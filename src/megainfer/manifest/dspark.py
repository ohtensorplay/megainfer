# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Universal Day-0 DSpark Parallel Block-Diffusion Speculative Draft Predictor.

Model-agnostic, pure-TensorPlay implementation of the DSpark block-diffusion
speculative draft head (zero external DL frameworks, zero external ``safetensors`` dependency,
zero per-model coupling — works with any :class:`~megainfer.manifest.ManifestModel`).

Architecture:
* Consumes ``K`` intermediate target hidden-state taps fused per draft layer
  via learned ``softmax(fuse_weight)`` + DFlare RMSNorm.
* Runs one parallel forward over ``[anchor_token, mask_1, ..., mask_M]``
  through a stack of bidirectional + cross-context DFlare attention blocks
  (keys/values concatenate ``[ctx_k || k]`` and ``[ctx_v || v]``).
* Refines draft logits via a lightweight Markov RNN head pre-folded into
  vocabulary space (``fold_weight = lm_head @ hidden_out``) with optional
  logit softcapping.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Sequence
from pathlib import Path

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F

from mega_spec.geometry import read_safetensors_shapes
from mega_models.llm.quant import dequantize_fp8_blockwise
from megainfer.manifest.schema import ManifestError, ManifestMetadata

_DSPARK_REQUIRED_KEYS = (
    "mask_embed",
    "fuse_weight",
    "norm.weight",
    "markov_head.dflare_norm.weight",
    "markov_head.markov_w1.weight",
    "markov_head.rnn_proj.weight",
    "markov_head.rnn_proj.bias",
    "markov_head.hidden_out.weight",
    "markov_head.hidden_out.bias",
)


def _single_file_shapes(shard: Path) -> dict[str, tuple[int, ...]]:
    with shard.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) < 8:
            return {}
        (header_len,) = struct.unpack("<Q", raw_len)
        header = json.loads(fh.read(header_len).decode("utf-8"))
    return {
        str(k): tuple(int(d) for d in v["shape"])
        for k, v in header.items()
        if k != "__metadata__"
        and isinstance(v, dict)
        and isinstance(v.get("shape"), list)
    }


def discover_dspark_source(
    package_root: Path,
    mtp_model_path: str | Path | None = None,
) -> Path | None:
    """Return the safetensors file or directory if DSpark draft weights exist."""

    candidates: list[Path] = []
    if mtp_model_path is not None:
        candidates.append(Path(mtp_model_path))
    sidecar = package_root / "mtp.safetensors"
    if sidecar.is_file():
        candidates.append(sidecar)
    candidates.append(package_root)

    for cand in candidates:
        shapes = (
            _single_file_shapes(cand)
            if cand.is_file()
            else read_safetensors_shapes(cand)
        )
        if shapes and all(k in shapes for k in _DSPARK_REQUIRED_KEYS):
            return cand
    return None


def _load_dspark_tensors(source: Path) -> dict[str, tp.Tensor]:
    shards = (
        [source]
        if source.is_file()
        else sorted(
            p for p in source.glob("*.safetensors") if not p.name.startswith("adapter_")
        )
    )
    raw: dict[str, tp.Tensor] = {}
    scales: dict[str, tp.Tensor] = {}
    for shard in shards:
        data = tp.load(str(shard), map_location="cpu", mmap=True)
        for k, v in data.items():
            if k.endswith("_scale_inv"):
                scales[k[: -len("_scale_inv")]] = v
            else:
                raw[k] = v
    out: dict[str, tp.Tensor] = {}
    for k, v in raw.items():
        if "float8" in str(v.dtype).lower():
            sc = scales.get(k)
            out[k] = dequantize_fp8_blockwise(v, sc) if sc is not None else v.float()
        else:
            out[k] = v
    return out


def _rms_norm(
    x: tp.Tensor,
    weight: tp.Tensor,
    eps: float,
    *,
    output_dtype: tp.dtype,
) -> tp.Tensor:
    xf = x.float()
    normed = xf * tp.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (normed * weight.float()).to(output_dtype)


class DSparkBlockPredictor(nn.Module):
    """Universal pure-TensorPlay DSpark parallel block-diffusion draft predictor."""

    uses_block_mtp_draft: bool = True
    eager_mtp_draft: bool = True
    supports_multistep_draft: bool = False

    def __init__(
        self,
        *,
        tensors: dict[str, tp.Tensor],
        meta: ManifestMetadata,
        embed_weight: tp.Tensor,
        lm_head_weight: tp.Tensor,
        embed_norm_weight: tp.Tensor | None = None,
        device: tp.device | str,
        dtype: tp.dtype,
        rope_theta: float = 1_000_000.0,
        softcap: float = 30.0,
        max_slots: int = 64,
    ) -> None:
        super().__init__()
        self.device = tp.device(device)
        self.dtype = dtype
        self.eps = float(meta.rms_norm_eps)
        self.softcap = float(softcap)
        self.embed_weight = embed_weight
        self.embed_norm_weight = embed_norm_weight
        self.lm_head_weight = lm_head_weight

        # Auto-infer full draft geometry directly from checkpoint tensors.
        num_layers = 0
        while f"layers.{num_layers}.self_attn.q_proj.weight" in tensors:
            num_layers += 1
        if num_layers <= 0:
            raise ManifestError("DSpark checkpoint has zero draft layers")
        self.num_layers = num_layers

        fuse_raw = tensors["fuse_weight"]
        if fuse_raw.ndim != 2 or int(fuse_raw.shape[0]) < num_layers + 1:
            raise ManifestError(
                f"DSpark fuse_weight shape {tuple(fuse_raw.shape)} incompatible "
                f"with num_layers={num_layers}"
            )
        self.num_feature_taps = int(fuse_raw.shape[1])
        self.hidden = int(tensors["mask_embed"].shape[-1])
        self.head_dim = int(tensors["layers.0.self_attn.q_norm.weight"].shape[-1])
        self.num_heads = int(
            tensors["layers.0.self_attn.q_proj.weight"].shape[0]
        ) // self.head_dim
        self.num_kv_heads = int(
            tensors["layers.0.self_attn.k_proj.weight"].shape[0]
        ) // self.head_dim
        self.rank = int(tensors["markov_head.markov_w1.weight"].shape[-1])

        # Spread feature taps evenly across target layers (works for any depth).
        self.aux_layer_indices: tuple[int, ...] = tuple(
            int(
                round(
                    i * max(0, meta.num_layers - 1) / max(1, self.num_feature_taps - 1)
                )
            )
            for i in range(self.num_feature_taps)
        )

        def _load(name: str, target_dtype: tp.dtype | None = None) -> tp.Tensor:
            if name not in tensors:
                raise ManifestError(f"DSpark checkpoint missing {name!r}")
            return tensors[name].to(
                device=self.device, dtype=target_dtype or self.dtype
            ).contiguous()

        self.fuse_alpha = tp.softmax(_load("fuse_weight", tp.float32), dim=-1)
        self.mask_embed = _load("mask_embed")
        self.norm_weight = _load("norm.weight")

        self.layers: list[dict[str, tp.Tensor]] = []
        for idx in range(self.num_layers):
            prefix = f"layers.{idx}."
            attn = f"{prefix}self_attn."
            self.layers.append(
                {
                    "input_norm": _load(prefix + "input_layernorm.weight"),
                    "post_norm": _load(prefix + "post_attention_layernorm.weight"),
                    "dflare_norm": _load(prefix + "dflare_norm.weight"),
                    "q": _load(attn + "q_proj.weight"),
                    "k": _load(attn + "k_proj.weight"),
                    "v": _load(attn + "v_proj.weight"),
                    "k_ctx": _load(attn + "k_proj_ctx.weight"),
                    "v_ctx": _load(attn + "v_proj_ctx.weight"),
                    "o": _load(attn + "o_proj.weight"),
                    "q_norm": _load(attn + "q_norm.weight"),
                    "k_norm": _load(attn + "k_norm.weight"),
                    "k_norm_ctx": _load(attn + "k_norm_ctx.weight"),
                    "gate": _load(prefix + "mlp.gate_proj.weight"),
                    "up": _load(prefix + "mlp.up_proj.weight"),
                    "down": _load(prefix + "mlp.down_proj.weight"),
                }
            )

        self.markov_dflare = _load("markov_head.dflare_norm.weight")
        self.markov_w1 = _load("markov_head.markov_w1.weight")
        self.rnn_proj = _load("markov_head.rnn_proj.weight", tp.float32)
        self.rnn_bias = _load("markov_head.rnn_proj.bias", tp.float32)
        hidden_out = _load("markov_head.hidden_out.weight", tp.float32)
        hidden_bias = _load("markov_head.hidden_out.bias", tp.float32)

        # Pre-fold Markov head output projection into target vocabulary space.
        self.fold_weight = tp.matmul(lm_head_weight.float(), hidden_out)
        self.fold_bias = tp.matmul(lm_head_weight.float(), hidden_bias)

        inv_freq = 1.0 / (
            float(rope_theta)
            ** (
                tp.arange(0, self.head_dim, 2, dtype=tp.float32, device=self.device)
                / self.head_dim
            )
        )
        self.register_buffer("_inv_freq", inv_freq, persistent=False)
        self.register_buffer(
            "state",
            tp.zeros((max_slots, self.rank), dtype=self.dtype, device=self.device),
            persistent=False,
        )

    @classmethod
    def from_checkpoint(
        cls,
        source: Path,
        meta: ManifestMetadata,
        *,
        embed_weight: tp.Tensor,
        lm_head_weight: tp.Tensor,
        embed_norm_weight: tp.Tensor | None = None,
        device: tp.device | str,
        dtype: tp.dtype,
    ) -> DSparkBlockPredictor:
        tensors = _load_dspark_tensors(source)
        return cls(
            tensors=tensors,
            meta=meta,
            embed_weight=embed_weight,
            lm_head_weight=lm_head_weight,
            embed_norm_weight=embed_norm_weight,
            device=device,
            dtype=dtype,
            rope_theta=meta.rope_theta,
        )

    def reset_slot(self, slot: int) -> None:
        if 0 <= slot < int(self.state.shape[0]):
            self.state[slot].zero_()

    def fuse_aux_hidden_states(self, tapped: Sequence[tp.Tensor]) -> tp.Tensor:
        """Stack ``K`` tapped target layer features into ``[T, K, H]``."""

        return tp.stack(tuple(tapped), dim=1)

    def _embed_tokens(self, token_ids: tp.Tensor) -> tp.Tensor:
        emb = F.embedding(token_ids, self.embed_weight)
        if self.embed_norm_weight is not None:
            return _rms_norm(
                emb, self.embed_norm_weight, self.eps, output_dtype=self.dtype
            )
        return emb.to(self.dtype)

    def _rope(self, x: tp.Tensor, positions: tp.Tensor) -> tp.Tensor:
        angles = positions.float().reshape(-1, 1) * self._inv_freq.reshape(1, -1)
        half = int(x.shape[-1]) // 2
        cos = tp.cos(angles).to(x.dtype).reshape(-1, 1, half)
        sin = tp.sin(angles).to(x.dtype).reshape(-1, 1, half)
        return tp.cat(
            (x[..., :half] * cos - x[..., half:] * sin, x[..., half:] * cos + x[..., :half] * sin),
            dim=-1,
        )

    def _mix(self, features: tp.Tensor, row: int, weight: tp.Tensor) -> tp.Tensor:
        mixed = tp.sum(
            features.float() * self.fuse_alpha[row].reshape(1, -1, 1),
            dim=1,
        )
        return _rms_norm(mixed, weight, self.eps, output_dtype=self.dtype)

    def _head_norm(self, x: tp.Tensor, weight: tp.Tensor, num_heads: int) -> tp.Tensor:
        shaped = x.reshape(int(x.shape[0]), num_heads, self.head_dim)
        return _rms_norm(
            shaped,
            weight.reshape(1, 1, self.head_dim),
            self.eps,
            output_dtype=self.dtype,
        )

    def _run_layers(
        self,
        x: tp.Tensor,
        features: tp.Tensor,
        positions: tp.Tensor,
    ) -> tp.Tensor:
        tokens = int(x.shape[0])
        repeat = self.num_heads // self.num_kv_heads
        residual: tp.Tensor | None = None
        for index, weights in enumerate(self.layers):
            context = self._mix(features[:tokens], index, weights["dflare_norm"])
            ctx_k = self._head_norm(
                F.linear(context, weights["k_ctx"]),
                weights["k_norm_ctx"],
                self.num_kv_heads,
            )
            ctx_k = self._rope(ctx_k, positions)
            ctx_v = F.linear(context, weights["v_ctx"]).reshape(
                tokens, self.num_kv_heads, self.head_dim
            )

            if residual is None:
                residual = x
                hidden = _rms_norm(
                    x, weights["input_norm"], self.eps, output_dtype=self.dtype
                )
            else:
                residual = residual + x
                hidden = _rms_norm(
                    residual, weights["input_norm"], self.eps, output_dtype=self.dtype
                )

            q = self._rope(
                self._head_norm(
                    F.linear(hidden, weights["q"]),
                    weights["q_norm"],
                    self.num_heads,
                ),
                positions,
            )
            k = self._rope(
                self._head_norm(
                    F.linear(hidden, weights["k"]),
                    weights["k_norm"],
                    self.num_kv_heads,
                ),
                positions,
            )
            v = F.linear(hidden, weights["v"]).reshape(
                tokens, self.num_kv_heads, self.head_dim
            )

            all_k = tp.cat((ctx_k, k), dim=0)
            all_v = tp.cat((ctx_v, v), dim=0)
            if repeat > 1:
                all_k = all_k.repeat_interleave(repeat, dim=1)
                all_v = all_v.repeat_interleave(repeat, dim=1)

            # [1, H, T, D] bidirectional SDPA over [ctx || self]
            q_sdpa = q.transpose(0, 1).unsqueeze(0)
            k_sdpa = all_k.transpose(0, 1).unsqueeze(0)
            v_sdpa = all_v.transpose(0, 1).unsqueeze(0)
            attended = (
                F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, is_causal=False)
                .squeeze(0)
                .transpose(0, 1)
                .reshape(tokens, self.num_heads * self.head_dim)
            )
            residual = residual + F.linear(attended, weights["o"])

            hidden = _rms_norm(
                residual, weights["post_norm"], self.eps, output_dtype=self.dtype
            )
            activated = (
                F.silu(F.linear(hidden, weights["gate"]).float())
                * F.linear(hidden, weights["up"]).float()
            ).to(self.dtype)
            x = F.linear(activated, weights["down"])

        assert residual is not None
        return _rms_norm(
            residual + x, self.norm_weight, self.eps, output_dtype=self.dtype
        )

    def _softcap(self, logits: tp.Tensor) -> tp.Tensor:
        if self.softcap <= 0.0:
            return logits
        return self.softcap * tp.tanh(logits / self.softcap)

    def forward(
        self,
        batch,
        target_hidden_states: tp.Tensor,
        cache,
        *,
        features: tp.Tensor | None = None,
        slot: int = 0,
    ) -> tp.Tensor:
        del cache
        feat = target_hidden_states if features is None else features
        tokens = int(batch.input_ids.shape[0])
        if int(feat.shape[0]) < tokens or int(feat.shape[1]) != self.num_feature_taps:
            raise ValueError(
                f"DSpark requires [{tokens}, {self.num_feature_taps}, {self.hidden}] features, "
                f"got {tuple(feat.shape)}"
            )
        slot_idx = slot % int(self.state.shape[0])
        x = self._embed_tokens(batch.input_ids)
        hidden = self._run_layers(x, feat, batch.positions)
        base_logits = F.linear(hidden, self.lm_head_weight)
        f_rnn = self._mix(feat[:tokens], self.num_layers, self.markov_dflare)
        context_input = tp.cat(
            (hidden[tokens - 1 : tokens].float(), f_rnn[tokens - 1 : tokens].float()),
            dim=-1,
        )
        context_bias = (
            tp.matmul(
                context_input, self.rnn_proj[:, 2 * self.rank :].transpose(0, 1)
            )
            + self.rnn_bias
        )
        last = batch.input_ids[tokens - 1 : tokens].long()
        prev = tp.index_select(self.markov_w1, 0, last)
        state_input = tp.cat(
            (self.state[slot_idx : slot_idx + 1].float(), prev.float()), dim=-1
        )
        raw = context_bias + tp.matmul(
            state_input, self.rnn_proj[:, : 2 * self.rank].transpose(0, 1)
        )
        gate_raw, candidate_raw, out_raw = raw.chunk(3, dim=-1)
        gate = tp.sigmoid(gate_raw)
        candidate = tp.tanh(candidate_raw)
        updated = (
            gate * self.state[slot_idx : slot_idx + 1].float()
            + (1.0 - gate) * candidate
        )
        self.state[slot_idx : slot_idx + 1] = updated.to(self.dtype)
        latent = tp.tanh(out_raw)
        bias = self.fold_bias + tp.matmul(latent, self.fold_weight.transpose(0, 1))
        return self._softcap(base_logits.float() + bias)

    @tp.inference_mode()
    def draft_block(
        self,
        anchor_id: int,
        features: tp.Tensor,
        anchor_position: int,
        slot: int,
        count: int = 7,
    ) -> tuple[int, ...]:
        """Propose ``count`` draft tokens in one parallel block-diffusion pass."""

        slot_idx = slot % int(self.state.shape[0])
        block = count + 1
        anchor = self._embed_tokens(
            tp.tensor((anchor_id,), dtype=tp.int64, device=self.device)
        )
        masks = self.mask_embed.reshape(1, -1).expand(count, -1)
        block_input = tp.cat((anchor, masks), dim=0)
        anchor_features = features.reshape(1, self.num_feature_taps, self.hidden)
        block_features = anchor_features.expand(block, -1, -1)
        positions = tp.arange(
            anchor_position,
            anchor_position + block,
            dtype=tp.int64,
            device=self.device,
        )
        hidden = self._run_layers(block_input, block_features, positions)
        base_logits = F.linear(hidden, self.lm_head_weight).float()
        f_rnn = self._mix(anchor_features, self.num_layers, self.markov_dflare)
        context_bias = (
            tp.matmul(
                tp.cat(
                    (hidden[1:block].float(), f_rnn.expand(count, -1).float()),
                    dim=-1,
                ),
                self.rnn_proj[:, 2 * self.rank :].transpose(0, 1),
            )
            + self.rnn_bias
        )
        state = self.state[slot_idx : slot_idx + 1].float()
        previous = anchor_id
        drafts: list[int] = []
        for step in range(count):
            prev = tp.index_select(
                self.markov_w1,
                0,
                tp.tensor((previous,), dtype=tp.int64, device=self.device),
            )
            state_input = tp.cat((state, prev.float()), dim=-1)
            raw = context_bias[step] + tp.matmul(
                state_input, self.rnn_proj[:, : 2 * self.rank].transpose(0, 1)
            )
            gate_raw, candidate_raw, out_raw = raw.chunk(3, dim=-1)
            gate = tp.sigmoid(gate_raw)
            candidate = tp.tanh(candidate_raw)
            state = gate * state + (1.0 - gate) * candidate
            latent = tp.tanh(out_raw)
            bias = self.fold_bias + tp.matmul(latent, self.fold_weight.transpose(0, 1))
            logits = self._softcap(base_logits[step + 1] + bias)
            previous = int(tp.argmax(logits, dim=-1).item())
            drafts.append(previous)
        self.state[slot_idx : slot_idx + 1] = state.to(self.dtype)
        return tuple(drafts)

    def compute_logits(
        self,
        hidden_states: tp.Tensor,
        lm_head_weight: tp.Tensor,
    ) -> tp.Tensor:
        del lm_head_weight
        return hidden_states


__all__ = ["DSparkBlockPredictor", "discover_dspark_source"]
