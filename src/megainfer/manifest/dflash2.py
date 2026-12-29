# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Universal Day-0 DFlash & DFlash-2 (DF2) Block-Diffusion Speculative Draft Predictor.

Pure-TensorPlay implementation supporting both **DFlash-1** (``DFlashDraftModel``)
and **DFlash-2 / DF2** (``DFlash2DraftModel``, Inco AI / Z-Lab 2026) with zero
external DL frameworks or external ``safetensors`` dependency, auto-discovered by
:class:`~megainfer.manifest.ManifestModel`:

* **Multi-layer target feature KV injection**: taps ``target_layer_ids``, fuses
  via ``fc`` + ``hidden_norm``, and injects target context K/V into every draft
  layer's non-causal attention (``K = [K_ctx || K_block]``, ``V = [V_ctx || V_block]``).
* **DF2 Grouped Dynamic Causal Convolutions** (``attention_conv``, ``mlp_conv``):
  two-tap (or ``K``-tap) dynamic depthwise grouped causal convolutions around
  attention and MLP sublayers eliminate suffix decay while keeping full single-pass
  block parallelism.
* **DF2 Low-Rank Bilinear Candidate Path Selector** (``candidate_selector``):
  scores top-``selector_top_k`` candidates per slot via
  ``Score(b | a) = U_t(b) + <A(a) * H(h_t), B(b)>`` and traces a coherent draft
  path (greedy or globally optimal Viterbi DP).
"""

from __future__ import annotations

import json
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F

from mega_spec.geometry import read_safetensors_shapes
from mega_models.llm.quant import dequantize_fp8_blockwise
from megainfer.manifest.schema import ManifestError, ManifestMetadata

_DFLASH_ARCHS = frozenset({"DFlashDraftModel", "DFlash2DraftModel"})


@dataclass(frozen=True, slots=True)
class DFlash2Config:
    """Configuration contract for DFlash-1 / DFlash-2 (DF2) draft checkpoints."""

    block_size: int = 8
    target_layer_ids: tuple[int, ...] = ()
    mask_token_id: int = 0
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 0
    selector_top_k: int = 16
    path_decoding: str = "viterbi"  # "greedy" | "viterbi"

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> DFlash2Config:
        inner = raw.get("dflash_config")
        cfg = inner if isinstance(inner, Mapping) else raw
        tids_raw = cfg.get("target_layer_ids") or ()
        tids = tuple(int(i) for i in tids_raw)
        return cls(
            block_size=max(2, int(cfg.get("block_size") or 8)),
            target_layer_ids=tids,
            mask_token_id=int(cfg.get("mask_token_id") or 0),
            conv_kernel_size=max(1, int(cfg.get("conv_kernel_size") or 2)),
            conv_group_size=max(1, int(cfg.get("conv_group_size") or 16)),
            selector_rank=max(0, int(cfg.get("selector_rank") or 0)),
            selector_top_k=max(1, int(cfg.get("selector_top_k") or 16)),
            path_decoding=str(cfg.get("path_decoding") or "viterbi").lower(),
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


def discover_dflash2_source(
    package_root: Path,
    mtp_model_path: str | Path | None = None,
) -> Path | None:
    """Detect a DFlash-1 or DFlash-2 (DF2) draft checkpoint directory or shard."""

    candidates: list[Path] = []
    if mtp_model_path is not None:
        candidates.append(Path(mtp_model_path))
    sidecar = package_root / "dflash2.safetensors"
    if sidecar.is_file():
        candidates.append(sidecar)
    sidecar_mtp = package_root / "mtp.safetensors"
    if sidecar_mtp.is_file():
        candidates.append(sidecar_mtp)

    for cand in candidates:
        cfg_file = (cand.parent if cand.is_file() else cand) / "config.json"
        if cfg_file.is_file():
            try:
                raw = json.loads(cfg_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                raw = {}
            if isinstance(raw, dict):
                archs = raw.get("architectures") or ()
                if "dflash_config" in raw or any(
                    str(a) in _DFLASH_ARCHS for a in archs
                ):
                    return cand
        shapes = (
            _single_file_shapes(cand)
            if cand.is_file()
            else read_safetensors_shapes(cand)
        )
        if shapes and any(
            k.startswith("candidate_selector.")
            or ".attention_conv." in k
            or ".mlp_conv." in k
            for k in shapes
        ):
            return cand
    return None


def _load_dflash2_tensors(source: Path) -> dict[str, tp.Tensor]:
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


class GroupedDynamicCausalConv(nn.Module):
    """DF2 grouped dynamic causal depthwise convolution (2-tap or ``K``-tap).

    For each position ``t`` and channel group ``g``:
        ``k_t = base_kernel + kernel_projection(x_t)``  (shape ``[T, G, K]``)
        ``y_t = sum_{j=0}^{K-1} k_{t, g, j} * x_{t - j}``
    where ``x_{t - j} = 0`` for ``t - j < 0`` (strictly causal across the draft block).
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        kernel_size: int = 2,
        group_size: int = 16,
        device: tp.device | str,
        dtype: tp.dtype,
    ) -> None:
        super().__init__()
        if hidden_size % group_size != 0:
            raise ManifestError(
                f"DF2 hidden_size ({hidden_size}) must be divisible by conv_group_size ({group_size})"
            )
        self.hidden_size = int(hidden_size)
        self.kernel_size = int(kernel_size)
        self.group_size = int(group_size)
        self.num_groups = self.hidden_size // self.group_size

        base = tp.zeros((self.num_groups, self.kernel_size), dtype=dtype, device=device)
        base[:, 0] = 1.0  # Identity initialization at tap 0
        self.base_kernel = nn.Parameter(base, requires_grad=False)
        self.kernel_projection = nn.Linear(
            self.hidden_size,
            self.num_groups * self.kernel_size,
            bias=True,
            device=device,
            dtype=dtype,
        )

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        """Apply grouped dynamic causal conv to ``x`` of shape ``[T, H]``."""

        t_len, hidden = int(x.shape[0]), int(x.shape[1])
        g = self.num_groups
        k = self.kernel_size
        gs = self.group_size

        dyn = self.kernel_projection(x).reshape(t_len, g, k)
        kernels = self.base_kernel.unsqueeze(0) + dyn  # [T, G, K]
        x_grp = x.reshape(t_len, g, gs)

        # Tap 0 (current position)
        out = kernels[:, :, 0:1] * x_grp
        # Causal predecessor taps 1 .. K-1
        for tap in range(1, k):
            if tap >= t_len:
                break
            shifted = tp.cat(
                (
                    tp.zeros((tap, g, gs), dtype=x.dtype, device=x.device),
                    x_grp[: t_len - tap],
                ),
                dim=0,
            )
            out = out + kernels[:, :, tap : tap + 1] * shifted
        return out.reshape(t_len, hidden)


class CandidatePathSelector(nn.Module):
    """DF2 low-rank bilinear candidate path selector.

    For each draft slot ``t = 0 .. M-1`` with top-``K`` candidates ``C_t``:
        ``Score_t(b | a) = U_t(b) + <A(a) * H(h_t), B(b)>``
    where ``A`` is ``predecessor_codebook [V, R]``, ``B`` is
    ``successor_codebook [V, R]``, and ``H`` is ``hidden_projection [R, H]``.
    """

    def __init__(
        self,
        *,
        vocab_size: int,
        hidden_size: int,
        rank: int,
        top_k: int = 16,
        device: tp.device | str,
        dtype: tp.dtype,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.rank = int(rank)
        self.top_k = max(1, min(int(top_k), self.vocab_size))
        self.predecessor_codebook = nn.Parameter(
            tp.zeros((self.vocab_size, self.rank), dtype=dtype, device=device),
            requires_grad=False,
        )
        self.successor_codebook = nn.Parameter(
            tp.zeros((self.vocab_size, self.rank), dtype=dtype, device=device),
            requires_grad=False,
        )
        self.hidden_projection = nn.Parameter(
            tp.zeros((self.rank, self.hidden_size), dtype=dtype, device=device),
            requires_grad=False,
        )

    @tp.inference_mode()
    def select_path(
        self,
        *,
        anchor_id: int,
        base_logits: tp.Tensor,  # [M, V]
        hidden_states: tp.Tensor,  # [M, H]
        mode: str = "viterbi",
    ) -> tuple[int, ...]:
        """Trace a coherent ``M``-token draft path conditioned on ``anchor_id``."""

        m = int(base_logits.shape[0])
        if m == 0:
            return ()
        k = min(self.top_k, int(base_logits.shape[1]))
        # Extract top-K unary scores & token IDs per draft slot
        unary_vals, cand_ids = tp.topk(base_logits.float(), k, dim=-1)  # [M, K]
        h_proj = F.linear(
            hidden_states.float(), self.hidden_projection.float()
        )  # [M, R]
        b_all = tp.index_select(
            self.successor_codebook.float(), 0, cand_ids.reshape(-1)
        ).reshape(m, k, self.rank)  # [M, K, R]

        if mode == "greedy" or m == 1:
            prev_id = int(anchor_id)
            chosen: list[int] = []
            for step in range(m):
                a_vec = self.predecessor_codebook[prev_id].float()  # [R]
                query = a_vec * h_proj[step]  # [R]
                trans = tp.matmul(b_all[step], query)  # [K]
                scores = unary_vals[step] + trans
                best_idx = int(tp.argmax(scores, dim=-1).item())
                prev_id = int(cand_ids[step, best_idx].item())
                chosen.append(prev_id)
            return tuple(chosen)

        # Exact Viterbi DP over M x K lattice (globally maximizes cumulative path score)
        a0 = self.predecessor_codebook[int(anchor_id)].float()  # [R]
        dp = unary_vals[0] + tp.matmul(b_all[0], a0 * h_proj[0])  # [K]
        backptrs: list[list[int]] = []
        for step in range(1, m):
            a_prev = tp.index_select(
                self.predecessor_codebook.float(), 0, cand_ids[step - 1]
            )  # [K_prev, R]
            q_prev = a_prev * h_proj[step].unsqueeze(0)  # [K_prev, R]
            # [K_prev, K_cur] transition matrix
            trans = tp.matmul(q_prev, b_all[step].transpose(0, 1))
            total = dp.unsqueeze(1) + trans + unary_vals[step].unsqueeze(0)
            best_vals, best_prev = total.max(dim=0)  # [K_cur]
            dp = best_vals
            backptrs.append([int(x) for x in best_prev.tolist()])

        # Backtrack globally optimal path
        idx = int(tp.argmax(dp, dim=-1).item())
        path_indices = [idx]
        for step in range(m - 2, -1, -1):
            idx = backptrs[step][idx]
            path_indices.append(idx)
        path_indices.reverse()
        return tuple(
            int(cand_ids[step, path_indices[step]].item()) for step in range(m)
        )


class DFlash2BlockPredictor(nn.Module):
    """Unified pure-TensorPlay DFlash-1 & DFlash-2 (DF2) parallel block-diffusion drafter."""

    uses_block_mtp_draft: bool = True
    eager_mtp_draft: bool = True
    supports_multistep_draft: bool = False
    num_feature_taps: int = 1

    def __init__(
        self,
        *,
        config: DFlash2Config,
        tensors: dict[str, tp.Tensor],
        meta: ManifestMetadata,
        embed_weight: tp.Tensor,
        lm_head_weight: tp.Tensor,
        device: tp.device | str,
        dtype: tp.dtype,
    ) -> None:
        super().__init__()
        self.config = config
        self.device = tp.device(device)
        self.dtype = dtype
        self.eps = float(meta.rms_norm_eps)
        self.hidden = int(meta.hidden_size)
        self.vocab_size = int(meta.vocab_size)
        self.embed_weight = embed_weight
        self.lm_head_weight = lm_head_weight

        # Detect layer prefix ("model.layers." or "layers.")
        lp = "model.layers." if "model.layers.0.self_attn.o_proj.weight" in tensors else "layers."
        num_layers = 0
        while f"{lp}{num_layers}.self_attn.o_proj.weight" in tensors:
            num_layers += 1
        if num_layers <= 0:
            raise ManifestError("DFlash/DF2 checkpoint has zero draft layers")
        self.num_layers = num_layers

        def _get(*keys: str, required: bool = True) -> tp.Tensor | None:
            for k in keys:
                if k in tensors:
                    return tensors[k].to(device=self.device, dtype=self.dtype).contiguous()
            if required:
                raise ManifestError(f"DFlash/DF2 checkpoint missing any of {keys}")
            return None

        self.fc_weight = _get("fc.weight", "model.fc.weight")
        assert self.fc_weight is not None
        self.hidden_norm = _get("hidden_norm.weight", "model.hidden_norm.weight", required=False)
        self.norm_weight = _get("norm.weight", "model.norm.weight")
        assert self.norm_weight is not None
        self.mask_embed = _get("mask_embed", "model.mask_embed", required=False)

        # Target feature tap layers (from config or evenly spaced matching fc.weight width)
        num_taps = max(1, int(self.fc_weight.shape[1]) // self.hidden)
        if config.target_layer_ids and len(config.target_layer_ids) == num_taps:
            self.aux_layer_indices: tuple[int, ...] = tuple(
                max(0, min(meta.num_layers - 1, idx))
                for idx in config.target_layer_ids
            )
        else:
            self.aux_layer_indices = tuple(
                int(round(i * max(0, meta.num_layers - 1) / max(1, num_taps - 1)))
                for i in range(num_taps)
            )

        # Infer attention geometry from layer 0
        q_w0 = _get(f"{lp}0.self_attn.q_proj.weight")
        k_w0 = _get(f"{lp}0.self_attn.k_proj.weight")
        assert q_w0 is not None and k_w0 is not None
        qn0 = _get(f"{lp}0.self_attn.q_norm.weight", required=False)
        self.head_dim = int(qn0.shape[-1]) if qn0 is not None else int(meta.head_dim)
        self.num_heads = int(q_w0.shape[0]) // self.head_dim
        self.num_kv_heads = int(k_w0.shape[0]) // self.head_dim

        self.layers: list[dict[str, Any]] = []
        self.has_dynamic_conv: bool = False
        for idx in range(self.num_layers):
            p = f"{lp}{idx}."
            attn = f"{p}self_attn."
            mlp = f"{p}mlp."

            attn_conv: GroupedDynamicCausalConv | None = None
            if f"{attn}attention_conv.base_kernel" in tensors:
                attn_conv = self._build_conv(tensors, f"{attn}attention_conv.")
                self.has_dynamic_conv = True

            mlp_conv: GroupedDynamicCausalConv | None = None
            if f"{mlp}mlp_conv.base_kernel" in tensors:
                mlp_conv = self._build_conv(tensors, f"{mlp}mlp_conv.")
                self.has_dynamic_conv = True

            gate_up_w = _get(f"{mlp}gate_up_proj.weight", required=False)
            if gate_up_w is not None:
                half = int(gate_up_w.shape[0]) // 2
                gate_w, up_w = gate_up_w[:half].contiguous(), gate_up_w[half:].contiguous()
            else:
                gate_w = _get(f"{mlp}gate_proj.weight")
                up_w = _get(f"{mlp}up_proj.weight")

            self.layers.append(
                {
                    "input_norm": _get(f"{p}input_layernorm.weight"),
                    "post_norm": _get(f"{p}post_attention_layernorm.weight"),
                    "q": _get(f"{attn}q_proj.weight"),
                    "k": _get(f"{attn}k_proj.weight"),
                    "v": _get(f"{attn}v_proj.weight"),
                    "o": _get(f"{attn}o_proj.weight"),
                    "q_norm": _get(f"{attn}q_norm.weight", required=False),
                    "k_norm": _get(f"{attn}k_norm.weight", required=False),
                    "k_ctx": _get(f"{attn}k_proj_ctx.weight", required=False),
                    "v_ctx": _get(f"{attn}v_proj_ctx.weight", required=False),
                    "attn_conv": attn_conv,
                    "mlp_conv": mlp_conv,
                    "gate": gate_w,
                    "up": up_w,
                    "down": _get(f"{mlp}down_proj.weight"),
                }
            )

        # Optional DF2 Low-Rank Bilinear Candidate Path Selector
        self.candidate_selector: CandidatePathSelector | None = None
        pred_cb = _get(
            "candidate_selector.predecessor_codebook",
            "candidate_selector.predecessor_codebook.weight",
            required=False,
        )
        succ_cb = _get(
            "candidate_selector.successor_codebook",
            "candidate_selector.successor_codebook.weight",
            required=False,
        )
        hid_proj = _get(
            "candidate_selector.hidden_projection",
            "candidate_selector.hidden_projection.weight",
            required=False,
        )
        if pred_cb is not None and succ_cb is not None and hid_proj is not None:
            rank = int(pred_cb.shape[1])
            selector = CandidatePathSelector(
                vocab_size=int(pred_cb.shape[0]),
                hidden_size=int(hid_proj.shape[1]),
                rank=rank,
                top_k=config.selector_top_k,
                device=self.device,
                dtype=self.dtype,
            )
            with tp.no_grad():
                selector.predecessor_codebook.copy_(pred_cb)
                selector.successor_codebook.copy_(succ_cb)
                selector.hidden_projection.copy_(hid_proj)
            self.candidate_selector = selector

        inv_freq = 1.0 / (
            float(meta.rope_theta)
            ** (
                tp.arange(0, self.head_dim, 2, dtype=tp.float32, device=self.device)
                / self.head_dim
            )
        )
        self.register_buffer("_inv_freq", inv_freq, persistent=False)

    def _build_conv(
        self, tensors: dict[str, tp.Tensor], prefix: str
    ) -> GroupedDynamicCausalConv:
        base_k = tensors[f"{prefix}base_kernel"]
        num_groups, kernel_size = int(base_k.shape[0]), int(base_k.shape[1])
        group_size = self.hidden // num_groups
        conv = GroupedDynamicCausalConv(
            hidden_size=self.hidden,
            kernel_size=kernel_size,
            group_size=group_size,
            device=self.device,
            dtype=self.dtype,
        )
        with tp.no_grad():
            conv.base_kernel.copy_(base_k.to(device=self.device, dtype=self.dtype))
            conv.kernel_projection.weight.copy_(
                tensors[f"{prefix}kernel_projection.weight"].to(
                    device=self.device, dtype=self.dtype
                )
            )
            bias_key = f"{prefix}kernel_projection.bias"
            if bias_key in tensors:
                conv.kernel_projection.bias.copy_(
                    tensors[bias_key].to(device=self.device, dtype=self.dtype)
                )
            else:
                conv.kernel_projection.bias.zero_()
        return conv

    @classmethod
    def from_checkpoint(
        cls,
        source: Path,
        meta: ManifestMetadata,
        *,
        embed_weight: tp.Tensor,
        lm_head_weight: tp.Tensor,
        device: tp.device | str,
        dtype: tp.dtype,
    ) -> DFlash2BlockPredictor:
        cfg_file = (source.parent if source.is_file() else source) / "config.json"
        if cfg_file.is_file():
            raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            cfg = DFlash2Config.from_dict(raw_cfg if isinstance(raw_cfg, dict) else {})
        else:
            cfg = DFlash2Config()
        tensors = _load_dflash2_tensors(source)
        return cls(
            config=cfg,
            tensors=tensors,
            meta=meta,
            embed_weight=embed_weight,
            lm_head_weight=lm_head_weight,
            device=device,
            dtype=dtype,
        )

    def fuse_aux_hidden_states(self, tapped: Sequence[tp.Tensor]) -> tp.Tensor:
        """Project concatenated target layer taps ``[T, K*H] -> [T, H]``."""

        fused = F.linear(tp.cat(tuple(tapped), dim=-1), self.fc_weight)
        if self.hidden_norm is not None:
            return _rms_norm(fused, self.hidden_norm, self.eps, output_dtype=self.dtype)
        return fused.to(self.dtype)

    def _rope(self, x: tp.Tensor, positions: tp.Tensor) -> tp.Tensor:
        angles = positions.float().reshape(-1, 1) * self._inv_freq.reshape(1, -1)
        half = int(x.shape[-1]) // 2
        cos = tp.cos(angles).to(x.dtype).reshape(-1, 1, half)
        sin = tp.sin(angles).to(x.dtype).reshape(-1, 1, half)
        return tp.cat(
            (x[..., :half] * cos - x[..., half:] * sin, x[..., half:] * cos + x[..., :half] * sin),
            dim=-1,
        )

    def _mask_embedding(self, count: int) -> tp.Tensor:
        if self.mask_embed is not None:
            return self.mask_embed.reshape(1, -1).expand(count, -1)
        mask_id = max(0, min(self.vocab_size - 1, self.config.mask_token_id))
        emb = F.embedding(
            tp.full((count,), mask_id, dtype=tp.int64, device=self.device),
            self.embed_weight,
        )
        return emb.to(self.dtype)

    def _run_layers(
        self,
        x: tp.Tensor,
        target_ctx: tp.Tensor,
        positions: tp.Tensor,
    ) -> tp.Tensor:
        tokens = int(x.shape[0])
        ctx_len = int(target_ctx.shape[0])
        repeat = self.num_heads // self.num_kv_heads
        ctx_positions = positions[:ctx_len]

        h = x
        for layer in self.layers:
            residual = h
            normed = _rms_norm(h, layer["input_norm"], self.eps, output_dtype=self.dtype)
            if layer["attn_conv"] is not None:
                normed = layer["attn_conv"](normed)

            q = F.linear(normed, layer["q"]).reshape(tokens, self.num_heads, self.head_dim)
            k = F.linear(normed, layer["k"]).reshape(tokens, self.num_kv_heads, self.head_dim)
            v = F.linear(normed, layer["v"]).reshape(tokens, self.num_kv_heads, self.head_dim)

            k_ctx_w = layer["k_ctx"] if layer["k_ctx"] is not None else layer["k"]
            v_ctx_w = layer["v_ctx"] if layer["v_ctx"] is not None else layer["v"]
            k_ctx = F.linear(target_ctx, k_ctx_w).reshape(
                ctx_len, self.num_kv_heads, self.head_dim
            )
            v_ctx = F.linear(target_ctx, v_ctx_w).reshape(
                ctx_len, self.num_kv_heads, self.head_dim
            )

            if layer["q_norm"] is not None and layer["k_norm"] is not None:
                q = _rms_norm(q, layer["q_norm"], self.eps, output_dtype=self.dtype)
                k = _rms_norm(k, layer["k_norm"], self.eps, output_dtype=self.dtype)
                k_ctx = _rms_norm(k_ctx, layer["k_norm"], self.eps, output_dtype=self.dtype)

            q = self._rope(q, positions)
            k = self._rope(k, positions)
            k_ctx = self._rope(k_ctx, ctx_positions)

            all_k = tp.cat((k_ctx, k), dim=0)
            all_v = tp.cat((v_ctx, v), dim=0)
            if repeat > 1:
                all_k = all_k.repeat_interleave(repeat, dim=1)
                all_v = all_v.repeat_interleave(repeat, dim=1)

            attended = (
                F.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0),
                    all_k.transpose(0, 1).unsqueeze(0),
                    all_v.transpose(0, 1).unsqueeze(0),
                    is_causal=False,
                )
                .squeeze(0)
                .transpose(0, 1)
                .reshape(tokens, self.num_heads * self.head_dim)
            )
            h = residual + F.linear(attended, layer["o"])

            residual2 = h
            normed2 = _rms_norm(h, layer["post_norm"], self.eps, output_dtype=self.dtype)
            if layer["mlp_conv"] is not None:
                normed2 = layer["mlp_conv"](normed2)
            act = (
                F.silu(F.linear(normed2, layer["gate"]).float())
                * F.linear(normed2, layer["up"]).float()
            ).to(self.dtype)
            h = residual2 + F.linear(act, layer["down"])

        return _rms_norm(h, self.norm_weight, self.eps, output_dtype=self.dtype)

    @tp.inference_mode()
    def draft_block(
        self,
        anchor_id: int,
        features: tp.Tensor,
        anchor_position: int,
        slot: int,
        count: int = 7,
    ) -> tuple[int, ...]:
        """Propose ``count`` coherent draft tokens in one parallel DF2 pass."""

        del slot
        block = count + 1
        anchor_emb = F.embedding(
            tp.tensor((anchor_id,), dtype=tp.int64, device=self.device),
            self.embed_weight,
        ).to(self.dtype)
        masks = self._mask_embedding(count)
        block_input = tp.cat((anchor_emb, masks), dim=0)
        target_ctx = features.reshape(1, self.hidden).to(
            device=self.device, dtype=self.dtype
        )
        positions = tp.arange(
            anchor_position,
            anchor_position + block,
            dtype=tp.int64,
            device=self.device,
        )
        hidden = self._run_layers(block_input, target_ctx, positions)
        draft_hidden = hidden[1:block]  # [count, H]
        base_logits = F.linear(draft_hidden, self.lm_head_weight)  # [count, V]

        if self.candidate_selector is not None:
            return self.candidate_selector.select_path(
                anchor_id=anchor_id,
                base_logits=base_logits,
                hidden_states=draft_hidden,
                mode=self.config.path_decoding,
            )
        return tuple(int(tok) for tok in tp.argmax(base_logits, dim=-1).tolist())

    def compute_logits(
        self,
        hidden_states: tp.Tensor,
        lm_head_weight: tp.Tensor,
    ) -> tp.Tensor:
        return F.linear(hidden_states, lm_head_weight)


__all__ = [
    "CandidatePathSelector",
    "DFlash2BlockPredictor",
    "DFlash2Config",
    "GroupedDynamicCausalConv",
    "discover_dflash2_source",
]
