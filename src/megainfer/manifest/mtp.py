# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Universal Day-0 Multi-Token Prediction (MTP / EAGLE) draft predictor for ManifestModel.

Automatically detects and loads checkpoint-native or external sidecar MTP/EAGLE
draft heads across frontier open-source layouts without model-specific glue:

* DeepSeek-V3 / R1 / Kimi-K2 / GLM-4.5 / MiMo:
  ``model.layers.{N}.{enorm,hnorm,eh_proj,shared_head.norm,self_attn.*,mlp.*}``
* Qwen3 / Qwen3.5 / standard MTP:
  ``mtp.{pre_fc_norm_embedding,pre_fc_norm_hidden,fc,norm,layers.0.*}``
* EAGLE-2 / EAGLE-3 (2025/2026) external ``--speculative-model-path`` or sidecar
  ``mtp.safetensors``:
  ``fc.weight`` (2H for EAGLE-2 or K*H multi-layer feature fusion for EAGLE-3),
  ``midlayer.{input_layernorm,hidden_norm,self_attn.*,mlp.*}``,
  optional compressed ``lm_head.weight`` + ``d2t`` draft-to-target vocab table.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F

from megainfer.contracts.geometry import read_safetensors_shapes
from megainfer.contracts.quant import dequantize_fp8_blockwise
from megainfer.contracts.rotary import RotaryCache
from megainfer.kernels.bindings import KernelBindings
from megainfer.kernels.ops import KernelPolicy
from megainfer.manifest.schema import ManifestError, ManifestMetadata
from megainfer.models.components.parameters import allocated_parameter
from megainfer.runtime.batch import BatchPhase, ExecutionBatch
from megainfer.runtime.cache import PagedKVCache


def _discover_mtp_source(
    package_root: Path,
    meta: ManifestMetadata,
    mtp_model_path: str | Path | None = None,
) -> tuple[Path, str]:
    """Locate the MTP safetensors directory/file and tensor key prefix."""

    num_layers = meta.num_layers
    prefix = meta.weight_prefix or "model."
    container = meta.layer_container or "layers"

    candidates: list[Path] = []
    if mtp_model_path is not None:
        candidates.append(Path(mtp_model_path))
    sidecar = package_root / "mtp.safetensors"
    if sidecar.is_file():
        candidates.append(sidecar)
    candidates.append(package_root)

    probe_prefixes = (
        "mtp.",
        f"{prefix}{container}.{num_layers}.",
        "model.mtp.",
        "",
    )

    for cand in candidates:
        shapes = (
            _single_file_shapes(cand)
            if cand.is_file()
            else read_safetensors_shapes(cand)
        )
        if not shapes:
            continue
        for p in probe_prefixes:
            has_fc = (
                f"{p}fc.weight" in shapes
                or f"{p}eh_proj.weight" in shapes
            )
            if has_fc:
                return cand, p
    raise ManifestError(
        f"no compatible MTP/EAGLE draft weights found under {package_root}"
        + (f" or {mtp_model_path}" if mtp_model_path else "")
    )


def _single_file_shapes(shard: Path) -> dict[str, tuple[int, ...]]:
    import json
    import struct

    with shard.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) < 8:
            return {}
        (header_len,) = struct.unpack("<Q", raw_len)
        header = json.loads(fh.read(header_len).decode("utf-8"))
    return {
        str(k): tuple(int(d) for d in v["shape"])
        for k, v in header.items()
        if k != "__metadata__" and isinstance(v, dict) and isinstance(v.get("shape"), list)
    }


def _load_raw_tensors(source: Path) -> dict[str, tp.Tensor]:
    shards = (
        [source]
        if source.is_file()
        else sorted(p for p in source.glob("*.safetensors") if not p.name.startswith("adapter_"))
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


class ManifestMultiTokenPredictor(nn.Module):
    """Universal 1-layer checkpoint-native or external MTP / EAGLE-2 / EAGLE-3 draft head."""

    supports_multistep_draft: bool = True

    def __init__(
        self,
        meta: ManifestMetadata,
        *,
        embed_weight: nn.Parameter,
        rotary: RotaryCache,
        device: tp.device,
        dtype: tp.dtype,
        kernel_policy: KernelPolicy,
        kernel_bindings: KernelBindings,
        intermediate_size: int,
        qk_norm: bool = False,
        qkv_bias: bool = False,
        offset_rms_norm: bool = False,
        eagle3: bool = False,
        aux_layer_indices: tuple[int, ...] = (),
        has_pre_fc_norms: bool = True,
        has_hidden_norm: bool = False,
        draft_vocab_size: int | None = None,
        has_d2t: bool = False,
    ) -> None:
        super().__init__()
        self.meta = meta
        self.embed_weight = embed_weight
        self.rotary = rotary
        self.device = device
        self.dtype = dtype
        self.kernel_policy = kernel_policy
        self.kernel_bindings = kernel_bindings
        self.offset_rms_norm = offset_rms_norm
        self.eps = meta.rms_norm_eps
        self.eagle3 = eagle3
        self.aux_layer_indices = aux_layer_indices
        self.has_pre_fc_norms = has_pre_fc_norms

        hidden = meta.hidden_size
        num_heads = meta.num_attention_heads
        num_kv_heads = meta.num_key_value_heads
        head_dim = meta.head_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.q_width = num_heads * head_dim
        self.kv_width = num_kv_heads * head_dim
        self.qkv_width = self.q_width + 2 * self.kv_width
        self.scale = meta.attention_multiplier or (head_dim**-0.5)

        fc_in_dim = len(aux_layer_indices) * hidden if eagle3 else 2 * hidden
        qkv_in_dim = 2 * hidden if eagle3 else hidden

        self.pre_fc_norm_embedding: nn.Parameter | None = (
            allocated_parameter((hidden,), device=device, dtype=dtype)
            if has_pre_fc_norms and not eagle3
            else None
        )
        self.pre_fc_norm_hidden: nn.Parameter | None = (
            allocated_parameter((hidden,), device=device, dtype=dtype)
            if has_pre_fc_norms and not eagle3
            else None
        )
        self.fc_weight = allocated_parameter((hidden, fc_in_dim), device=device, dtype=dtype)

        self.input_layernorm = allocated_parameter((hidden,), device=device, dtype=dtype)
        self.hidden_norm: nn.Parameter | None = (
            allocated_parameter((hidden,), device=device, dtype=dtype)
            if has_hidden_norm
            else None
        )
        self.qkv_weight = allocated_parameter(
            (self.qkv_width, qkv_in_dim), device=device, dtype=dtype
        )
        self.qkv_bias: nn.Parameter | None = (
            allocated_parameter((self.qkv_width,), device=device, dtype=dtype)
            if qkv_bias
            else None
        )
        self.q_norm: nn.Parameter | None = (
            allocated_parameter((head_dim,), device=device, dtype=dtype) if qk_norm else None
        )
        self.k_norm: nn.Parameter | None = (
            allocated_parameter((head_dim,), device=device, dtype=dtype) if qk_norm else None
        )
        self.o_proj_weight = allocated_parameter(
            (hidden, self.q_width), device=device, dtype=dtype
        )
        self.post_attention_layernorm = allocated_parameter(
            (hidden,), device=device, dtype=dtype
        )
        self.gate_up_weight = allocated_parameter(
            (2 * intermediate_size, hidden), device=device, dtype=dtype
        )
        self.down_proj_weight = allocated_parameter(
            (hidden, intermediate_size), device=device, dtype=dtype
        )
        self.norm = allocated_parameter((hidden,), device=device, dtype=dtype)
        self.draft_lm_head: nn.Parameter | None = (
            allocated_parameter((draft_vocab_size, hidden), device=device, dtype=dtype)
            if draft_vocab_size is not None
            else None
        )
        self.d2t_target_ids: tp.Tensor | None = (
            tp.zeros((draft_vocab_size,), dtype=tp.int64, device=device)
            if has_d2t and draft_vocab_size is not None
            else None
        )
        self._last_pre_norm_hidden: tp.Tensor | None = None

    @classmethod
    def from_checkpoint(
        cls,
        package_root: Path,
        meta: ManifestMetadata,
        *,
        embed_weight: nn.Parameter,
        rotary: RotaryCache,
        device: tp.device,
        dtype: tp.dtype,
        kernel_policy: KernelPolicy,
        kernel_bindings: KernelBindings,
        mtp_model_path: str | Path | None = None,
        lm_head_weight: tp.Tensor | None = None,
        embed_norm_weight: tp.Tensor | None = None,
    ) -> ManifestMultiTokenPredictor | Any:
        from megainfer.manifest.dflash2 import (
            DFlash2BlockPredictor,
            discover_dflash2_source,
        )
        from megainfer.manifest.dspark import (
            DSparkBlockPredictor,
            discover_dspark_source,
        )

        dflash2_source = discover_dflash2_source(package_root, mtp_model_path)
        if dflash2_source is not None:
            if lm_head_weight is None:
                raise ManifestError(
                    "DFlash/DF2 predictor requires target lm_head_weight"
                )
            return DFlash2BlockPredictor.from_checkpoint(
                dflash2_source,
                meta,
                embed_weight=embed_weight,
                lm_head_weight=lm_head_weight,
                device=device,
                dtype=dtype,
            )

        dspark_source = discover_dspark_source(package_root, mtp_model_path)
        if dspark_source is not None:
            if lm_head_weight is None:
                raise ManifestError(
                    "DSpark predictor requires target lm_head_weight for Markov head folding"
                )
            return DSparkBlockPredictor.from_checkpoint(
                dspark_source,
                meta,
                embed_weight=embed_weight,
                lm_head_weight=lm_head_weight,
                embed_norm_weight=embed_norm_weight,
                device=device,
                dtype=dtype,
            )

        source, p = _discover_mtp_source(package_root, meta, mtp_model_path)
        tensors = _load_raw_tensors(source)

        # Resolve layer prefix: layers.0. (Qwen3.5/MTP), midlayer. (EAGLE-2/3), or flat (DeepSeek).
        if f"{p}layers.0.self_attn.o_proj.weight" in tensors:
            lp = f"{p}layers.0."
        elif f"{p}midlayer.self_attn.o_proj.weight" in tensors:
            lp = f"{p}midlayer."
        else:
            lp = p

        down_key = f"{lp}mlp.down_proj.weight"
        if down_key not in tensors:
            raise ManifestError(f"MTP checkpoint missing {down_key!r}")
        inter_size = int(tensors[down_key].shape[1])
        has_qk_norm = (
            f"{lp}self_attn.q_norm.weight" in tensors
            and f"{lp}self_attn.k_norm.weight" in tensors
        )
        has_qkv_bias = (
            f"{lp}self_attn.qkv_proj.bias" in tensors
            or f"{lp}self_attn.q_proj.bias" in tensors
        )

        # Detect EAGLE-3 multi-layer feature fusion from qkv input width (2 * H) + fc width (K * H).
        hidden = meta.hidden_size
        q_probe = tensors.get(f"{lp}self_attn.qkv_proj.weight")
        if q_probe is None:
            q_probe = tensors.get(f"{lp}self_attn.q_proj.weight")
        if q_probe is None:
            raise ManifestError(f"MTP checkpoint missing {lp}self_attn.q_proj.weight")
        eagle3 = int(q_probe.shape[1]) == 2 * hidden

        fc_tensor = tensors.get(f"{p}fc.weight")
        if fc_tensor is None:
            fc_tensor = tensors.get(f"{p}eh_proj.weight")
        if fc_tensor is None:
            raise ManifestError(f"MTP checkpoint missing {p}fc.weight / eh_proj.weight")

        aux_layer_indices: tuple[int, ...] = ()
        if eagle3:
            num_taps = int(fc_tensor.shape[1]) // hidden
            if num_taps < 1 or int(fc_tensor.shape[1]) != num_taps * hidden:
                raise ManifestError(
                    f"EAGLE-3 fc.weight width {int(fc_tensor.shape[1])} must be a multiple "
                    f"of hidden_size {hidden}"
                )
            explicit_taps = _read_eagle_aux_layers(source)
            if explicit_taps is not None and len(explicit_taps) == num_taps:
                aux_layer_indices = tuple(
                    max(0, min(meta.num_layers - 1, idx)) for idx in explicit_taps
                )
            else:
                aux_layer_indices = tuple(
                    int(round(i * (meta.num_layers - 1) / max(1, num_taps - 1)))
                    for i in range(num_taps)
                )

        has_pre_fc_norms = (
            f"{p}pre_fc_norm_embedding.weight" in tensors or f"{p}enorm.weight" in tensors
        ) and (
            f"{p}pre_fc_norm_hidden.weight" in tensors or f"{p}hnorm.weight" in tensors
        )
        has_hidden_norm = f"{lp}hidden_norm.weight" in tensors
        lm_head_t = tensors.get(f"{p}lm_head.weight")
        draft_vocab_size = int(lm_head_t.shape[0]) if lm_head_t is not None else None
        has_d2t = f"{p}d2t" in tensors

        predictor = cls(
            meta,
            embed_weight=embed_weight,
            rotary=rotary,
            device=device,
            dtype=dtype,
            kernel_policy=kernel_policy,
            kernel_bindings=kernel_bindings,
            intermediate_size=inter_size,
            qk_norm=has_qk_norm,
            qkv_bias=has_qkv_bias,
            offset_rms_norm=meta.offset_rms_norm,
            eagle3=eagle3,
            aux_layer_indices=aux_layer_indices,
            has_pre_fc_norms=has_pre_fc_norms,
            has_hidden_norm=has_hidden_norm,
            draft_vocab_size=draft_vocab_size,
            has_d2t=has_d2t,
        )
        predictor._load_tensors(tensors, p=p, lp=lp)
        return predictor

    def _load_tensors(
        self, tensors: dict[str, tp.Tensor], *, p: str, lp: str
    ) -> None:
        def _copy(dst: nn.Parameter, *keys: str) -> None:
            for k in keys:
                if k in tensors:
                    with tp.no_grad():
                        dst.copy_(tensors[k].to(device=self.device, dtype=self.dtype))
                    return
            raise ManifestError(f"MTP checkpoint missing any of {keys}")

        if self.pre_fc_norm_embedding is not None:
            _copy(
                self.pre_fc_norm_embedding,
                f"{p}pre_fc_norm_embedding.weight",
                f"{p}enorm.weight",
            )
        if self.pre_fc_norm_hidden is not None:
            _copy(
                self.pre_fc_norm_hidden,
                f"{p}pre_fc_norm_hidden.weight",
                f"{p}hnorm.weight",
            )
        _copy(self.fc_weight, f"{p}fc.weight", f"{p}eh_proj.weight")
        _copy(self.input_layernorm, f"{lp}input_layernorm.weight")
        if self.hidden_norm is not None:
            _copy(self.hidden_norm, f"{lp}hidden_norm.weight")
        _copy(self.o_proj_weight, f"{lp}self_attn.o_proj.weight")
        _copy(self.post_attention_layernorm, f"{lp}post_attention_layernorm.weight")
        _copy(self.down_proj_weight, f"{lp}mlp.down_proj.weight")
        _copy(self.norm, f"{p}norm.weight", f"{p}shared_head.norm.weight")
        if self.draft_lm_head is not None:
            _copy(self.draft_lm_head, f"{p}lm_head.weight")
        if self.d2t_target_ids is not None:
            d2t = tensors[f"{p}d2t"].to(device=self.device, dtype=tp.int64)
            base = tp.arange(int(d2t.shape[0]), dtype=tp.int64, device=self.device)
            with tp.no_grad():
                self.d2t_target_ids.copy_(base + d2t)

        with tp.no_grad():
            if f"{lp}self_attn.qkv_proj.weight" in tensors:
                self.qkv_weight.copy_(
                    tensors[f"{lp}self_attn.qkv_proj.weight"].to(
                        device=self.device, dtype=self.dtype
                    )
                )
            else:
                q = tensors[f"{lp}self_attn.q_proj.weight"]
                k = tensors[f"{lp}self_attn.k_proj.weight"]
                v = tensors[f"{lp}self_attn.v_proj.weight"]
                self.qkv_weight.copy_(
                    tp.cat((q, k, v), dim=0).to(device=self.device, dtype=self.dtype)
                )
            if self.qkv_bias is not None:
                if f"{lp}self_attn.qkv_proj.bias" in tensors:
                    self.qkv_bias.copy_(
                        tensors[f"{lp}self_attn.qkv_proj.bias"].to(
                            device=self.device, dtype=self.dtype
                        )
                    )
                else:
                    qb = tensors[f"{lp}self_attn.q_proj.bias"]
                    kb = tensors[f"{lp}self_attn.k_proj.bias"]
                    vb = tensors[f"{lp}self_attn.v_proj.bias"]
                    self.qkv_bias.copy_(
                        tp.cat((qb, kb, vb), dim=0).to(
                            device=self.device, dtype=self.dtype
                        )
                    )
            if self.q_norm is not None and self.k_norm is not None:
                self.q_norm.copy_(
                    tensors[f"{lp}self_attn.q_norm.weight"].to(
                        device=self.device, dtype=self.dtype
                    )
                )
                self.k_norm.copy_(
                    tensors[f"{lp}self_attn.k_norm.weight"].to(
                        device=self.device, dtype=self.dtype
                    )
                )
            if f"{lp}mlp.gate_up_proj.weight" in tensors:
                self.gate_up_weight.copy_(
                    tensors[f"{lp}mlp.gate_up_proj.weight"].to(
                        device=self.device, dtype=self.dtype
                    )
                )
            else:
                gw = tensors[f"{lp}mlp.gate_proj.weight"]
                uw = tensors[f"{lp}mlp.up_proj.weight"]
                self.gate_up_weight.copy_(
                    tp.cat((gw, uw), dim=0).to(device=self.device, dtype=self.dtype)
                )

    def fuse_aux_hidden_states(self, tapped: Sequence[tp.Tensor]) -> tp.Tensor:
        """EAGLE-3 multi-layer feature fusion: project concatenated layer taps to (T, H)."""

        return F.linear(tp.cat(tuple(tapped), dim=-1), self.fc_weight)

    def _rms(self, x: tp.Tensor, weight: nn.Parameter) -> tp.Tensor:
        w = weight + 1.0 if self.offset_rms_norm else weight
        if self.kernel_policy.use_triton:
            return self.kernel_bindings.core.rms_norm(x, w, self.eps)
        return F.rms_norm(x, (int(weight.shape[-1]),), w, self.eps)

    def forward(
        self,
        batch: ExecutionBatch,
        target_hidden_states: tp.Tensor,
        cache: PagedKVCache,
    ) -> tp.Tensor:
        from megainfer.manifest.runtime import (
            _mixed_attention_portable,
            _mixed_attention_triton,
        )

        core = self.kernel_bindings.core
        emb = F.embedding(batch.input_ids, self.embed_weight)
        if self.meta.embedding_multiplier != 1.0:
            emb = emb * self.meta.embedding_multiplier
        if self.eagle3:
            residual = target_hidden_states
            emb_normed = self._rms(emb, self.input_layernorm)
            tgt_normed = (
                self._rms(target_hidden_states, self.hidden_norm)
                if self.hidden_norm is not None
                else target_hidden_states
            )
            normed = tp.cat((emb_normed, tgt_normed), dim=-1)
        else:
            if self.pre_fc_norm_embedding is not None:
                emb = self._rms(emb, self.pre_fc_norm_embedding)
            tgt = (
                self._rms(target_hidden_states, self.pre_fc_norm_hidden)
                if self.pre_fc_norm_hidden is not None
                else target_hidden_states
            )
            hidden = F.linear(tp.cat((emb, tgt), dim=-1), self.fc_weight)
            residual = hidden
            normed = self._rms(hidden, self.input_layernorm)
        qkv = (
            F.linear(normed, self.qkv_weight, self.qkv_bias)
            if self.qkv_bias is not None
            else core.linear(normed, self.qkv_weight)
        )
        k_cache, v_cache = cache.layer(0)
        if self.q_norm is not None and self.k_norm is not None:
            qw = self.q_norm + 1.0 if self.offset_rms_norm else self.q_norm
            kw = self.k_norm + 1.0 if self.offset_rms_norm else self.k_norm
            query = core.fused_qkv_norm_rope_cache_write(
                qkv,
                qw,
                kw,
                self.eps,
                batch.positions,
                batch.slot_mapping,
                self.rotary.cos,
                self.rotary.sin,
                k_cache,
                v_cache,
                batch.token_active,
                num_query_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
            )
        else:
            q, k, v = qkv.split((self.q_width, self.kv_width, self.kv_width), dim=-1)
            query = core.rope_cache_write(
                q.view(-1, self.num_heads, self.head_dim),
                k.view(-1, self.num_kv_heads, self.head_dim),
                v.view(-1, self.num_kv_heads, self.head_dim),
                batch.positions,
                batch.slot_mapping,
                self.rotary.cos,
                self.rotary.sin,
                k_cache,
                v_cache,
                batch.token_active,
            )

        if batch.all_decode:
            attn_out = core.paged_decode_attention(
                query,
                k_cache,
                v_cache,
                batch.block_tables,
                batch.sequence_lengths,
                batch.page_size,
            )
        elif core.paged_prefill_attention is not None:
            attn_out = _mixed_attention_triton(
                query,
                k_cache,
                v_cache,
                batch,
                paged_decode=core.paged_decode_attention,
                paged_prefill=core.paged_prefill_attention,
            )
        else:
            attn_out = _mixed_attention_portable(
                query, k_cache, v_cache, batch, scale=self.scale
            )
        proj = core.linear(attn_out.reshape(int(query.shape[0]), -1), self.o_proj_weight)
        hidden = residual + proj * self.meta.residual_multiplier

        residual = hidden
        normed = self._rms(hidden, self.post_attention_layernorm)
        gu = core.linear(normed, self.gate_up_weight)
        act = core.silu_and_mul(gu)
        mlp_out = core.linear(act, self.down_proj_weight)
        hidden = residual + mlp_out * self.meta.residual_multiplier
        self._last_pre_norm_hidden = hidden
        return self._rms(hidden, self.norm)

    def rollout_draft_chain(
        self,
        *,
        first_draft_token: int,
        initial_hidden: tp.Tensor,
        start_position: int,
        page_table: tuple[int, ...],
        block_tables: tp.Tensor,
        page_size: int,
        cache: PagedKVCache,
        lm_head_weight: tp.Tensor,
        count: int,
    ) -> tuple[int, ...]:
        """Autoregressively roll out up to ``count`` draft tokens (EAGLE-2/3 / MTP chain).

        Uses only physical KV slots already owned by the request in ``page_table``
        (stopping cleanly at a page boundary if unallocated), so speculative KV
        entries never leak or corrupt other sequences and are overwritten by the
        verified target tokens on the next step.
        """

        drafts: list[int] = [int(first_draft_token)]
        if count <= 1:
            return tuple(drafts)
        carry = initial_hidden
        if carry.ndim == 1:
            carry = carry.unsqueeze(0)
        for step in range(1, count):
            pos = start_position + step - 1
            page_idx = pos // page_size
            if page_idx >= len(page_table):
                break
            slot = page_table[page_idx] * page_size + (pos % page_size)
            step_batch = ExecutionBatch(
                input_ids=tp.tensor((drafts[-1],), dtype=tp.int64, device=self.device),
                positions=tp.tensor((pos,), dtype=tp.int64, device=self.device),
                slot_mapping=tp.tensor((slot,), dtype=tp.int64, device=self.device),
                block_tables=block_tables,
                sequence_lengths=tp.tensor((pos + 1,), dtype=tp.int32, device=self.device),
                token_active=tp.ones(1, dtype=tp.bool, device=self.device),
                query_start_loc=(0, 1),
                query_lengths=(1,),
                context_lengths=(pos,),
                phases=(BatchPhase.DECODE,),
                sample_indices=tp.zeros(1, dtype=tp.int64, device=self.device),
                page_size=page_size,
            )
            out_h = self.forward(step_batch, carry, cache)
            logits = self.compute_logits(out_h[-1:], lm_head_weight)
            drafts.append(int(tp.argmax(logits, dim=-1).item()))
            carry = (
                self._last_pre_norm_hidden[-1:]
                if self.eagle3 and self._last_pre_norm_hidden is not None
                else out_h[-1:]
            )
        return tuple(drafts)

    def compute_logits(
        self,
        hidden_states: tp.Tensor,
        lm_head_weight: tp.Tensor,
    ) -> tp.Tensor:
        if self.draft_lm_head is not None:
            draft_logits = F.linear(hidden_states, self.draft_lm_head)
            if self.d2t_target_ids is not None:
                target_vocab = int(lm_head_weight.shape[0])
                full = tp.full(
                    (int(draft_logits.shape[0]), target_vocab),
                    -1e4,
                    dtype=draft_logits.dtype,
                    device=draft_logits.device,
                )
                full.index_copy_(-1, self.d2t_target_ids, draft_logits)
                logits = full
            else:
                logits = draft_logits
        else:
            logits = F.linear(hidden_states, lm_head_weight)
        if self.meta.logit_scale != 1.0:
            logits = logits * self.meta.logit_scale
        return logits


def _read_eagle_aux_layers(source: Path) -> tuple[int, ...] | None:
    cfg_path = (source.parent if source.is_file() else source) / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    for key in ("eagle_aux_hidden_state_layer_ids", "aux_hidden_state_layer_ids"):
        val = raw.get(key)
        if isinstance(val, list) and val and all(isinstance(v, int) for v in val):
            return tuple(int(v) for v in val)
    return None


__all__ = ["ManifestMultiTokenPredictor"]
