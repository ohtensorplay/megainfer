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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F

from mega_spec.geometry import read_safetensors_shapes
from mega_models.llm.quant import dequantize_fp8_blockwise
from mega_models.llm.rotary import RotaryCache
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
        """EAGLE-3 multi-layer feature fusion: project concatenated layer taps to (..., H)."""

        return F.linear(tp.cat(tuple(tapped), dim=-1), self.fc_weight)

    def rollout_draft_tree_batched(
        self,
        *,
        root_tokens: tp.Tensor,
        initial_hidden: tp.Tensor,
        tree_spec: SpeculativeTreeSpec,
        lm_head_weight: tp.Tensor,
        context_lengths: tp.Tensor | None = None,
        block_tables: tp.Tensor | None = None,
        page_size: int = 16,
        cache: PagedKVCache | None = None,
        temperature: float = 0.0,
    ) -> tuple[tp.Tensor, tp.Tensor, tp.Tensor]:
        """Expand a batched EAGLE-3 draft tree for ``B >= 1`` sequences in parallel.

        Each depth level expands all active parent nodes across the batch in a
        single vectorized projection + tree-masked attention pass, selecting
        top-k sibling branches per parent node according to ``tree_spec``.

        Returns:
            ``(tree_tokens, tree_draft_probs, tree_hidden)`` with shapes
            ``[B, T]`` (int64), ``[B, T]`` (float32), and ``[B, T, H]``.
        """

        if root_tokens.ndim != 1:
            raise ValueError("root_tokens must have shape [B]")
        batch_size = int(root_tokens.shape[0])
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        device = self.device
        tree_size = tree_spec.size
        hidden_size = self.meta.hidden_size

        if initial_hidden.ndim == 3 and self.eagle3:
            # Accept [B, K, H] multi-layer taps directly.
            taps = [initial_hidden[:, i, :] for i in range(int(initial_hidden.shape[1]))]
            root_hidden = self.fuse_aux_hidden_states(taps)
        elif initial_hidden.ndim == 2:
            root_hidden = initial_hidden.to(device=device, dtype=self.dtype)
        else:
            raise ValueError(
                "initial_hidden must have shape [B, H] or [B, num_taps, H]"
            )

        tree_tokens = tp.zeros((batch_size, tree_size), dtype=tp.int64, device=device)
        tree_draft_probs = tp.ones(
            (batch_size, tree_size), dtype=tp.float32, device=device
        )
        tree_hidden = tp.zeros(
            (batch_size, tree_size, hidden_size), dtype=self.dtype, device=device
        )
        tree_tokens[:, 0].copy_(root_tokens.to(device=device, dtype=tp.int64))
        tree_hidden[:, 0, :].copy_(root_hidden)

        # Accumulate draft KV along the tree for exact tree-masked self-attention.
        tree_k = tp.zeros(
            (batch_size, tree_size, self.num_kv_heads, self.head_dim),
            dtype=self.dtype,
            device=device,
        )
        tree_v = tp.zeros_like(tree_k)
        full_tree_mask = tree_spec.tree_mask_tensor(device=device)

        # Expand level by level in topological order: parents at depth d produce
        # children at depth d + 1.
        for depth in range(tree_spec.max_depth):
            parent_nodes = tuple(
                node
                for node in range(tree_size)
                if tree_spec.depths[node] == depth and tree_spec.children[node]
            )
            if not parent_nodes:
                continue
            p_idx = tp.tensor(parent_nodes, dtype=tp.int64, device=device)
            p_tokens = tree_tokens.index_select(1, p_idx)  # [B, P]
            p_hidden = tree_hidden.index_select(1, p_idx)  # [B, P, H]
            num_parents = len(parent_nodes)
            flat_tokens = p_tokens.reshape(-1)
            flat_hidden = p_hidden.reshape(-1, hidden_size)

            emb = F.embedding(flat_tokens, self.embed_weight)
            if self.meta.embedding_multiplier != 1.0:
                emb = emb * self.meta.embedding_multiplier
            if self.eagle3:
                residual = flat_hidden
                emb_normed = self._rms(emb, self.input_layernorm)
                tgt_normed = (
                    self._rms(flat_hidden, self.hidden_norm)
                    if self.hidden_norm is not None
                    else flat_hidden
                )
                normed = tp.cat((emb_normed, tgt_normed), dim=-1)
            else:
                if self.pre_fc_norm_embedding is not None:
                    emb = self._rms(emb, self.pre_fc_norm_embedding)
                tgt = (
                    self._rms(flat_hidden, self.pre_fc_norm_hidden)
                    if self.pre_fc_norm_hidden is not None
                    else flat_hidden
                )
                fused = F.linear(tp.cat((emb, tgt), dim=-1), self.fc_weight)
                residual = fused
                normed = self._rms(fused, self.input_layernorm)

            qkv = (
                F.linear(normed, self.qkv_weight, self.qkv_bias)
                if self.qkv_bias is not None
                else F.linear(normed, self.qkv_weight)
            )
            q, k, v = qkv.split((self.q_width, self.kv_width, self.kv_width), dim=-1)
            q = q.view(batch_size, num_parents, self.num_heads, self.head_dim)
            k = k.view(batch_size, num_parents, self.num_kv_heads, self.head_dim)
            v = v.view(batch_size, num_parents, self.num_kv_heads, self.head_dim)
            if self.q_norm is not None and self.k_norm is not None:
                qw = self.q_norm + 1.0 if self.offset_rms_norm else self.q_norm
                kw = self.k_norm + 1.0 if self.offset_rms_norm else self.k_norm
                q = F.rms_norm(q, (self.head_dim,), qw, self.eps)
                k = F.rms_norm(k, (self.head_dim,), kw, self.eps)

            # Write parent KV into tree_k/tree_v at parent node slots.
            for slot_i, node_id in enumerate(parent_nodes):
                tree_k[:, node_id].copy_(k[:, slot_i])
                tree_v[:, node_id].copy_(v[:, slot_i])

            # Attend to ancestor tree nodes (+ optional paged prefix KV cache).
            sub_mask = full_tree_mask.index_select(0, p_idx)  # [P, T]
            attn_out = batched_tree_attention(
                q,
                tree_k,
                tree_v,
                tree_mask=sub_mask,
                scale=self.scale,
                key_cache=None if cache is None else cache.layer(0)[0],
                value_cache=None if cache is None else cache.layer(0)[1],
                block_tables=block_tables,
                context_lengths=context_lengths,
                page_size=page_size,
            )
            proj = F.linear(
                attn_out.reshape(batch_size * num_parents, -1),
                self.o_proj_weight,
            )
            h_mid = residual + proj * self.meta.residual_multiplier
            normed_mlp = self._rms(h_mid, self.post_attention_layernorm)
            gu = F.linear(normed_mlp, self.gate_up_weight)
            gate, up = gu.chunk(2, dim=-1)
            mlp_out = F.linear(F.silu(gate) * up, self.down_proj_weight)
            h_next_pre = h_mid + mlp_out * self.meta.residual_multiplier
            h_next_norm = self._rms(h_next_pre, self.norm)
            logits = self.compute_logits(h_next_norm, lm_head_weight).view(
                batch_size, num_parents, -1
            )
            carry_mat = (h_next_pre if self.eagle3 else h_next_norm).view(
                batch_size, num_parents, hidden_size
            )
            probs = tp.softmax(
                logits.float() / (temperature if temperature > 0.0 else 1.0),
                dim=-1,
            )

            for slot_i, node_id in enumerate(parent_nodes):
                children = tree_spec.children[node_id]
                fanout = len(children)
                top_probs, top_ids = tp.topk(probs[:, slot_i, :], k=fanout, dim=-1)
                for branch_k, child_id in enumerate(children):
                    tree_tokens[:, child_id].copy_(top_ids[:, branch_k])
                    tree_draft_probs[:, child_id].copy_(top_probs[:, branch_k])
                    tree_hidden[:, child_id, :].copy_(carry_mat[:, slot_i, :])

        return tree_tokens, tree_draft_probs, tree_hidden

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


@dataclass(frozen=True, slots=True)
class SpeculativeTreeSpec:
    """Static speculative draft tree topology for batched EAGLE-3 verification.

    Node ``0`` is always the root (last verified token); every other node ``i``
    has ``0 <= parents[i] < i`` in strict topological order.
    """

    parents: tuple[int, ...]
    depths: tuple[int, ...]
    children: tuple[tuple[int, ...], ...]
    paths: tuple[tuple[int, ...], ...]

    @property
    def size(self) -> int:
        return len(self.parents)

    @property
    def max_depth(self) -> int:
        return max(self.depths) if self.depths else 0

    @classmethod
    def from_parents(cls, parents: Sequence[int]) -> SpeculativeTreeSpec:
        p = tuple(int(v) for v in parents)
        if not p or p[0] != -1:
            raise ValueError("speculative tree must start with root parent -1")
        n = len(p)
        depths: list[int] = [0] * n
        child_lists: list[list[int]] = [[] for _ in range(n)]
        paths: list[tuple[int, ...]] = [(0,)]
        for i in range(1, n):
            parent = p[i]
            if not (0 <= parent < i):
                raise ValueError(
                    f"node {i} has invalid parent {parent}; parents must be topological"
                )
            depths[i] = depths[parent] + 1
            child_lists[parent].append(i)
            paths.append((*paths[parent], i))
        return cls(
            parents=p,
            depths=tuple(depths),
            children=tuple(tuple(c) for c in child_lists),
            paths=tuple(paths),
        )

    @classmethod
    def chain(cls, length: int) -> SpeculativeTreeSpec:
        if length < 1:
            raise ValueError("chain tree length must be >= 1")
        return cls.from_parents([-1, *range(length - 1)])

    @classmethod
    def eagle3_default(cls, *, width: int = 2, depth: int = 3) -> SpeculativeTreeSpec:
        """Build a balanced EAGLE-3 fanout tree (root + depth levels)."""
        if width < 1 or depth < 1:
            raise ValueError("tree width and depth must be >= 1")
        parents: list[int] = [-1]
        frontier = [0]
        for level in range(depth):
            next_frontier: list[int] = []
            # Keep deeper levels compact so total nodes stay graph-friendly.
            branch_w = width if level < 2 else max(1, width // 2)
            for parent in frontier:
                for _ in range(branch_w):
                    node_id = len(parents)
                    parents.append(parent)
                    next_frontier.append(node_id)
            frontier = next_frontier
        return cls.from_parents(parents)

    def tree_mask_tensor(self, *, device: str | tp.device = "cpu") -> tp.Tensor:
        """Return ``[T, T]`` bool mask where ``mask[i, j]`` iff ``j`` is an ancestor of ``i``."""
        n = self.size
        rows = [[False] * n for _ in range(n)]
        for i, path in enumerate(self.paths):
            for anc in path:
                rows[i][anc] = True
        return tp.tensor(rows, dtype=tp.bool, device=device)

    def position_offsets_tensor(
        self, *, device: str | tp.device = "cpu"
    ) -> tp.Tensor:
        return tp.tensor(self.depths, dtype=tp.int64, device=device)


@dataclass(slots=True)
class TreeVerificationResult:
    """Result of batched EAGLE-3 tree verification across ``B`` sequences."""

    accepted_tokens: tuple[tuple[int, ...], ...]
    accepted_node_paths: tuple[tuple[int, ...], ...]
    accepted_lengths: tp.Tensor
    bonus_tokens: tp.Tensor
    committed_hidden: tp.Tensor | None = None


def batched_tree_attention(
    query: tp.Tensor,
    tree_k: tp.Tensor,
    tree_v: tp.Tensor,
    *,
    tree_mask: tp.Tensor,
    scale: float,
    key_cache: tp.Tensor | None = None,
    value_cache: tp.Tensor | None = None,
    block_tables: tp.Tensor | None = None,
    context_lengths: tp.Tensor | None = None,
    page_size: int = 16,
) -> tp.Tensor:
    """Batched tree-masked GQA/MHA attention over paged prefix KV + candidate tree KV.

    Args:
        query: ``[B, Q, num_heads, head_dim]`` query states for tree nodes.
        tree_k: ``[B, T, num_kv_heads, head_dim]`` candidate tree keys.
        tree_v: ``[B, T, num_kv_heads, head_dim]`` candidate tree values.
        tree_mask: ``[Q, T]`` boolean ancestor mask (True = visible).
        scale: attention logit scale (``head_dim**-0.5``).
        key_cache / value_cache: optional ``[num_pages, page_size, num_kv_heads, head_dim]``.
        block_tables: optional ``[B, max_blocks]`` int32 page table.
        context_lengths: optional ``[B]`` int32/int64 prefix lengths before root node.
    """

    batch_size, num_q, num_heads, head_dim = query.shape
    num_kv_heads = int(tree_k.shape[2])
    q_per_kv = num_heads // num_kv_heads
    dtype = query.dtype
    device = query.device

    k_tree_exp = (
        tree_k.repeat_interleave(q_per_kv, dim=2) if q_per_kv > 1 else tree_k
    )
    v_tree_exp = (
        tree_v.repeat_interleave(q_per_kv, dim=2) if q_per_kv > 1 else tree_v
    )

    q_f = query.float().permute(0, 2, 1, 3)  # [B, H, Q, D]
    kt_f = k_tree_exp.float().permute(0, 2, 1, 3)  # [B, H, T, D]
    vt_f = v_tree_exp.float().permute(0, 2, 1, 3)  # [B, H, T, D]

    tree_scores = tp.matmul(q_f, kt_f.transpose(-2, -1)) * float(scale)
    mask_bc = tree_mask.to(device=device, dtype=tp.bool).unsqueeze(0).unsqueeze(0)
    tree_scores = tree_scores.masked_fill(~mask_bc, -1e9)

    has_prefix = (
        key_cache is not None
        and value_cache is not None
        and block_tables is not None
        and context_lengths is not None
        and int(block_tables.shape[1]) > 0
    )
    if not has_prefix:
        probs = tp.softmax(tree_scores, dim=-1)
        out = tp.matmul(probs, vt_f)
        return out.permute(0, 2, 1, 3).to(dtype)

    assert key_cache is not None
    assert value_cache is not None
    assert block_tables is not None
    assert context_lengths is not None

    max_blocks = int(block_tables.shape[1])
    max_prefix = max_blocks * int(page_size)
    # Vectorized paged gather without host sync (graph-capture safe!).
    flat_pages = block_tables.long().clamp(min=0)  # [B, max_blocks]
    k_prefix = key_cache.index_select(0, flat_pages.reshape(-1)).view(
        batch_size, max_prefix, num_kv_heads, head_dim
    )
    v_prefix = value_cache.index_select(0, flat_pages.reshape(-1)).view(
        batch_size, max_prefix, num_kv_heads, head_dim
    )
    if q_per_kv > 1:
        k_prefix = k_prefix.repeat_interleave(q_per_kv, dim=2)
        v_prefix = v_prefix.repeat_interleave(q_per_kv, dim=2)
    kp_f = k_prefix.float().permute(0, 2, 1, 3)  # [B, H, P, D]
    vp_f = v_prefix.float().permute(0, 2, 1, 3)  # [B, H, P, D]

    prefix_scores = tp.matmul(q_f, kp_f.transpose(-2, -1)) * float(scale)
    pos_range = tp.arange(max_prefix, device=device, dtype=tp.int64).unsqueeze(0)
    prefix_mask = pos_range < context_lengths.to(device=device, dtype=tp.int64).unsqueeze(1)
    prefix_scores = prefix_scores.masked_fill(
        ~prefix_mask[:, None, None, :], -1e9
    )

    all_scores = tp.cat((prefix_scores, tree_scores), dim=-1)
    all_v = tp.cat((vp_f, vt_f), dim=-2)
    probs = tp.softmax(all_scores, dim=-1)
    out = tp.matmul(probs, all_v)
    return out.permute(0, 2, 1, 3).to(dtype)


def verify_draft_tree_batched(
    *,
    tree_tokens: tp.Tensor,
    target_logits: tp.Tensor,
    tree_spec: SpeculativeTreeSpec,
    target_hidden: tp.Tensor | None = None,
    temperature: float = 0.0,
    draft_probs: tp.Tensor | None = None,
    uniform_samples: tp.Tensor | None = None,
) -> TreeVerificationResult:
    """Verify batched ``[B, T]`` EAGLE-3 candidate trees against target logits ``[B, T, V]``.

    Supports both exact greedy verification (``temperature == 0.0``, matching
    autoregressive greedy decoding token-for-token) and lossless speculative
    rejection sampling (``temperature > 0.0``) across arbitrary batch sizes
    ``B >= 1``.
    """

    if tree_tokens.ndim != 2 or target_logits.ndim != 3:
        raise ValueError("tree_tokens must be [B, T] and target_logits [B, T, V]")
    batch_size, tree_size = int(tree_tokens.shape[0]), int(tree_tokens.shape[1])
    if tree_size != tree_spec.size:
        raise ValueError("tree_tokens width does not match tree_spec.size")
    device = tree_tokens.device

    tokens_cpu = tree_tokens.detach().to("cpu").tolist()
    accepted_tokens_list: list[tuple[int, ...]] = []
    accepted_paths_list: list[tuple[int, ...]] = []
    accepted_lengths_list: list[int] = []
    bonus_tokens_list: list[int] = []
    leaf_nodes: list[int] = []

    if temperature <= 0.0:
        target_argmax = tp.argmax(target_logits, dim=-1).detach().to("cpu").tolist()
        for b in range(batch_size):
            cur = 0
            path: list[int] = [0]
            emitted: list[int] = []
            while True:
                pred = int(target_argmax[b][cur])
                matched_child: int | None = None
                for child in tree_spec.children[cur]:
                    if int(tokens_cpu[b][child]) == pred:
                        matched_child = child
                        break
                if matched_child is None:
                    emitted.append(pred)
                    bonus_tokens_list.append(pred)
                    break
                emitted.append(pred)
                path.append(matched_child)
                cur = matched_child
            accepted_tokens_list.append(tuple(emitted))
            accepted_paths_list.append(tuple(path))
            accepted_lengths_list.append(len(path) - 1)
            leaf_nodes.append(cur)
    else:
        target_probs = tp.softmax(target_logits.float() / float(temperature), dim=-1)
        if draft_probs is None:
            raise ValueError("draft_probs is required when temperature > 0.0")
        draft_probs_cpu = draft_probs.detach().to("cpu").tolist()
        if uniform_samples is None:
            uniform_samples = tp.rand(
                (batch_size, tree_size), dtype=tp.float32, device="cpu"
            )
        u_cpu = uniform_samples.detach().to("cpu").tolist()

        for b in range(batch_size):
            cur = 0
            path = [0]
            emitted = []
            while True:
                children = tree_spec.children[cur]
                p_row = target_probs[b, cur].detach().to("cpu")
                accepted_child: int | None = None
                for child in children:
                    tok = int(tokens_cpu[b][child])
                    p_tgt = float(p_row[tok].item())
                    p_drf = max(float(draft_probs_cpu[b][child]), 1e-12)
                    if float(u_cpu[b][child]) <= min(1.0, p_tgt / p_drf):
                        accepted_child = child
                        emitted.append(tok)
                        path.append(child)
                        cur = child
                        break
                if accepted_child is None:
                    # Residual / bonus token from target distribution at current leaf.
                    bonus = int(tp.argmax(p_row, dim=-1).item())
                    emitted.append(bonus)
                    bonus_tokens_list.append(bonus)
                    break
            accepted_tokens_list.append(tuple(emitted))
            accepted_paths_list.append(tuple(path))
            accepted_lengths_list.append(len(path) - 1)
            leaf_nodes.append(cur)

    committed_hidden: tp.Tensor | None = None
    if target_hidden is not None:
        batch_idx = tp.arange(batch_size, dtype=tp.int64, device=target_hidden.device)
        leaf_idx = tp.tensor(leaf_nodes, dtype=tp.int64, device=target_hidden.device)
        committed_hidden = target_hidden[batch_idx, leaf_idx]

    return TreeVerificationResult(
        accepted_tokens=tuple(accepted_tokens_list),
        accepted_node_paths=tuple(accepted_paths_list),
        accepted_lengths=tp.tensor(
            accepted_lengths_list, dtype=tp.int64, device=device
        ),
        bonus_tokens=tp.tensor(bonus_tokens_list, dtype=tp.int64, device=device),
        committed_hidden=committed_hidden,
    )


def commit_tree_kv_to_paged_cache(
    *,
    tree_k: tp.Tensor,
    tree_v: tp.Tensor,
    accepted_node_paths: Sequence[Sequence[int]],
    context_lengths: Sequence[int],
    block_tables: tp.Tensor,
    key_cache: tp.Tensor,
    value_cache: tp.Tensor,
    page_size: int,
) -> tuple[int, ...]:
    """Compact only accepted tree-path KV entries into sequential paged KV slots.

    ``tree_k`` / ``tree_v`` have shape ``[B, T, num_kv_heads, head_dim]`` for one
    layer (or ``[L, B, T, num_kv_heads, head_dim]`` for all layers). Rejected
    sibling branches are never committed into the paged cache.

    Returns the updated context length per sequence.
    """

    batched_layers = tree_k.ndim == 5
    new_lengths: list[int] = []
    for b, (path, ctx_len) in enumerate(zip(accepted_node_paths, context_lengths)):
        base_pos = int(ctx_len)
        for step, node_id in enumerate(path):
            pos = base_pos + step
            page_idx = pos // page_size
            slot_in_page = pos % page_size
            phys_page = int(block_tables[b, page_idx].item())
            if batched_layers:
                key_cache[:, phys_page, slot_in_page].copy_(tree_k[:, b, node_id])
                value_cache[:, phys_page, slot_in_page].copy_(tree_v[:, b, node_id])
            else:
                key_cache[phys_page, slot_in_page].copy_(tree_k[b, node_id])
                value_cache[phys_page, slot_in_page].copy_(tree_v[b, node_id])
        new_lengths.append(base_pos + len(path))
    return tuple(new_lengths)


__all__ = [
    "ManifestMultiTokenPredictor",
    "SpeculativeTreeSpec",
    "TreeVerificationResult",
    "batched_tree_attention",
    "commit_tree_kv_to_paged_cache",
    "verify_draft_tree_batched",
]
