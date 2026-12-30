"""Model-agnostic flat-launch runtime for Kern-style model packages.

Loads a verified ``manifest.json`` + optional hash-pinned ``kernels/`` +
standard HuggingFace ``.safetensors`` weights, lowers every ``program``
(``prefill``, ``decode``) into an immutable flat launch list of pre-bound
callables + integer buffer slot indices (zero hot-path dict lookups), and
executes natively inside MegaInfer's ``Engine`` or standalone via
:class:`ManifestRuntime`.
"""

from __future__ import annotations

import importlib.util
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import tensorplay
import tensorplay.nn.functional as F
from tensorplay import nn

from megainfer.kernels import fallback as fallback_kernels
from megainfer.kernels.bindings import KernelBindings, bind_kernel_plan
from megainfer.kernels.ops import GroupedMoEWorkspace, KernelPolicy
from megainfer.loading import SafetensorsSource, TensorSource, WeightLoadReport
from megainfer.manifest.schema import (
    KernelArtifactDecl,
    ManifestError,
    ManifestMetadata,
    ModelPackageManifest,
    ProgramCall,
    ProgramDecl,
)
from mega_models.llm.quant import dequantize_fp8_blockwise as _dequantize_fp8_blockwise
from mega_models.llm.rotary import RotaryCache
from megainfer.manifest.verify import verify_manifest, verify_manifest_package
from megainfer.models.components.int4_linear import (
    Int4GroupLinear,
    unpack_packed_int4,
)
from megainfer.models.components.mtp import MTPTargetMixin
from megainfer.models.components.parameters import allocated_parameter
from megainfer.runtime.batch import BatchPhase, ExecutionBatch
from megainfer.runtime.cache import PagedKVCache
from megainfer.runtime.collectives import (
    CollectiveGroup,
    NOOP_COLLECTIVE,
    bind_all_reduce,
)


@dataclass(slots=True)
class _Int4MoEWeights:
    """Resident W4A16 expert stack for grouped Marlin / Triton INT4 / portable MoE."""

    packed_u8: tensorplay.Tensor | None  # [E, N, K//2] uint8
    scale: tensorplay.Tensor | None  # [E, N, K//g] activation dtype
    scale_zero: tensorplay.Tensor | None  # [E, K//g, N, 2] activation dtype (zero=8)
    marlin_q: tensorplay.Tensor | None  # [E, K//16, N*2] int32
    marlin_s: tensorplay.Tensor | None  # [E, K//g, N] bf16
    group_size: int
    num_experts: int
    out_features: int
    in_features: int


def _is_online_int4_eligible(
    decl: Any,
    *,
    group_size: int,
    include_lm_head: bool,
) -> bool:
    if decl.transform not in {"identity", "concat_dim0"}:
        return False
    if len(decl.shape) != 2:
        return False
    in_features = int(decl.shape[1])
    if in_features < group_size or (in_features % group_size) != 0 or (in_features % 8) != 0:
        return False
    name = str(decl.name)
    if name == "lm_head.weight":
        return include_lm_head
    if not name.startswith("layers."):
        return False
    excluded_suffixes = (
        ".in_proj_ba.weight",
        ".conv1d.weight",
        ".router.weight",
        ".gate.weight",
        ".norm.weight",
        "layernorm.weight",
    )
    if name.endswith(excluded_suffixes) or ".shared_expert_gate." in name:
        return False
    return True


def _quantize_dense_to_compressed_int4(
    weight: tensorplay.Tensor,
    *,
    group_size: int,
    device: tensorplay.device,
    scale_dtype: tensorplay.dtype,
) -> tuple[tensorplay.Tensor, tensorplay.Tensor]:
    """Symmetric group-wise W4A16 quantization into compressed-tensors int32 layout."""

    with tensorplay.no_grad():
        w = weight.detach().to(device=device, dtype=tensorplay.float32).contiguous()
        if w.dim() != 2:
            raise ManifestError(f"online INT4 requires 2-D weight, got shape {tuple(w.shape)}")
        n, k = int(w.shape[0]), int(w.shape[1])
        if k % group_size != 0 or k % 8 != 0:
            raise ManifestError(
                f"online INT4 weight width {k} must be divisible by group_size={group_size} and 8"
            )
        groups = k // group_size
        wg = w.reshape(n, groups, group_size)
        max_abs = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
        scale_f32 = max_abs / 7.0
        q_signed = tensorplay.round(wg / scale_f32).clamp(-7, 7)
        codes = (q_signed + 8).to(tensorplay.int32).reshape(n, k // 8, 8)
        packed = tensorplay.zeros((n, k // 8), dtype=tensorplay.int32, device=device)
        for shift_idx in range(8):
            packed = packed | (codes[:, :, shift_idx] << (4 * shift_idx))
        scale = scale_f32.squeeze(-1).to(dtype=scale_dtype).contiguous()
        return packed.contiguous(), scale


@dataclass(slots=True)
class _FP8MoEWeights:
    """Resident native FP8 E4M3 block-128x128 MoE expert stack (optionally EP-sharded)."""

    weight: tensorplay.Tensor  # [E_local, N, K] float8_e4m3fn
    scale_inv: tensorplay.Tensor  # [E_local, ceil(N/128), ceil(K/128)] float32
    num_experts_total: int
    expert_offset: int
    block_n: int = 128
    block_k: int = 128


def _build_fp8_e4m3_lut() -> np.ndarray:
    """Exact 256-entry IEEE FP8 E4M3FN -> float32 decode table."""

    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        if exp == 0xF and mant == 0x7:
            lut[b] = 0.0
        elif exp == 0:
            lut[b] = sign * (2.0**-6) * (mant / 8.0)
        else:
            lut[b] = sign * (2.0 ** (exp - 7)) * (1.0 + mant / 8.0)
    return lut


_FP8_E4M3_LUT: np.ndarray = _build_fp8_e4m3_lut()


class _CPUPLEShardedTable:
    """CPU-resident sharded N-gram embedding table (0 bytes GPU VRAM, zero-copy mmap)."""

    def __init__(self) -> None:
        self.shards: dict[int, tuple[np.ndarray, bool, Any]] = {}
        self.weight_scale: float = 1.0
        self.layer_multipliers: np.ndarray | None = None
        self.ngram_heads_offsets: np.ndarray | None = None
        self.ngram_heads_vocab_sizes: np.ndarray | None = None
        self._ordered_shards: list[tuple[np.ndarray, bool]] | None = None
        self._shard_starts: np.ndarray | None = None
        self._shard_ends: np.ndarray | None = None
        self._row_dim: int = 0
        self._total_rows: int = 0

    def add_shard(self, shard_idx: int, tensor: tensorplay.Tensor) -> None:
        cpu_t = tensor if tensor.device.type == "cpu" else tensor.to(device="cpu")
        if "float8" in str(cpu_t.dtype).lower():
            u8_t = cpu_t.contiguous().view(tensorplay.uint8)
            self.shards[shard_idx] = (u8_t.numpy(), True, u8_t)
        else:
            f32_t = cpu_t.float().contiguous()
            self.shards[shard_idx] = (f32_t.numpy(), False, f32_t)
        self._ordered_shards = None

    def _finalize(self) -> None:
        if self._ordered_shards is not None:
            return
        if not self.shards:
            raise ManifestError("PLE N-gram embedding shards were not loaded")
        ordered: list[tuple[np.ndarray, bool]] = []
        starts: list[int] = []
        ends: list[int] = []
        cur = 0
        for idx in sorted(self.shards):
            arr, is_fp8, _ref = self.shards[idx]
            ordered.append((arr, is_fp8))
            starts.append(cur)
            cur += int(arr.shape[0])
            ends.append(cur)
            self._row_dim = int(arr.shape[1])
        self._ordered_shards = ordered
        self._shard_starts = np.asarray(starts, dtype=np.int64)
        self._shard_ends = np.asarray(ends, dtype=np.int64)
        self._shard_starts_list: list[int] = starts
        self._shard_ends_list: list[int] = ends
        self._uniform_shard_rows: int = (
            int(ordered[0][0].shape[0])
            if ordered
            and all(int(a.shape[0]) == int(ordered[0][0].shape[0]) for a, _ in ordered[:-1])
            else 0
        )
        self._lut_scaled: np.ndarray = (_FP8_E4M3_LUT * np.float32(self.weight_scale)).astype(
            np.float32, copy=False
        )
        self._total_rows = cur

    def prefault(self) -> None:
        """Sequentially touch 1 byte per 4KB page so OS page cache is warm."""

        self._finalize()
        assert self._ordered_shards is not None
        for arr, _is_fp8 in self._ordered_shards:
            flat = arr.reshape(-1)
            if flat.size > 0:
                _ = int(flat[::4096].sum())

    def lookup(self, row_indices: np.ndarray) -> np.ndarray:
        self._finalize()
        assert self._ordered_shards is not None
        assert self._shard_starts is not None and self._shard_ends is not None
        flat = np.asarray(row_indices, dtype=np.int64).reshape(-1)
        n_rows = int(flat.shape[0])
        out = np.empty((n_rows, self._row_dim), dtype=np.float32)
        lut = self._lut_scaled
        if len(self._ordered_shards) == 1:
            arr, is_fp8 = self._ordered_shards[0]
            raw = arr[flat]
            out[:] = lut[raw] if is_fp8 else raw
            return out
        # Fast O(1) per-row decode path for small decode batches (avoids searchsorted/unique overhead).
        if n_rows <= 64 and self._uniform_shard_rows > 0:
            s_rows = self._uniform_shard_rows
            shards = self._ordered_shards
            n_shards = len(shards)
            for k, r_val in enumerate(flat.tolist()):
                s_idx = r_val // s_rows
                if s_idx >= n_shards:
                    s_idx = n_shards - 1
                arr, is_fp8 = shards[s_idx]
                raw = arr[r_val - s_idx * s_rows]
                out[k] = lut[raw] if is_fp8 else raw
            return out
        shard_ids = np.searchsorted(self._shard_ends, flat, side="right")
        for s_idx in np.unique(shard_ids):
            mask = shard_ids == s_idx
            arr, is_fp8 = self._ordered_shards[int(s_idx)]
            local_rows = flat[mask] - self._shard_starts[int(s_idx)]
            raw = arr[local_rows]
            out[mask] = lut[raw] if is_fp8 else raw
        return out


def _portable_fp8_moe_ffn(
    hidden: tensorplay.Tensor,
    gate_w: tensorplay.Tensor,
    gu_fp8: _FP8MoEWeights,
    dn_fp8: _FP8MoEWeights,
    *,
    top_k: int,
    norm_topk_prob: bool,
    scoring_func: str = "softmax",
    score_bias: tensorplay.Tensor | None = None,
    router_bias: tensorplay.Tensor | None = None,
) -> tensorplay.Tensor:
    """Portable FP8 block-128x128 MoE fallback (CPU / non-Triton reference math)."""

    router_logits = F.linear(hidden, gate_w, router_bias)
    if scoring_func == "sigmoid" or score_bias is not None:
        scores = tensorplay.sigmoid(router_logits.float())
        choice = scores + score_bias.float() if score_bias is not None else scores
        _, topk_ids = tensorplay.topk(choice, top_k, dim=-1)
        topk_weights = scores.gather(-1, topk_ids)
    else:
        probs = tensorplay.softmax(router_logits.float(), dim=-1)
        topk_weights, topk_ids = tensorplay.topk(probs, top_k, dim=-1)
    if norm_topk_prob:
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
    topk_weights = topk_weights.to(hidden.dtype)

    out = tensorplay.zeros_like(hidden)
    e_local = int(gu_fp8.weight.shape[0])
    e_off = gu_fp8.expert_offset
    inter = int(gu_fp8.weight.shape[1]) // 2
    for local_e in range(e_local):
        global_e = e_off + local_e
        matched = topk_ids == global_e
        if not bool(matched.any().item()):
            continue
        positions = tensorplay.nonzero(matched, as_tuple=False)
        token_rows = positions[:, 0]
        k_cols = positions[:, 1]
        x_e = hidden.index_select(0, token_rows)
        w13 = _dequantize_fp8_blockwise(
            gu_fp8.weight[local_e],
            gu_fp8.scale_inv[local_e],
            device=hidden.device,
            dtype=hidden.dtype,
        )
        w2 = _dequantize_fp8_blockwise(
            dn_fp8.weight[local_e],
            dn_fp8.scale_inv[local_e],
            device=hidden.device,
            dtype=hidden.dtype,
        )
        gu = F.linear(x_e, w13)
        gate_part, up_part = gu.split((inter, inter), dim=-1)
        y_e = F.linear(F.silu(gate_part) * up_part, w2)
        w_e = topk_weights[token_rows, k_cols].unsqueeze(-1)
        out.index_add_(0, token_rows, y_e * w_e)
    return out


def _dequantize_int4_u8(
    packed_u8: tensorplay.Tensor,
    scale: tensorplay.Tensor,
    group_size: int,
    *,
    dtype: tensorplay.dtype,
) -> tensorplay.Tensor:
    """Exact ``(code - 8) * scale`` dequantization for one ``[N, K//2]`` uint8 matrix."""

    codes = unpack_packed_int4(packed_u8).to(dtype) - 8.0
    n, k = int(codes.shape[0]), int(codes.shape[1])
    num_groups = k // group_size
    s = scale.to(device=codes.device, dtype=dtype).reshape(n, num_groups, 1)
    return (codes.reshape(n, num_groups, group_size) * s).reshape(n, k)


def _tp_shard_int4_pair(
    weight_name: str,
    packed_i32: tensorplay.Tensor,
    scale: tensorplay.Tensor,
    *,
    tp_size: int,
    tp_rank: int,
    meta: ManifestMetadata,
) -> tuple[tensorplay.Tensor, tensorplay.Tensor]:
    """Shard a 2-D ``[N, K//8]`` int32 packed weight + ``[N, K//g]`` scale for TP."""

    if tp_size <= 1:
        return packed_i32, scale
    kind = _tp_shard_kind(weight_name)
    if kind == "replicated":
        return packed_i32, scale
    if kind == "col_dim0":
        return (
            _tp_slice_axis(packed_i32, 0, tp_size, tp_rank, weight_name),
            _tp_slice_axis(scale, 0, tp_size, tp_rank, f"{weight_name}.scale"),
        )
    if kind == "row_dim1":
        return (
            _tp_slice_axis(packed_i32, 1, tp_size, tp_rank, weight_name),
            _tp_slice_axis(scale, 1, tp_size, tp_rank, f"{weight_name}.scale"),
        )
    if kind == "qkv":
        q_w = meta.num_attention_heads * meta.head_dim
        kv_w = meta.num_key_value_heads * meta.head_dim
        pq, pk, pv = packed_i32.split((q_w, kv_w, kv_w), dim=0)
        sq, sk, sv = scale.split((q_w, kv_w, kv_w), dim=0)
        p_out = tensorplay.cat(
            (
                _tp_slice_axis(pq, 0, tp_size, tp_rank, f"{weight_name}.q"),
                _tp_slice_axis(pk, 0, tp_size, tp_rank, f"{weight_name}.k"),
                _tp_slice_axis(pv, 0, tp_size, tp_rank, f"{weight_name}.v"),
            ),
            dim=0,
        )
        s_out = tensorplay.cat(
            (
                _tp_slice_axis(sq, 0, tp_size, tp_rank, f"{weight_name}.q.scale"),
                _tp_slice_axis(sk, 0, tp_size, tp_rank, f"{weight_name}.k.scale"),
                _tp_slice_axis(sv, 0, tp_size, tp_rank, f"{weight_name}.v.scale"),
            ),
            dim=0,
        )
        return p_out, s_out
    if kind == "gate_up_dim0":
        half = _tp_div(int(packed_i32.shape[0]), 2, weight_name)
        pg, pu = packed_i32.split((half, half), dim=0)
        sg, su = scale.split((half, half), dim=0)
        return (
            tensorplay.cat(
                (
                    _tp_slice_axis(pg, 0, tp_size, tp_rank, f"{weight_name}.gate"),
                    _tp_slice_axis(pu, 0, tp_size, tp_rank, f"{weight_name}.up"),
                ),
                dim=0,
            ),
            tensorplay.cat(
                (
                    _tp_slice_axis(sg, 0, tp_size, tp_rank, f"{weight_name}.gate.scale"),
                    _tp_slice_axis(su, 0, tp_size, tp_rank, f"{weight_name}.up.scale"),
                ),
                dim=0,
            ),
        )
    return packed_i32, scale


def _build_int4_moe_weights(
    packed_i32: tensorplay.Tensor,
    scale: tensorplay.Tensor,
    *,
    device: tensorplay.device,
    dtype: tensorplay.dtype,
    use_triton: bool,
) -> _Int4MoEWeights:
    """Pack a stacked ``[E, N, K//8]`` int32 expert tensor into Marlin / Triton INT4."""

    num_experts, out_features, packed_words = (int(v) for v in packed_i32.shape)
    in_features = packed_words * 8
    num_groups = int(scale.shape[2])
    if num_groups <= 0 or in_features % num_groups != 0:
        raise ManifestError(
            f"invalid INT4 MoE scale shape {tuple(scale.shape)} for in_features={in_features}"
        )
    group_size = in_features // num_groups
    packed_u8 = (
        packed_i32.to(device=device)
        .contiguous()
        .view(tensorplay.uint8)
        .reshape(num_experts, out_features, in_features // 2)
        .contiguous()
    )
    scale_dev = scale.to(device=device, dtype=dtype).contiguous()
    scale_by_group = scale_dev.transpose(1, 2).contiguous()  # [E, K//g, N]
    zeros = tensorplay.full_like(scale_by_group, 8.0)
    scale_zero = tensorplay.stack((scale_by_group, zeros), dim=-1).contiguous()

    marlin_q = None
    marlin_s = None
    if (
        device.type == "cuda"
        and dtype == tensorplay.bfloat16
        and group_size == 32
        and out_features % 128 == 0
        and in_features % 128 == 0
        and 0 < num_experts <= 256
    ):
        try:
            from megainfer.kernels.marlin_moe import pack_experts, prepare_marlin_moe

            dev_idx = (
                int(device.index)
                if device.index is not None and device.index >= 0
                else int(tensorplay.cuda.current_device())
            )
            props = tensorplay.cuda.get_device_properties(dev_idx)
            if int(props.major) >= 8:
                prepare_marlin_moe(device)
                marlin_q, marlin_s = pack_experts(packed_u8, scale_zero)
        except Exception:
            marlin_q = None
            marlin_s = None

    if marlin_q is not None:
        # Marlin owns the expert stack; release duplicate packed/scale copies.
        return _Int4MoEWeights(
            packed_u8=None,
            scale=None,
            scale_zero=None,
            marlin_q=marlin_q,
            marlin_s=marlin_s,
            group_size=group_size,
            num_experts=num_experts,
            out_features=out_features,
            in_features=in_features,
        )

    return _Int4MoEWeights(
        packed_u8=packed_u8,
        scale=scale_dev if not (device.type == "cuda" and use_triton) else None,
        scale_zero=scale_zero if (device.type == "cuda" and use_triton) else None,
        marlin_q=None,
        marlin_s=None,
        group_size=group_size,
        num_experts=num_experts,
        out_features=out_features,
        in_features=in_features,
    )


def _portable_int4_moe_ffn(
    hidden: tensorplay.Tensor,
    gate_w: tensorplay.Tensor,
    gu_w: _Int4MoEWeights,
    dn_w: _Int4MoEWeights,
    *,
    top_k: int,
    norm_topk_prob: bool,
    scoring_func: str = "softmax",
    score_bias: tensorplay.Tensor | None = None,
    router_bias: tensorplay.Tensor | None = None,
    gate_up_bias: tensorplay.Tensor | None = None,
    down_bias: tensorplay.Tensor | None = None,
    swiglu_limit: float = 0.0,
    swiglu_alpha: float = 1.702,
) -> tensorplay.Tensor:
    """Sparse active-expert W4A16 MoE fallback (CPU / non-Triton reference math)."""

    router_logits = F.linear(hidden, gate_w, router_bias)
    if scoring_func == "sigmoid" or score_bias is not None:
        scores = tensorplay.sigmoid(router_logits.float())
        choice = scores + score_bias.float() if score_bias is not None else scores
        _, topk_ids = tensorplay.topk(choice, top_k, dim=-1)
        topk_weights = scores.gather(-1, topk_ids)
    else:
        probs = tensorplay.softmax(router_logits.float(), dim=-1)
        topk_weights, topk_ids = tensorplay.topk(probs, top_k, dim=-1)
    if norm_topk_prob:
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
    topk_weights = topk_weights.to(hidden.dtype)

    out = tensorplay.zeros_like(hidden)
    assert gu_w.packed_u8 is not None and dn_w.packed_u8 is not None
    assert gu_w.scale is not None and dn_w.scale is not None
    inter = gu_w.out_features // 2
    for e_idx in range(gu_w.num_experts):
        matched = topk_ids == e_idx
        token_index = matched.any(dim=-1).nonzero().reshape(-1)
        if token_index.numel() == 0:
            continue
        x_e = hidden.index_select(0, token_index)
        w13 = _dequantize_int4_u8(
            gu_w.packed_u8[e_idx], gu_w.scale[e_idx], gu_w.group_size, dtype=hidden.dtype
        )
        w2 = _dequantize_int4_u8(
            dn_w.packed_u8[e_idx], dn_w.scale[e_idx], dn_w.group_size, dtype=hidden.dtype
        )
        gu_b = gate_up_bias[e_idx] if gate_up_bias is not None else None
        dn_b = down_bias[e_idx] if down_bias is not None else None
        gu = F.linear(x_e, w13, gu_b)
        gate_part, up_part = gu.split((inter, inter), dim=-1)
        if swiglu_limit > 0.0:
            gate_part = tensorplay.clamp(gate_part, max=swiglu_limit)
            up_part = tensorplay.clamp(up_part, min=-swiglu_limit, max=swiglu_limit)
            act = (gate_part * tensorplay.sigmoid(gate_part * swiglu_alpha)) * (
                up_part + 1.0
            )
        else:
            act = F.silu(gate_part) * up_part
        expert_out = F.linear(act, w2, dn_b)
        w_e = (topk_weights * matched.to(topk_weights.dtype)).sum(dim=-1, keepdim=True)[
            token_index
        ]
        out = out.index_add(0, token_index, expert_out * w_e)
    return out


@dataclass(frozen=True, slots=True)
class _LaunchStep:
    """One lowered instruction: pre-bound callable + integer buffer slot indices."""

    fn: Callable[..., Any]
    in_slots: tuple[int, ...]
    out_slots: tuple[int, ...]
    host_break: bool = False


@dataclass(slots=True)
class _BreakableDecodeGraph:
    """Captured breakable CUDA Graph bucket for a fixed decode batch geometry."""

    batch_size: int
    max_blocks: int
    static_batch: ExecutionBatch
    graphs: list[Any]
    break_steps: list[_LaunchStep]
    break_in_bufs: list[tuple[tensorplay.Tensor, ...]]
    break_out_bufs: list[tensorplay.Tensor]
    output_buf: tensorplay.Tensor
    stream: Any
    hoisted_steps: list[_LaunchStep]
    hoisted_out_bufs: list[tensorplay.Tensor]


@dataclass(frozen=True, slots=True)
class _GDNOnlyCache:
    """Zero-KV-cache state container for hybrid GDN + non-causal full-attention models."""

    gdn: Any


@dataclass(frozen=True, slots=True)
class _LoweredProgram:
    """Flat, immutable launch list for one execution phase (prefill / decode / encode / head)."""

    name: str
    num_slots: int
    input_slot: int
    output_slot: int
    steps: tuple[_LaunchStep, ...]
    input_slots: tuple[tuple[str, int], ...] = ()
    output_slots: tuple[tuple[str, int], ...] = ()
    hidden_slot: int = -1
    aux_tap_count: int = 0
    aux_tap_by_step: dict[int, tuple[int, ...]] = None  # type: ignore[assignment]


class _ManifestModelConfig:
    """Minimal config view expected by ``Engine`` and ``PagedKVCache``."""

    def __init__(self, meta: ManifestMetadata, *, tp_size: int = 1) -> None:
        self.model_type = meta.model_type
        self.vocab_size = meta.vocab_size
        self.hidden_size = meta.hidden_size
        self.num_hidden_layers = meta.num_layers
        self.num_attention_heads = meta.num_attention_heads // tp_size
        self.num_key_value_heads = meta.num_key_value_heads // tp_size
        self.head_dim = meta.head_dim
        self.max_position_embeddings = meta.max_position_embeddings
        self.rms_norm_eps = meta.rms_norm_eps
        self.rope_theta = meta.rope_theta
        self.tie_word_embeddings = meta.tie_word_embeddings
        self.vision_config: Any = None
        self.audio_config: Any = None


def _tp_shard_kind(weight_name: str) -> str:
    """Classify a manifest weight name into its Megatron-LM TP sharding rule."""

    if weight_name.endswith((".self_attn.qkv.weight", ".self_attn.qkv.bias")):
        return "qkv"
    if weight_name.endswith(".linear_attn.in_proj_qkvz.weight"):
        return "gdn_qkvz"
    if weight_name.endswith(".linear_attn.conv1d.weight"):
        return "gdn_conv1d"
    if weight_name.endswith(
        (
            ".self_attn.sinks",
            ".self_attn.q_gate_proj.weight",
            ".linear_attn.A_log",
            ".linear_attn.dt_bias",
            ".mlp.fc1.weight",
            ".mlp.fc1.bias",
        )
    ):
        return "col_dim0"
    if weight_name.endswith(
        (
            ".self_attn.kv.weight",
            ".linear_attn.in_proj_ba.weight",
            ".mlp.gate_up.weight",
            ".mlp.gate_up.bias",
            ".mlp.shared_expert.gate_up.weight",
        )
    ):
        return "gate_up_dim0"
    if weight_name.endswith(
        (
            ".self_attn.o_proj.weight",
            ".linear_attn.out_proj.weight",
            ".mlp.down_proj.weight",
            ".mlp.shared_expert.down_proj.weight",
        )
    ):
        return "row_dim1"
    if weight_name.endswith(
        (
            ".mlp.experts.gate_up.weight",
            ".mlp.experts.gate_up.bias",
        )
    ):
        return "experts_gate_up_dim1"
    if weight_name.endswith(".mlp.experts.down.weight"):
        return "experts_down_dim2"
    if weight_name.endswith(".mlp.experts.down.bias"):
        return "rank0_only"
    return "replicated"


def _tp_div(size: int, tp_size: int, what: str) -> int:
    if size % tp_size != 0:
        raise ManifestError(f"{what} ({size}) is not divisible by tp_size={tp_size}")
    return size // tp_size


def _tp_local_shape(
    weight_name: str,
    shape: tuple[int, ...],
    tp_size: int,
) -> tuple[int, ...]:
    if tp_size <= 1:
        return shape
    kind = _tp_shard_kind(weight_name)
    if kind in {"qkv", "col_dim0", "gate_up_dim0", "gdn_qkvz", "gdn_conv1d"}:
        return (_tp_div(shape[0], tp_size, weight_name), *shape[1:])
    if kind == "row_dim1":
        return (shape[0], _tp_div(shape[1], tp_size, weight_name), *shape[2:])
    if kind == "experts_gate_up_dim1":
        return (shape[0], _tp_div(shape[1], tp_size, weight_name), *shape[2:])
    if kind == "experts_down_dim2":
        return (shape[0], shape[1], _tp_div(shape[2], tp_size, weight_name))
    return shape


def _tp_slice_axis(
    tensor: tensorplay.Tensor,
    axis: int,
    tp_size: int,
    tp_rank: int,
    what: str,
) -> tensorplay.Tensor:
    full = int(tensor.shape[axis])
    local = _tp_div(full, tp_size, what)
    start = tp_rank * local
    return tensor.narrow(axis, start, local).contiguous()


def _tp_shard_gdn_qkv(
    tensor: tensorplay.Tensor,
    *,
    tp_size: int,
    tp_rank: int,
    meta: ManifestMetadata,
    what: str,
) -> tensorplay.Tensor:
    """Shard a GDN ``[2*K_w + V_w, ...]`` tensor by slicing Q, K, and V independently."""

    k_w = meta.linear_num_key_heads * meta.linear_key_head_dim
    v_w = meta.linear_num_value_heads * meta.linear_value_head_dim
    q, k, v = tensor.split((k_w, k_w, v_w), dim=0)
    return tensorplay.cat(
        (
            _tp_slice_axis(q, 0, tp_size, tp_rank, f"{what}.q"),
            _tp_slice_axis(k, 0, tp_size, tp_rank, f"{what}.k"),
            _tp_slice_axis(v, 0, tp_size, tp_rank, f"{what}.v"),
        ),
        dim=0,
    )


def _tp_shard_full_tensor(
    weight_name: str,
    tensor: tensorplay.Tensor,
    *,
    tp_size: int,
    tp_rank: int,
    meta: ManifestMetadata,
) -> tensorplay.Tensor:
    if tp_size <= 1:
        return tensor
    kind = _tp_shard_kind(weight_name)
    if kind == "replicated":
        return tensor
    if kind == "rank0_only":
        return tensor if tp_rank == 0 else tensorplay.zeros_like(tensor)
    if kind == "col_dim0":
        return _tp_slice_axis(tensor, 0, tp_size, tp_rank, weight_name)
    if kind == "row_dim1":
        return _tp_slice_axis(tensor, 1, tp_size, tp_rank, weight_name)
    if kind == "gdn_conv1d":
        return _tp_shard_gdn_qkv(
            tensor, tp_size=tp_size, tp_rank=tp_rank, meta=meta, what=weight_name
        )
    if kind == "gdn_qkvz":
        k_w = meta.linear_num_key_heads * meta.linear_key_head_dim
        v_w = meta.linear_num_value_heads * meta.linear_value_head_dim
        q, k, v, z = tensor.split((k_w, k_w, v_w, v_w), dim=0)
        return tensorplay.cat(
            (
                _tp_slice_axis(q, 0, tp_size, tp_rank, f"{weight_name}.q"),
                _tp_slice_axis(k, 0, tp_size, tp_rank, f"{weight_name}.k"),
                _tp_slice_axis(v, 0, tp_size, tp_rank, f"{weight_name}.v"),
                _tp_slice_axis(z, 0, tp_size, tp_rank, f"{weight_name}.z"),
            ),
            dim=0,
        )
    if kind == "qkv":
        q_w = meta.num_attention_heads * meta.head_dim
        kv_w = meta.num_key_value_heads * meta.head_dim
        q, k, v = tensor.split((q_w, kv_w, kv_w), dim=0)
        return tensorplay.cat(
            (
                _tp_slice_axis(q, 0, tp_size, tp_rank, f"{weight_name}.q"),
                _tp_slice_axis(k, 0, tp_size, tp_rank, f"{weight_name}.k"),
                _tp_slice_axis(v, 0, tp_size, tp_rank, f"{weight_name}.v"),
            ),
            dim=0,
        )
    if kind == "gate_up_dim0":
        half = _tp_div(int(tensor.shape[0]), 2, weight_name)
        gate, up = tensor.split((half, half), dim=0)
        return tensorplay.cat(
            (
                _tp_slice_axis(gate, 0, tp_size, tp_rank, f"{weight_name}.gate"),
                _tp_slice_axis(up, 0, tp_size, tp_rank, f"{weight_name}.up"),
            ),
            dim=0,
        )
    if kind == "experts_gate_up_dim1":
        half = _tp_div(int(tensor.shape[1]), 2, weight_name)
        gate, up = tensor.split((half, half), dim=1)
        return tensorplay.cat(
            (
                _tp_slice_axis(gate, 1, tp_size, tp_rank, f"{weight_name}.gate"),
                _tp_slice_axis(up, 1, tp_size, tp_rank, f"{weight_name}.up"),
            ),
            dim=1,
        )
    if kind == "experts_down_dim2":
        return _tp_slice_axis(tensor, 2, tp_size, tp_rank, weight_name)
    return tensor


def _load_pinned_kernel_callable(
    package_root: Path,
    decl: KernelArtifactDecl,
) -> Callable[..., Any]:
    """Load an already hash-verified Python/TensorPlay kernel module from kernels/."""

    artifact_path = package_root / decl.path
    module_name = f"megainfer._pinned_kernel_{decl.name}_{decl.sha256[:12]}"
    spec = importlib.util.spec_from_file_location(module_name, artifact_path)
    if spec is None or spec.loader is None:
        raise ManifestError(
            f"cannot load pinned kernel module {decl.name!r} from {artifact_path}"
        )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, decl.entrypoint, None)
    if not callable(fn):
        raise ManifestError(
            f"pinned kernel {decl.name!r} has no callable entrypoint {decl.entrypoint!r}"
        )
    return fn


def _mixed_attention_triton(
    query: tensorplay.Tensor,
    key_cache: tensorplay.Tensor,
    value_cache: tensorplay.Tensor,
    batch: ExecutionBatch,
    *,
    paged_decode: Callable[..., Any],
    paged_prefill: Callable[..., Any],
) -> tensorplay.Tensor:
    query_start_loc_device = batch.query_start_loc_device
    assert query_start_loc_device is not None
    decode_count = 0
    for phase in batch.phases:
        if phase is not BatchPhase.DECODE:
            break
        decode_count += 1
    if decode_count == 0:
        return paged_prefill(
            query,
            key_cache,
            value_cache,
            batch.block_tables,
            query_start_loc_device,
            batch.positions,
            query_lengths=batch.query_lengths,
            context_lengths=batch.context_lengths,
            page_size=batch.page_size,
        )
    output = tensorplay.empty_like(query)
    if decode_count:
        paged_decode(
            query[:decode_count],
            key_cache,
            value_cache,
            batch.block_tables[:decode_count],
            batch.sequence_lengths[:decode_count],
            batch.page_size,
            output=output[:decode_count],
        )
    if decode_count < batch.num_sequences:
        paged_prefill(
            query,
            key_cache,
            value_cache,
            batch.block_tables[decode_count:],
            query_start_loc_device[decode_count:],
            batch.positions,
            query_lengths=batch.query_lengths[decode_count:],
            context_lengths=batch.context_lengths[decode_count:],
            page_size=batch.page_size,
            output=output,
        )
    return output


def _mixed_attention_portable(
    query: tensorplay.Tensor,
    key_cache: tensorplay.Tensor,
    value_cache: tensorplay.Tensor,
    batch: ExecutionBatch,
    *,
    scale: float,
    sliding_window: int = 0,
    sinks: tensorplay.Tensor | None = None,
    is_causal: bool = True,
) -> tensorplay.Tensor:
    """Portable TensorPlay paged SDPA with causal/non-causal, sliding window & GPT-OSS sinks."""

    if (
        sinks is None
        and sliding_window == 0
        and fallback_kernels.kv_quant_of(key_cache) is None
    ):
        from megainfer.kernels import ops as kernel_ops

        if kernel_ops._has_native_mega_op("varlen_flash_attn", query):
            from tensorplay.ops import mega as mega_ops

            cu_q = batch.query_start_loc_device
            if cu_q is None:
                cu_q = tensorplay.tensor(
                    batch.query_start_loc,
                    dtype=tensorplay.int32,
                    device=query.device,
                )
            max_q = max(batch.query_lengths, default=0)
            max_k = max(
                (q + c for q, c in zip(batch.query_lengths, batch.context_lengths)),
                default=max_q,
            )
            return mega_ops.varlen_flash_attn(
                query,
                key_cache,
                value_cache,
                cu_q,
                None,
                max_q,
                max_k,
                scale=scale,
                causal=is_causal,
                seqused_k=batch.sequence_lengths,
                block_table=batch.block_tables,
            )

    outputs: list[tensorplay.Tensor] = []
    num_kv_heads = key_cache.shape[2]
    num_query_heads = query.shape[1]
    repeats = num_query_heads // num_kv_heads
    page_size = key_cache.shape[1]
    for index, (query_len, context_len) in enumerate(
        zip(batch.query_lengths, batch.context_lengths)
    ):
        start = batch.query_start_loc[index]
        end = start + query_len
        total_len = context_len + query_len
        q_seq = query[start:end].transpose(0, 1).unsqueeze(0)  # [1, H, Q, D]
        num_pages = (total_len + page_size - 1) // page_size
        page_ids = batch.block_tables[index, :num_pages].to(tensorplay.long)
        k_pages = key_cache.index_select(0, page_ids).reshape(
            num_pages * page_size, num_kv_heads, -1
        )[:total_len]
        v_pages = value_cache.index_select(0, page_ids).reshape(
            num_pages * page_size, num_kv_heads, -1
        )[:total_len]
        if sinks is not None:
            if repeats > 1:
                k_pages = k_pages.repeat_interleave(repeats, dim=1)
                v_pages = v_pages.repeat_interleave(repeats, dim=1)
            k_seq = k_pages.transpose(0, 1).unsqueeze(0)  # [1, H, KV, D]
            v_seq = v_pages.transpose(0, 1).unsqueeze(0)
            mask: tensorplay.Tensor | None
            if is_causal:
                q_pos = tensorplay.arange(
                    context_len, total_len, device=query.device
                ).unsqueeze(1)
                kv_pos = tensorplay.arange(total_len, device=query.device).unsqueeze(0)
                mask = kv_pos <= q_pos
                if sliding_window > 0:
                    mask = mask & (kv_pos > (q_pos - sliding_window))
            elif sliding_window > 0:
                q_pos = tensorplay.arange(
                    context_len, total_len, device=query.device
                ).unsqueeze(1)
                kv_pos = tensorplay.arange(total_len, device=query.device).unsqueeze(0)
                mask = (kv_pos - q_pos).abs() < sliding_window
            else:
                mask = None
            # GPT-OSS attention sinks: append per-head sink logit before softmax,
            # then drop the sink column before multiplying V.
            scores = (q_seq.float() @ k_seq.float().transpose(-2, -1)) * scale
            if mask is not None:
                scores = tensorplay.where(
                    mask.unsqueeze(0).unsqueeze(0),
                    scores,
                    tensorplay.full_like(scores, -1e9),
                )
            sink_col = (
                sinks.float()
                .view(1, num_query_heads, 1, 1)
                .expand(1, num_query_heads, query_len, 1)
            )
            probs = tensorplay.softmax(
                tensorplay.cat((scores, sink_col), dim=-1), dim=-1
            )[..., :-1]
            attn = (probs.to(v_seq.dtype) @ v_seq)
        else:
            use_cpu_fp32 = (
                query.device.type == "cpu" and query.dtype != tensorplay.float32
            )
            if sliding_window == 0 and query_len == 1:
                # Single-token decode sequence inside a mixed batch: direct
                # grouped matmul avoids SDPA dispatch and head expansion.
                q_g = query[start:end].reshape(num_kv_heads, repeats, -1)
                if use_cpu_fp32:
                    k_h = k_pages.float().transpose(0, 1)
                    v_h = v_pages.float().transpose(0, 1)
                    sc = tensorplay.matmul(
                        q_g.float(), k_h.transpose(-2, -1)
                    ) * scale
                    out_seq = (
                        tensorplay.matmul(tensorplay.softmax(sc, dim=-1), v_h)
                        .to(query.dtype)
                        .reshape(1, num_query_heads, -1)
                    )
                else:
                    k_h = k_pages.transpose(0, 1)
                    v_h = v_pages.transpose(0, 1)
                    sc = tensorplay.matmul(
                        q_g.float(), k_h.float().transpose(-2, -1)
                    ) * scale
                    probs = tensorplay.softmax(sc, dim=-1).to(v_h.dtype)
                    out_seq = tensorplay.matmul(probs, v_h).reshape(
                        1, num_query_heads, -1
                    )
                outputs.append(out_seq)
                continue
            if query.device.type == "cpu":
                # Grouped FP32 BMM avoids CPU SDPA GQA/mask dispatch overhead
                # on short/medium prefill chunks.
                head_dim_seq = query.shape[-1]
                q_in = (
                    query[start:end]
                    .float()
                    .reshape(query_len, num_kv_heads, repeats, head_dim_seq)
                    .permute(1, 2, 0, 3)
                    .reshape(num_kv_heads, repeats * query_len, head_dim_seq)
                )
                k_h = k_pages.float().transpose(0, 1)
                v_h = v_pages.float().transpose(0, 1)
                sc = (
                    tensorplay.bmm(q_in, k_h.transpose(-2, -1)) * scale
                ).reshape(num_kv_heads, repeats, query_len, total_len)
                if is_causal or sliding_window > 0:
                    q_pos = tensorplay.arange(
                        context_len, total_len, device=query.device
                    ).unsqueeze(1)
                    kv_pos = tensorplay.arange(
                        total_len, device=query.device
                    ).unsqueeze(0)
                    if is_causal:
                        mask = kv_pos <= q_pos
                        if sliding_window > 0:
                            mask = mask & (kv_pos > (q_pos - sliding_window))
                    else:
                        mask = (kv_pos - q_pos).abs() < sliding_window
                    sc = sc.masked_fill(~mask, float("-inf"))
                pr = tensorplay.softmax(sc, dim=-1).reshape(
                    num_kv_heads, repeats * query_len, total_len
                )
                out_seq = (
                    tensorplay.bmm(pr, v_h)
                    .reshape(num_kv_heads, repeats, query_len, head_dim_seq)
                    .permute(2, 0, 1, 3)
                    .reshape(query_len, num_query_heads, head_dim_seq)
                )
                if query.dtype != tensorplay.float32:
                    out_seq = out_seq.to(query.dtype)
                outputs.append(out_seq)
                continue
            q_in = q_seq
            k_seq = k_pages.transpose(0, 1).unsqueeze(0)  # [1, H_kv, KV, D]
            v_seq = v_pages.transpose(0, 1).unsqueeze(0)
            use_gqa = repeats > 1
            if sliding_window == 0 and not is_causal:
                attn = F.scaled_dot_product_attention(
                    q_in,
                    k_seq,
                    v_seq,
                    is_causal=False,
                    scale=scale,
                    enable_gqa=use_gqa,
                )
            elif sliding_window == 0 and is_causal and context_len == 0:
                attn = F.scaled_dot_product_attention(
                    q_in,
                    k_seq,
                    v_seq,
                    is_causal=True,
                    scale=scale,
                    enable_gqa=use_gqa,
                )
            else:
                q_pos = tensorplay.arange(
                    context_len, total_len, device=query.device
                ).unsqueeze(1)
                kv_pos = tensorplay.arange(total_len, device=query.device).unsqueeze(0)
                if is_causal:
                    mask = kv_pos <= q_pos
                    if sliding_window > 0:
                        mask = mask & (kv_pos > (q_pos - sliding_window))
                else:
                    mask = (kv_pos - q_pos).abs() < sliding_window
                attn = F.scaled_dot_product_attention(
                    q_in,
                    k_seq,
                    v_seq,
                    attn_mask=mask,
                    scale=scale,
                    enable_gqa=use_gqa,
                )
        outputs.append(attn.squeeze(0).transpose(0, 1))  # [Q, H, D]
    if len(outputs) == 1:
        return outputs[0]
    return tensorplay.cat(outputs, dim=0)


def _portable_moe_ffn(
    hidden: tensorplay.Tensor,
    gate_weight: tensorplay.Tensor,
    gate_up_weight: tensorplay.Tensor,
    down_weight: tensorplay.Tensor,
    *,
    top_k: int,
    norm_topk_prob: bool,
    scoring_func: str = "softmax",
    score_bias: tensorplay.Tensor | None = None,
    router_bias: tensorplay.Tensor | None = None,
    gate_up_bias: tensorplay.Tensor | None = None,
    down_bias: tensorplay.Tensor | None = None,
    swiglu_limit: float = 0.0,
    swiglu_alpha: float = 1.702,
    num_expert_groups: int = 0,
) -> tensorplay.Tensor:
    """Exact TensorPlay-native routed SwiGLU / GPT-OSS / MoGE MoE (portable across all backends)."""

    router_logits = F.linear(hidden, gate_weight, router_bias)
    num_experts = gate_up_weight.shape[0]
    if scoring_func == "sigmoid":
        scores = tensorplay.sigmoid(router_logits.float())
        choice = scores + score_bias.float() if score_bias is not None else scores
    else:
        scores = tensorplay.softmax(router_logits.float(), dim=-1)
        choice = scores

    if (
        num_expert_groups > 1
        and num_experts % num_expert_groups == 0
        and top_k % num_expert_groups == 0
    ):
        # MoGE (Mixture of Grouped Experts): pick top_k // G experts from each
        # group so every expert group receives an identical token load.
        experts_per_group = num_experts // num_expert_groups
        k_per_group = top_k // num_expert_groups
        grouped_choice = choice.reshape(-1, num_expert_groups, experts_per_group)
        _, local_ids = tensorplay.topk(grouped_choice, k_per_group, dim=-1)
        group_offsets = (
            tensorplay.arange(num_expert_groups, device=hidden.device, dtype=local_ids.dtype)
            * experts_per_group
        ).reshape(1, num_expert_groups, 1)
        topk_ids = (local_ids + group_offsets).reshape(-1, top_k)
        topk_weights = scores.gather(-1, topk_ids)
    else:
        _, topk_ids = tensorplay.topk(choice, top_k, dim=-1)
        topk_weights = scores.gather(-1, topk_ids)
    if norm_topk_prob:
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
    topk_weights = topk_weights.to(hidden.dtype)
    output = tensorplay.zeros_like(hidden)
    inter = down_weight.shape[2]
    for expert_idx in range(num_experts):
        token_mask = topk_ids == expert_idx
        if not bool(token_mask.any().item()):
            continue
        positions = tensorplay.nonzero(token_mask, as_tuple=False)
        token_rows = positions[:, 0]
        k_cols = positions[:, 1]
        x_e = hidden.index_select(0, token_rows)
        gu_b = gate_up_bias[expert_idx] if gate_up_bias is not None else None
        gu = F.linear(x_e, gate_up_weight[expert_idx], gu_b)
        gate, up = gu.split((inter, inter), dim=-1)
        if swiglu_limit > 0.0:
            gate = tensorplay.clamp(gate, max=swiglu_limit)
            up = tensorplay.clamp(up, min=-swiglu_limit, max=swiglu_limit)
            act = (gate * tensorplay.sigmoid(gate * swiglu_alpha)) * (up + 1.0)
        else:
            act = F.silu(gate) * up
        dn_b = down_bias[expert_idx] if down_bias is not None else None
        y_e = F.linear(act, down_weight[expert_idx], dn_b)
        w_e = topk_weights[token_rows, k_cols].unsqueeze(-1)
        output.index_add_(0, token_rows, y_e * w_e)
    return output


def _portable_short_conv1d(
    x: tensorplay.Tensor,
    weight: tensorplay.Tensor,
    bias: tensorplay.Tensor | None,
    *,
    activation: str = "silu",
) -> tensorplay.Tensor:
    """Portable causal depthwise 1D convolution over a token sequence ``[T, C]``.

    ``weight`` has shape ``[C, 1, K]`` (or ``[C, K]``). Uses TensorPlay native
    ``F.conv1d`` with left causal padding ``K - 1`` so hybrid short-conv models
    run natively across all TensorPlay backends.
    """

    w = weight.unsqueeze(1) if weight.ndim == 2 else weight
    kernel_size = int(w.shape[-1])
    channels = int(w.shape[0])
    # [T, C] -> [1, C, T], left-pad by K - 1 for strict causality.
    inp = x.transpose(0, 1).unsqueeze(0)
    if kernel_size > 1:
        pad = tensorplay.zeros(
            (1, channels, kernel_size - 1),
            dtype=x.dtype,
            device=x.device,
        )
        inp = tensorplay.cat((pad, inp), dim=-1)
    out = F.conv1d(inp, w, bias=bias, groups=channels)
    out = out.squeeze(0).transpose(0, 1)
    if activation == "silu":
        return F.silu(out)
    return out


def _portable_gated_delta_net(
    q: tensorplay.Tensor,
    k: tensorplay.Tensor,
    v: tensorplay.Tensor,
    gate: tensorplay.Tensor,
    beta: tensorplay.Tensor,
) -> tensorplay.Tensor:
    """Portable linear-time gated delta-rule recurrence over ``[T, H, D]``."""

    seq_len, num_heads, head_dim = q.shape
    v_dim = v.shape[-1]
    state = tensorplay.zeros(
        (num_heads, head_dim, v_dim), dtype=tensorplay.float32, device=q.device
    )
    outputs: list[tensorplay.Tensor] = []
    qf, kf, vf = q.float(), k.float(), v.float()
    gf = gate.float().exp()
    bf = beta.float()
    for t in range(seq_len):
        state = state * gf[t].view(num_heads, 1, 1)
        pred = (state * kf[t].unsqueeze(-1)).sum(dim=1)  # [H, V]
        delta = (vf[t] - pred) * bf[t].view(num_heads, 1)
        state = state + kf[t].unsqueeze(-1) * delta.unsqueeze(1)
        out_t = (state * qf[t].unsqueeze(-1)).sum(dim=1)
        outputs.append(out_t.to(q.dtype))
    return tensorplay.stack(outputs, dim=0)


class ManifestModel(MTPTargetMixin, nn.Module):
    """Model-agnostic nn.Module executing any verified ``manifest.json`` package."""

    _supports_speculative_cuda_graph: bool = True
    uses_mrope: bool = False

    def __init__(
        self,
        manifest: ModelPackageManifest,
        *,
        package_root: Path,
        device: tensorplay.device | str,
        dtype: tensorplay.dtype,
        kernel_policy: KernelPolicy | None = None,
        kernel_bindings: KernelBindings | None = None,
        tp_size: int = 1,
        tp_rank: int = 0,
        collective: CollectiveGroup | None = None,
        int4_targets: frozenset[str] = frozenset(),
        fp8_moe_targets: frozenset[str] = frozenset(),
        online_int4_targets: frozenset[str] = frozenset(),
        online_int4_group_size: int = 128,
    ) -> None:
        super().__init__()
        if tp_size <= 0 or not (0 <= tp_rank < tp_size):
            raise ManifestError(
                f"invalid TP geometry: tp_size={tp_size}, tp_rank={tp_rank}"
            )
        if tp_size > 1:
            _tp_div(manifest.metadata.num_attention_heads, tp_size, "num_attention_heads")
            _tp_div(manifest.metadata.num_key_value_heads, tp_size, "num_key_value_heads")
            if manifest.metadata.linear_num_value_heads > 0:
                _tp_div(
                    manifest.metadata.linear_num_key_heads,
                    tp_size,
                    "linear_num_key_heads",
                )
                _tp_div(
                    manifest.metadata.linear_num_value_heads,
                    tp_size,
                    "linear_num_value_heads",
                )
            for prog in manifest.programs:
                for call in prog.calls:
                    if call.op in {"mla_attention", "short_conv1d"}:
                        raise ManifestError(
                            f"TP>1 is not supported for manifest op {call.op!r} yet"
                        )
        self.manifest = manifest
        self.package_root = package_root
        self.device = tensorplay.device(device)
        self.dtype = dtype
        self.tp_size = int(tp_size)
        self.tp_rank = int(tp_rank)
        self.collective = collective or NOOP_COLLECTIVE
        self.config = _ManifestModelConfig(manifest.metadata, tp_size=self.tp_size)
        self.num_kv_cache_layers = (
            manifest.metadata.num_layers * max(1, manifest.metadata.num_loops)
        )
        if manifest.metadata.linear_num_value_heads > 0:
            self.cache_gdn_num_key_heads = (
                manifest.metadata.linear_num_key_heads // self.tp_size
            )
            self.cache_gdn_num_value_heads = (
                manifest.metadata.linear_num_value_heads // self.tp_size
            )
        self._all_reduce = bind_all_reduce(self.collective)
        self.kernel_policy = kernel_policy or KernelPolicy(
            use_triton=self.device.type == "cuda"
        )
        self.kernel_bindings = kernel_bindings or bind_kernel_plan(
            self.kernel_policy,
            device=self.device,
            dtype=self.dtype,
        )

        self.rotary = RotaryCache(manifest.metadata, device=self.device)
        # Identity cos/sin table used by MLA to write already-rotated K/V into
        # PagedKVCache via the fused CUDA-Graph-safe rope_cache_write kernel.
        cache_half_hd = manifest.metadata.head_dim // 2
        self.register_buffer(
            "_identity_cos",
            tensorplay.ones((1, cache_half_hd), dtype=tensorplay.float32, device=self.device),
            persistent=False,
        )
        self.register_buffer(
            "_identity_sin",
            tensorplay.zeros((1, cache_half_hd), dtype=tensorplay.float32, device=self.device),
            persistent=False,
        )

        # Allocate declared weights (sharded per TP rank when tp_size > 1).
        # Weights known to be INT4-packed or native FP8-MoE skip dense BF16
        # allocation so quantized checkpoints never spike VRAM during init.
        self._weight_map: dict[str, nn.Parameter] = {}
        self._weight_params = nn.ParameterDict()
        self._int4_linears = nn.ModuleDict()
        self._online_int4_targets: frozenset[str] = frozenset(online_int4_targets)
        self._online_int4_group_size: int = int(online_int4_group_size)
        self._int4_moe_weights: dict[str, _Int4MoEWeights] = {}
        self._fp8_moe_weights: dict[str, _FP8MoEWeights] = {}
        self._ple_tables: dict[int, _CPUPLEShardedTable] = {
            lid - 1: _CPUPLEShardedTable()
            for lid in manifest.metadata.ple_layer_ids
            if 1 <= lid <= manifest.metadata.num_layers
        }
        self._ple_runtime_state: dict[int, dict[int, tuple[list[int], tensorplay.Tensor]]] = {}
        self._ple_prev_tokens: dict[int, dict[int, list[int]]] = {}
        self._ple_conv_arenas: dict[int, tensorplay.Tensor] = {}
        self._qsa_k_cache: dict[int, dict[int, tensorplay.Tensor]] = {}
        self._qsa_k_arenas: dict[int, tensorplay.Tensor] = {}
        self._hc_packed_weights: dict[str, tensorplay.Tensor] = {}
        self._gdn_packed_weights: dict[str, tensorplay.Tensor] = {}
        self._moe_shared_packed_weights: dict[str, tensorplay.Tensor] = {}
        self._vocab_parallel_lm_head: bool = (
            self.tp_size > 1
            and not manifest.metadata.tie_word_embeddings
            and (manifest.metadata.vocab_size % self.tp_size == 0)
            and callable(getattr(self.collective, "all_gather", None))
        )
        self._decode_cuda_graph_enabled: bool = False
        self._decode_graph_buckets: dict[tuple[int, int, int, bool], _BreakableDecodeGraph] = {}
        self._in_graph_capture: bool = False
        self._in_sparse_qsa_capture: bool = False
        for decl in manifest.weights:
            if decl.transform == "alias":
                continue
            param_dtype = (
                tensorplay.float32
                if decl.dtype == "float32"
                and (
                    decl.name.endswith(".A_log")
                    or decl.name.endswith(".dt_bias")
                    or decl.name.endswith(".linear_attn.norm.weight")
                )
                else self.dtype
            )
            if decl.name in fp8_moe_targets and len(decl.shape) == 3:
                num_e, n_out, k_in = decl.shape
                e_local = _tp_div(num_e, self.tp_size, decl.name)
                self._fp8_moe_weights[decl.name] = _FP8MoEWeights(
                    weight=tensorplay.empty(
                        (e_local, n_out, k_in),
                        dtype=tensorplay.float8_e4m3fn,
                        device=self.device,
                    ),
                    scale_inv=tensorplay.empty(
                        (e_local, (n_out + 127) // 128, (k_in + 127) // 128),
                        dtype=tensorplay.float32,
                        device=self.device,
                    ),
                    num_experts_total=num_e,
                    expert_offset=self.tp_rank * e_local,
                )
                local_shape: tuple[int, ...] = (0,)
            elif decl.name in int4_targets:
                local_shape = (0,)
            elif decl.name == "lm_head.weight" and self._vocab_parallel_lm_head:
                local_shape = (
                    _tp_div(decl.shape[0], self.tp_size, decl.name),
                    *decl.shape[1:],
                )
            else:
                local_shape = _tp_local_shape(decl.name, decl.shape, self.tp_size)
            param = allocated_parameter(
                local_shape, device=self.device, dtype=param_dtype
            )
            safe_key = decl.name.replace(".", "__")
            self._weight_params[safe_key] = param
            self._weight_map[decl.name] = param
        for decl in manifest.weights:
            if decl.transform == "alias":
                self._weight_map[decl.name] = self._weight_map[decl.alias_of]

        # Load verified custom kernel callables (hashes were checked by verify).
        self._custom_kernels: dict[str, Callable[..., Any]] = {
            k.name: _load_pinned_kernel_callable(package_root, k)
            for k in manifest.kernels
        }
        self._moe_workspace: GroupedMoEWorkspace | None = None
        self._lora: Any = None
        self.mtp: Any = None
        self.vision_tower: Any = None
        self.audio_tower: Any = None
        self.vision_graph_runtime: Any = None
        self.audio_graph_runtime: Any = None
        self.multimodal_geometry: Any = None
        self._init_mtp_state(dtype=self.dtype, device=self.device)

        # Lower programs once into flat launch lists (zero hot-path dict lookups).
        self._programs: dict[str, _LoweredProgram] = {}
        self._relower_programs()

    def _relower_programs(self) -> None:
        self._hc_packed_weights.clear()
        self._gdn_packed_weights.clear()
        self._moe_shared_packed_weights.clear()
        self._decode_graph_buckets.clear()
        self._programs = {
            prog.name: self._lower_program(prog) for prog in self.manifest.programs
        }
        self._prefill_program = (
            self._programs.get("prefill")
            or self._programs.get("encode")
            or next(iter(self._programs.values()))
        )
        self._decode_program = self._programs.get("decode") or self._prefill_program
        self._encode_program = self._programs.get("encode") or self._prefill_program
        self._readout_heads = {h.name: h for h in self.manifest.readout_heads}

    def _refresh_hc_packed_weights(self) -> None:
        """Refresh packed HC/GDN/MoE-shared buffers in place after weight loads."""
        with tensorplay.no_grad():
            for key, packed in self._hc_packed_weights.items():
                w_down_name, w_inj_name = key.split("|", 1)
                w_down = self._weight_map[w_down_name]
                w_inj = self._weight_map[w_inj_name]
                lr = int(w_down.shape[0])
                packed[:lr].copy_(w_down)
                packed[lr:].copy_(w_inj)
            for key, packed in self._gdn_packed_weights.items():
                qkvz_name, ba_name = key.split("|", 1)
                w_qkvz = self._weight_map[qkvz_name]
                w_ba = self._weight_map[ba_name]
                q_rows = int(w_qkvz.shape[0])
                packed[:q_rows].copy_(w_qkvz)
                packed[q_rows:].copy_(w_ba)
            for key, packed in self._moe_shared_packed_weights.items():
                r_name, gu_name, sg_name = key.split("|", 2)
                w_r = self._weight_map[r_name]
                w_gu = self._weight_map[gu_name]
                w_sg = self._weight_map[sg_name]
                n0 = int(w_r.shape[0])
                n1 = n0 + int(w_gu.shape[0])
                packed[:n0].copy_(w_r)
                packed[n0:n1].copy_(w_gu)
                packed[n1:].copy_(w_sg)

    def enable_decode_cuda_graph(self, enabled: bool = True) -> None:
        """Enable or disable automatic Breakable Accelerator Graph capture/replay on decode."""
        self._decode_cuda_graph_enabled = bool(enabled) and bool(
            tensorplay.accelerator.is_graph_supported(self.device)
        )
        if not self._decode_cuda_graph_enabled:
            self._decode_graph_buckets.clear()

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        *,
        device: tensorplay.device | str,
        dtype: tensorplay.dtype,
        kernel_policy: KernelPolicy | None = None,
        kernel_bindings: KernelBindings | None = None,
        enable_mtp: bool = False,
        mtp_model_path: str | Path | None = None,
        tp_size: int = 1,
        tp_rank: int = 0,
        collective: CollectiveGroup | None = None,
        load_multimodal: bool = True,
        weight_quant: str = "none",
        weight_quant_group_size: int = 128,
        weight_quant_lm_head: bool = False,
    ) -> tuple[ManifestModel, WeightLoadReport]:
        root = Path(model_path)
        pkg_root = root if root.is_dir() else root.parent
        manifest, _report = verify_manifest_package(root, check_weights=True)
        return cls.from_manifest(
            manifest,
            pkg_root,
            device=device,
            dtype=dtype,
            kernel_policy=kernel_policy,
            kernel_bindings=kernel_bindings,
            enable_mtp=enable_mtp,
            mtp_model_path=mtp_model_path,
            tp_size=tp_size,
            tp_rank=tp_rank,
            collective=collective,
            load_multimodal=load_multimodal,
            weight_quant=weight_quant,
            weight_quant_group_size=weight_quant_group_size,
            weight_quant_lm_head=weight_quant_lm_head,
            _already_verified=True,
        )

    @classmethod
    def from_manifest(
        cls,
        manifest: ModelPackageManifest,
        package_root: str | Path,
        *,
        device: tensorplay.device | str,
        dtype: tensorplay.dtype,
        kernel_policy: KernelPolicy | None = None,
        kernel_bindings: KernelBindings | None = None,
        enable_mtp: bool = False,
        mtp_model_path: str | Path | None = None,
        tp_size: int = 1,
        tp_rank: int = 0,
        collective: CollectiveGroup | None = None,
        load_multimodal: bool = True,
        weight_quant: str = "none",
        weight_quant_group_size: int = 128,
        weight_quant_lm_head: bool = False,
        _already_verified: bool = False,
    ) -> tuple[ManifestModel, WeightLoadReport]:
        pkg_root = Path(package_root)
        if not pkg_root.is_dir():
            pkg_root = pkg_root.parent
        if not _already_verified:
            manifest, _report = verify_manifest(
                manifest, pkg_root, check_weights=True
            )
        if weight_quant not in {"none", "w4a16"}:
            raise ManifestError(
                f"unsupported weight_quant {weight_quant!r}; expected 'none' or 'w4a16'"
            )
        if weight_quant_group_size <= 0 or (weight_quant_group_size % 8) != 0:
            raise ManifestError(
                f"weight_quant_group_size must be a positive multiple of 8, got {weight_quant_group_size}"
            )
        from mega_spec.geometry import read_safetensors_shapes

        raw_shapes = read_safetensors_shapes(pkg_root)
        int4_targets: set[str] = set()
        online_int4_targets: set[str] = set()
        fp8_moe_targets: set[str] = set()
        online_int4_enabled = weight_quant == "w4a16"
        if raw_shapes:
            for decl in manifest.weights:
                if decl.transform == "alias" or not decl.sources:
                    continue
                if all(
                    src.endswith(".weight")
                    and f"{src}_packed" in raw_shapes
                    and f"{src}_scale" in raw_shapes
                    for src in decl.sources
                ):
                    int4_targets.add(decl.name)
                elif (
                    decl.transform in {"stack_experts", "stack_experts_gate_up"}
                    and len(decl.shape) == 3
                    and (decl.shape[0] % tp_size == 0)
                    and (
                        decl.transform == "stack_experts"
                        or (decl.shape[1] // 2) % 128 == 0
                    )
                    and all(f"{src}_scale_inv" in raw_shapes for src in decl.sources)
                ):
                    fp8_moe_targets.add(decl.name)
                elif online_int4_enabled and _is_online_int4_eligible(
                    decl,
                    group_size=weight_quant_group_size,
                    include_lm_head=weight_quant_lm_head,
                ):
                    int4_targets.add(decl.name)
                    online_int4_targets.add(decl.name)
        model = cls(
            manifest,
            package_root=pkg_root,
            device=device,
            dtype=dtype,
            kernel_policy=kernel_policy,
            kernel_bindings=kernel_bindings,
            tp_size=tp_size,
            tp_rank=tp_rank,
            collective=collective,
            int4_targets=frozenset(int4_targets),
            fp8_moe_targets=frozenset(fp8_moe_targets),
            online_int4_targets=frozenset(online_int4_targets),
            online_int4_group_size=weight_quant_group_size,
        )
        load_report = model.load_weights(pkg_root)
        if load_multimodal:
            model._attach_multimodal_towers(pkg_root)
        if enable_mtp:
            from megainfer.manifest.mtp import ManifestMultiTokenPredictor

            if "lm_head.weight" not in model._weight_map:
                raise ManifestError("enable_mtp requires a manifest with lm_head.weight")
            model.mtp = ManifestMultiTokenPredictor.from_checkpoint(
                pkg_root,
                manifest.metadata,
                embed_weight=model._weight_map["embed_tokens.weight"],
                lm_head_weight=model._weight_map["lm_head.weight"],
                rotary=model.rotary,
                device=model.device,
                dtype=model.dtype,
                kernel_policy=model.kernel_policy,
                kernel_bindings=model.kernel_bindings,
                mtp_model_path=mtp_model_path,
            )
            if model.mtp.aux_layer_indices:
                model._relower_programs()
        return model, load_report

    def _attach_multimodal_towers(self, pkg_root: Path) -> None:
        from mega_spec.multimodal import MultimodalGeometry

        mm = MultimodalGeometry.from_checkpoint(
            pkg_root, text_hidden_size=self.manifest.metadata.hidden_size
        )
        if mm is None or not mm.is_multimodal:
            return
        from mega_models.vision.towers import (
            UniversalAudioTower,
            UniversalVisionTower,
            load_multimodal_safetensors,
        )

        prefixes: list[str] = []
        if mm.vision is not None:
            prefixes.extend((mm.vision.vision_prefix, mm.vision.projector_prefix))
        if mm.audio is not None:
            prefixes.extend((mm.audio.audio_prefix, mm.audio.projector_prefix))
        mm_tensors = load_multimodal_safetensors(pkg_root, prefixes)
        if not mm_tensors:
            return

        if mm.vision is not None and any(
            k.startswith(mm.vision.vision_prefix)
            or k.startswith(mm.vision.projector_prefix)
            for k in mm_tensors
        ):
            vt = UniversalVisionTower(
                mm.vision,
                device=self.device,
                dtype=self.dtype,
                requires_grad=False,
            )
            vt.load_hf_tensors(mm_tensors)
            self.vision_tower = vt
            self.config.vision_config = mm.vision
            self.vision_graph_runtime = self._wrap_graph_runtime(vt)

        if mm.audio is not None and any(
            k.startswith(mm.audio.audio_prefix)
            or k.startswith(mm.audio.projector_prefix)
            for k in mm_tensors
        ):
            at = UniversalAudioTower(
                mm.audio,
                device=self.device,
                dtype=self.dtype,
                requires_grad=False,
            )
            at.load_hf_tensors(mm_tensors)
            self.audio_tower = at
            self.config.audio_config = mm.audio
            self.audio_graph_runtime = self._wrap_graph_runtime(at)

        if self.vision_tower is not None or self.audio_tower is not None:
            self.multimodal_geometry = mm

    def _wrap_graph_runtime(self, module: nn.Module) -> Any:
        """Embed Layer 0 ``tensorplay.serve.GraphRuntime`` in-process for multimodal towers."""
        try:
            from tensorplay.serve import GraphRuntime, GraphRuntimeConfig

            return GraphRuntime(
                module,
                GraphRuntimeConfig(
                    backend="auto",
                    device=str(self.device),
                    dtype=self.dtype,
                    use_accelerator_graph=False,
                ),
            )
        except Exception:  # noqa: BLE001
            return None

    def sleep_multimodal_towers(self, *, offload_weights: bool = False) -> None:
        """Forward Engine sleep transitions to embedded GraphRuntime multimodal towers."""
        for gr in (self.vision_graph_runtime, self.audio_graph_runtime):
            if gr is not None and hasattr(gr, "sleep"):
                gr.sleep(offload_weights=offload_weights)

    def wake_multimodal_towers(self) -> None:
        """Restore embedded GraphRuntime multimodal towers on Engine wake."""
        for gr in (self.vision_graph_runtime, self.audio_graph_runtime):
            if gr is not None and hasattr(gr, "wake"):
                gr.wake()

    def input_embeddings(self, input_ids: tensorplay.Tensor) -> tensorplay.Tensor:
        """Compute token embeddings for multimodal media-row scattering."""

        return F.embedding(input_ids, self._weight_map["embed_tokens.weight"])

    def encode_images(
        self,
        pixel_values: tensorplay.Tensor,
        grid_thw: tensorplay.Tensor,
    ) -> tensorplay.Tensor:
        if self.vision_tower is None:
            raise ManifestError("loaded manifest model has no vision tower")
        pv = pixel_values.to(device=self.device, dtype=self.dtype)
        if self.vision_graph_runtime is not None and grid_thw is None:
            return self.vision_graph_runtime.infer(pv)
        return self.vision_tower.encode_images(pv, grid_thw)

    def encode_audios(
        self,
        input_features: tensorplay.Tensor,
        feature_lengths: Sequence[int],
    ) -> tuple[tensorplay.Tensor, tuple[int, ...]]:
        if self.audio_tower is None:
            raise ManifestError("loaded manifest model has no audio tower")
        if self.audio_graph_runtime is not None and feature_lengths is None:
            return self.audio_graph_runtime.infer(input_features)
        return self.audio_tower.encode_audios(input_features, feature_lengths)

    def lm_head(self) -> nn.Parameter:
        return self._weight_map["lm_head.weight"]

    def _int4_linear_for(self, weight_name: str) -> Int4GroupLinear | None:
        safe_key = weight_name.replace(".", "__")
        if safe_key in self._int4_linears:
            return self._int4_linears[safe_key]  # type: ignore[return-value]
        return None

    def _linear_dims(self, weight_name: str) -> tuple[int, int] | None:
        int4_mod = self._int4_linear_for(weight_name)
        if int4_mod is not None:
            return (int4_mod.in_features, int4_mod.out_features)
        w = self._weight_map.get(weight_name)
        if w is None or w.dim() != 2:
            return None
        return (int(w.shape[1]), int(w.shape[0]))

    def lora_target_geometry(
        self, max_rank: int
    ) -> dict[int, dict[str, tuple[int, int, int]]] | None:
        """Expose dense & hybrid GDN projection geometry for ``LoRAManager.bind_model``."""

        meta = self.manifest.metadata
        if meta.num_experts > 0:
            return None
        geometry: dict[int, dict[str, tuple[int, int, int]]] = {}
        for i in range(meta.num_layers):
            lp = f"layers.{i}"
            gu_d = self._linear_dims(f"{lp}.mlp.gate_up.weight")
            d_d = self._linear_dims(f"{lp}.mlp.down_proj.weight")
            if gu_d is None or d_d is None:
                return None
            layer_geom: dict[str, tuple[int, int, int]] = {
                "gate_up_proj": (gu_d[0], gu_d[1], 2 * max_rank),
                "down_proj": (d_d[0], d_d[1], max_rank),
            }
            qkv_d = self._linear_dims(f"{lp}.self_attn.qkv.weight")
            o_d = self._linear_dims(f"{lp}.self_attn.o_proj.weight")
            if qkv_d is not None and o_d is not None:
                layer_geom["qkv_proj"] = (qkv_d[0], qkv_d[1], 3 * max_rank)
                layer_geom["o_proj"] = (o_d[0], o_d[1], max_rank)
            else:
                qkvz_d = self._linear_dims(f"{lp}.linear_attn.in_proj_qkvz.weight")
                ba_d = self._linear_dims(f"{lp}.linear_attn.in_proj_ba.weight")
                out_d = self._linear_dims(f"{lp}.linear_attn.out_proj.weight")
                if qkvz_d is None or out_d is None:
                    return None
                v_width = out_d[0]
                conv_width = qkvz_d[1] - v_width
                if conv_width <= 0:
                    return None
                layer_geom["in_proj_qkv"] = (qkvz_d[0], conv_width, max_rank)
                layer_geom["in_proj_z"] = (qkvz_d[0], v_width, max_rank)
                if ba_d is not None and ba_d[1] >= 2 and ba_d[1] % 2 == 0:
                    half_ba = ba_d[1] // 2
                    layer_geom["in_proj_a"] = (ba_d[0], half_ba, max_rank)
                    layer_geom["in_proj_b"] = (ba_d[0], half_ba, max_rank)
                layer_geom["out_proj"] = (out_d[0], out_d[1], max_rank)
            geometry[i] = layer_geom
        return geometry

    def bind_lora(self, lora_state: Any) -> None:
        """Bind a ``LoRAState`` and re-lower linear launch ops with LoRA hooks."""

        self._lora = lora_state
        self._relower_programs()

    def configure_moe_workspace(self, max_batched_tokens: int) -> int:
        meta = self.manifest.metadata
        if (
            not self.kernel_policy.use_triton
            or meta.num_experts <= 0
            or self._fp8_moe_weights
        ):
            return 0
        if max_batched_tokens <= 0:
            raise ManifestError("MoE workspace token budget must be positive")
        workspace = GroupedMoEWorkspace.allocate(
            max_tokens=max_batched_tokens,
            num_experts=meta.num_experts,
            hidden_size=meta.hidden_size,
            intermediate_size=meta.moe_intermediate_size,
            dtype=self.dtype,
            device=self.device,
            max_top_k=max(1, meta.experts_per_token),
        )
        self._moe_workspace = workspace
        return workspace.nbytes

    def warmup_prefill_kernels(self, *, max_batched_tokens: int) -> tuple[int, ...]:
        return ()

    def load_weights(
        self,
        source_path: str | Path | TensorSource,
    ) -> WeightLoadReport:
        source = (
            source_path
            if isinstance(source_path, TensorSource)
            else SafetensorsSource(source_path)
        )
        return self._load_weight_source(source, partial=False)

    def load_weight_tensors(
        self,
        tensors: Any,
        *,
        partial: bool = False,
    ) -> WeightLoadReport:
        """Apply an in-memory mapping of HF source tensors in place.

        Preserves parameter storage addresses (CUDA-Graph safe) and supports
        ``partial=True`` slice-level updates for ``identity``, ``concat_dim0``,
        ``stack_experts``, ``stack_experts_gate_up``, plus Day-0 vision/audio
        towers and projectors.
        """

        mm_prefixes: list[str] = []
        if self.vision_tower is not None:
            mm_prefixes.extend(
                (
                    self.vision_tower.config.vision_prefix,
                    self.vision_tower.config.projector_prefix,
                )
            )
        if self.audio_tower is not None:
            mm_prefixes.extend(
                (
                    self.audio_tower.config.audio_prefix,
                    self.audio_tower.config.projector_prefix,
                )
            )
        if mm_prefixes and isinstance(tensors, Mapping):
            mm_subset = {
                k: v
                for k, v in tensors.items()
                if any(k.startswith(p) for p in mm_prefixes)
            }
            if mm_subset:
                if self.vision_tower is not None:
                    self.vision_tower.load_hf_tensors(mm_subset)
                if self.audio_tower is not None:
                    self.audio_tower.load_hf_tensors(mm_subset)
                text_only = {
                    k: v for k, v in tensors.items() if k not in mm_subset
                }
                if not text_only:
                    return WeightLoadReport(
                        tensor_count=len(mm_subset),
                        total_bytes=sum(
                            int(t.numel()) * int(t.element_size())
                            for t in mm_subset.values()
                        ),
                        source_names=tuple(mm_subset.keys()),
                        target_names=tuple(mm_subset.keys()),
                    )
                tensors = text_only
        return self._load_weight_source(TensorSource(tensors), partial=partial)

    def _concat_dim0_slices(
        self,
        decl_name: str,
        num_sources: int,
        dim0: int,
    ) -> tuple[tuple[int, int], ...] | None:
        meta = self.manifest.metadata
        q_width = self.config.num_attention_heads * meta.head_dim
        kv_width = self.config.num_key_value_heads * meta.head_dim
        if (
            num_sources == 3
            and ".qkv." in decl_name
            and q_width + 2 * kv_width == dim0
        ):
            return (
                (0, q_width),
                (q_width, q_width + kv_width),
                (q_width + kv_width, dim0),
            )
        if (
            num_sources == 2
            and ".linear_attn.in_proj_qkvz." in decl_name
            and meta.linear_num_value_heads > 0
        ):
            k_w = (meta.linear_num_key_heads // self.tp_size) * meta.linear_key_head_dim
            v_w = (meta.linear_num_value_heads // self.tp_size) * meta.linear_value_head_dim
            conv_w = 2 * k_w + v_w
            if conv_w + v_w == dim0:
                return ((0, conv_w), (conv_w, dim0))
        if num_sources > 0 and dim0 % num_sources == 0:
            width = dim0 // num_sources
            return tuple((i * width, (i + 1) * width) for i in range(num_sources))
        return None

    def _load_weight_source(
        self,
        source: SafetensorsSource | TensorSource,
        *,
        partial: bool,
    ) -> WeightLoadReport:
        identity_targets: dict[str, tuple[str, nn.Parameter, str]] = {}
        direct_slices: dict[str, tuple[str, int, Any]] = {}
        staged_lookup: dict[str, tuple[str, int]] = {}
        staged_decls: dict[str, tuple[int, nn.Parameter]] = {}
        staged_parts: dict[str, list[tensorplay.Tensor | None]] = {}
        expected_slice_counts: dict[str, int] = {}
        seen_slices: dict[str, set[int]] = {}
        alias_names: set[str] = set()
        int4_only_targets: set[str] = set()
        fp8_moe_source_map: dict[str, tuple[str, int, int, int, bool]] = {}
        fp8_moe_expected: dict[str, int] = {}
        fp8_moe_seen: dict[str, set[int]] = {}
        # Maps every HF source tensor name to (decl, source_index) so INT4
        # compressed-tensors pairs (weight_packed + weight_scale) work for both
        # pre-detected int4_targets (0-byte placeholder) and dynamic TensorSource.
        int4_source_map: dict[str, tuple[Any, int]] = {}
        int4_staged_parts: dict[str, list[tuple[tensorplay.Tensor, tensorplay.Tensor] | None]] = {}

        for decl in self.manifest.weights:
            if decl.transform == "alias":
                alias_names.add(decl.name)
                continue
            for idx, src_name in enumerate(decl.sources):
                int4_source_map[src_name] = (decl, idx)
            if decl.name in self._fp8_moe_weights:
                fp8_obj = self._fp8_moe_weights[decl.name]
                e_start = fp8_obj.expert_offset
                e_end = e_start + int(fp8_obj.weight.shape[0])
                fp8_moe_expected[decl.name] = len(decl.sources)
                fp8_moe_seen[decl.name] = set()
                for idx, src_name in enumerate(decl.sources):
                    if decl.transform == "stack_experts":
                        e_idx, sub_slot = idx, 0
                    else:
                        e_idx, sub_slot = idx // 2, idx % 2
                    is_local = e_start <= e_idx < e_end
                    fp8_moe_source_map[src_name] = (
                        decl.name,
                        idx,
                        e_idx - e_start,
                        sub_slot,
                        is_local,
                    )
                continue
            target = self._weight_map[decl.name]
            if target.numel() == 0:
                int4_only_targets.add(decl.name)
                continue
            if decl.transform in {"identity", "transpose_last2", "deinterleave_wqkv"}:
                identity_targets[decl.sources[0]] = (
                    decl.name,
                    target,
                    decl.transform,
                )
            elif decl.transform == "concat_dim0":
                slices = self._concat_dim0_slices(
                    decl.name, len(decl.sources), int(target.shape[0])
                )
                if slices is not None:
                    expected_slice_counts[decl.name] = len(decl.sources)
                    seen_slices[decl.name] = set()
                    for idx, (src_name, (start, end)) in enumerate(
                        zip(decl.sources, slices, strict=True)
                    ):
                        direct_slices[src_name] = (
                            decl.name,
                            idx,
                            target[start:end],
                        )
                else:
                    staged_decls[decl.name] = (len(decl.sources), target)
                    staged_parts[decl.name] = [None] * len(decl.sources)
                    for idx, src_name in enumerate(decl.sources):
                        staged_lookup[src_name] = (decl.name, idx)
            elif decl.transform == "stack_experts":
                expected_slice_counts[decl.name] = len(decl.sources)
                seen_slices[decl.name] = set()
                for idx, src_name in enumerate(decl.sources):
                    direct_slices[src_name] = (decl.name, idx, target[idx])
            elif decl.transform == "stack_experts_gate_up":
                inter = int(target.shape[1]) // 2
                expected_slice_counts[decl.name] = len(decl.sources)
                seen_slices[decl.name] = set()
                for idx, src_name in enumerate(decl.sources):
                    expert_idx = idx // 2
                    start = inter if (idx % 2 == 1) else 0
                    direct_slices[src_name] = (
                        decl.name,
                        idx,
                        target[expert_idx, start : start + inter],
                    )
            else:
                raise ManifestError(
                    f"unsupported weight transform {decl.transform!r}"
                )

        loaded_targets: list[str] = []
        loaded_set: set[str] = set()
        pending_fp8: dict[str, tensorplay.Tensor] = {}
        pending_scales: dict[str, tensorplay.Tensor] = {}
        pending_int4_packed: dict[str, tensorplay.Tensor] = {}
        pending_int4_scale: dict[str, tensorplay.Tensor] = {}
        int4_installed = False

        def _record_target(tname: str) -> None:
            if tname not in loaded_set:
                loaded_set.add(tname)
                loaded_targets.append(tname)

        def _release_dense_placeholder(tname: str) -> None:
            cur = self._weight_map.get(tname)
            if cur is not None and cur.numel() > 0:
                empty = allocated_parameter((0,), device=self.device, dtype=self.dtype)
                self._weight_params[tname.replace(".", "__")] = empty
                self._weight_map[tname] = empty

        def _install_int4_linear(
            tname: str,
            packed_i32: tensorplay.Tensor,
            scale: tensorplay.Tensor,
        ) -> None:
            nonlocal int4_installed
            if self.tp_size > 1:
                packed_i32, scale = _tp_shard_int4_pair(
                    tname,
                    packed_i32,
                    scale,
                    tp_size=self.tp_size,
                    tp_rank=self.tp_rank,
                    meta=self.manifest.metadata,
                )
            out_features = int(packed_i32.shape[0])
            in_features = int(packed_i32.shape[1]) * 8
            num_groups = int(scale.shape[1])
            if num_groups <= 0 or in_features % num_groups != 0:
                raise ManifestError(
                    f"invalid INT4 scale shape {tuple(scale.shape)} for {tname!r}"
                )
            group_size = in_features // num_groups
            mod = Int4GroupLinear(
                in_features,
                out_features,
                group_size=group_size,
                device=self.device,
                dtype=self.dtype,
            )
            mod.load_compressed(packed_i32, scale)
            self._int4_linears[tname.replace(".", "__")] = mod
            _release_dense_placeholder(tname)
            int4_installed = True
            _record_target(tname)

        def _apply_int4_pair(
            base_name: str,
            packed_i32: tensorplay.Tensor,
            scale: tensorplay.Tensor,
        ) -> None:
            nonlocal int4_installed
            entry = int4_source_map.get(base_name)
            if entry is None:
                if base_name == "lm_head.weight" and "lm_head.weight" in alias_names:
                    return
                if partial:
                    raise ManifestError(
                        f"unknown INT4 weight source {base_name!r} for manifest model"
                    )
                return
            decl, idx = entry
            tname = decl.name
            with tensorplay.no_grad():
                if decl.transform == "identity":
                    _install_int4_linear(tname, packed_i32, scale)
                    return
                if decl.transform == "concat_dim0":
                    parts = int4_staged_parts.setdefault(tname, [None] * len(decl.sources))
                    parts[idx] = (packed_i32.detach().clone(), scale.detach().clone())
                    if all(p is not None for p in parts):
                        cat_p = tensorplay.cat([p[0] for p in parts if p is not None], dim=0)
                        cat_s = tensorplay.cat([p[1] for p in parts if p is not None], dim=0)
                        int4_staged_parts[tname] = []
                        _install_int4_linear(tname, cat_p, cat_s)
                    return
                if decl.transform in {"stack_experts", "stack_experts_gate_up"}:
                    parts = int4_staged_parts.setdefault(tname, [None] * len(decl.sources))
                    parts[idx] = (packed_i32.detach().clone(), scale.detach().clone())
                    if all(p is not None for p in parts):
                        if decl.transform == "stack_experts":
                            p_stack = tensorplay.stack(
                                [p[0] for p in parts if p is not None], dim=0
                            )
                            s_stack = tensorplay.stack(
                                [p[1] for p in parts if p is not None], dim=0
                            )
                            if self.tp_size > 1 and _tp_shard_kind(tname) == "experts_down_dim2":
                                p_stack = _tp_slice_axis(
                                    p_stack, 2, self.tp_size, self.tp_rank, tname
                                )
                                s_stack = _tp_slice_axis(
                                    s_stack, 2, self.tp_size, self.tp_rank, f"{tname}.scale"
                                )
                        else:
                            num_e = len(decl.sources) // 2
                            ep_list = []
                            es_list = []
                            for e_i in range(num_e):
                                g_pair = parts[2 * e_i]
                                u_pair = parts[2 * e_i + 1]
                                assert g_pair is not None and u_pair is not None
                                gp, gs = g_pair
                                up, us = u_pair
                                if self.tp_size > 1:
                                    gp = _tp_slice_axis(gp, 0, self.tp_size, self.tp_rank, tname)
                                    gs = _tp_slice_axis(gs, 0, self.tp_size, self.tp_rank, tname)
                                    up = _tp_slice_axis(up, 0, self.tp_size, self.tp_rank, tname)
                                    us = _tp_slice_axis(us, 0, self.tp_size, self.tp_rank, tname)
                                ep_list.append(tensorplay.cat((gp, up), dim=0))
                                es_list.append(tensorplay.cat((gs, us), dim=0))
                            p_stack = tensorplay.stack(ep_list, dim=0)
                            s_stack = tensorplay.stack(es_list, dim=0)
                        int4_staged_parts[tname] = []
                        self._int4_moe_weights[tname] = _build_int4_moe_weights(
                            p_stack,
                            s_stack,
                            device=self.device,
                            dtype=self.dtype,
                            use_triton=self.kernel_policy.use_triton,
                        )
                        _release_dense_placeholder(tname)
                        int4_installed = True
                        _record_target(tname)
                    return
                raise ManifestError(
                    f"unsupported INT4 weight transform {decl.transform!r} for {tname!r}"
                )

        def _apply_tensor(name: str, tensor: tensorplay.Tensor) -> None:
            with tensorplay.no_grad():
                ident = identity_targets.get(name)
                if ident is not None:
                    tname, target, xform = ident
                    src_t = tensor.to(device=self.device, dtype=target.dtype)
                    if xform == "transpose_last2":
                        src_t = src_t.transpose(-2, -1).contiguous()
                    elif xform == "deinterleave_wqkv":
                        meta = self.manifest.metadata
                        groups = meta.num_attention_heads // meta.num_key_value_heads
                        q_w = meta.num_attention_heads * meta.head_dim
                        kv_w = meta.num_key_value_heads * meta.head_dim
                        packed = src_t.view(
                            meta.num_key_value_heads,
                            groups + 2,
                            meta.head_dim,
                            meta.hidden_size,
                        )
                        q = packed[:, :groups].reshape(q_w, meta.hidden_size)
                        k = packed[:, groups].reshape(kv_w, meta.hidden_size)
                        v = packed[:, groups + 1].reshape(kv_w, meta.hidden_size)
                        src_t = tensorplay.cat((q, k, v), dim=0)
                    if self.tp_size > 1:
                        if tname == "lm_head.weight" and self._vocab_parallel_lm_head:
                            src_t = _tp_slice_axis(
                                src_t, 0, self.tp_size, self.tp_rank, tname
                            )
                        else:
                            src_t = _tp_shard_full_tensor(
                                tname,
                                src_t,
                                tp_size=self.tp_size,
                                tp_rank=self.tp_rank,
                                meta=self.manifest.metadata,
                            )
                    if tuple(src_t.shape) != tuple(target.shape):
                        raise ManifestError(
                            f"weight {tname!r} shape mismatch: "
                            f"expected {tuple(target.shape)}, got {tuple(src_t.shape)}"
                        )
                    target.copy_(src_t)
                    _record_target(tname)
                    return

                slice_info = direct_slices.get(name)
                if slice_info is not None:
                    tname, idx, target_view = slice_info
                    src_slice = tensor.to(device=self.device, dtype=target_view.dtype)
                    if self.tp_size > 1:
                        kind = _tp_shard_kind(tname)
                        if kind == "gdn_qkvz" and idx == 0:
                            src_slice = _tp_shard_gdn_qkv(
                                src_slice,
                                tp_size=self.tp_size,
                                tp_rank=self.tp_rank,
                                meta=self.manifest.metadata,
                                what=name,
                            )
                        elif kind in {
                            "qkv",
                            "gate_up_dim0",
                            "col_dim0",
                            "gdn_qkvz",
                            "experts_gate_up_dim1",
                        }:
                            src_slice = _tp_slice_axis(
                                src_slice, 0, self.tp_size, self.tp_rank, name
                            )
                        elif kind == "experts_down_dim2":
                            src_slice = _tp_slice_axis(
                                src_slice, 1, self.tp_size, self.tp_rank, name
                            )
                        elif kind == "rank0_only" and self.tp_rank > 0:
                            src_slice = tensorplay.zeros_like(src_slice)
                    if tuple(src_slice.shape) != tuple(target_view.shape):
                        raise ManifestError(
                            f"weight slice {name!r} for {tname!r} shape mismatch: "
                            f"expected {tuple(target_view.shape)}, got {tuple(src_slice.shape)}"
                        )
                    target_view.copy_(src_slice)
                    seen = seen_slices[tname]
                    seen.add(idx)
                    if partial or len(seen) == expected_slice_counts[tname]:
                        _record_target(tname)
                    return

                cat_info = staged_lookup.get(name)
                if cat_info is not None:
                    tname, idx = cat_info
                    parts = staged_parts[tname]
                    parts[idx] = tensor.to(device=self.device, dtype=self.dtype)
                    if all(p is not None for p in parts):
                        _count, target = staged_decls[tname]
                        packed = tensorplay.cat(parts, dim=0)
                        if self.tp_size > 1:
                            packed = _tp_shard_full_tensor(
                                tname,
                                packed,
                                tp_size=self.tp_size,
                                tp_rank=self.tp_rank,
                                meta=self.manifest.metadata,
                            )
                        if tuple(packed.shape) != tuple(target.shape):
                            raise ManifestError(
                                f"packed weight {tname!r} shape mismatch: "
                                f"expected {tuple(target.shape)}, got {tuple(packed.shape)}"
                            )
                        target.copy_(packed)
                        _record_target(tname)
                        staged_parts[tname] = []
                    return

                if name == "lm_head.weight" and "lm_head.weight" in alias_names:
                    return
                if partial:
                    raise ManifestError(
                        f"unknown weight source {name!r} for manifest model"
                    )

        def _apply_fp8_moe_pair(
            base_name: str,
            fp8_w: tensorplay.Tensor,
            scale_inv: tensorplay.Tensor,
        ) -> bool:
            entry = fp8_moe_source_map.get(base_name)
            if entry is None:
                return False
            tname, idx, local_e, sub_slot, is_local = entry
            if is_local:
                fp8_obj = self._fp8_moe_weights[tname]
                with tensorplay.no_grad():
                    if tname.endswith(".experts.down.weight"):
                        fp8_obj.weight[local_e].copy_(
                            fp8_w.to(device=self.device, dtype=tensorplay.float8_e4m3fn)
                        )
                        fp8_obj.scale_inv[local_e].copy_(
                            scale_inv.to(device=self.device, dtype=tensorplay.float32)
                        )
                    else:
                        inter = int(fp8_obj.weight.shape[1]) // 2
                        s_inter = int(fp8_obj.scale_inv.shape[1]) // 2
                        r0 = sub_slot * inter
                        sr0 = sub_slot * s_inter
                        fp8_obj.weight[local_e, r0 : r0 + inter].copy_(
                            fp8_w.to(device=self.device, dtype=tensorplay.float8_e4m3fn)
                        )
                        fp8_obj.scale_inv[local_e, sr0 : sr0 + s_inter].copy_(
                            scale_inv.to(device=self.device, dtype=tensorplay.float32)
                        )
            seen = fp8_moe_seen[tname]
            seen.add(idx)
            if partial or len(seen) == fp8_moe_expected[tname]:
                _record_target(tname)
            return True

        def _consume_ple_cpu(name: str, tensor: tensorplay.Tensor) -> bool:
            if ".ple.ple_embedding." not in name:
                return False
            # Extract layer index from "...layers.{i}.ple.ple_embedding...."
            before, after = name.split(".ple.ple_embedding.", 1)
            layer_str = before.rsplit(".", 1)[-1]
            if not layer_str.isdigit():
                return False
            li = int(layer_str)
            table = self._ple_tables.setdefault(li, _CPUPLEShardedTable())
            if after == "layer_multipliers":
                table.layer_multipliers = (
                    tensor.to(device="cpu").numpy().astype(np.int64, copy=True)
                )
            elif after == "ngram_heads_offsets":
                table.ngram_heads_offsets = (
                    tensor.to(device="cpu").numpy().astype(np.int64, copy=True)
                )
            elif after == "ngram_heads_vocab_sizes":
                table.ngram_heads_vocab_sizes = (
                    tensor.to(device="cpu").numpy().astype(np.int64, copy=True)
                )
            elif after == "ngram_embedding.weight_scale":
                table.weight_scale = float(tensor.to(device="cpu").float().item())
            elif after.startswith("ngram_embedding.shard_") and after.endswith(".weight"):
                s_idx = int(
                    after[len("ngram_embedding.shard_") : -len(".weight")]
                )
                table.add_shard(s_idx, tensor)
            elif after == "ngram_embedding.weight":
                table.add_shard(0, tensor)
            return True

        def _consume(name: str, tensor: tensorplay.Tensor) -> None:
            if _consume_ple_cpu(name, tensor):
                return
            if name.endswith(".weight_shape"):
                return
            if name.endswith(".weight_packed"):
                base = name[: -len("_packed")]
                scale_t = pending_int4_scale.pop(base, None)
                if scale_t is not None:
                    _apply_int4_pair(base, tensor, scale_t)
                else:
                    pending_int4_packed[base] = tensor.detach().clone()
                return
            if name.endswith(".weight_scale"):
                base = name[: -len("_scale")]
                packed_t = pending_int4_packed.pop(base, None)
                if packed_t is not None:
                    _apply_int4_pair(base, packed_t, tensor)
                else:
                    pending_int4_scale[base] = tensor.detach().clone()
                return
            if name.endswith("_scale_inv"):
                base = name[: -len("_scale_inv")]
                fp8_entry = fp8_moe_source_map.get(base)
                if fp8_entry is not None and not fp8_entry[4]:
                    # Non-local EP expert: skip immediately without caching
                    pending_fp8.pop(base, None)
                    _apply_fp8_moe_pair(base, tensor, tensor)
                    return
                fp8_w = pending_fp8.pop(base, None)
                if fp8_w is not None:
                    if not _apply_fp8_moe_pair(base, fp8_w, tensor):
                        deq = _dequantize_fp8_blockwise(
                            fp8_w, tensor, device=self.device, dtype=self.dtype
                        )
                        _apply_tensor(base, deq)
                else:
                    pending_scales[base] = tensor.detach().clone()
                return
            if "float8" in str(tensor.dtype).lower():
                fp8_entry = fp8_moe_source_map.get(name)
                if fp8_entry is not None and not fp8_entry[4]:
                    # Non-local EP expert: skip immediately without cloning
                    pending_scales.pop(name, None)
                    return
                scale_inv = pending_scales.pop(name, None)
                if scale_inv is not None:
                    if not _apply_fp8_moe_pair(name, tensor, scale_inv):
                        deq = _dequantize_fp8_blockwise(
                            tensor, scale_inv, device=self.device, dtype=self.dtype
                        )
                        _apply_tensor(name, deq)
                else:
                    pending_fp8[name] = tensor.detach().clone()
                return
            int4_entry = int4_source_map.get(name)
            if (
                int4_entry is not None
                and int4_entry[0].name in self._online_int4_targets
            ):
                packed_i32, scale = _quantize_dense_to_compressed_int4(
                    tensor,
                    group_size=self._online_int4_group_size,
                    device=self.device,
                    scale_dtype=self.dtype,
                )
                _apply_int4_pair(name, packed_i32, scale)
                return
            _apply_tensor(name, tensor)

        stream_report = source.stream(_consume)
        # Flush any unscaled FP8 tensors directly.
        for leftover_name, fp8_w in pending_fp8.items():
            _apply_tensor(
                leftover_name, fp8_w.to(device=self.device, dtype=self.dtype)
            )
        pending_fp8.clear()
        pending_scales.clear()
        pending_int4_packed.clear()
        pending_int4_scale.clear()
        if int4_installed:
            self._relower_programs()
        else:
            self._refresh_hc_packed_weights()
        if not partial:
            expected_targets = (
                len(identity_targets)
                + len(expected_slice_counts)
                + len(staged_decls)
                + len(int4_only_targets)
                + len(fp8_moe_expected)
            )
            if len(loaded_targets) != expected_targets:
                raise ManifestError(
                    f"loaded {len(loaded_targets)}/{expected_targets} manifest weights"
                )
        else:
            incomplete = [
                tname
                for tname, parts in staged_parts.items()
                if parts and any(p is not None for p in parts)
            ]
            if incomplete:
                raise ManifestError(
                    f"incomplete custom concat_dim0 partial update for {incomplete}"
                )
        return WeightLoadReport(
            tensor_count=stream_report.tensor_count,
            total_bytes=stream_report.total_bytes,
            source_names=stream_report.source_names,
            target_names=tuple(loaded_targets),
        )

    def _try_fuse_hc_combine_mix(
        self,
        c0: ProgramCall,
        c1: ProgramCall,
        slot_index: dict[str, int],
    ) -> _LaunchStep | None:
        """Peephole fusion: ``hc_combine(s, b, inj) -> s`` + ``hc_mix(s) -> (m[, inj2])``."""
        if (
            not (self.kernel_policy.use_triton and self.device.type == "cuda")
            or c0.op != "hc_combine"
            or c1.op != "hc_mix"
            or len(c0.outputs) != 1
            or len(c1.inputs) != 1
            or c0.outputs[0] != c1.inputs[0]
        ):
            return None
        from megainfer.kernels.hyper_connection import (
            hc_combine_and_norm_fused,
            hc_gated_stream_mean,
            hc_silu_up_gated_mean_fused,
        )

        attrs1 = c1.attr_dict()
        hc_c = int(attrs1["hc_count"])
        hc_eps = float(attrs1.get("eps", self.manifest.metadata.rms_norm_eps))
        hc_off = bool(attrs1.get("offset", True))
        bw = tuple(self._weight_map[n] for n in c1.weights)
        w_norm, w_down, w_up = bw[0], bw[1], bw[2]
        w_inject = bw[3] if len(bw) > 3 else None
        inv_hc = 1.0 / float(hc_c)
        linear_fn = self.kernel_bindings.core.linear
        lowrank_dim = int(w_down.shape[0])
        can_fuse_up = (
            lowrank_dim > 0
            and (lowrank_dim & (lowrank_dim - 1)) == 0
            and lowrank_dim <= 512
        )
        in_slots = tuple(slot_index[n] for n in c0.inputs)
        out_slots = (slot_index[c0.outputs[0]],) + tuple(slot_index[n] for n in c1.outputs)
        if w_inject is not None:
            pack_key = f"{c1.weights[1]}|{c1.weights[3]}"
            w_di = self._hc_packed_weights.get(pack_key)
            if w_di is None:
                w_di = tensorplay.cat((w_down, w_inject), dim=0).contiguous()
                self._hc_packed_weights[pack_key] = w_di

            def _fused_hc_cm_inj(
                batch: ExecutionBatch,
                cache: PagedKVCache,
                streams: tensorplay.Tensor,
                block_out: tensorplay.Tensor,
                prev_inj: tensorplay.Tensor,
                _hc=hc_c,
                _eps=hc_eps,
                _off=hc_off,
                _wn=w_norm,
                _wdi=w_di,
                _lr=lowrank_dim,
                _wu=w_up,
                _ihc=inv_hc,
                _lf=linear_fn,
                _cn=hc_combine_and_norm_fused,
                _gm=hc_gated_stream_mean,
                _fu=hc_silu_up_gated_mean_fused,
                _cfu=can_fuse_up,
            ) -> tuple[tensorplay.Tensor, tensorplay.Tensor, tensorplay.Tensor]:
                new_streams, xn = _cn(streams, block_out, prev_inj, _wn, _eps, offset=_off)
                di = _lf(xn, _wdi)
                if _cfu and batch.all_decode:
                    mixed = _fu(xn, di, _wu, hc=_hc, lowrank=_lr)
                else:
                    lo = F.silu(di[:, :_lr] * _ihc)
                    gate = _lf(lo, _wu)
                    mixed = _gm(xn, gate, _hc)
                return new_streams, mixed, di[:, _lr:]

            return _LaunchStep(fn=_fused_hc_cm_inj, in_slots=in_slots, out_slots=out_slots)

        def _fused_hc_cm_noinj(
            batch: ExecutionBatch,
            cache: PagedKVCache,
            streams: tensorplay.Tensor,
            block_out: tensorplay.Tensor,
            prev_inj: tensorplay.Tensor,
            _hc=hc_c,
            _eps=hc_eps,
            _off=hc_off,
            _wn=w_norm,
            _wd=w_down,
            _lr=lowrank_dim,
            _wu=w_up,
            _ihc=inv_hc,
            _lf=linear_fn,
            _cn=hc_combine_and_norm_fused,
            _gm=hc_gated_stream_mean,
            _fu=hc_silu_up_gated_mean_fused,
            _cfu=can_fuse_up,
        ) -> tuple[tensorplay.Tensor, tensorplay.Tensor]:
            new_streams, xn = _cn(streams, block_out, prev_inj, _wn, _eps, offset=_off)
            d_out = _lf(xn, _wd)
            if _cfu and batch.all_decode:
                mixed = _fu(xn, d_out, _wu, hc=_hc, lowrank=_lr)
            else:
                lo = F.silu(d_out * _ihc)
                gate = _lf(lo, _wu)
                mixed = _gm(xn, gate, _hc)
            return new_streams, mixed

        return _LaunchStep(fn=_fused_hc_cm_noinj, in_slots=in_slots, out_slots=out_slots)

    def _try_fuse_fp8_moe_shared(
        self,
        calls: Sequence[ProgramCall],
        idx: int,
        slot_index: dict[str, int],
    ) -> _LaunchStep | None:
        """Peephole fusion: FP8 ``moe_ffn`` + gated ``shared_expert`` -> 1 packed GEMM + fused add."""
        if not (self.kernel_policy.use_triton and self.device.type == "cuda"):
            return None
        if idx + 6 >= len(calls):
            return None
        c0, c1, c2, c3, c4, c5, c6 = calls[idx : idx + 7]
        if (
            c0.op != "moe_ffn"
            or c1.op != "linear"
            or c2.op != "silu_mul"
            or c3.op != "linear"
            or c4.op != "linear"
            or c5.op != "sigmoid_mul"
            or c6.op != "residual_add"
        ):
            return None
        x_name = c0.inputs[0]
        if c1.inputs != (x_name,) or c4.inputs != (x_name,):
            return None
        if (
            len(c1.weights) != 1
            or len(c3.weights) != 1
            or len(c4.weights) != 1
            or self._int4_linear_for(c1.weights[0]) is not None
            or self._int4_linear_for(c3.weights[0]) is not None
            or self._int4_linear_for(c4.weights[0]) is not None
        ):
            return None
        if (
            c2.inputs != c1.outputs
            or c3.inputs != c2.outputs
            or c5.inputs != (c4.outputs[0], c3.outputs[0])
            or c6.inputs != (c0.outputs[0], c5.outputs[0])
            or c6.outputs != c0.outputs
            or float(c6.attr_dict().get("scale", 1.0)) != 1.0
        ):
            return None
        attrs0 = c0.attr_dict()
        if (
            bool(attrs0.get("has_score_bias", False))
            or bool(attrs0.get("has_router_bias", False))
            or bool(attrs0.get("has_expert_bias", False))
            or float(attrs0.get("swiglu_limit", 0.0)) != 0.0
            or str(attrs0.get("scoring_func", "softmax")).lower() != "softmax"
            or len(c0.weights) != 3
        ):
            return None
        gu_fp8 = self._fp8_moe_weights.get(c0.weights[1])
        dn_fp8 = self._fp8_moe_weights.get(c0.weights[2])
        if gu_fp8 is None or dn_fp8 is None:
            return None
        dev_idx = (
            int(self.device.index)
            if self.device.index is not None and self.device.index >= 0
            else int(tensorplay.cuda.current_device())
        )
        props = tensorplay.cuda.get_device_properties(dev_idx)
        if (int(props.major), int(props.minor)) < (8, 9):
            return None
        do_tp_moe = self.tp_size > 1 and not bool(attrs0.get("defer_tp_reduce", False))
        do_tp_sh = (
            self.tp_size > 1
            and _tp_shard_kind(c3.weights[0]) == "row_dim1"
            and not bool(c3.attr_dict().get("defer_tp_reduce", False))
        )
        if do_tp_moe != do_tp_sh:
            return None

        from megainfer.kernels.hyper_connection import fused_sigmoid_mul_add
        from megainfer.kernels.moe_grouped_fp8 import routed_moe_grouped_fp8

        w_r = self._weight_map[c0.weights[0]]
        w_sgu = self._weight_map[c1.weights[0]]
        w_sdn = self._weight_map[c3.weights[0]]
        w_sg = self._weight_map[c4.weights[0]]
        if not (w_r.dtype == w_sgu.dtype == w_sg.dtype):
            return None
        pack_key = f"{c0.weights[0]}|{c1.weights[0]}|{c4.weights[0]}"
        w_packed = self._moe_shared_packed_weights.get(pack_key)
        if w_packed is None:
            w_packed = tensorplay.cat((w_r, w_sgu, w_sg), dim=0).contiguous()
            self._moe_shared_packed_weights[pack_key] = w_packed

        n_r = int(w_r.shape[0])
        n_sgu = int(w_sgu.shape[0])
        n_sg = int(w_sg.shape[0])
        top_k = int(attrs0["top_k"])
        norm_topk = bool(attrs0.get("norm_topk_prob", False))
        route_scale = float(attrs0.get("routed_scaling_factor", 1.0))
        moe_kernels = self.kernel_bindings.moe
        core = self.kernel_bindings.core
        linear_fn = core.linear
        silu_fn = core.silu_and_mul
        reduce_fn = self._all_reduce

        def _run_fused_fp8_moe_shared(
            batch: ExecutionBatch,
            cache: PagedKVCache,
            x: tensorplay.Tensor,
            _wp=w_packed,
            _nr=n_r,
            _nsgu=n_sgu,
            _nsg=n_sg,
            _wsdn=w_sdn,
            _gu=gu_fp8,
            _dn=dn_fp8,
            _tk=top_k,
            _nt=norm_topk,
            _rs=route_scale,
            _mk=moe_kernels,
            _lf=linear_fn,
            _sm=silu_fn,
            _fp8=routed_moe_grouped_fp8,
            _fsma=fused_sigmoid_mul_add,
            _red=do_tp_moe,
            _rf=reduce_fn,
        ) -> tensorplay.Tensor:
            proj = _lf(x, _wp)
            router_logits, shared_gu, shared_gate = proj.split((_nr, _nsgu, _nsg), dim=-1)
            if _tk == 1:
                topk_weights, topk_ids = _mk.top1(router_logits, normalize=_nt)
            else:
                topk_weights, topk_ids = _mk.topk(router_logits, _tk, normalize=_nt)
            moe_out = _fp8(
                x,
                _gu.weight,
                _gu.scale_inv,
                _dn.weight,
                _dn.scale_inv,
                topk_ids,
                topk_weights,
                expert_offset=_gu.expert_offset,
            )
            if _rs != 1.0:
                moe_out = moe_out * _rs
            shared_down = _lf(_sm(shared_gu), _wsdn)
            out = _fsma(moe_out, shared_gate, shared_down)
            if _red:
                _rf(out)
            return out

        return _LaunchStep(
            fn=_run_fused_fp8_moe_shared,
            in_slots=(slot_index[x_name],),
            out_slots=(slot_index[c6.outputs[0]],),
        )

    def _lower_program(self, program: ProgramDecl) -> _LoweredProgram:
        slot_index = {
            buf.name: idx for idx, buf in enumerate(self.manifest.buffers)
        }
        steps_list: list[_LaunchStep] = []
        call_to_last_step: dict[int, int] = {}
        calls = program.calls
        call_idx = 0
        while call_idx < len(calls):
            fused_moe = self._try_fuse_fp8_moe_shared(calls, call_idx, slot_index)
            if fused_moe is not None:
                steps_list.append(fused_moe)
                last_s = len(steps_list) - 1
                for j in range(call_idx, call_idx + 7):
                    call_to_last_step[j] = last_s
                call_idx += 7
                continue
            if call_idx + 1 < len(calls):
                fused_hc = self._try_fuse_hc_combine_mix(
                    calls[call_idx], calls[call_idx + 1], slot_index
                )
                if fused_hc is not None:
                    steps_list.append(fused_hc)
                    last_s = len(steps_list) - 1
                    call_to_last_step[call_idx] = last_s
                    call_to_last_step[call_idx + 1] = last_s
                    call_idx += 2
                    continue
            lowered = self._lower_call(calls[call_idx], slot_index)
            if isinstance(lowered, tuple):
                steps_list.extend(lowered)
            else:
                steps_list.append(lowered)
            call_to_last_step[call_idx] = len(steps_list) - 1
            call_idx += 1
        steps = tuple(steps_list)
        hidden_slot = slot_index.get("hidden", -1)
        aux_tap_by_step: dict[int, tuple[int, ...]] = {}
        aux_tap_count = 0
        mtp = getattr(self, "mtp", None)
        aux_layers = getattr(mtp, "aux_layer_indices", ()) if mtp is not None else ()
        if aux_layers and hidden_slot >= 0:
            layer_end_step: dict[int, int] = {}
            current_layer = -1
            for call_idx, call in enumerate(program.calls):
                for wname in call.weights:
                    if wname.startswith("layers."):
                        parts = wname.split(".", 2)
                        if len(parts) >= 2 and parts[1].isdigit():
                            current_layer = int(parts[1])
                if current_layer >= 0 and "hidden" in call.outputs:
                    layer_end_step[current_layer] = call_to_last_step[call_idx]
            step_to_taps: dict[int, list[int]] = {}
            for tap_pos, layer_idx in enumerate(aux_layers):
                step_idx = layer_end_step.get(layer_idx)
                if step_idx is not None:
                    step_to_taps.setdefault(step_idx, []).append(tap_pos)
            aux_tap_by_step = {k: tuple(v) for k, v in step_to_taps.items()}
            aux_tap_count = len(aux_layers)
        return _LoweredProgram(
            name=program.name,
            num_slots=len(slot_index),
            input_slot=slot_index[program.inputs[0]],
            output_slot=slot_index[program.outputs[0]],
            steps=steps,
            input_slots=tuple((name, slot_index[name]) for name in program.inputs),
            output_slots=tuple((name, slot_index[name]) for name in program.outputs),
            hidden_slot=hidden_slot,
            aux_tap_count=aux_tap_count,
            aux_tap_by_step=aux_tap_by_step,
        )

    def _lower_call(
        self,
        call: ProgramCall,
        slot_index: dict[str, int],
    ) -> _LaunchStep | tuple[_LaunchStep, ...]:
        attrs = call.attr_dict()
        in_slots = tuple(slot_index[name] for name in call.inputs)
        out_slots = tuple(slot_index[name] for name in call.outputs)
        bound_weights = tuple(self._weight_map[name] for name in call.weights)
        core = self.kernel_bindings.core

        if call.op == "embedding":
            weight = bound_weights[0]
            fn = lambda batch, cache, ids, _w=weight: (
                batch.input_embeddings
                if batch.input_embeddings is not None
                else F.embedding(ids, _w)
            )
        elif call.op == "scale":
            factor = float(attrs["factor"])
            fn = lambda batch, cache, x, _f=factor: x * _f
        elif call.op == "layer_norm":
            weight = bound_weights[0]
            bias = bound_weights[1] if len(bound_weights) > 1 else None
            eps = float(attrs.get("eps", self.manifest.metadata.rms_norm_eps))
            norm_shape = (int(weight.shape[-1]),)
            fn = (
                lambda batch, cache, x, _ns=norm_shape, _w=weight, _b=bias, _e=eps: F.layer_norm(
                    x, _ns, _w, _b, _e
                )
            )
        elif call.op == "rms_norm":
            weight = bound_weights[0]
            eps = float(attrs.get("eps", self.manifest.metadata.rms_norm_eps))
            use_offset = bool(attrs.get("offset", False))
            if self.kernel_policy.use_triton:
                rms_fn = core.rms_norm
                if use_offset:
                    fn = (
                        lambda batch, cache, x, _w=weight, _e=eps, _f=rms_fn: _f(
                            x, _w + 1.0, _e
                        )
                    )
                else:
                    fn = lambda batch, cache, x, _w=weight, _e=eps, _f=rms_fn: _f(
                        x, _w, _e
                    )
            else:
                norm_shape = (int(weight.shape[-1]),)
                if use_offset:
                    fn = (
                        lambda batch, cache, x, _ns=norm_shape, _w=weight, _e=eps: F.rms_norm(
                            x, _ns, _w + 1.0, _e
                        )
                    )
                else:
                    _rms_fn = tensorplay.rms_norm
                    fn = (
                        lambda batch, cache, x, _ns=norm_shape, _w=weight, _e=eps, _r=_rms_fn: _r(
                            x, _ns, _w, _e
                        )
                    )
        elif call.op == "fused_add_rms_norm":
            weight = bound_weights[0]
            eps = float(attrs.get("eps", self.manifest.metadata.rms_norm_eps))
            from tensorplay.ops import mega as _mega_ops

            if self.device.type == "cpu" and hasattr(
                tensorplay._C, "_cpu_fused_add_rms_norm"
            ):
                _cpu_fused = tensorplay._C._cpu_fused_add_rms_norm
                fn = (
                    lambda batch, cache, x, res, _w=weight, _e=eps, _f=_cpu_fused: _f(
                        x, res, _w, _e
                    )
                )
            elif self.kernel_policy.use_triton or _mega_ops.has_mega_op(
                "fused_add_rms_norm", self.device
            ):
                fused_fn = core.fused_add_rms_norm
                fn = lambda batch, cache, x, res, _w=weight, _e=eps, _f=fused_fn: _f(
                    x, res, _w, _e
                )
            else:
                norm_shape = (int(weight.shape[-1]),)
                _rms_fn = tensorplay.rms_norm

                def _portable_fused(
                    batch: ExecutionBatch,
                    cache: PagedKVCache,
                    x: tensorplay.Tensor,
                    res: tensorplay.Tensor,
                    _ns=norm_shape,
                    _w=weight,
                    _e=eps,
                    _r=_rms_fn,
                ) -> tuple[tensorplay.Tensor, tensorplay.Tensor]:
                    updated = res + x
                    return _r(updated, _ns, _w, _e), updated

                fn = _portable_fused
        elif call.op == "linear":
            weight = bound_weights[0]
            bias = bound_weights[1] if len(bound_weights) > 1 else None
            int4_mod = self._int4_linear_for(call.weights[0])
            linear_fn = core.linear
            lora_binding = self._resolve_lora_linear_target(call.weights[0])
            needs_tp_reduce = (
                self.tp_size > 1
                and _tp_shard_kind(call.weights[0]) == "row_dim1"
                and not bool(attrs.get("defer_tp_reduce", False))
            )
            reduce_fn = self._all_reduce
            if int4_mod is not None:
                if lora_binding is not None and self._lora is not None:
                    lora_layer_idx, lora_target = lora_binding
                    lora_state = self._lora

                    def _run_int4_lora_linear(
                        batch: ExecutionBatch,
                        cache: PagedKVCache,
                        x: tensorplay.Tensor,
                        _m=int4_mod,
                        _b=bias,
                        _ls=lora_state,
                        _li=lora_layer_idx,
                        _lt=lora_target,
                        _red=needs_tp_reduce,
                        _rf=reduce_fn,
                    ) -> tensorplay.Tensor:
                        out = _m(x)
                        if batch.lora_slots is not None:
                            _ls.apply(_lt, x, out, batch.lora_slots, layer_index=_li)
                        if _red:
                            _rf(out)
                        return out if _b is None else out + _b

                    fn = _run_int4_lora_linear
                elif needs_tp_reduce:
                    def _run_int4_tp_linear(
                        batch: ExecutionBatch,
                        cache: PagedKVCache,
                        x: tensorplay.Tensor,
                        _m=int4_mod,
                        _b=bias,
                        _rf=reduce_fn,
                    ) -> tensorplay.Tensor:
                        out = _m(x)
                        _rf(out)
                        return out if _b is None else out + _b

                    fn = _run_int4_tp_linear
                elif bias is None:
                    if (
                        self.device.type == "cpu"
                        and getattr(int4_mod, "packed_tc", None) is not None
                    ):
                        _cpu_mm = tensorplay._C._weight_int4pack_mm_for_cpu
                        _w_tc = int4_mod.packed_tc
                        _sz_tc = int4_mod.scale_zero
                        _g_tc = int(int4_mod.group_size)
                        fn = (
                            lambda batch, cache, x, _f=_cpu_mm, _w=_w_tc, _g=_g_tc, _sz=_sz_tc: _f(
                                x, _w, _g, _sz
                            )
                        )
                    else:
                        fn = lambda batch, cache, x, _m=int4_mod: _m(x)
                else:
                    fn = lambda batch, cache, x, _m=int4_mod, _b=bias: _m(x) + _b
            elif lora_binding is not None and self._lora is not None:
                lora_layer_idx, lora_target = lora_binding
                lora_state = self._lora

                def _run_lora_linear(
                    batch: ExecutionBatch,
                    cache: PagedKVCache,
                    x: tensorplay.Tensor,
                    _w=weight,
                    _b=bias,
                    _lf=linear_fn,
                    _ls=lora_state,
                    _li=lora_layer_idx,
                    _lt=lora_target,
                    _red=needs_tp_reduce,
                    _rf=reduce_fn,
                ) -> tensorplay.Tensor:
                    if _red:
                        out = _lf(x, _w)
                        if batch.lora_slots is not None:
                            _ls.apply(_lt, x, out, batch.lora_slots, layer_index=_li)
                        _rf(out)
                        return out if _b is None else out + _b
                    out = _lf(x, _w) if _b is None else F.linear(x, _w, _b)
                    if batch.lora_slots is not None:
                        _ls.apply(_lt, x, out, batch.lora_slots, layer_index=_li)
                    return out

                fn = _run_lora_linear
            elif needs_tp_reduce:
                from tensorplay.ops import mega as _mega_ops

                _comm_name = str(getattr(self.collective, "comm_name", "") or "")
                if _comm_name and _mega_ops.has_mega_op("matmul_all_reduce", self.device):
                    _mar_fn = _mega_ops.matmul_all_reduce

                    def _run_tp_mc2_row_linear(
                        batch: ExecutionBatch,
                        cache: PagedKVCache,
                        x: tensorplay.Tensor,
                        _w=weight,
                        _b=bias,
                        _cn=_comm_name,
                        _rf=reduce_fn,
                        _mar=_mar_fn,
                    ) -> tensorplay.Tensor:
                        return _mar(x, _w, bias=_b, group_name=_cn, reduce_fn=_rf)

                    fn = _run_tp_mc2_row_linear
                else:
                    def _run_tp_row_linear(
                        batch: ExecutionBatch,
                        cache: PagedKVCache,
                        x: tensorplay.Tensor,
                        _w=weight,
                        _b=bias,
                        _lf=linear_fn,
                        _rf=reduce_fn,
                    ) -> tensorplay.Tensor:
                        out = _lf(x, _w)
                        _rf(out)
                        return out if _b is None else out + _b

                    fn = _run_tp_row_linear
            elif (
                call.weights[0] == "lm_head.weight"
                and self._vocab_parallel_lm_head
                and bias is None
            ):
                ag_fn = self.collective.all_gather
                tp_sz = self.tp_size

                def _run_vocab_parallel_lm_head(
                    batch: ExecutionBatch,
                    cache: PagedKVCache,
                    x: tensorplay.Tensor,
                    _w=weight,
                    _lf=linear_fn,
                    _ag=ag_fn,
                    _tp=tp_sz,
                ) -> tensorplay.Tensor:
                    local_out = _lf(x, _w)  # [B, V_local]
                    b_sz, v_loc = int(local_out.shape[0]), int(local_out.shape[1])
                    gathered = tensorplay.empty(
                        (_tp, b_sz, v_loc),
                        dtype=local_out.dtype,
                        device=local_out.device,
                    )
                    _ag(gathered, local_out)
                    if b_sz == 1:
                        return gathered.reshape(1, _tp * v_loc)
                    return gathered.transpose(0, 1).reshape(b_sz, _tp * v_loc)

                fn = _run_vocab_parallel_lm_head
            elif bias is None:
                from tensorplay.ops import mega as _mega_ops

                if (
                    _mega_ops.has_mega_op("packed_linear", self.device)
                    and _mega_ops.has_mega_op("pack_linear_weight", self.device)
                ):
                    _packed_box: list[Any] = [None]
                    _packed_fn = _mega_ops.packed_linear
                    _pack_fn = _mega_ops.pack_linear_weight
                    _w_name = call.weights[0]
                    if not hasattr(self, "_packed_linear_boxes"):
                        self._packed_linear_boxes: dict[str, list[tuple[tensorplay.Tensor, list[Any]]]] = {}
                    self._packed_linear_boxes.setdefault(_w_name, []).append((weight, _packed_box))

                    def _run_maybe_packed_linear(
                        batch: ExecutionBatch,
                        cache: PagedKVCache,
                        x: tensorplay.Tensor,
                        _w=weight,
                        _f=linear_fn,
                        _box=_packed_box,
                        _pf=_packed_fn,
                    ) -> tensorplay.Tensor:
                        pw = _box[0]
                        if pw is not None:
                            return _pf(x, pw)
                        return _f(x, _w)

                    fn = _run_maybe_packed_linear
                else:
                    fn = lambda batch, cache, x, _w=weight, _f=linear_fn: _f(x, _w)
            else:
                fn = lambda batch, cache, x, _w=weight, _b=bias: F.linear(x, _w, _b)
        elif call.op == "qkv_rope_kv_write":
            layer_idx = int(attrs["layer_index"])
            num_heads = _tp_div(int(attrs["num_heads"]), self.tp_size, "num_heads")
            num_kv_heads = _tp_div(
                int(attrs["num_kv_heads"]), self.tp_size, "num_kv_heads"
            )
            head_dim = int(attrs["head_dim"])
            q_width = num_heads * head_dim
            kv_width = num_kv_heads * head_dim
            eps = float(attrs.get("eps", self.manifest.metadata.rms_norm_eps))
            use_offset = bool(attrs.get("offset", False))
            use_rope = bool(attrs.get("use_rope", True))
            qk_l2_norm = bool(attrs.get("qk_l2_norm", False))
            temp_scale = float(attrs.get("attn_temp_scale", 0.0))
            temp_floor = float(attrs.get("attn_temp_floor", 8192.0))
            q_norm_w = bound_weights[0] if len(bound_weights) == 2 else None
            k_norm_w = bound_weights[1] if len(bound_weights) == 2 else None
            rotary = self.rotary
            rope_write = core.rope_cache_write
            fused_qkv = core.fused_qkv_norm_rope_cache_write
            id_cos = self._identity_cos
            id_sin = self._identity_sin
            split_inputs = len(call.inputs) == 2

            if (
                q_norm_w is not None
                and k_norm_w is not None
                and use_rope
                and not qk_l2_norm
                and temp_scale == 0.0
            ):
                if rotary.permutation is None:
                    def _run_qkv_norm(
                        batch: ExecutionBatch,
                        cache: PagedKVCache,
                        *args: tensorplay.Tensor,
                        _li=layer_idx,
                        _qw=q_norm_w,
                        _kw=k_norm_w,
                        _e=eps,
                        _nh=num_heads,
                        _nkv=num_kv_heads,
                        _rot=rotary,
                        _fq=fused_qkv,
                        _off=use_offset,
                        _si=split_inputs,
                    ) -> tensorplay.Tensor:
                        qkv = tensorplay.cat(args, dim=-1) if _si else args[0]
                        kv_arena = cache.kv if hasattr(cache, "kv") else cache
                        k_cache, v_cache = kv_arena.layer(_li)
                        eff_qw = _qw + 1.0 if _off else _qw
                        eff_kw = _kw + 1.0 if _off else _kw
                        return _fq(
                            qkv,
                            eff_qw,
                            eff_kw,
                            _e,
                            batch.positions,
                            batch.slot_mapping,
                            _rot.cos,
                            _rot.sin,
                            k_cache,
                            v_cache,
                            batch.token_active,
                            num_query_heads=_nh,
                            num_kv_heads=_nkv,
                        )

                    fn = _run_qkv_norm
                else:
                    use_triton_norm = self.kernel_policy.use_triton
                    triton_norm = core.rms_norm

                    def _run_qkv_norm_partial_rope(
                        batch: ExecutionBatch,
                        cache: PagedKVCache,
                        *args: tensorplay.Tensor,
                        _li=layer_idx,
                        _qw=q_width,
                        _kvw=kv_width,
                        _nh=num_heads,
                        _nkv=num_kv_heads,
                        _hd=head_dim,
                        _qnw=q_norm_w,
                        _knw=k_norm_w,
                        _e=eps,
                        _rot=rotary,
                        _rw=rope_write,
                        _off=use_offset,
                        _si=split_inputs,
                        _ut=use_triton_norm,
                        _tn=triton_norm,
                    ) -> tensorplay.Tensor:
                        kv_arena = cache.kv if hasattr(cache, "kv") else cache
                        k_cache, v_cache = kv_arena.layer(_li)
                        if _si:
                            q_raw, kv_raw = args
                            k_raw, v_raw = kv_raw.split((_kvw, _kvw), dim=-1)
                        else:
                            q_raw, k_raw, v_raw = args[0].split(
                                (_qw, _kvw, _kvw), dim=-1
                            )
                        t_len = int(q_raw.shape[0])
                        eff_qw = _qnw + 1.0 if _off else _qnw
                        eff_kw = _knw + 1.0 if _off else _knw
                        if _ut:
                            q_n = _tn(q_raw.reshape(t_len * _nh, _hd), eff_qw, _e).view(
                                t_len, _nh, _hd
                            )
                            k_n = _tn(
                                k_raw.reshape(t_len * _nkv, _hd), eff_kw, _e
                            ).view(t_len, _nkv, _hd)
                        else:
                            q_n = F.rms_norm(
                                q_raw.view(t_len, _nh, _hd), (_hd,), eff_qw, _e
                            )
                            k_n = F.rms_norm(
                                k_raw.view(t_len, _nkv, _hd), (_hd,), eff_kw, _e
                            )
                        perm = _rot.permutation
                        assert perm is not None
                        q_p = q_n.index_select(-1, perm).contiguous()
                        k_p = k_n.index_select(-1, perm).contiguous()
                        v_3d = v_raw.view(t_len, _nkv, _hd).contiguous()
                        return _rw(
                            q_p,
                            k_p,
                            v_3d,
                            batch.positions,
                            batch.slot_mapping,
                            _rot.cos,
                            _rot.sin,
                            k_cache,
                            v_cache,
                            batch.token_active,
                        )

                    fn = _run_qkv_norm_partial_rope
            else:
                def _run_qkv(
                    batch: ExecutionBatch,
                    cache: PagedKVCache,
                    *args: tensorplay.Tensor,
                    _li=layer_idx,
                    _qw=q_width,
                    _kvw=kv_width,
                    _nh=num_heads,
                    _nkv=num_kv_heads,
                    _hd=head_dim,
                    _e=eps,
                    _rot=rotary,
                    _rw=rope_write,
                    _si=split_inputs,
                    _ur=use_rope,
                    _l2=qk_l2_norm,
                    _ts=temp_scale,
                    _tf=temp_floor,
                    _ic=id_cos,
                    _is=id_sin,
                ) -> tensorplay.Tensor:
                    kv_arena = cache.kv if hasattr(cache, "kv") else cache
                    k_cache, v_cache = kv_arena.layer(_li)
                    if _si:
                        q_raw, kv_raw = args
                        k_raw, v_raw = kv_raw.split((_kvw, _kvw), dim=-1)
                    else:
                        q_raw, k_raw, v_raw = args[0].split(
                            (_qw, _kvw, _kvw), dim=-1
                        )
                    q = q_raw.view(-1, _nh, _hd)
                    k = k_raw.view(-1, _nkv, _hd)
                    v = v_raw.view(-1, _nkv, _hd)
                    if _ur and _rot.permutation is not None:
                        q = q.index_select(-1, _rot.permutation).contiguous()
                        k = k.index_select(-1, _rot.permutation).contiguous()
                    if _ur:
                        q = _rw(
                            q,
                            k,
                            v,
                            batch.positions,
                            batch.slot_mapping,
                            _rot.cos,
                            _rot.sin,
                            k_cache,
                            v_cache,
                            batch.token_active,
                        )
                    else:
                        if _ts > 0.0:
                            pos_f = batch.positions.float()
                            scales = (
                                tensorplay.log(
                                    tensorplay.floor((pos_f + 1.0) / _tf) + 1.0
                                )
                                * _ts
                                + 1.0
                            ).to(q.dtype).view(-1, 1, 1)
                            q = q * scales
                        q = _rw(
                            q.contiguous(),
                            k.contiguous(),
                            v.contiguous(),
                            batch.positions * 0,
                            batch.slot_mapping,
                            _ic,
                            _is,
                            k_cache,
                            v_cache,
                            batch.token_active,
                        )
                    if _l2:
                        # Llama-4 QK L2-norm applied after RoPE on RoPE layers.
                        q = (
                            q.float()
                            * tensorplay.rsqrt(
                                q.float().square().mean(dim=-1, keepdim=True) + _e
                            )
                        ).to(q.dtype)
                        # Also normalize written K in cache cleanly for portable/exact L2.
                        k_rot = (
                            k.float()
                            * tensorplay.rsqrt(
                                k.float().square().mean(dim=-1, keepdim=True) + _e
                            )
                        ).to(k.dtype)
                        if _ur:
                            # Re-run rotary on L2-normalized k? Llama-4 normalizes AFTER RoPE!
                            # Compute rotated k, L2-norm it, and write with identity RoPE.
                            half = _hd // 2
                            cos = (
                                _rot.cos.index_select(0, batch.positions.long())
                                .to(k.dtype)
                                .unsqueeze(1)
                            )
                            sin = (
                                _rot.sin.index_select(0, batch.positions.long())
                                .to(k.dtype)
                                .unsqueeze(1)
                            )
                            k1, k2 = k[..., :half], k[..., half:]
                            k_r = tensorplay.cat(
                                (k1 * cos - k2 * sin, k2 * cos + k1 * sin), dim=-1
                            )
                            k_r = (
                                k_r.float()
                                * tensorplay.rsqrt(
                                    k_r.float().square().mean(dim=-1, keepdim=True) + _e
                                )
                            ).to(k.dtype)
                            q = _rw(
                                q.contiguous(),
                                k_r.contiguous(),
                                v.contiguous(),
                                batch.positions * 0,
                                batch.slot_mapping,
                                _ic,
                                _is,
                                k_cache,
                                v_cache,
                                batch.token_active,
                            )
                    return q

                if (
                    self.device.type == "cpu"
                    and use_rope
                    and (not split_inputs)
                    and (not qk_l2_norm)
                    and rotary.permutation is None
                    and hasattr(tensorplay._C, "_cpu_rope_and_cache_write")
                ):
                    _c_rope = tensorplay._C._cpu_rope_and_cache_write
                    _cos_t = rotary.cos
                    _sin_t = rotary.sin

                    def _run_qkv_cpu_fast(
                        batch: ExecutionBatch,
                        cache: PagedKVCache,
                        qkv: tensorplay.Tensor,
                        _li=layer_idx,
                        _qw=q_width,
                        _kvw=kv_width,
                        _nh=num_heads,
                        _nkv=num_kv_heads,
                        _hd=head_dim,
                        _cos=_cos_t,
                        _sin=_sin_t,
                        _cr=_c_rope,
                    ) -> tensorplay.Tensor:
                        kv_arena = cache.kv if hasattr(cache, "kv") else cache
                        k_cache, v_cache = kv_arena.layer(_li)
                        q_raw, k_raw, v_raw = qkv.split((_qw, _kvw, _kvw), dim=-1)
                        return _cr(
                            q_raw.view(-1, _nh, _hd),
                            k_raw.view(-1, _nkv, _hd),
                            v_raw.view(-1, _nkv, _hd),
                            batch.positions,
                            batch.slot_mapping,
                            _cos,
                            _sin,
                            k_cache,
                            v_cache,
                            batch.token_active,
                        )

                    fn = _run_qkv_cpu_fast
                else:
                    fn = _run_qkv
        elif call.op == "mla_rope_kv_write":
            layer_idx = int(attrs["layer_index"])
            num_heads = int(attrs["num_heads"])
            qk_nope = int(attrs["qk_nope_head_dim"])
            qk_rope = int(attrs["qk_rope_head_dim"])
            v_hd = int(attrs["v_head_dim"])
            cache_hd = int(attrs["cache_head_dim"])
            kv_lora_rank = int(attrs["kv_lora_rank"])
            eps = float(attrs.get("eps", self.manifest.metadata.rms_norm_eps))
            kv_norm_w, kv_b_w = bound_weights[0], bound_weights[1]
            q_hd = qk_nope + qk_rope
            rotary = self.rotary
            rope_write = core.rope_cache_write
            linear_fn = core.linear
            use_triton_norm = self.kernel_policy.use_triton
            triton_norm = core.rms_norm
            id_cos = self._identity_cos
            id_sin = self._identity_sin

            def _run_mla(
                batch: ExecutionBatch,
                cache: PagedKVCache,
                q_full: tensorplay.Tensor,
                kv_compressed: tensorplay.Tensor,
                _li=layer_idx,
                _nh=num_heads,
                _qn=qk_nope,
                _qr=qk_rope,
                _vh=v_hd,
                _ch=cache_hd,
                _qh=q_hd,
                _kr=kv_lora_rank,
                _e=eps,
                _knw=kv_norm_w,
                _kbw=kv_b_w,
                _rot=rotary,
                _rw=rope_write,
                _lf=linear_fn,
                _ut=use_triton_norm,
                _tn=triton_norm,
                _ic=id_cos,
                _is=id_sin,
            ) -> tensorplay.Tensor:
                t_len = int(q_full.shape[0])
                c_kv, k_pe = kv_compressed.split((_kr, _qr), dim=-1)
                c_kv_norm = (
                    _tn(c_kv, _knw, _e)
                    if _ut
                    else F.rms_norm(c_kv, (_kr,), _knw, _e)
                )
                kv_up = _lf(c_kv_norm, _kbw).view(t_len, _nh, _qn + _vh)
                k_nope, v = kv_up.split((_qn, _vh), dim=-1)

                q_views = q_full.view(t_len, _nh, _qh)
                q_nope, q_pe = q_views.split((_qn, _qr), dim=-1)

                # Apply RoPE on the qk_rope_head_dim slice.
                pos_idx = batch.positions.long()
                half = _qr // 2
                cos = _rot.cos.index_select(0, pos_idx).to(q_pe.dtype).unsqueeze(1)
                sin = _rot.sin.index_select(0, pos_idx).to(q_pe.dtype).unsqueeze(1)
                q1, q2 = q_pe[..., :half], q_pe[..., half:]
                q_pe_rot = tensorplay.cat(
                    (q1 * cos - q2 * sin, q2 * cos + q1 * sin), dim=-1
                )
                k_pe_3d = k_pe.unsqueeze(1)
                k1, k2 = k_pe_3d[..., :half], k_pe_3d[..., half:]
                k_pe_rot = tensorplay.cat(
                    (k1 * cos - k2 * sin, k2 * cos + k1 * sin), dim=-1
                ).expand(t_len, _nh, _qr)

                q = tensorplay.cat((q_nope, q_pe_rot), dim=-1)
                k = tensorplay.cat((k_nope, k_pe_rot), dim=-1)
                if _ch > _qh:
                    pad_q = tensorplay.zeros(
                        (t_len, _nh, _ch - _qh), dtype=q.dtype, device=q.device
                    )
                    q = tensorplay.cat((q, pad_q), dim=-1)
                    k = tensorplay.cat((k, pad_q), dim=-1)
                if _ch > _vh:
                    pad_v = tensorplay.zeros(
                        (t_len, _nh, _ch - _vh), dtype=v.dtype, device=v.device
                    )
                    v = tensorplay.cat((v, pad_v), dim=-1)

                kv_arena = cache.kv if hasattr(cache, "kv") else cache
                k_cache, v_cache = kv_arena.layer(_li)
                zero_pos = batch.positions * 0
                return _rw(
                    q.contiguous(),
                    k.contiguous(),
                    v.contiguous(),
                    zero_pos,
                    batch.slot_mapping,
                    _ic,
                    _is,
                    k_cache,
                    v_cache,
                    batch.token_active,
                )

            fn = _run_mla
        elif call.op == "split_half":
            interleaved = bool(attrs.get("interleaved", False))
            if interleaved:
                hd = int(attrs["head_dim"])

                def _run_split_half_interleaved(
                    batch: ExecutionBatch,
                    cache: PagedKVCache,
                    x: tensorplay.Tensor,
                    _hd=hd,
                ) -> tuple[tensorplay.Tensor, tensorplay.Tensor]:
                    t_len = int(x.shape[0])
                    v = x.view(t_len, -1, 2, _hd)
                    return (
                        v[:, :, 0, :].reshape(t_len, -1).contiguous(),
                        v[:, :, 1, :].reshape(t_len, -1).contiguous(),
                    )

                fn = _run_split_half_interleaved
            else:
                def _run_split_half(
                    batch: ExecutionBatch,
                    cache: PagedKVCache,
                    x: tensorplay.Tensor,
                ) -> tuple[tensorplay.Tensor, tensorplay.Tensor]:
                    half = int(x.shape[-1]) // 2
                    return x.split((half, half), dim=-1)

                fn = _run_split_half
        elif call.op == "slice_last":
            num_heads = int(attrs["num_heads"])
            head_dim = int(attrs["head_dim"])
            keep_dim = int(attrs["keep_dim"])
            fn = (
                lambda batch, cache, x, _nh=num_heads, _hd=head_dim, _kd=keep_dim: x.view(
                    int(x.shape[0]), _nh, _hd
                )[:, :, :_kd]
                .contiguous()
                .view(int(x.shape[0]), _nh * _kd)
            )
        elif call.op == "activation":
            kind = str(attrs.get("kind", "gelu")).lower()
            if kind in {"gelu_tanh", "gelu_new", "gelu_fast"} or (
                kind.startswith("gelu") and "tanh" in kind
            ):
                fn = lambda batch, cache, x: F.gelu(x, approximate="tanh")
            elif kind == "gelu":
                fn = lambda batch, cache, x: F.gelu(x, approximate="none")
            elif kind == "relu":
                fn = lambda batch, cache, x: F.relu(x)
            elif kind == "tanh":
                fn = lambda batch, cache, x: tensorplay.tanh(x)
            elif kind == "sigmoid":
                fn = lambda batch, cache, x: tensorplay.sigmoid(x)
            else:
                fn = lambda batch, cache, x: F.silu(x)
        elif call.op == "dense_attention":
            num_heads = _tp_div(int(attrs["num_heads"]), self.tp_size, "num_heads")
            num_kv_heads = _tp_div(
                int(attrs["num_kv_heads"]), self.tp_size, "num_kv_heads"
            )
            head_dim = int(attrs["head_dim"])
            q_width = num_heads * head_dim
            kv_width = num_kv_heads * head_dim
            repeats = num_heads // num_kv_heads
            eps = float(attrs.get("eps", self.manifest.metadata.rms_norm_eps))
            use_offset = bool(attrs.get("offset", False))
            use_rope = bool(attrs.get("use_rope", True))
            qk_l2_norm = bool(attrs.get("qk_l2_norm", False))
            temp_scale = float(attrs.get("attn_temp_scale", 0.0))
            temp_floor = float(attrs.get("attn_temp_floor", 8192.0))
            sliding_window = int(attrs.get("sliding_window", 0))
            is_causal = bool(attrs.get("is_causal", self.manifest.metadata.is_causal))
            has_qk_norm = bool(attrs.get("has_qk_norm", False))
            has_sinks = bool(attrs.get("has_sinks", False))
            w_idx = 0
            q_norm_w = bound_weights[w_idx] if has_qk_norm else None
            k_norm_w = bound_weights[w_idx + 1] if has_qk_norm else None
            if has_qk_norm:
                w_idx += 2
            sinks_w = bound_weights[w_idx] if has_sinks else None
            scale = (
                self.manifest.metadata.attention_multiplier
                or (head_dim**-0.5)
            )
            rotary = self.rotary
            split_inputs = len(call.inputs) == 2

            def _run_dense_attn(
                batch: ExecutionBatch,
                cache: Any,
                *args: tensorplay.Tensor,
                _qw=q_width,
                _kvw=kv_width,
                _nh=num_heads,
                _nkv=num_kv_heads,
                _hd=head_dim,
                _rep=repeats,
                _qnw=q_norm_w,
                _knw=k_norm_w,
                _sk=sinks_w,
                _e=eps,
                _off=use_offset,
                _ur=use_rope,
                _l2=qk_l2_norm,
                _ts=temp_scale,
                _tf=temp_floor,
                _sw=sliding_window,
                _ic=is_causal,
                _sc=scale,
                _rot=rotary,
                _si=split_inputs,
            ) -> tensorplay.Tensor:
                del cache
                if _si:
                    q_raw, kv_raw = args
                    k_raw, v_raw = kv_raw.split((_kvw, _kvw), dim=-1)
                else:
                    q_raw, k_raw, v_raw = args[0].split((_qw, _kvw, _kvw), dim=-1)
                t_len = int(q_raw.shape[0])
                q = q_raw.view(t_len, _nh, _hd)
                k = k_raw.view(t_len, _nkv, _hd)
                v = v_raw.view(t_len, _nkv, _hd)
                if _qnw is not None and _knw is not None:
                    eff_qw = _qnw + 1.0 if _off else _qnw
                    eff_kw = _knw + 1.0 if _off else _knw
                    q = F.rms_norm(q, (_hd,), eff_qw, _e)
                    k = F.rms_norm(k, (_hd,), eff_kw, _e)
                elif _l2:
                    q = (
                        q.float()
                        * tensorplay.rsqrt(q.float().square().mean(dim=-1, keepdim=True) + _e)
                    ).to(q.dtype)
                    k = (
                        k.float()
                        * tensorplay.rsqrt(k.float().square().mean(dim=-1, keepdim=True) + _e)
                    ).to(k.dtype)
                if _ur:
                    q = _rot.apply(
                        q.transpose(0, 1).unsqueeze(0), batch.positions.long()
                    ).squeeze(0).transpose(0, 1)
                    k = _rot.apply(
                        k.transpose(0, 1).unsqueeze(0), batch.positions.long()
                    ).squeeze(0).transpose(0, 1)
                if _ts != 0.0:
                    pos_f = batch.positions.float()
                    factor = tensorplay.log(tensorplay.floor(pos_f / _tf) + 1.0) * _ts + 1.0
                    q = (q.float() * factor.view(t_len, 1, 1)).to(q.dtype)

                outputs: list[tensorplay.Tensor] = []
                for idx_seq, query_len in enumerate(batch.query_lengths):
                    start = batch.query_start_loc[idx_seq]
                    end = start + query_len
                    q_seq = q[start:end].transpose(0, 1).unsqueeze(0)
                    k_part = k[start:end]
                    v_part = v[start:end]
                    if _rep > 1:
                        k_part = k_part.repeat_interleave(_rep, dim=1)
                        v_part = v_part.repeat_interleave(_rep, dim=1)
                    k_seq = k_part.transpose(0, 1).unsqueeze(0)
                    v_seq = v_part.transpose(0, 1).unsqueeze(0)
                    mask: tensorplay.Tensor | None = None
                    if _ic:
                        pos_idx = tensorplay.arange(query_len, device=q.device)
                        mask = pos_idx.unsqueeze(0) <= pos_idx.unsqueeze(1)
                        if _sw > 0:
                            mask = mask & (pos_idx.unsqueeze(0) > (pos_idx.unsqueeze(1) - _sw))
                    elif _sw > 0:
                        pos_idx = tensorplay.arange(query_len, device=q.device)
                        mask = (pos_idx.unsqueeze(0) - pos_idx.unsqueeze(1)).abs() < _sw
                    if _sk is not None:
                        scores = (q_seq.float() @ k_seq.float().transpose(-2, -1)) * _sc
                        if mask is not None:
                            scores = tensorplay.where(
                                mask.unsqueeze(0).unsqueeze(0),
                                scores,
                                tensorplay.full_like(scores, -1e9),
                            )
                        sink_col = (
                            _sk.float()
                            .view(1, _nh, 1, 1)
                            .expand(1, _nh, query_len, 1)
                        )
                        probs = tensorplay.softmax(
                            tensorplay.cat((scores, sink_col), dim=-1), dim=-1
                        )[..., :-1]
                        attn = probs.to(v_seq.dtype) @ v_seq
                    elif mask is None:
                        attn = F.scaled_dot_product_attention(
                            q_seq, k_seq, v_seq, is_causal=False, scale=_sc
                        )
                    else:
                        attn = F.scaled_dot_product_attention(
                            q_seq, k_seq, v_seq, attn_mask=mask, scale=_sc
                        )
                    outputs.append(attn.squeeze(0).transpose(0, 1))
                return tensorplay.cat(outputs, dim=0).reshape(t_len, _qw)

            fn = _run_dense_attn
        elif call.op == "paged_attention":
            layer_idx = int(attrs["layer_index"])
            head_dim = int(attrs["head_dim"])
            sliding_window = int(attrs.get("sliding_window", 0))
            is_causal = bool(attrs.get("is_causal", self.manifest.metadata.is_causal))
            has_indexer = bool(attrs.get("has_indexer", False))
            has_sinks = (
                (len(bound_weights) == 4)
                if has_indexer
                else (len(bound_weights) >= 1)
            )
            sinks_w = bound_weights[0] if has_sinks else None
            idx_w_offset = 1 if has_sinks else 0
            idx_qk_w = bound_weights[idx_w_offset] if has_indexer else None
            idx_qn_w = bound_weights[idx_w_offset + 1] if has_indexer else None
            idx_kn_w = bound_weights[idx_w_offset + 2] if has_indexer else None
            idx_n_heads = int(attrs.get("indexer_n_heads", 0))
            idx_kv_heads = int(attrs.get("indexer_kv_heads", 1))
            idx_head_dim = int(attrs.get("indexer_head_dim", 0))
            idx_budget = int(attrs.get("indexer_budget", 0))
            idx_ratio = max(1, int(attrs.get("indexer_compress_ratio", 4)))
            idx_eps = float(attrs.get("eps", self.manifest.metadata.rms_norm_eps))
            idx_offset = bool(attrs.get("offset", False))
            scale = (
                self.manifest.metadata.attention_multiplier
                or (head_dim**-0.5)
            )
            paged_decode = core.paged_decode_attention
            paged_prefill = core.paged_prefill_attention
            rotary = self.rotary
            idx_rot_dim = int(
                round(head_dim * self.manifest.metadata.partial_rotary_factor)
            )
            idx_rot_half = min(idx_head_dim // 2, idx_rot_dim // 2)

            if not has_indexer:
                import inspect as _inspect

                try:
                    _pd_sig = _inspect.signature(paged_decode)
                    _pd_has_host_seq = "seqused_k_host" in _pd_sig.parameters
                except Exception:
                    _pd_has_host_seq = False

                def _run_attn(
                    batch: ExecutionBatch,
                    cache: PagedKVCache,
                    query: tensorplay.Tensor,
                    _li=layer_idx,
                    _sc=scale,
                    _sw=sliding_window,
                    _sk=sinks_w,
                    _ic=is_causal,
                    _pd=paged_decode,
                    _pp=paged_prefill,
                    _phs=_pd_has_host_seq,
                ) -> tensorplay.Tensor:
                    kv_arena = cache.kv if hasattr(cache, "kv") else cache
                    k_cache, v_cache = kv_arena.layer(_li)
                    if (not _ic) or _sw > 0 or _sk is not None:
                        out = _mixed_attention_portable(
                            query,
                            k_cache,
                            v_cache,
                            batch,
                            scale=_sc,
                            sliding_window=_sw,
                            sinks=_sk,
                            is_causal=_ic,
                        )
                    elif batch.all_decode:
                        if _phs:
                            host_seq = tuple(
                                c + q
                                for c, q in zip(
                                    batch.context_lengths, batch.query_lengths
                                )
                            )
                            out = _pd(
                                query,
                                k_cache,
                                v_cache,
                                batch.block_tables,
                                batch.sequence_lengths,
                                batch.page_size,
                                seqused_k_host=host_seq,
                            )
                        else:
                            out = _pd(
                                query,
                                k_cache,
                                v_cache,
                                batch.block_tables,
                                batch.sequence_lengths,
                                batch.page_size,
                            )
                    elif _pp is not None:
                        out = _mixed_attention_triton(
                            query,
                            k_cache,
                            v_cache,
                            batch,
                            paged_decode=_pd,
                            paged_prefill=_pp,
                        )
                    else:
                        out = _mixed_attention_portable(
                            query, k_cache, v_cache, batch, scale=_sc
                        )
                    return out.reshape(query.shape[0], -1)

                if (
                    self.device.type == "cpu"
                    and is_causal
                    and sliding_window == 0
                    and sinks_w is None
                    and hasattr(tensorplay._C, "_cpu_paged_attention")
                ):
                    _c_paged = tensorplay._C._cpu_paged_attention

                    def _run_attn_cpu_fast(
                        batch: ExecutionBatch,
                        cache: PagedKVCache,
                        query: tensorplay.Tensor,
                        _li=layer_idx,
                        _sc=scale,
                        _cp=_c_paged,
                        _pd=paged_decode,
                        _pp=paged_prefill,
                    ) -> tensorplay.Tensor:
                        kv_arena = cache.kv if hasattr(cache, "kv") else cache
                        k_cache, v_cache = kv_arena.layer(_li)
                        if batch.all_decode:
                            out = _cp(
                                query,
                                k_cache,
                                v_cache,
                                batch.block_tables,
                                batch.sequence_lengths,
                                _sc,
                            )
                        elif _pp is not None:
                            out = _mixed_attention_triton(
                                query,
                                k_cache,
                                v_cache,
                                batch,
                                paged_decode=_pd,
                                paged_prefill=_pp,
                            )
                        else:
                            out = _mixed_attention_portable(
                                query, k_cache, v_cache, batch, scale=_sc
                            )
                        return out.reshape(query.shape[0], -1)

                    fn = _run_attn_cpu_fast
                else:
                    fn = _run_attn
            else:
                qsa_cache = self._qsa_k_cache.setdefault(layer_idx, {})
                idx_k_w = idx_qk_w[idx_n_heads * idx_head_dim :]
                use_triton_qsa = self.kernel_policy.use_triton and self.device.type == "cuda"
                qsa_arena_cap = max(4096, idx_budget + idx_ratio + 64)
                if use_triton_qsa and layer_idx not in self._qsa_k_arenas:
                    self._qsa_k_arenas[layer_idx] = tensorplay.zeros(
                        (16, qsa_arena_cap, idx_kv_heads * idx_head_dim),
                        dtype=self.dtype,
                        device=self.device,
                    )
                qsa_arena = self._qsa_k_arenas.get(layer_idx)
                qsa_write_fn = None
                if use_triton_qsa:
                    from megainfer.kernels.hyper_connection import qsa_k_cache_write

                    qsa_write_fn = qsa_k_cache_write

                def _apply_idx_rope(
                    x: tensorplay.Tensor,
                    pos: tensorplay.Tensor,
                    _rot=rotary,
                    _rh=idx_rot_half,
                ) -> tensorplay.Tensor:
                    if _rh <= 0:
                        return x
                    cos = _rot.cos.index_select(0, pos.long())[:, :_rh].to(x.dtype)
                    sin = _rot.sin.index_select(0, pos.long())[:, :_rh].to(x.dtype)
                    if x.ndim == 3:
                        cos = cos.unsqueeze(1)
                        sin = sin.unsqueeze(1)
                    x1 = x[..., :_rh]
                    x2 = x[..., _rh : 2 * _rh]
                    rot_part = tensorplay.cat(
                        (x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1
                    )
                    if 2 * _rh < int(x.shape[-1]):
                        return tensorplay.cat((rot_part, x[..., 2 * _rh :]), dim=-1)
                    return rot_part

                def _run_qsa_attn(
                    batch: ExecutionBatch,
                    cache: PagedKVCache,
                    query: tensorplay.Tensor,
                    normed: tensorplay.Tensor,
                    _self=self,
                    _li=layer_idx,
                    _sc=scale,
                    _pd=paged_decode,
                    _pp=paged_prefill,
                    _iqkw=idx_qk_w,
                    _ikw=idx_k_w,
                    _iqnw=idx_qn_w,
                    _iknw=idx_kn_w,
                    _inh=idx_n_heads,
                    _ikvh=idx_kv_heads,
                    _ihd=idx_head_dim,
                    _ib=idx_budget,
                    _ir=idx_ratio,
                    _ie=idx_eps,
                    _ioff=idx_offset,
                    _qc=qsa_cache,
                    _qa=qsa_arena,
                    _qw=qsa_write_fn,
                ) -> tensorplay.Tensor:
                    assert _iqkw is not None and _iqnw is not None and _iknw is not None
                    kv_arena = cache.kv if hasattr(cache, "kv") else cache
                    k_cache, v_cache = kv_arena.layer(_li)

                    # Fast CUDA-Graph-safe decode path: when total_len <= budget + ratio - 1,
                    # QSA is mathematically identical to dense paged decode; only K-indexer
                    # history (13x smaller GEMM than Q+K) is written into the static GPU arena.
                    if (
                        batch.all_decode
                        and _qa is not None
                        and _qw is not None
                        and (
                            (_self._in_graph_capture and not _self._in_sparse_qsa_capture)
                            or (
                                not _self._in_graph_capture
                                and max(batch.context_lengths) + 1 <= _ib + _ir - 1
                            )
                        )
                    ):
                        k_idx_raw = F.linear(normed, _ikw)
                        slots_t = (
                            batch.gdn_state_indices[:, 0]
                            if batch.gdn_state_indices is not None
                            else batch.block_tables[:, 0]
                        )
                        _qw(k_idx_raw, slots_t, batch.positions, batch.token_active, _qa)
                        out = _pd(
                            query,
                            k_cache,
                            v_cache,
                            batch.block_tables,
                            batch.sequence_lengths,
                            batch.page_size,
                        )
                        return out.reshape(query.shape[0], -1)

                    # CUDA-Graph-safe GPU sparse QSA decode path (zero .item(), zero loops):
                    # handles S > budget + ratio - 1 (e.g. S=2048..4096) inside Unbroken CUDA Graph!
                    page_sz_qsa = int(k_cache.shape[1])
                    cap_len = ((int(batch.block_tables.shape[1]) * page_sz_qsa + _ir - 1) // _ir) * _ir
                    if (
                        batch.all_decode
                        and _qa is not None
                        and _qw is not None
                        and cap_len <= int(_qa.shape[1])
                        and (
                            _self._in_sparse_qsa_capture
                            or max(batch.context_lengths) + 1 > _ib + _ir - 1
                        )
                    ):
                        b_sz = int(query.shape[0])
                        n_blks = cap_len // _ir
                        qk_idx = F.linear(normed, _iqkw)
                        q_idx_raw, k_idx_raw = qk_idx.split(
                            (_inh * _ihd, _ikvh * _ihd), dim=-1
                        )
                        slots_t = (
                            batch.gdn_state_indices[:, 0]
                            if batch.gdn_state_indices is not None
                            else batch.block_tables[:, 0]
                        )
                        _qw(k_idx_raw, slots_t, batch.positions, batch.token_active, _qa)
                        k_all = _qa.index_select(0, slots_t.long())[:, :cap_len, :].float()
                        seq_lens = batch.sequence_lengths.to(tensorplay.int64).unsqueeze(1)
                        pos_grid = tensorplay.arange(cap_len, device=query.device).unsqueeze(0)
                        valid_pos = (pos_grid < seq_lens).unsqueeze(-1).float()
                        k_blk = (k_all * valid_pos).view(b_sz, n_blks, _ir, _ihd).mean(dim=2)
                        eff_ikn = _iknw.float() + 1.0 if _ioff else _iknw.float()
                        eff_iqn = _iqnw.float() + 1.0 if _ioff else _iqnw.float()
                        k_blk = (
                            k_blk
                            * tensorplay.rsqrt(k_blk.square().mean(dim=-1, keepdim=True) + _ie)
                            * eff_ikn
                        )
                        blk_pos = tensorplay.arange(n_blks, device=query.device) * _ir
                        if idx_rot_half > 0:
                            cos_b = rotary.cos.index_select(0, blk_pos.long())[:, :idx_rot_half].unsqueeze(0)
                            sin_b = rotary.sin.index_select(0, blk_pos.long())[:, :idx_rot_half].unsqueeze(0)
                            k1, k2 = k_blk[..., :idx_rot_half], k_blk[..., idx_rot_half : 2 * idx_rot_half]
                            k_rot = tensorplay.cat((k1 * cos_b - k2 * sin_b, k2 * cos_b + k1 * sin_b), dim=-1)
                            if 2 * idx_rot_half < _ihd:
                                k_blk = tensorplay.cat((k_rot, k_blk[..., 2 * idx_rot_half :]), dim=-1)
                            else:
                                k_blk = k_rot
                        q_i = q_idx_raw.view(b_sz, _inh, _ihd).float()
                        q_i = (
                            q_i
                            * tensorplay.rsqrt(q_i.square().mean(dim=-1, keepdim=True) + _ie)
                            * eff_iqn
                        )
                        q_i = _apply_idx_rope(q_i, batch.positions)
                        blk_scores = F.relu(tensorplay.einsum("bhd,bnd->bhn", q_i, k_blk)).sum(dim=1)
                        blk_valid = blk_pos.unsqueeze(0) < seq_lens
                        blk_scores = tensorplay.where(
                            blk_valid, blk_scores, tensorplay.full_like(blk_scores, -1e9)
                        )
                        n_keep_blks = min(n_blks, (_ib + _ir - 1) // _ir)
                        _, top_blks = tensorplay.topk(blk_scores, n_keep_blks, dim=-1)
                        tok_pos = (
                            top_blks.unsqueeze(-1) * _ir
                            + tensorplay.arange(_ir, device=query.device)
                        ).reshape(b_sz, -1)
                        tok_valid = tok_pos < seq_lens
                        safe_pos = tensorplay.where(
                            tok_valid, tok_pos, tensorplay.zeros_like(tok_pos)
                        )
                        log_pages = safe_pos // page_sz_qsa
                        page_offs = safe_pos % page_sz_qsa
                        phys_pages = batch.block_tables.to(tensorplay.int64).gather(1, log_pages)
                        phys_slots = (phys_pages * page_sz_qsa + page_offs).reshape(-1)
                        num_kv_h = int(k_cache.shape[2])
                        hd_kv = int(k_cache.shape[3])
                        num_q_h = int(query.shape[1])
                        k_sel = (
                            k_cache.reshape(-1, num_kv_h, hd_kv)
                            .index_select(0, phys_slots)
                            .view(b_sz, -1, num_kv_h, hd_kv)
                        )
                        v_sel = (
                            v_cache.reshape(-1, num_kv_h, hd_kv)
                            .index_select(0, phys_slots)
                            .view(b_sz, -1, num_kv_h, hd_kv)
                        )
                        reps = num_q_h // num_kv_h
                        if reps > 1:
                            k_sel = k_sel.repeat_interleave(reps, dim=2)
                            v_sel = v_sel.repeat_interleave(reps, dim=2)
                        q_4d = query.unsqueeze(2)
                        attn_s = F.scaled_dot_product_attention(
                            q_4d,
                            k_sel.transpose(1, 2),
                            v_sel.transpose(1, 2),
                            attn_mask=tok_valid.view(b_sz, 1, 1, -1),
                            scale=_sc,
                        )
                        return attn_s.reshape(b_sz, -1)

                    max_total = max(
                        (ctx_l + q_l for q_l, ctx_l in zip(batch.query_lengths, batch.context_lengths)),
                        default=0,
                    )
                    if max_total <= _ib + _ir - 1:
                        k_idx_raw = F.linear(normed, _ikw)
                        q_idx_raw = None
                    else:
                        qk_idx = F.linear(normed, _iqkw)
                        q_idx_raw, k_idx_raw = qk_idx.split(
                            (_inh * _ihd, _ikvh * _ihd), dim=-1
                        )
                    # Maintain per-sequence raw indexer key history (syncing GPU arena if used).
                    slots_list = (
                        batch.gdn_state_indices[:, 0].to(device="cpu").tolist()
                        if batch.gdn_state_indices is not None
                        else batch.block_tables[:, 0].to(device="cpu").tolist()
                    )
                    slots: list[int] = [int(s) for s in slots_list]
                    for seq_i, (q_len, ctx_len) in enumerate(
                        zip(batch.query_lengths, batch.context_lengths)
                    ):
                        s_pos = batch.query_start_loc[seq_i]
                        e_pos = s_pos + q_len
                        slot = slots[seq_i]
                        k_seg = k_idx_raw[s_pos:e_pos]
                        if _qa is not None and slot < int(_qa.shape[0]) and ctx_len + q_len <= int(_qa.shape[1]):
                            _qa[slot, ctx_len : ctx_len + q_len].copy_(k_seg)
                        if ctx_len == 0 or slot not in _qc:
                            _qc[slot] = k_seg.detach()
                        else:
                            prev = _qc[slot]
                            if int(prev.shape[0]) < ctx_len and _qa is not None and slot < int(_qa.shape[0]):
                                prev = _qa[slot, :ctx_len].clone()
                            _qc[slot] = tensorplay.cat((prev[:ctx_len], k_seg.detach()), dim=0)

                    # When every sequence fits inside indexer_budget + ratio - 1,
                    # QSA is mathematically identical to dense causal attention.
                    if max_total <= _ib + _ir - 1:
                        if batch.all_decode:
                            out = _pd(
                                query,
                                k_cache,
                                v_cache,
                                batch.block_tables,
                                batch.sequence_lengths,
                                batch.page_size,
                            )
                        elif _pp is not None:
                            out = _mixed_attention_triton(
                                query,
                                k_cache,
                                v_cache,
                                batch,
                                paged_decode=_pd,
                                paged_prefill=_pp,
                            )
                        else:
                            out = _mixed_attention_portable(
                                query, k_cache, v_cache, batch, scale=_sc
                            )
                        return out.reshape(query.shape[0], -1)
                    assert q_idx_raw is not None

                    # Long-context sparse QSA block-pooled top-k attention.
                    eff_iqn = _iqnw.float() + 1.0 if _ioff else _iqnw.float()
                    eff_ikn = _iknw.float() + 1.0 if _ioff else _iknw.float()
                    num_kv_h = int(k_cache.shape[2])
                    num_q_h = int(query.shape[1])
                    repeats = num_q_h // num_kv_h
                    page_size = int(k_cache.shape[1])
                    outputs: list[tensorplay.Tensor] = []
                    for seq_i, (q_len, ctx_len) in enumerate(
                        zip(batch.query_lengths, batch.context_lengths)
                    ):
                        s_pos = batch.query_start_loc[seq_i]
                        e_pos = s_pos + q_len
                        total_l = ctx_len + q_len
                        num_pages = (total_l + page_size - 1) // page_size
                        page_ids = batch.block_tables[seq_i, :num_pages].to(
                            tensorplay.long
                        )
                        k_pages = k_cache.index_select(0, page_ids).reshape(
                            num_pages * page_size, num_kv_h, -1
                        )[:total_l]
                        v_pages = v_cache.index_select(0, page_ids).reshape(
                            num_pages * page_size, num_kv_h, -1
                        )[:total_l]
                        if repeats > 1:
                            k_pages = k_pages.repeat_interleave(repeats, dim=1)
                            v_pages = v_pages.repeat_interleave(repeats, dim=1)
                        q_seq = query[s_pos:e_pos].transpose(0, 1).unsqueeze(0)
                        k_seq = k_pages.transpose(0, 1).unsqueeze(0)
                        v_seq = v_pages.transpose(0, 1).unsqueeze(0)
                        q_pos = tensorplay.arange(
                            ctx_len, total_l, device=query.device
                        )
                        kv_pos = tensorplay.arange(total_l, device=query.device)
                        causal = kv_pos.unsqueeze(0) <= q_pos.unsqueeze(1)
                        if total_l <= _ib + _ir - 1:
                            attn = F.scaled_dot_product_attention(
                                q_seq, k_seq, v_seq, attn_mask=causal, scale=_sc
                            )
                        else:
                            k_all = _qc[slots[seq_i]][:total_l].float()
                            n_blks = (total_l + _ir - 1) // _ir
                            pad_n = n_blks * _ir - total_l
                            if pad_n > 0:
                                k_pad = tensorplay.cat(
                                    (
                                        k_all,
                                        tensorplay.zeros(
                                            (pad_n, _ihd),
                                            dtype=tensorplay.float32,
                                            device=k_all.device,
                                        ),
                                    ),
                                    dim=0,
                                )
                            else:
                                k_pad = k_all
                            k_blk = k_pad.view(n_blks, _ir, _ihd).mean(dim=1)
                            k_blk = (
                                k_blk
                                * tensorplay.rsqrt(
                                    k_blk.square().mean(dim=-1, keepdim=True) + _ie
                                )
                                * eff_ikn
                            )
                            blk_pos = (
                                tensorplay.arange(n_blks, device=query.device) * _ir
                            )
                            k_blk = _apply_idx_rope(k_blk, blk_pos)

                            q_i = q_idx_raw[s_pos:e_pos].view(q_len, _inh, _ihd).float()
                            q_i = (
                                q_i
                                * tensorplay.rsqrt(
                                    q_i.square().mean(dim=-1, keepdim=True) + _ie
                                )
                                * eff_iqn
                            )
                            q_i = _apply_idx_rope(q_i, q_pos)

                            # [q_len, _inh, n_blks] -> relu -> sum over heads -> [q_len, n_blks]
                            blk_scores = F.relu(
                                tensorplay.einsum("qhd,bd->qhb", q_i, k_blk)
                            ).sum(dim=1)
                            tok_scores = blk_scores.repeat_interleave(_ir, dim=1)[
                                :, :total_l
                            ]
                            tok_scores = tensorplay.where(
                                causal,
                                tok_scores,
                                tensorplay.full_like(tok_scores, -1e9),
                            )
                            width = min(total_l, _ib + _ir - 1)
                            _, top_idx = tensorplay.topk(tok_scores, width, dim=-1)
                            sparse_mask = tensorplay.zeros(
                                (q_len, total_l),
                                dtype=tensorplay.bool,
                                device=query.device,
                            )
                            sparse_mask.scatter_(
                                1,
                                top_idx,
                                tensorplay.ones_like(top_idx, dtype=tensorplay.bool),
                            )
                            sparse_mask = sparse_mask & causal
                            attn = F.scaled_dot_product_attention(
                                q_seq, k_seq, v_seq, attn_mask=sparse_mask, scale=_sc
                            )
                        outputs.append(attn.squeeze(0).transpose(0, 1))
                    return tensorplay.cat(outputs, dim=0).reshape(query.shape[0], -1)

                fn = _run_qsa_attn
        elif call.op == "silu_mul":
            if self.device.type == "cpu" and hasattr(tensorplay._C, "_cpu_swiglu"):
                _c_swiglu = tensorplay._C._cpu_swiglu
                fn = lambda batch, cache, gate_up, _f=_c_swiglu: _f(gate_up)
            else:
                silu_fn = core.silu_and_mul
                fn = lambda batch, cache, gate_up, _f=silu_fn: _f(gate_up)
        elif call.op == "gelu_mul":
            approx = str(attrs.get("approximate", "tanh"))

            def _run_gelu_mul(
                batch: ExecutionBatch,
                cache: PagedKVCache,
                gate_up: tensorplay.Tensor,
                _approx=approx,
            ) -> tensorplay.Tensor:
                half = int(gate_up.shape[-1]) // 2
                gate, up = gate_up.split((half, half), dim=-1)
                return F.gelu(gate, approximate=_approx) * up

            fn = _run_gelu_mul
        elif call.op == "sigmoid_mul":
            fn = lambda batch, cache, g, x: tensorplay.sigmoid(g) * x
        elif call.op == "softcap":
            cap = float(attrs["cap"])
            fn = lambda batch, cache, x, _c=cap: tensorplay.tanh(x / _c) * _c
        elif call.op == "moe_ffn":
            gate_w, gate_up_w, down_w = (
                bound_weights[0],
                bound_weights[1],
                bound_weights[2],
            )
            w_idx = 3
            score_bias = None
            router_bias = None
            gate_up_bias = None
            down_bias = None
            if bool(attrs.get("has_score_bias", False)):
                score_bias = bound_weights[w_idx]
                w_idx += 1
            elif len(bound_weights) == 4 and not bool(attrs.get("has_router_bias", False)):
                score_bias = bound_weights[3]
                w_idx = 4
            if bool(attrs.get("has_router_bias", False)):
                router_bias = bound_weights[w_idx]
                w_idx += 1
            if bool(attrs.get("has_expert_bias", False)):
                gate_up_bias = bound_weights[w_idx]
                down_bias = bound_weights[w_idx + 1]
                w_idx += 2
            top_k = int(attrs["top_k"])
            norm_topk = bool(attrs.get("norm_topk_prob", False))
            num_expert_groups = int(attrs.get("num_expert_groups", 0))
            scoring_func = str(attrs.get("scoring_func", "softmax")).lower()
            route_scale = float(attrs.get("routed_scaling_factor", 1.0))
            swiglu_limit = float(attrs.get("swiglu_limit", 0.0))
            swiglu_alpha = float(attrs.get("swiglu_alpha", 1.702))
            do_tp_reduce = self.tp_size > 1 and not bool(
                attrs.get("defer_tp_reduce", False)
            )
            from tensorplay.ops import mega as _mega_ops

            can_layer0_grouped_moe = (
                not self.kernel_policy.use_triton
                and _mega_ops.has_mega_op("grouped_mm", self.device)
                and router_bias is None
                and gate_up_bias is None
                and down_bias is None
            )
            use_portable_moe = (
                not self.kernel_policy.use_triton
                or router_bias is not None
                or gate_up_bias is not None
                or swiglu_limit > 0.0
                or num_expert_groups > 1
            )
            gu_int4 = self._int4_moe_weights.get(call.weights[1])
            dn_int4 = self._int4_moe_weights.get(call.weights[2])
            gu_fp8 = self._fp8_moe_weights.get(call.weights[1])
            dn_fp8 = self._fp8_moe_weights.get(call.weights[2])
            if gu_fp8 is not None and dn_fp8 is not None:
                moe_kernels = self.kernel_bindings.moe
                linear_fn = core.linear
                supports_triton_fp8 = False
                if (
                    self.kernel_policy.use_triton
                    and self.device.type == "cuda"
                    and router_bias is None
                    and gate_up_bias is None
                    and swiglu_limit == 0.0
                ):
                    dev_idx = (
                        int(self.device.index)
                        if self.device.index is not None and self.device.index >= 0
                        else int(tensorplay.cuda.current_device())
                    )
                    props = tensorplay.cuda.get_device_properties(dev_idx)
                    supports_triton_fp8 = (int(props.major), int(props.minor)) >= (8, 9)
                if supports_triton_fp8:
                    from megainfer.kernels.moe_grouped_fp8 import (
                        routed_moe_grouped_fp8,
                    )

                    def _run_cuda_fp8_moe(
                        batch: ExecutionBatch,
                        cache: PagedKVCache,
                        x: tensorplay.Tensor,
                        _gw=gate_w,
                        _gu=gu_fp8,
                        _dn=dn_fp8,
                        _sb=score_bias,
                        _tk=top_k,
                        _nt=norm_topk,
                        _sf=scoring_func,
                        _rs=route_scale,
                        _mk=moe_kernels,
                        _lf=linear_fn,
                        _fp8_fn=routed_moe_grouped_fp8,
                    ) -> tensorplay.Tensor:
                        router_logits = _lf(x, _gw)
                        if _sf == "sigmoid" or _sb is not None:
                            scores = tensorplay.sigmoid(router_logits.float())
                            choice = (
                                scores + _sb.float() if _sb is not None else scores
                            )
                            _, topk_ids = tensorplay.topk(choice, _tk, dim=-1)
                            topk_weights = scores.gather(-1, topk_ids)
                            if _nt:
                                topk_weights = topk_weights / (
                                    topk_weights.sum(dim=-1, keepdim=True) + 1e-20
                                )
                            topk_ids = topk_ids.to(tensorplay.int32)
                            topk_weights = topk_weights.to(tensorplay.float32)
                        elif _tk == 1:
                            topk_weights, topk_ids = _mk.top1(
                                router_logits, normalize=_nt
                            )
                        else:
                            topk_weights, topk_ids = _mk.topk(
                                router_logits, _tk, normalize=_nt
                            )
                        out = _fp8_fn(
                            x,
                            _gu.weight,
                            _gu.scale_inv,
                            _dn.weight,
                            _dn.scale_inv,
                            topk_ids,
                            topk_weights,
                            expert_offset=_gu.expert_offset,
                        )
                        out = out * _rs if _rs != 1.0 else out
                        if do_tp_reduce:
                            self._all_reduce(out)
                        return out

                    fn = _run_cuda_fp8_moe
                else:
                    def _run_portable_fp8_moe(
                        batch: ExecutionBatch,
                        cache: PagedKVCache,
                        x: tensorplay.Tensor,
                        _gw=gate_w,
                        _gu=gu_fp8,
                        _dn=dn_fp8,
                        _sb=score_bias,
                        _rb=router_bias,
                        _tk=top_k,
                        _nt=norm_topk,
                        _sf=scoring_func,
                        _rs=route_scale,
                    ) -> tensorplay.Tensor:
                        out = _portable_fp8_moe_ffn(
                            x,
                            _gw,
                            _gu,
                            _dn,
                            top_k=_tk,
                            norm_topk_prob=_nt,
                            scoring_func=_sf,
                            score_bias=_sb,
                            router_bias=_rb,
                        )
                        out = out * _rs if _rs != 1.0 else out
                        if do_tp_reduce:
                            self._all_reduce(out)
                        return out

                    fn = _run_portable_fp8_moe
            elif gu_int4 is not None and dn_int4 is not None:
                moe_kernels = self.kernel_bindings.moe
                linear_fn = core.linear
                use_marlin = (
                    gu_int4.marlin_q is not None
                    and dn_int4.marlin_q is not None
                    and router_bias is None
                    and gate_up_bias is None
                    and swiglu_limit == 0.0
                )
                use_grouped_int4 = (
                    not use_marlin
                    and self.kernel_policy.use_triton
                    and gu_int4.scale_zero is not None
                    and dn_int4.scale_zero is not None
                    and router_bias is None
                    and gate_up_bias is None
                    and swiglu_limit == 0.0
                )
                if use_marlin or use_grouped_int4:
                    use_gelu = (
                        self.manifest.metadata.hidden_act
                        in {"gelu", "gelu_tanh", "gelu_new", "gelu_fast"}
                        or (
                            "gelu" in str(attrs.get("act", ""))
                            and "tanh" in str(attrs.get("act", ""))
                        )
                    )

                    def _run_cuda_int4_moe(
                        batch: ExecutionBatch,
                        cache: PagedKVCache,
                        x: tensorplay.Tensor,
                        _gw=gate_w,
                        _gu=gu_int4,
                        _dn=dn_int4,
                        _sb=score_bias,
                        _tk=top_k,
                        _nt=norm_topk,
                        _sf=scoring_func,
                        _rs=route_scale,
                        _mk=moe_kernels,
                        _lf=linear_fn,
                        _um=use_marlin,
                        _ug=use_gelu,
                    ) -> tensorplay.Tensor:
                        router_logits = _lf(x, _gw)
                        if _sf == "sigmoid" or _sb is not None:
                            scores = tensorplay.sigmoid(router_logits.float())
                            choice = scores + _sb.float() if _sb is not None else scores
                            _, topk_ids = tensorplay.topk(choice, _tk, dim=-1)
                            topk_weights = scores.gather(-1, topk_ids)
                            if _nt:
                                topk_weights = topk_weights / (
                                    topk_weights.sum(dim=-1, keepdim=True) + 1e-20
                                )
                            topk_ids = topk_ids.to(tensorplay.int32)
                            topk_weights = topk_weights.to(tensorplay.float32)
                        elif _tk == 1:
                            topk_weights, topk_ids = _mk.top1(
                                router_logits, normalize=_nt
                            )
                        else:
                            topk_weights, topk_ids = _mk.topk(
                                router_logits, _tk, normalize=_nt
                            )
                        if _um:
                            from megainfer.kernels.marlin_moe import grouped_marlin_moe

                            assert _gu.marlin_q is not None and _gu.marlin_s is not None
                            assert _dn.marlin_q is not None and _dn.marlin_s is not None
                            out = grouped_marlin_moe(
                                x,
                                topk_ids,
                                topk_weights,
                                _gu.marlin_q,
                                _gu.marlin_s,
                                _dn.marlin_q,
                                _dn.marlin_s,
                                use_gelu=_ug,
                            )
                        else:
                            from megainfer.kernels.moe_grouped_int4 import (
                                routed_moe_grouped_int4,
                            )

                            assert _gu.packed_u8 is not None and _gu.scale_zero is not None
                            assert _dn.packed_u8 is not None and _dn.scale_zero is not None
                            out = routed_moe_grouped_int4(
                                x,
                                _gu.packed_u8,
                                _gu.scale_zero,
                                _dn.packed_u8,
                                _dn.scale_zero,
                                topk_ids,
                                topk_weights,
                                group_size=_gu.group_size,
                                num_experts=_gu.num_experts,
                                gate_softcap=0.0,
                                up_softcap=0.0,
                                interleaved=False,
                                cap_fn=lambda g, u, _gs, _us: F.silu(g) * u,
                            )
                        out = out * _rs if _rs != 1.0 else out
                        if do_tp_reduce:
                            self._all_reduce(out)
                        return out

                    fn = _run_cuda_int4_moe
                else:
                    def _run_portable_int4_moe(
                        batch: ExecutionBatch,
                        cache: PagedKVCache,
                        x: tensorplay.Tensor,
                        _gw=gate_w,
                        _gu=gu_int4,
                        _dn=dn_int4,
                        _sb=score_bias,
                        _rb=router_bias,
                        _gub=gate_up_bias,
                        _dnb=down_bias,
                        _tk=top_k,
                        _nt=norm_topk,
                        _sf=scoring_func,
                        _rs=route_scale,
                        _lim=swiglu_limit,
                        _alp=swiglu_alpha,
                    ) -> tensorplay.Tensor:
                        out = _portable_int4_moe_ffn(
                            x,
                            _gw,
                            _gu,
                            _dn,
                            top_k=_tk,
                            norm_topk_prob=_nt,
                            scoring_func=_sf,
                            score_bias=_sb,
                            router_bias=_rb,
                            gate_up_bias=_gub,
                            down_bias=_dnb,
                            swiglu_limit=_lim,
                            swiglu_alpha=_alp,
                        )
                        out = out * _rs if _rs != 1.0 else out
                        if do_tp_reduce:
                            self._all_reduce(out)
                        return out

                    fn = _run_portable_int4_moe
            elif not use_portable_moe:
                moe_kernels = self.kernel_bindings.moe
                policy = self.kernel_policy
                linear_fn = core.linear

                def _run_triton_moe(
                    batch: ExecutionBatch,
                    cache: PagedKVCache,
                    x: tensorplay.Tensor,
                    _gw=gate_w,
                    _guw=gate_up_w,
                    _dw=down_w,
                    _sb=score_bias,
                    _tk=top_k,
                    _nt=norm_topk,
                    _sf=scoring_func,
                    _rs=route_scale,
                    _mk=moe_kernels,
                    _pol=policy,
                    _lf=linear_fn,
                ) -> tensorplay.Tensor:
                    ws = self._moe_workspace
                    router_logits = _lf(x, _gw)
                    if _sf == "sigmoid" or _sb is not None:
                        scores = tensorplay.sigmoid(router_logits.float())
                        choice = scores + _sb.float() if _sb is not None else scores
                        _, topk_ids = tensorplay.topk(choice, _tk, dim=-1)
                        topk_weights = scores.gather(-1, topk_ids)
                        if _nt:
                            topk_weights = topk_weights / (
                                topk_weights.sum(dim=-1, keepdim=True) + 1e-20
                            )
                        topk_ids = topk_ids.to(tensorplay.int32)
                        topk_weights = topk_weights.to(tensorplay.float32)
                    elif _tk == 1:
                        route_out = (
                            None
                            if ws is None
                            else (
                                ws.topk_weights[: x.shape[0]],
                                ws.topk_ids[: x.shape[0]],
                            )
                        )
                        topk_weights, topk_ids = _mk.top1(
                            router_logits,
                            normalize=_nt,
                            output=route_out,
                        )
                    else:
                        topk_weights, topk_ids = _mk.topk(
                            router_logits,
                            _tk,
                            normalize=_nt,
                        )
                    if (
                        ws is not None
                        and x.shape[0] >= _pol.grouped_moe_min_tokens
                        and _tk <= ws.max_top_k
                    ):
                        out = _mk.routed_grouped(
                            x,
                            _guw,
                            _dw,
                            topk_ids,
                            topk_weights,
                            workspace=ws,
                        )
                    else:
                        routed_impl = (
                            _mk.routed_small
                            if (batch.all_decode or x.shape[0] <= _pol.moe_max_tokens)
                            else _mk.routed_fallback
                        )
                        out = routed_impl(x, _guw, _dw, topk_ids, topk_weights)
                    out = out * _rs if _rs != 1.0 else out
                    if do_tp_reduce:
                        self._all_reduce(out)
                    return out

                fn = _run_triton_moe
            elif can_layer0_grouped_moe:
                from megainfer.kernels.ops import routed_moe_grouped_mega

                linear_fn = core.linear
                num_experts = int(gate_up_w.shape[0])
                use_moge = (
                    num_expert_groups > 1
                    and num_experts % num_expert_groups == 0
                    and top_k % num_expert_groups == 0
                )
                use_fused_gating = (
                    scoring_func != "sigmoid"
                    and score_bias is None
                    and not use_moge
                    and _mega_ops.has_mega_op("moe_gating_topk_softmax", self.device)
                )
                group_offsets = (
                    (
                        tensorplay.arange(
                            num_expert_groups, device=self.device, dtype=tensorplay.int64
                        )
                        * (num_experts // num_expert_groups)
                    ).reshape(1, num_expert_groups, 1)
                    if use_moge
                    else None
                )
                moe_pack_box: list[Any] = [None]
                if not hasattr(self, "_packed_moe_boxes"):
                    self._packed_moe_boxes: dict[
                        tuple[str, str], list[tuple[tensorplay.Tensor, tensorplay.Tensor, list[Any]]]
                    ] = {}
                self._packed_moe_boxes.setdefault(
                    (call.weights[1], call.weights[2]), []
                ).append((gate_up_w, down_w, moe_pack_box))

                def _run_layer0_grouped_moe(
                    batch: ExecutionBatch,
                    cache: PagedKVCache,
                    x: tensorplay.Tensor,
                    _gw=gate_w,
                    _guw=gate_up_w,
                    _dw=down_w,
                    _sb=score_bias,
                    _tk=top_k,
                    _nt=norm_topk,
                    _sf=scoring_func,
                    _rs=route_scale,
                    _lim=swiglu_limit,
                    _alp=swiglu_alpha,
                    _neg=num_expert_groups,
                    _moge=use_moge,
                    _goff=group_offsets,
                    _fg=use_fused_gating,
                    _ne=num_experts,
                    _lf=linear_fn,
                    _box=moe_pack_box,
                    _rmg=routed_moe_grouped_mega,
                    _mops=_mega_ops,
                ) -> tensorplay.Tensor:
                    router_logits = _lf(x, _gw)
                    if _fg:
                        topk_weights, topk_ids = _mops.moe_gating_topk_softmax(
                            router_logits, _tk, renorm=_nt
                        )
                    else:
                        if _sf == "sigmoid":
                            scores = tensorplay.sigmoid(router_logits.float())
                            choice = scores + _sb.float() if _sb is not None else scores
                        else:
                            scores = tensorplay.softmax(router_logits.float(), dim=-1)
                            choice = scores
                        if _moge and _goff is not None:
                            epg = _ne // _neg
                            kpg = _tk // _neg
                            _, local_ids = tensorplay.topk(
                                choice.reshape(-1, _neg, epg), kpg, dim=-1
                            )
                            topk_ids = (local_ids + _goff).reshape(-1, _tk)
                            topk_weights = scores.gather(-1, topk_ids)
                        else:
                            _, topk_ids = tensorplay.topk(choice, _tk, dim=-1)
                            topk_weights = scores.gather(-1, topk_ids)
                        if _nt:
                            topk_weights = topk_weights / (
                                topk_weights.sum(dim=-1, keepdim=True) + 1e-20
                            )
                        topk_ids = topk_ids.to(tensorplay.int32)
                    packed = _box[0]
                    if packed is not None:
                        gu_eff, dn_eff = packed
                        out = _rmg(
                            x,
                            gu_eff,
                            dn_eff,
                            topk_ids,
                            topk_weights,
                            pretransposed_weights=True,
                            swiglu_limit=_lim,
                            swiglu_alpha=_alp,
                        )
                    else:
                        out = _rmg(
                            x,
                            _guw,
                            _dw,
                            topk_ids,
                            topk_weights,
                            pretransposed_weights=False,
                            swiglu_limit=_lim,
                            swiglu_alpha=_alp,
                        )
                    out = out * _rs if _rs != 1.0 else out
                    if do_tp_reduce:
                        self._all_reduce(out)
                    return out

                fn = _run_layer0_grouped_moe
            else:
                def _run_portable_moe(
                    batch: ExecutionBatch,
                    cache: PagedKVCache,
                    x: tensorplay.Tensor,
                    _gw=gate_w,
                    _guw=gate_up_w,
                    _dw=down_w,
                    _sb=score_bias,
                    _rb=router_bias,
                    _gub=gate_up_bias,
                    _dnb=down_bias,
                    _tk=top_k,
                    _nt=norm_topk,
                    _sf=scoring_func,
                    _rs=route_scale,
                    _lim=swiglu_limit,
                    _alp=swiglu_alpha,
                    _neg=num_expert_groups,
                ) -> tensorplay.Tensor:
                    out = _portable_moe_ffn(
                        x,
                        _gw,
                        _guw,
                        _dw,
                        top_k=_tk,
                        norm_topk_prob=_nt,
                        scoring_func=_sf,
                        score_bias=_sb,
                        router_bias=_rb,
                        gate_up_bias=_gub,
                        down_bias=_dnb,
                        swiglu_limit=_lim,
                        swiglu_alpha=_alp,
                        num_expert_groups=_neg,
                    )
                    out = out * _rs if _rs != 1.0 else out
                    if do_tp_reduce:
                        self._all_reduce(out)
                    return out

                fn = _run_portable_moe
        elif call.op == "short_conv1d":
            conv_w = bound_weights[0]
            conv_b = bound_weights[1] if len(bound_weights) > 1 else None
            act = str(attrs.get("activation", "silu"))
            fn = (
                lambda batch, cache, x, _w=conv_w, _b=conv_b, _a=act: _portable_short_conv1d(
                    x, _w, _b, activation=_a
                )
            )
        elif call.op == "gated_delta_net":
            if len(bound_weights) == 7:
                qkvz_w, ba_w, conv_w, a_log, dt_bias, gdn_norm_w, out_w = bound_weights
                qkvz_int4 = self._int4_linear_for(call.weights[0])
                out_int4 = self._int4_linear_for(call.weights[6])
                gdn_li = int(attrs.get("layer_index", 0))
                n_kh = _tp_div(int(attrs["num_key_heads"]), self.tp_size, "num_key_heads")
                n_vh = _tp_div(
                    int(attrs["num_value_heads"]), self.tp_size, "num_value_heads"
                )
                k_hd = int(attrs["key_head_dim"])
                v_hd = int(attrs["value_head_dim"])
                conv_k = int(attrs.get("conv_kernel_dim", 4))
                gdn_eps = float(attrs.get("eps", self.manifest.metadata.rms_norm_eps))
                out_gate_type = str(attrs.get("output_gate_type", "silu")).lower()
                k_width = n_kh * k_hd
                v_width = n_vh * v_hd
                conv_width = 2 * k_width + v_width
                key_repeat = n_vh // n_kh
                gdn_scale = k_hd**-0.5
                use_triton_gdn = self.kernel_policy.use_triton
                needs_tp_reduce = self.tp_size > 1
                reduce_fn = self._all_reduce
                gdn_pack_key = f"{call.weights[0]}|{call.weights[1]}"
                qkvz_rows = (
                    qkvz_int4.out_features
                    if qkvz_int4 is not None
                    else (int(qkvz_w.shape[0]) if qkvz_w.dim() >= 1 else 0)
                )
                w_qkvz_ba = None
                if (
                    qkvz_int4 is None
                    and qkvz_w.dim() == 2
                    and ba_w.dim() == 2
                    and qkvz_w.numel() > 0
                    and ba_w.numel() > 0
                    and qkvz_w.dtype == ba_w.dtype
                ):
                    w_qkvz_ba = self._gdn_packed_weights.get(gdn_pack_key)
                    if w_qkvz_ba is None:
                        w_qkvz_ba = tensorplay.cat((qkvz_w, ba_w), dim=0).contiguous()
                        self._gdn_packed_weights[gdn_pack_key] = w_qkvz_ba

                def _delta_step_portable(
                    q: tensorplay.Tensor,
                    k: tensorplay.Tensor,
                    v: tensorplay.Tensor,
                    a: tensorplay.Tensor,
                    b: tensorplay.Tensor,
                    state: tensorplay.Tensor,
                    _al=a_log,
                    _db=dt_bias,
                    _sc=gdn_scale,
                ) -> tuple[tensorplay.Tensor, tensorplay.Tensor]:
                    qf = q.float()
                    qf = qf * tensorplay.rsqrt(qf.square().sum(dim=-1, keepdim=True) + 1e-6)
                    kf = k.float()
                    kf = kf * tensorplay.rsqrt(kf.square().sum(dim=-1, keepdim=True) + 1e-6)
                    vf = v.float()
                    decay = tensorplay.exp(
                        -tensorplay.exp(_al) * F.softplus(a.float() + _db)
                    )
                    beta = tensorplay.sigmoid(b.float())
                    st = state.float() * decay[:, :, None, None]
                    mem = tensorplay.einsum("bhkv,bhk->bhv", st, kf)
                    delta = (vf - mem) * beta[:, :, None]
                    st = st + kf.unsqueeze(-1) * delta.unsqueeze(-2)
                    out = tensorplay.einsum("bhkv,bhk->bhv", st, qf * _sc)
                    return out.to(v.dtype), st

                def _split_gdn_qkv(
                    mixed: tensorplay.Tensor,
                    _kw=k_width,
                    _vw=v_width,
                    _nkh=n_kh,
                    _nvh=n_vh,
                    _khd=k_hd,
                    _vhd=v_hd,
                    _rep=key_repeat,
                ) -> tuple[tensorplay.Tensor, tensorplay.Tensor, tensorplay.Tensor]:
                    q, k, v = mixed.split((_kw, _kw, _vw), dim=-1)
                    q = q.view(-1, _nkh, _khd)
                    k = k.view(-1, _nkh, _khd)
                    v = v.view(-1, _nvh, _vhd)
                    if _rep > 1:
                        q = q.repeat_interleave(_rep, dim=1)
                        k = k.repeat_interleave(_rep, dim=1)
                    return q, k, v

                gdn_lora = self._lora

                def _run_gdn(
                    batch: ExecutionBatch,
                    cache: Any,
                    x: tensorplay.Tensor,
                    _li=gdn_li,
                    _qkvz=qkvz_w,
                    _qkvz_i4=qkvz_int4,
                    _ba=ba_w,
                    _qkvz_ba=w_qkvz_ba,
                    _qr=qkvz_rows,
                    _cw=conv_w,
                    _al=a_log,
                    _db=dt_bias,
                    _nw=gdn_norm_w,
                    _ow=out_w,
                    _out_i4=out_int4,
                    _cwid=conv_width,
                    _vwid=v_width,
                    _nkh=n_kh,
                    _nvh=n_vh,
                    _vhd=v_hd,
                    _ck=conv_k,
                    _eps=gdn_eps,
                    _sc=gdn_scale,
                    _core=core,
                    _ut=use_triton_gdn,
                    _lora=gdn_lora,
                ) -> tensorplay.Tensor:
                    state_indices = batch.gdn_state_indices
                    if state_indices is None or not hasattr(cache, "gdn"):
                        raise ManifestError("GDN layer requires HybridCache with gdn_state_indices")
                    if _qkvz_i4 is not None:
                        qkvz = _qkvz_i4(x)
                        ba = F.linear(x, _ba)
                    elif _qkvz_ba is not None:
                        qkvz_ba = F.linear(x, _qkvz_ba)
                        qkvz, ba = qkvz_ba.split((_qr, int(_qkvz_ba.shape[0]) - _qr), dim=-1)
                    else:
                        qkvz = F.linear(x, _qkvz)
                        ba = F.linear(x, _ba)
                    mixed_qkv, z = qkvz.split((_cwid, _vwid), dim=-1)
                    b, a = ba.chunk(2, dim=-1)
                    if _lora is not None and batch.lora_slots is not None:
                        _lora.apply("in_proj_qkv", x, mixed_qkv, batch.lora_slots, layer_index=_li)
                        _lora.apply("in_proj_z", x, z, batch.lora_slots, layer_index=_li)
                        _lora.apply("in_proj_b", x, b, batch.lora_slots, layer_index=_li)
                        _lora.apply("in_proj_a", x, a, batch.lora_slots, layer_index=_li)
                    conv_cache, rec_cache = cache.gdn.layer(_li)

                    triton_dec = (
                        _ut
                        and batch.all_decode
                        and _core.gdn_causal_conv_update is not None
                        and _core.gdn_packed_recurrent_decode is not None
                    )
                    triton_pre = (
                        _ut
                        and not batch.all_decode
                        and _core.gdn_causal_conv_prefill is not None
                        and _core.gdn_packed_recurrent_prefill is not None
                        and batch.query_start_loc_device is not None
                    )
                    if triton_dec:
                        conv_out = _core.gdn_causal_conv_update(
                            mixed_qkv, conv_cache, _cw, state_indices[:, 0], batch.token_active
                        )
                        gdn_core = _core.gdn_packed_recurrent_decode(
                            conv_out,
                            a,
                            b,
                            _al,
                            _db,
                            rec_cache,
                            state_indices[:, 1],
                            batch.token_active,
                            num_key_heads=_nkh,
                            scale=_sc,
                        )
                    elif triton_pre:
                        max_q = max(batch.query_lengths)
                        conv_out = _core.gdn_causal_conv_prefill(
                            mixed_qkv,
                            conv_cache,
                            _cw,
                            batch.query_start_loc_device,
                            batch.positions,
                            state_indices,
                            max_query_tokens=max_q,
                        )
                        gdn_core = _core.gdn_packed_recurrent_prefill(
                            conv_out,
                            a,
                            b,
                            _al,
                            _db,
                            rec_cache,
                            batch.query_start_loc_device,
                            batch.positions,
                            state_indices,
                            num_key_heads=_nkh,
                            scale=_sc,
                            max_query_tokens=max_q,
                        )
                    elif batch.all_decode:
                        c_idx = state_indices[:, 0].long()
                        r_idx = state_indices[:, 1].long()
                        prior = conv_cache.index_select(0, c_idx)
                        combined = tensorplay.cat((prior, mixed_qkv.unsqueeze(-1)), dim=-1)
                        conv_out = F.silu((combined * _cw[:, 0, :].unsqueeze(0)).sum(dim=-1))
                        conv_cache.index_copy_(0, c_idx, combined[:, :, 1:])
                        q, k, v = _split_gdn_qkv(conv_out)
                        st = rec_cache.index_select(0, r_idx)
                        gdn_core, st = _delta_step_portable(q, k, v, a, b, st)
                        rec_cache.index_copy_(0, r_idx, st)
                    else:
                        gdn_core = tensorplay.empty(
                            (int(x.shape[0]), _nvh, _vhd), dtype=x.dtype, device=x.device
                        )
                        for seq_i, (s_pos, e_pos, ctx_l) in enumerate(
                            zip(
                                batch.query_start_loc[:-1],
                                batch.query_start_loc[1:],
                                batch.context_lengths,
                            )
                        ):
                            ci = int(state_indices[seq_i, 0].item())
                            ri = int(state_indices[seq_i, 1].item())
                            prior_c = conv_cache[ci]
                            st = rec_cache[ri]
                            if ctx_l == 0:
                                prior_c.zero_()
                                st.zero_()
                            raw = mixed_qkv[s_pos:e_pos].transpose(0, 1)
                            combined = tensorplay.cat((prior_c, raw), dim=-1)
                            conv_s = F.conv1d(
                                combined.unsqueeze(0), _cw, groups=_cwid
                            ).squeeze(0).transpose(0, 1)
                            conv_s = F.silu(conv_s)
                            prior_c.copy_(combined[:, -(_ck - 1) :])
                            q, k, v = _split_gdn_qkv(conv_s)
                            for t_i in range(e_pos - s_pos):
                                tok_out, st_b = _delta_step_portable(
                                    q[t_i : t_i + 1],
                                    k[t_i : t_i + 1],
                                    v[t_i : t_i + 1],
                                    a[s_pos + t_i : s_pos + t_i + 1],
                                    b[s_pos + t_i : s_pos + t_i + 1],
                                    st.unsqueeze(0),
                                )
                                gdn_core[s_pos + t_i] = tok_out[0]
                                st = st_b[0]
                            rec_cache[ri].copy_(st)

                    if (triton_dec or triton_pre) and _core.gdn_gated_rms_norm is not None:
                        gated = _core.gdn_gated_rms_norm(
                            gdn_core,
                            z.view(int(x.shape[0]), _nvh, _vhd),
                            _nw,
                            _eps,
                            gate_mode=out_gate_type,
                        ).reshape(int(x.shape[0]), _vwid)
                    else:
                        nf = gdn_core.reshape(-1, _vhd).float()
                        nf = nf * tensorplay.rsqrt(nf.square().mean(dim=-1, keepdim=True) + _eps)
                        nf = nf * _nw.float()
                        zf = z.reshape(-1, _vhd).float()
                        z_act = (
                            tensorplay.sigmoid(zf)
                            if out_gate_type == "sigmoid"
                            else F.silu(zf)
                        )
                        gated = (nf * z_act).to(x.dtype).reshape(
                            int(x.shape[0]), _vwid
                        )
                    out = _out_i4(gated) if _out_i4 is not None else F.linear(gated, _ow)
                    if _lora is not None and batch.lora_slots is not None:
                        _lora.apply("out_proj", gated, out, batch.lora_slots, layer_index=_li)
                    if needs_tp_reduce:
                        reduce_fn(out)
                    return out

                fn = _run_gdn
            else:
                fn = lambda batch, cache, q, k, v, g, b: _portable_gated_delta_net(
                    q, k, v, g, b
                )
        elif call.op == "hc_init":
            hc_c = int(attrs["hc_count"])

            def _run_hc_init(
                batch: ExecutionBatch,
                cache: PagedKVCache,
                x: tensorplay.Tensor,
                _hc=hc_c,
            ) -> tensorplay.Tensor:
                return x.unsqueeze(1).expand(int(x.shape[0]), _hc, int(x.shape[-1])).contiguous()

            fn = _run_hc_init
        elif call.op == "hc_mix":
            hc_c = int(attrs["hc_count"])
            hc_eps = float(attrs.get("eps", self.manifest.metadata.rms_norm_eps))
            hc_off = bool(attrs.get("offset", True))
            w_norm, w_down, w_up = bound_weights[0], bound_weights[1], bound_weights[2]
            w_inject = bound_weights[3] if len(bound_weights) > 3 else None
            inv_hc = 1.0 / float(hc_c)
            linear_fn = core.linear
            if self.kernel_policy.use_triton and self.device.type == "cuda":
                from megainfer.kernels.hyper_connection import (
                    hc_gated_stream_mean,
                    hc_grouped_rms_norm,
                    hc_silu_up_gated_mean_fused,
                )

                if w_inject is not None:
                    pack_key = f"{call.weights[1]}|{call.weights[3]}"
                    lowrank_dim = int(w_down.shape[0])
                    can_fuse_up = (
                        lowrank_dim > 0
                        and (lowrank_dim & (lowrank_dim - 1)) == 0
                        and lowrank_dim <= 512
                    )
                    w_di = self._hc_packed_weights.get(pack_key)
                    if w_di is None:
                        w_di = tensorplay.cat((w_down, w_inject), dim=0).contiguous()
                        self._hc_packed_weights[pack_key] = w_di

                    def _run_hc_mix_triton_packed(
                        batch: ExecutionBatch,
                        cache: PagedKVCache,
                        streams: tensorplay.Tensor,
                        _hc=hc_c,
                        _eps=hc_eps,
                        _off=hc_off,
                        _wn=w_norm,
                        _wdi=w_di,
                        _lr=lowrank_dim,
                        _wu=w_up,
                        _ihc=inv_hc,
                        _lf=linear_fn,
                        _gn=hc_grouped_rms_norm,
                        _gm=hc_gated_stream_mean,
                        _fu=hc_silu_up_gated_mean_fused,
                        _cfu=can_fuse_up,
                    ) -> Any:
                        xn = _gn(streams, _wn, _eps, offset=_off)
                        di = _lf(xn, _wdi)
                        if _cfu and batch.all_decode:
                            mixed = _fu(xn, di, _wu, hc=_hc, lowrank=_lr)
                        else:
                            lo = F.silu(di[:, :_lr] * _ihc)
                            gate = _lf(lo, _wu)
                            mixed = _gm(xn, gate, _hc)
                        return mixed, di[:, _lr:]

                    fn = _run_hc_mix_triton_packed
                else:
                    lowrank_dim = int(w_down.shape[0])
                    can_fuse_up = (
                        lowrank_dim > 0
                        and (lowrank_dim & (lowrank_dim - 1)) == 0
                        and lowrank_dim <= 512
                    )

                    def _run_hc_mix_triton(
                        batch: ExecutionBatch,
                        cache: PagedKVCache,
                        streams: tensorplay.Tensor,
                        _hc=hc_c,
                        _eps=hc_eps,
                        _off=hc_off,
                        _wn=w_norm,
                        _wd=w_down,
                        _lr=lowrank_dim,
                        _wu=w_up,
                        _ihc=inv_hc,
                        _lf=linear_fn,
                        _gn=hc_grouped_rms_norm,
                        _gm=hc_gated_stream_mean,
                        _fu=hc_silu_up_gated_mean_fused,
                        _cfu=can_fuse_up,
                    ) -> Any:
                        xn = _gn(streams, _wn, _eps, offset=_off)
                        d_out = _lf(xn, _wd)
                        if _cfu and batch.all_decode:
                            return _fu(xn, d_out, _wu, hc=_hc, lowrank=_lr)
                        lo = F.silu(d_out * _ihc)
                        gate = _lf(lo, _wu)
                        return _gm(xn, gate, _hc)

                    fn = _run_hc_mix_triton
            else:
                def _run_hc_mix(
                    batch: ExecutionBatch,
                    cache: PagedKVCache,
                    streams: tensorplay.Tensor,
                    _hc=hc_c,
                    _eps=hc_eps,
                    _off=hc_off,
                    _wn=w_norm,
                    _wd=w_down,
                    _wu=w_up,
                    _wi=w_inject,
                    _ihc=inv_hc,
                    _lf=linear_fn,
                ) -> Any:
                    t_len, _, h_dim = (
                        int(streams.shape[0]),
                        int(streams.shape[1]),
                        int(streams.shape[2]),
                    )
                    xf = streams.float()
                    inv_rms = tensorplay.rsqrt(
                        xf.square().mean(dim=-1, keepdim=True) + _eps
                    )
                    wn_f = (_wn.float() + 1.0 if _off else _wn.float()).reshape(
                        1, _hc, h_dim
                    )
                    xn_f = xf * inv_rms * wn_f
                    xn = xn_f.to(streams.dtype).reshape(t_len, _hc * h_dim)
                    lo = F.silu(_lf(xn, _wd) * _ihc)
                    gate = _lf(lo, _wu)
                    mixed = (
                        (
                            xn_f.reshape(t_len, _hc * h_dim)
                            * tensorplay.sigmoid(gate.float())
                        )
                        .reshape(t_len, _hc, h_dim)
                        .mean(dim=1)
                        .to(streams.dtype)
                    )
                    if _wi is not None:
                        inject = _lf(xn, _wi)
                        return mixed, inject
                    return mixed

                fn = _run_hc_mix
        elif call.op == "hc_combine":
            hc_c = int(attrs["hc_count"])
            inv_hc = 1.0 / float(hc_c)
            if self.kernel_policy.use_triton and self.device.type == "cuda":
                from megainfer.kernels.hyper_connection import hc_combine_fused

                fn = (
                    lambda batch, cache, streams, block_out, inject, _cf=hc_combine_fused: _cf(
                        streams, block_out, inject
                    )
                )
            else:
                def _run_hc_combine(
                    batch: ExecutionBatch,
                    cache: PagedKVCache,
                    streams: tensorplay.Tensor,
                    block_out: tensorplay.Tensor,
                    inject: tensorplay.Tensor,
                    _ihc=inv_hc,
                ) -> tensorplay.Tensor:
                    w = (
                        (2.0 * tensorplay.sigmoid(inject.float() * _ihc))
                        .to(streams.dtype)
                        .unsqueeze(-1)
                    )
                    return streams + block_out.unsqueeze(1) * w

                fn = _run_hc_combine
        elif call.op == "ple_ngram":
            ple_li = int(attrs["layer_index"])
            hc_c = int(attrs.get("hc_count", 1))
            n_gram = int(attrs["ngram_size"])
            per_gram = int(attrs["heads_per_ngram"])
            conv_k = int(attrs["conv_kernel_size"])
            eos_id = int(attrs.get("eos_token_id", 0))
            ple_eps = float(attrs.get("eps", self.manifest.metadata.rms_norm_eps))
            ple_off = bool(attrs.get("offset", True))
            (
                ple_key_w,
                ple_val_w,
                ple_nk_w,
                ple_nq_w,
                ple_nc_w,
                ple_conv_w,
            ) = bound_weights
            n_heads = (n_gram - 1) * per_gram
            n_prev = n_gram - 1
            dil = n_gram
            hist_len = (conv_k - 1) * dil
            ple_table = self._ple_tables.setdefault(ple_li, _CPUPLEShardedTable())
            ple_states = self._ple_runtime_state.setdefault(ple_li, {})
            ple_prev = self._ple_prev_tokens.setdefault(ple_li, {})
            linear_fn = core.linear

            if self.kernel_policy.use_triton and self.device.type == "cuda":
                from megainfer.kernels.hyper_connection import (
                    hc_grouped_rms_norm,
                    ple_dilated_conv_decode,
                )

                h_dim_meta = int(self.manifest.metadata.hidden_size)
                hc_dim_meta = hc_c * h_dim_meta
                if ple_li not in self._ple_conv_arenas:
                    self._ple_conv_arenas[ple_li] = tensorplay.zeros(
                        (64, hist_len, hc_dim_meta),
                        dtype=tensorplay.float32,
                        device=self.device,
                    )
                conv_arena = self._ple_conv_arenas[ple_li]
                default_slots = tensorplay.arange(
                    64, dtype=tensorplay.int32, device=self.device
                )
                ple_emb_slot = slot_index.setdefault(
                    f"__ple_emb_{ple_li}", len(slot_index)
                )
                ple_hash_cache: dict[str, Any] = {}

                def _ple_cpu_lookup(
                    batch: ExecutionBatch,
                    cache: PagedKVCache,
                    input_ids: tensorplay.Tensor,
                    _self=self,
                    _ng=n_gram,
                    _pg=per_gram,
                    _nh=n_heads,
                    _np=n_prev,
                    _eos=eos_id,
                    _tbl=ple_table,
                    _prev=ple_prev,
                    _hc_meta=ple_hash_cache,
                    _dev=self.device,
                    _dt=self.dtype,
                    _in_w=int(ple_key_w.shape[1]),
                ) -> tensorplay.Tensor:
                    t_len = int(input_ids.shape[0])
                    if _self._in_graph_capture:
                        return tensorplay.zeros((t_len, _in_w), dtype=_dt, device=_dev)
                    toks_cpu = (
                        input_ids.to(device="cpu").numpy().astype(np.int64, copy=False)
                    )
                    if "mult" not in _hc_meta:
                        assert _tbl.layer_multipliers is not None
                        assert _tbl.ngram_heads_offsets is not None
                        assert _tbl.ngram_heads_vocab_sizes is not None
                        _hc_meta["mult"] = [int(v) for v in _tbl.layer_multipliers.tolist()]
                        _hc_meta["h_off"] = [int(v) for v in _tbl.ngram_heads_offsets.tolist()]
                        _hc_meta["h_voc"] = [int(v) for v in _tbl.ngram_heads_vocab_sizes.tolist()]
                    mult = _hc_meta["mult"]
                    h_off = _hc_meta["h_off"]
                    h_voc = _hc_meta["h_voc"]
                    mask64 = 0xFFFFFFFFFFFFFFFF

                    if batch.host_state_slots is not None:
                        seq_slots = [int(s) for s in batch.host_state_slots]
                    elif batch.gdn_state_indices is not None:
                        seq_slots = [
                            int(s)
                            for s in batch.gdn_state_indices[:, 0]
                            .to(device="cpu")
                            .tolist()
                        ]
                    else:
                        seq_slots = list(range(len(batch.query_lengths)))

                    rows = np.empty(t_len * _nh, dtype=np.int64)
                    for seq_i, (q_len, ctx_len) in enumerate(
                        zip(batch.query_lengths, batch.context_lengths)
                    ):
                        s_pos = batch.query_start_loc[seq_i]
                        slot = seq_slots[seq_i]
                        if ctx_len == 0 or slot not in _prev:
                            prev_buf: list[int] = []
                            _prev[slot] = prev_buf
                        else:
                            prev_buf = _prev[slot]

                        for loc_t in range(q_len):
                            tok_idx = s_pos + loc_t
                            cur_tok = int(toks_cpu[tok_idx])
                            ctx = [cur_tok]
                            cut = False
                            for s in range(1, _ng):
                                if cut or s > len(prev_buf):
                                    cut = True
                                    ctx.append(_eos)
                                else:
                                    pt = prev_buf[-s]
                                    if pt < 0 or pt == _eos:
                                        cut = True
                                        ctx.append(_eos)
                                    else:
                                        ctx.append(pt)
                            row_base = tok_idx * _nh
                            for n in range(2, _ng + 1):
                                mixed = (ctx[0] * mult[0]) & mask64
                                for j in range(1, n):
                                    mixed ^= (ctx[j] * mult[j]) & mask64
                                base = (n - 2) * _pg
                                for g in range(_pg):
                                    hi = base + g
                                    rows[row_base + hi] = (
                                        (mixed % h_voc[hi]) + h_off[hi]
                                    )
                            prev_buf.append(cur_tok)
                            if len(prev_buf) > _np:
                                del prev_buf[:-_np]

                    emb_np = _tbl.lookup(rows).reshape(t_len, -1)
                    return tensorplay.from_numpy(emb_np).to(device=_dev, dtype=_dt)

                def _ple_gpu_apply(
                    batch: ExecutionBatch,
                    cache: PagedKVCache,
                    emb: tensorplay.Tensor,
                    streams: tensorplay.Tensor,
                    _hc=hc_c,
                    _ck=conv_k,
                    _dil=dil,
                    _hist=hist_len,
                    _eps=ple_eps,
                    _off=ple_off,
                    _kw=ple_key_w,
                    _vw=ple_val_w,
                    _nk=ple_nk_w,
                    _nq=ple_nq_w,
                    _nc=ple_nc_w,
                    _cw=ple_conv_w,
                    _arena=conv_arena,
                    _dslots=default_slots,
                    _lf=linear_fn,
                    _gn=hc_grouped_rms_norm,
                    _conv_dec=ple_dilated_conv_decode,
                ) -> tensorplay.Tensor:
                    t_len = int(emb.shape[0])
                    h_dim = int(streams.shape[-1])
                    hc_dim = _hc * h_dim
                    key = _lf(emb, _kw).view(t_len, _hc, h_dim)
                    val = _lf(emb, _vw)  # [T, H]

                    streams_3d = (
                        streams if streams.ndim == 3 else streams.unsqueeze(1)
                    )
                    key_n = _gn(key, _nk, _eps, offset=_off).view(t_len, _hc, h_dim).float()
                    qry_n = _gn(streams_3d, _nq, _eps, offset=_off).view(t_len, _hc, h_dim).float()
                    s_dot = (key_n * qry_n).sum(dim=-1, keepdim=True) * (
                        1.0 / math.sqrt(float(h_dim))
                    )
                    mag = tensorplay.sqrt(tensorplay.clamp(s_dot.abs(), min=1e-6))
                    gate = tensorplay.sigmoid(tensorplay.sign(s_dot) * mag)
                    gated = (val.float().unsqueeze(1) * gate).to(streams.dtype)
                    normed_c = _gn(gated, _nc, _eps, offset=_off).float()  # [T, hc*H]

                    if batch.all_decode:
                        slots_t = (
                            batch.gdn_state_indices[:, 0]
                            if batch.gdn_state_indices is not None
                            else _dslots[:t_len]
                        )
                        conv_out_all = _conv_dec(
                            normed_c,
                            _arena,
                            _cw,
                            slots_t,
                            batch.token_active,
                            conv_k=_ck,
                            dilation=_dil,
                        )
                    else:
                        w_conv = _cw.reshape(hc_dim, _ck).float()
                        conv_out_all = tensorplay.empty(
                            (t_len, hc_dim),
                            dtype=tensorplay.float32,
                            device=streams.device,
                        )
                        if batch.gdn_state_indices is not None:
                            seq_slots = [
                                int(s)
                                for s in batch.gdn_state_indices[:, 0]
                                .to(device="cpu")
                                .tolist()
                            ]
                        else:
                            seq_slots = list(range(len(batch.query_lengths)))
                        for seq_i, (q_len, ctx_len) in enumerate(
                            zip(batch.query_lengths, batch.context_lengths)
                        ):
                            s_pos = batch.query_start_loc[seq_i]
                            e_pos = s_pos + q_len
                            slot = seq_slots[seq_i]
                            conv_buf = _arena[slot]
                            if ctx_len == 0:
                                conv_buf.zero_()
                            padded = tensorplay.cat(
                                (conv_buf, normed_c[s_pos:e_pos]), dim=0
                            )
                            conv_buf.copy_(padded[-_hist:])
                            acc: tensorplay.Tensor | None = None
                            for k_i in range(_ck):
                                tap_start = _hist - (_ck - 1 - k_i) * _dil
                                shifted = padded[tap_start : tap_start + q_len]
                                term = shifted * w_conv[:, k_i].unsqueeze(0)
                                acc = term if acc is None else (acc + term)
                            assert acc is not None
                            conv_out_all[s_pos:e_pos] = F.silu(acc)

                    out_3d = (
                        streams_3d
                        + gated
                        + conv_out_all.to(streams.dtype).view(t_len, _hc, h_dim)
                    )
                    return out_3d if streams.ndim == 3 else out_3d.squeeze(1)

                return (
                    _LaunchStep(
                        fn=_ple_cpu_lookup,
                        in_slots=(in_slots[0],),
                        out_slots=(ple_emb_slot,),
                        host_break=True,
                    ),
                    _LaunchStep(
                        fn=_ple_gpu_apply,
                        in_slots=(ple_emb_slot, in_slots[1]),
                        out_slots=out_slots,
                        host_break=False,
                    ),
                )

            def _run_ple_ngram(
                batch: ExecutionBatch,
                cache: PagedKVCache,
                input_ids: tensorplay.Tensor,
                streams: tensorplay.Tensor,
                _hc=hc_c,
                _ng=n_gram,
                _pg=per_gram,
                _nh=n_heads,
                _np=n_prev,
                _ck=conv_k,
                _dil=dil,
                _hist=hist_len,
                _eos=eos_id,
                _eps=ple_eps,
                _off=ple_off,
                _kw=ple_key_w,
                _vw=ple_val_w,
                _nk=ple_nk_w,
                _nq=ple_nq_w,
                _nc=ple_nc_w,
                _cw=ple_conv_w,
                _tbl=ple_table,
                _st=ple_states,
                _lf=linear_fn,
            ) -> tensorplay.Tensor:
                t_len = int(input_ids.shape[0])
                h_dim = int(streams.shape[-1])
                hc_dim = _hc * h_dim
                toks_cpu = input_ids.to(device="cpu").numpy().astype(np.int64, copy=False)
                assert _tbl.layer_multipliers is not None
                assert _tbl.ngram_heads_offsets is not None
                assert _tbl.ngram_heads_vocab_sizes is not None
                mult = [int(v) for v in _tbl.layer_multipliers.tolist()]
                h_off = [int(v) for v in _tbl.ngram_heads_offsets.tolist()]
                h_voc = [int(v) for v in _tbl.ngram_heads_vocab_sizes.tolist()]
                mask64 = 0xFFFFFFFFFFFFFFFF

                rows = np.empty(t_len * _nh, dtype=np.int64)
                seq_slots: list[int] = []
                for seq_i, (q_len, ctx_len) in enumerate(
                    zip(batch.query_lengths, batch.context_lengths)
                ):
                    s_pos = batch.query_start_loc[seq_i]
                    slot = (
                        int(batch.gdn_state_indices[seq_i, 0].item())
                        if batch.gdn_state_indices is not None
                        else seq_i
                    )
                    seq_slots.append(slot)
                    if ctx_len == 0 or slot not in _st:
                        prev_buf: list[int] = []
                        conv_buf = tensorplay.zeros(
                            (_hist, hc_dim),
                            dtype=tensorplay.float32,
                            device=streams.device,
                        )
                        _st[slot] = (prev_buf, conv_buf)
                    else:
                        prev_buf, conv_buf = _st[slot]

                    for loc_t in range(q_len):
                        tok_idx = s_pos + loc_t
                        cur_tok = int(toks_cpu[tok_idx])
                        ctx = [cur_tok]
                        cut = False
                        for s in range(1, _ng):
                            if cut or s > len(prev_buf):
                                cut = True
                                ctx.append(_eos)
                            else:
                                pt = prev_buf[-s]
                                if pt < 0 or pt == _eos:
                                    cut = True
                                    ctx.append(_eos)
                                else:
                                    ctx.append(pt)
                        row_base = tok_idx * _nh
                        for n in range(2, _ng + 1):
                            mixed = (ctx[0] * mult[0]) & mask64
                            for j in range(1, n):
                                mixed ^= (ctx[j] * mult[j]) & mask64
                            base = (n - 2) * _pg
                            for g in range(_pg):
                                hi = base + g
                                rows[row_base + hi] = (mixed % h_voc[hi]) + h_off[hi]
                        prev_buf.append(cur_tok)
                        if len(prev_buf) > _np:
                            del prev_buf[:-_np]

                emb_np = _tbl.lookup(rows).reshape(t_len, -1)
                emb = tensorplay.from_numpy(emb_np).to(
                    device=streams.device, dtype=streams.dtype
                )

                key = _lf(emb, _kw).view(t_len, _hc, h_dim)
                val = _lf(emb, _vw)  # [T, H]

                def _gnorm(
                    x_3d: tensorplay.Tensor,
                    w: tensorplay.Tensor,
                ) -> tensorplay.Tensor:
                    xf = x_3d.float()
                    inv = tensorplay.rsqrt(
                        xf.square().mean(dim=-1, keepdim=True) + _eps
                    )
                    wf = (w.float() + 1.0 if _off else w.float()).reshape(1, _hc, h_dim)
                    return xf * inv * wf

                streams_3d = (
                    streams if streams.ndim == 3 else streams.unsqueeze(1)
                )
                key_n = _gnorm(key, _nk)
                qry_n = _gnorm(streams_3d, _nq)
                s_dot = (key_n * qry_n).sum(dim=-1, keepdim=True) * (
                    1.0 / math.sqrt(float(h_dim))
                )
                mag = tensorplay.sqrt(tensorplay.clamp(s_dot.abs(), min=1e-6))
                gate = tensorplay.sigmoid(tensorplay.sign(s_dot) * mag)
                gated = (val.float().unsqueeze(1) * gate).to(streams.dtype)
                normed_c = _gnorm(gated, _nc).reshape(t_len, hc_dim)  # float32

                w_conv = _cw.reshape(hc_dim, _ck).float()
                conv_out_all = tensorplay.empty(
                    (t_len, hc_dim), dtype=tensorplay.float32, device=streams.device
                )
                for seq_i, (q_len, _ctx_len) in enumerate(
                    zip(batch.query_lengths, batch.context_lengths)
                ):
                    s_pos = batch.query_start_loc[seq_i]
                    e_pos = s_pos + q_len
                    _pb, conv_buf = _st[seq_slots[seq_i]]
                    padded = tensorplay.cat((conv_buf, normed_c[s_pos:e_pos]), dim=0)
                    conv_buf.copy_(padded[-_hist:])
                    acc: tensorplay.Tensor | None = None
                    for k_i in range(_ck):
                        tap_start = _hist - (_ck - 1 - k_i) * _dil
                        shifted = padded[tap_start : tap_start + q_len]
                        term = shifted * w_conv[:, k_i].unsqueeze(0)
                        acc = term if acc is None else (acc + term)
                    assert acc is not None
                    conv_out_all[s_pos:e_pos] = F.silu(acc)

                out_3d = (
                    streams_3d
                    + gated
                    + conv_out_all.to(streams.dtype).view(t_len, _hc, h_dim)
                )
                return out_3d if streams.ndim == 3 else out_3d.squeeze(1)

            fn = _run_ple_ngram
        elif call.op == "residual_add":
            scale = float(attrs.get("scale", 1.0))
            if scale == 1.0:
                fn = lambda batch, cache, res, delta: res + delta
            else:
                fn = lambda batch, cache, res, delta, _s=scale: res + delta * _s
        elif call.op == "sample_gather":
            model_ref = self

            def _run_sample(
                batch: ExecutionBatch,
                cache: PagedKVCache,
                hidden: tensorplay.Tensor,
                _m=model_ref,
            ) -> tensorplay.Tensor:
                if _m._mtp_hidden_buffer is not None and not (
                    _m.mtp is not None and getattr(_m.mtp, "aux_layer_indices", ())
                ):
                    _m._capture_mtp_hidden(hidden)
                if batch.all_decode or batch.sample_indices is None:
                    return hidden
                # Chunked prefill marks non-final chunks with sentinel -1;
                # clamp to 0 so gather stays in bounds without host sync.
                return hidden.index_select(0, batch.sample_indices.clamp(min=0))

            fn = _run_sample
        elif call.op == "gather_positions":
            policy = str(attrs.get("default_policy", "sample")).lower()

            def _run_gather(
                batch: ExecutionBatch,
                cache: PagedKVCache,
                hidden: tensorplay.Tensor,
                _pol=policy,
            ) -> tensorplay.Tensor:
                if _pol == "all" or batch is None:
                    return hidden
                if _pol == "last":
                    ends = [end - 1 for end in batch.query_start_loc[1:]]
                    idx = tensorplay.tensor(ends, dtype=tensorplay.int64, device=hidden.device)
                    return hidden.index_select(0, idx)
                if batch.sample_indices is None:
                    return hidden
                return hidden.index_select(0, batch.sample_indices.clamp(min=0))

            fn = _run_gather
        elif call.op == "reshape_slots":
            slots = int(attrs["slots"])
            hdim = int(attrs.get("hidden_size", self.manifest.metadata.hidden_size))
            out_width = slots * hdim

            def _run_reshape_slots(
                batch: ExecutionBatch,
                cache: PagedKVCache,
                x: tensorplay.Tensor,
                _sl=slots,
                _ow=out_width,
            ) -> tensorplay.Tensor:
                n_rows = int(x.shape[0])
                if n_rows == 0 or (n_rows % _sl) != 0:
                    raise ManifestError(
                        f"reshape_slots(slots={_sl}) requires row count divisible by {_sl}, got {n_rows}"
                    )
                return x.contiguous().reshape(-1, _ow)

            fn = _run_reshape_slots
        elif call.op == "sigmoid":
            fn = lambda batch, cache, x: tensorplay.sigmoid(x)
        elif call.op == "all_reduce":
            if self.tp_size <= 1:
                fn = lambda batch, cache, x: x
            else:
                reduce_fn = self._all_reduce

                def _run_reduce(
                    batch: ExecutionBatch,
                    cache: PagedKVCache,
                    x: tensorplay.Tensor,
                    _rf=reduce_fn,
                ) -> tensorplay.Tensor:
                    _rf(x)
                    return x

                fn = _run_reduce
        elif call.op == "custom_kernel":
            kernel_fn = self._custom_kernels[call.kernel]
            fn = lambda batch, cache, *args, _kf=kernel_fn, _a=attrs: _kf(
                *args, **_a
            )
        else:
            raise ManifestError(f"cannot lower unsupported op {call.op!r}")

        return _LaunchStep(fn=fn, in_slots=in_slots, out_slots=out_slots)

    @staticmethod
    def _resolve_lora_linear_target(weight_name: str) -> tuple[int, str] | None:
        """Map a manifest linear weight name to ``(layer_index, lora_target)``."""

        if not weight_name.startswith("layers."):
            return None
        parts = weight_name.split(".", 2)
        if len(parts) != 3 or not parts[1].isdigit():
            return None
        layer_idx = int(parts[1])
        suffix = parts[2]
        mapping = {
            "self_attn.qkv.weight": "qkv_proj",
            "self_attn.o_proj.weight": "o_proj",
            "mlp.gate_up.weight": "gate_up_proj",
            "mlp.down_proj.weight": "down_proj",
        }
        target = mapping.get(suffix)
        return (layer_idx, target) if target is not None else None

    def _capture_breakable_decode_graph(
        self,
        batch: ExecutionBatch,
        cache: PagedKVCache,
        *,
        sparse_qsa: bool = False,
    ) -> _BreakableDecodeGraph:
        """Capture ``_decode_program`` into 1+ CUDA Graphs split only at host breaks."""
        program = self._decode_program
        bs = int(batch.input_ids.shape[0])
        max_blocks = int(batch.block_tables.shape[1])

        static_batch = ExecutionBatch(
            input_ids=tensorplay.zeros((bs,), dtype=batch.input_ids.dtype, device=self.device),
            positions=tensorplay.zeros((bs,), dtype=batch.positions.dtype, device=self.device),
            slot_mapping=tensorplay.zeros((bs,), dtype=batch.slot_mapping.dtype, device=self.device),
            block_tables=tensorplay.zeros(
                (bs, max_blocks), dtype=batch.block_tables.dtype, device=self.device
            ),
            sequence_lengths=tensorplay.ones(
                (bs,), dtype=batch.sequence_lengths.dtype, device=self.device
            ),
            # Inactive during warmup/capture so live KV/GDN/PLE/QSA caches are untouched.
            token_active=tensorplay.zeros((bs,), dtype=tensorplay.bool, device=self.device),
            query_start_loc=tuple(range(bs + 1)),
            query_lengths=(1,) * bs,
            context_lengths=(0,) * bs,
            phases=(BatchPhase.DECODE,) * bs,
            page_size=batch.page_size,
            sample_indices=tensorplay.arange(bs, dtype=tensorplay.int64, device=self.device),
            gdn_state_indices=(
                tensorplay.zeros_like(batch.gdn_state_indices)
                if batch.gdn_state_indices is not None
                else None
            ),
            validate_contract=False,
        )

        # Dataflow hoisting: any host_break step whose inputs depend ONLY on the
        # program root input (e.g., CPU PLE N-gram table lookup on ``input_ids``)
        # has zero dependency on prior GPU layers, so hoisting it before Graph 0
        # collapses the entire 40-layer forward pass into ONE unbroken CUDA Graph!
        hoisted_steps: list[_LaunchStep] = []
        gpu_segments: list[list[_LaunchStep]] = [[]]
        break_steps: list[_LaunchStep] = []
        for step in program.steps:
            if step.host_break:
                if all(idx == program.input_slot for idx in step.in_slots):
                    hoisted_steps.append(step)
                else:
                    break_steps.append(step)
                    gpu_segments.append([])
            else:
                gpu_segments[-1].append(step)

        from megainfer.runtime.graphs import (
            _create_capture_stream,
            _stream_ctx,
            _sync_stream,
            _wait_stream,
        )

        capture_stream, current_stream = _create_capture_stream(self.device)
        pool = tensorplay.accelerator.graph_pool_handle(self.device)

        def _exec_steps(
            step_list: list[_LaunchStep],
            slots: list[Any],
            b_arg: ExecutionBatch,
        ) -> None:
            for st in step_list:
                args = tuple(slots[idx] for idx in st.in_slots)
                res = st.fn(b_arg, cache, *args)
                if len(st.out_slots) == 1:
                    slots[st.out_slots[0]] = res
                else:
                    for idx, val in zip(st.out_slots, res, strict=True):
                        slots[idx] = val

        self._in_graph_capture = True
        self._in_sparse_qsa_capture = bool(sparse_qsa)
        try:
            # 2 eager warmup passes on capture_stream so JIT & comms settle.
            with _stream_ctx(self.device, capture_stream), tensorplay.inference_mode():
                for _ in range(2):
                    w_slots: list[Any] = [None] * program.num_slots
                    w_slots[program.input_slot] = static_batch.input_ids
                    for h_step in hoisted_steps:
                        h_args = tuple(w_slots[i] for i in h_step.in_slots)
                        w_slots[h_step.out_slots[0]] = h_step.fn(
                            static_batch, cache, *h_args
                        )
                    for seg_idx, seg in enumerate(gpu_segments):
                        _exec_steps(seg, w_slots, static_batch)
                        if seg_idx < len(break_steps):
                            b_step = break_steps[seg_idx]
                            b_args = tuple(w_slots[i] for i in b_step.in_slots)
                            w_slots[b_step.out_slots[0]] = b_step.fn(
                                static_batch, cache, *b_args
                            )
            _sync_stream(self.device, capture_stream)

            # Allocate fixed-address bridge buffers for hoisted & host-break outputs.
            slots: list[Any] = [None] * program.num_slots
            slots[program.input_slot] = static_batch.input_ids
            hoisted_out_bufs: list[tensorplay.Tensor] = []
            for h_step in hoisted_steps:
                h_in = tuple(slots[i] for i in h_step.in_slots)
                with _stream_ctx(self.device, capture_stream), tensorplay.inference_mode():
                    h_out = h_step.fn(static_batch, cache, *h_in).contiguous()
                hoisted_out_bufs.append(h_out)
                slots[h_step.out_slots[0]] = h_out

            graphs: list[Any] = []
            break_in_bufs: list[tuple[tensorplay.Tensor, ...]] = []
            break_out_bufs: list[tensorplay.Tensor] = []

            for seg_idx, seg in enumerate(gpu_segments):
                g = tensorplay.accelerator.Graph(device=self.device)
                with tensorplay.accelerator.graph(
                    g, pool=pool, stream=capture_stream
                ), tensorplay.inference_mode():
                    _exec_steps(seg, slots, static_batch)
                graphs.append(g)
                if seg_idx < len(break_steps):
                    b_step = break_steps[seg_idx]
                    b_in = tuple(slots[i] for i in b_step.in_slots)
                    break_in_bufs.append(b_in)
                    with _stream_ctx(self.device, capture_stream), tensorplay.inference_mode():
                        b_out = b_step.fn(static_batch, cache, *b_in).contiguous()
                    break_out_bufs.append(b_out)
                    slots[b_step.out_slots[0]] = b_out
            _sync_stream(self.device, capture_stream)
            _wait_stream(current_stream, capture_stream)
        finally:
            self._in_graph_capture = False
            self._in_sparse_qsa_capture = False

        return _BreakableDecodeGraph(
            batch_size=bs,
            max_blocks=max_blocks,
            static_batch=static_batch,
            graphs=graphs,
            break_steps=break_steps,
            break_in_bufs=break_in_bufs,
            break_out_bufs=break_out_bufs,
            output_buf=slots[program.output_slot],
            stream=capture_stream,
            hoisted_steps=hoisted_steps,
            hoisted_out_bufs=hoisted_out_bufs,
        )

    def _run_breakable_decode_graph(
        self,
        batch: ExecutionBatch,
        cache: PagedKVCache,
        *,
        sparse_qsa: bool = False,
    ) -> tensorplay.Tensor:
        bs = int(batch.input_ids.shape[0])
        max_blocks = int(batch.block_tables.shape[1])
        key = (bs, max_blocks, id(cache), bool(sparse_qsa))
        bucket = self._decode_graph_buckets.get(key)
        if bucket is None:
            bucket = self._capture_breakable_decode_graph(
                batch, cache, sparse_qsa=sparse_qsa
            )
            self._decode_graph_buckets[key] = bucket

        with tensorplay.inference_mode():
            sb = bucket.static_batch
            if self.kernel_policy.use_triton and self.device.type == "cuda":
                from megainfer.kernels.decode_relay import relay_decode_batch

                relay_decode_batch(
                    batch.input_ids,
                    batch.positions,
                    batch.slot_mapping,
                    batch.block_tables,
                    batch.sequence_lengths,
                    batch.token_active,
                    sb.input_ids,
                    sb.positions,
                    sb.slot_mapping,
                    sb.block_tables,
                    sb.sequence_lengths,
                    sb.token_active,
                    batch.gdn_state_indices,
                    None,
                    sb.gdn_state_indices,
                    None,
                )
            else:
                sb.input_ids.copy_(batch.input_ids)
                sb.positions.copy_(batch.positions)
                sb.slot_mapping.copy_(batch.slot_mapping)
                sb.block_tables.copy_(batch.block_tables)
                sb.sequence_lengths.copy_(batch.sequence_lengths)
                sb.token_active.copy_(batch.token_active)
                if sb.gdn_state_indices is not None and batch.gdn_state_indices is not None:
                    sb.gdn_state_indices.copy_(batch.gdn_state_indices)

            # Run hoisted root-input host lookups (e.g., CPU PLE) before Graph 0
            # so the entire model executes as ONE unbroken GPU CUDA Graph!
            for h_idx, h_step in enumerate(bucket.hoisted_steps):
                h_res = h_step.fn(batch, cache, batch.input_ids)
                bucket.hoisted_out_bufs[h_idx].copy_(h_res)

            bucket.graphs[0].replay()
            for b_idx, b_step in enumerate(bucket.break_steps):
                b_res = b_step.fn(batch, cache, *bucket.break_in_bufs[b_idx])
                bucket.break_out_bufs[b_idx].copy_(b_res)
                bucket.graphs[b_idx + 1].replay()
            return bucket.output_buf

    def allocate_cache(
        self,
        *,
        page_size: int = 16,
        max_pages: int = 64,
        max_slots: int = 8,
    ) -> Any:
        """Allocate only the state arenas declared in ``manifest.states``.

        Pure non-causal dense-attention models declare no state arenas and
        return ``None`` (zero KV-cache memory allocated). Hybrid GDN +
        non-causal models allocate only ``GDNStateCache`` (zero KV-cache).
        """

        meta = self.manifest.metadata
        has_kv_state = any(s.name == "kv_cache" for s in self.manifest.states)
        has_gdn_state = any(s.name == "gdn_state" for s in self.manifest.states)
        if not has_kv_state and not has_gdn_state:
            return None
        if not has_gdn_state:
            return PagedKVCache(
                num_layers=self.num_kv_cache_layers,
                num_pages=max_pages,
                page_size=page_size,
                num_kv_heads=self.config.num_key_value_heads,
                head_dim=self.config.head_dim,
                dtype=self.dtype,
                device=self.device,
            )
        from megainfer.runtime.hybrid_cache import GDNStateCache, HybridCache

        gdn_layers = tuple(
            i
            for i, lt in enumerate(meta.layer_types)
            if lt == "linear_attention" and meta.linear_num_value_heads > 0
        )
        num_loops = max(1, meta.num_loops)
        all_gdn_layers = tuple(
            i + loop_idx * meta.num_layers
            for loop_idx in range(num_loops)
            for i in gdn_layers
        )
        kh = self.cache_gdn_num_key_heads
        vh = self.cache_gdn_num_value_heads
        gdn = GDNStateCache(
            layer_indices=all_gdn_layers,
            num_slots=max(1, max_slots),
            conv_width=2 * kh * meta.linear_key_head_dim + vh * meta.linear_value_head_dim,
            conv_kernel_dim=meta.linear_conv_kernel_dim,
            num_value_heads=vh,
            key_head_dim=meta.linear_key_head_dim,
            value_head_dim=meta.linear_value_head_dim,
            dtype=self.dtype,
            device=self.device,
        )
        if not has_kv_state:
            return _GDNOnlyCache(gdn=gdn)

        full_layers = tuple(
            i + loop_idx * meta.num_layers
            for loop_idx in range(num_loops)
            for i in range(meta.num_layers)
            if i not in set(gdn_layers)
        )
        kv = PagedKVCache(
            num_layers=self.num_kv_cache_layers,
            num_pages=max_pages,
            page_size=page_size,
            num_kv_heads=self.config.num_key_value_heads,
            head_dim=self.config.head_dim,
            dtype=self.dtype,
            device=self.device,
            layer_indices=full_layers,
        )
        return HybridCache(kv=kv, gdn=gdn)

    def _ephemeral_cache_for_batch(self, batch: ExecutionBatch) -> Any:
        max_block = int(batch.block_tables.max().item()) if batch.block_tables.numel() else 0
        max_slot = 0
        if batch.gdn_state_indices is not None and batch.gdn_state_indices.numel():
            max_slot = int(batch.gdn_state_indices.max().item())
        return self.allocate_cache(
            page_size=batch.page_size,
            max_pages=max(16, max_block + 2),
            max_slots=max(2, max_slot + 2),
        )

    def run_program(
        self,
        program_name: str,
        batch: ExecutionBatch | None = None,
        cache: Any = None,
        *,
        inputs: Mapping[str, tensorplay.Tensor] | None = None,
    ) -> dict[str, tensorplay.Tensor]:
        """Execute any verified named program and return all declared outputs."""

        program = self._programs.get(program_name)
        if program is None:
            raise ManifestError(f"manifest defines no program named {program_name!r}")
        if cache is None and batch is not None and program_name in {"encode", "prefill", "decode", "forward"}:
            cache = self._ephemeral_cache_for_batch(batch)
        slots: list[Any] = [None] * program.num_slots
        if inputs is not None:
            for name, idx in program.input_slots:
                if name in inputs:
                    slots[idx] = inputs[name]
                elif name == "input_ids" and batch is not None:
                    slots[idx] = batch.input_ids
                else:
                    raise ManifestError(
                        f"program {program_name!r} missing required input {name!r}"
                    )
        elif batch is not None:
            slots[program.input_slot] = batch.input_ids
        else:
            raise ManifestError(
                f"program {program_name!r} requires either batch or inputs"
            )
        for step in program.steps:
            args = tuple(slots[idx] for idx in step.in_slots)
            result = step.fn(batch, cache, *args)
            if len(step.out_slots) == 1:
                slots[step.out_slots[0]] = result
            else:
                for idx, value in zip(step.out_slots, result, strict=True):
                    slots[idx] = value
        return {name: slots[idx] for name, idx in program.output_slots}

    def forward_outputs(
        self,
        batch: ExecutionBatch,
        cache: Any = None,
        *,
        heads: Sequence[str] | None = None,
        head_positions: Mapping[str, tensorplay.Tensor | Sequence[int]] | None = None,
        return_hidden: bool = False,
    ) -> dict[str, tensorplay.Tensor]:
        """Run backbone once and evaluate any combination of declared readout heads.

        Supports per-head marker token positions via ``head_positions`` (keyed by
        head name or ``"*"`` default) so multi-head decision, grounding, reward,
        and reranker checkpoints execute with zero redundant backbone passes.
        """

        if "encode" not in self._programs:
            logits = self.forward(batch, cache)
            return {"logits": logits}

        if cache is None:
            cache = self._ephemeral_cache_for_batch(batch)
        enc_out = self.run_program("encode", batch, cache)
        hidden = next(iter(enc_out.values()))
        outputs: dict[str, tensorplay.Tensor] = {}
        if return_hidden:
            outputs["hidden"] = hidden

        if heads is None:
            selected_heads = tuple(self.manifest.readout_heads)
        else:
            selected_heads = tuple(
                self._readout_heads[name]
                if name in self._readout_heads
                else (_ for _ in ()).throw(
                    ManifestError(f"unknown readout head {name!r}")
                )
                for name in heads
            )

        for head in selected_heads:
            pos_raw = None
            if head_positions is not None:
                if head.name in head_positions:
                    pos_raw = head_positions[head.name]
                elif "*" in head_positions:
                    pos_raw = head_positions["*"]
            if pos_raw is not None:
                if isinstance(pos_raw, tensorplay.Tensor):
                    pos_t = pos_raw.to(device=hidden.device, dtype=tensorplay.int64).reshape(-1)
                else:
                    pos_t = tensorplay.tensor(
                        list(pos_raw), dtype=tensorplay.int64, device=hidden.device
                    )
                if pos_t.numel() == 0:
                    continue
                head_states = hidden.index_select(0, pos_t)
            elif batch.sample_indices is not None:
                head_states = hidden.index_select(
                    0, batch.sample_indices.clamp(min=0)
                )
            else:
                head_states = hidden

            # When heads is None (auto-all), skip multi-slot heads whose slot count
            # does not divide the default sample row count.
            if heads is None and (int(head_states.shape[0]) % head.slots) != 0:
                continue

            head_res = self.run_program(
                head.program, batch, cache, inputs={"head_in": head_states}
            )
            outputs[head.name] = next(iter(head_res.values()))

        return outputs

    def pack_linear_weights(self, *, release_original: bool = False) -> int:
        """Pre-pack eligible dense linear weights into hardware-native matrix layout via Layer 0.

        Completely backend-agnostic: delegates to ``tensorplay.ops.mega.pack_linear_weight``.
        Backends without a native packed layout (e.g., CPU/CUDA ND) are a no-op returning 0.
        Set ``release_original=True`` in inference-only serving to free the unpacked ND copies.
        """
        from tensorplay.ops import mega as _mega_ops

        boxes = getattr(self, "_packed_linear_boxes", None)
        moe_boxes = getattr(self, "_packed_moe_boxes", None)
        packed_count = 0
        with tensorplay.no_grad():
            if boxes and _mega_ops.has_mega_op("pack_linear_weight", self.device):
                for _w_name, entries in boxes.items():
                    if not entries:
                        continue
                    weight = entries[0][0]
                    packed = _mega_ops.pack_linear_weight(weight)
                    if packed is not weight:
                        for _w, box in entries:
                            box[0] = packed
                        if release_original:
                            weight.data = tensorplay.empty(
                                (0,), dtype=weight.dtype, device=weight.device
                            )
                        packed_count += 1
            if moe_boxes:
                has_pack = _mega_ops.has_mega_op("pack_linear_weight", self.device)
                for _pair_key, entries in moe_boxes.items():
                    if not entries:
                        continue
                    gu_w, dn_w, _ = entries[0]
                    if gu_w.numel() == 0 or dn_w.numel() == 0:
                        continue
                    gu_p = _mega_ops.pack_linear_weight(gu_w) if has_pack else gu_w
                    dn_p = _mega_ops.pack_linear_weight(dn_w) if has_pack else dn_w
                    if gu_p is gu_w:
                        gu_p = gu_w.detach().transpose(1, 2).contiguous()
                    if dn_p is dn_w:
                        dn_p = dn_w.detach().transpose(1, 2).contiguous()
                    for _gu, _dn, box in entries:
                        box[0] = (gu_p, dn_p)
                    if release_original:
                        gu_w.data = tensorplay.empty(
                            (0,), dtype=gu_w.dtype, device=gu_w.device
                        )
                        dn_w.data = tensorplay.empty(
                            (0,), dtype=dn_w.dtype, device=dn_w.device
                        )
                    packed_count += 2
        return packed_count

    def forward(
        self,
        batch: ExecutionBatch,
        cache: PagedKVCache | None = None,
    ) -> tensorplay.Tensor:
        if cache is None:
            cache = self._ephemeral_cache_for_batch(batch)
        program = self._decode_program if batch.all_decode else self._prefill_program
        if (
            self._decode_cuda_graph_enabled
            and batch.all_decode
            and self.manifest.metadata.execution_mode == "causal_lm"
            and self.manifest.metadata.is_causal
            and not program.aux_tap_by_step
            and self._mtp_hidden_buffer is None
        ):
            idx_b = self.manifest.metadata.indexer_budget
            idx_r = max(1, self.manifest.metadata.indexer_compress_ratio)
            max_seq = max(batch.context_lengths, default=0) + 1
            is_sparse_qsa = idx_b > 0 and max_seq > (idx_b + idx_r - 1)
            qsa_cap = max(4096, idx_b + idx_r + 64)
            if not is_sparse_qsa or (
                int(batch.block_tables.shape[1]) * batch.page_size <= qsa_cap
                and int(batch.input_ids.shape[0]) <= 16
            ):
                return self._run_breakable_decode_graph(
                    batch, cache, sparse_qsa=is_sparse_qsa
                )
        slots: list[Any] = [None] * program.num_slots
        slots[program.input_slot] = batch.input_ids
        prev_cpu_cache = (
            fallback_kernels.begin_cpu_step_cache()
            if self.device.type == "cpu"
            else None
        )
        try:
            if not program.aux_tap_by_step:
                fast_cache = getattr(self, "_fast_steps_cache", None)
                if fast_cache is None:
                    fast_cache = {}
                    self._fast_steps_cache = fast_cache
                prog_key = id(program)
                fast_steps = fast_cache.get(prog_key)
                if fast_steps is None:
                    fast_steps = tuple(
                        (
                            step.fn,
                            step.in_slots,
                            step.out_slots,
                            len(step.in_slots),
                            len(step.out_slots),
                        )
                        for step in program.steps
                    )
                    fast_cache[prog_key] = fast_steps
                for fn, in_slots, out_slots, n_in, n_out in fast_steps:
                    if n_in == 1:
                        result = fn(batch, cache, slots[in_slots[0]])
                    elif n_in == 2:
                        result = fn(
                            batch, cache, slots[in_slots[0]], slots[in_slots[1]]
                        )
                    elif n_in == 3:
                        result = fn(
                            batch,
                            cache,
                            slots[in_slots[0]],
                            slots[in_slots[1]],
                            slots[in_slots[2]],
                        )
                    else:
                        result = fn(
                            batch, cache, *(slots[idx] for idx in in_slots)
                        )
                    if n_out == 1:
                        slots[out_slots[0]] = result
                    elif n_out == 2:
                        slots[out_slots[0]], slots[out_slots[1]] = result
                    else:
                        for idx, value in zip(out_slots, result, strict=True):
                            slots[idx] = value
            else:
                tapped: list[Any] = [None] * program.aux_tap_count
                for step_idx, step in enumerate(program.steps):
                    args = tuple(slots[idx] for idx in step.in_slots)
                    result = step.fn(batch, cache, *args)
                    if len(step.out_slots) == 1:
                        slots[step.out_slots[0]] = result
                    else:
                        for idx, value in zip(step.out_slots, result, strict=True):
                            slots[idx] = value
                    tap_positions = program.aux_tap_by_step.get(step_idx)
                    if tap_positions is not None:
                        h_val = slots[program.hidden_slot]
                        for tap_pos in tap_positions:
                            tapped[tap_pos] = h_val
                if self._mtp_hidden_buffer is not None and self.mtp is not None:
                    self._capture_mtp_hidden(self.mtp.fuse_aux_hidden_states(tapped))
            return slots[program.output_slot]
        finally:
            if self.device.type == "cpu":
                fallback_kernels.end_cpu_step_cache(prev_cpu_cache)


class ManifestRuntime:
    """Standalone Kern-style runtime for verified model packages.

    Runs a verified model package directly — standalone or embedded inside an
    external serving engine — without instantiating MegaInfer's full Scheduler or
    Gateway stack.
    """

    def __init__(
        self,
        model: ManifestModel,
        *,
        page_size: int = 16,
        max_pages: int = 64,
        max_slots: int = 8,
    ) -> None:
        self.model = model
        self.manifest = model.manifest
        self.page_size = page_size
        self.cache = model.allocate_cache(
            page_size=page_size,
            max_pages=max_pages,
            max_slots=max_slots,
        )

    @classmethod
    def load(
        cls,
        package_path: str | Path,
        *,
        device: str = "cpu",
        dtype: str = "bfloat16",
        page_size: int = 16,
        max_pages: int = 64,
    ) -> ManifestRuntime:
        tp_dtype = getattr(tensorplay, dtype)
        policy = KernelPolicy(use_triton=device.startswith("cuda"))
        model, _ = ManifestModel.from_pretrained(
            package_path,
            device=device,
            dtype=tp_dtype,
            kernel_policy=policy,
        )
        return cls(model, page_size=page_size, max_pages=max_pages)

    def pack_linear_weights(self, *, release_original: bool = False) -> int:
        return self.model.pack_linear_weights(release_original=release_original)

    @tensorplay.inference_mode()
    def forward(
        self,
        batch: ExecutionBatch,
        cache: Any = None,
    ) -> tensorplay.Tensor:
        return self.model(batch, cache or self.cache)

    @tensorplay.inference_mode()
    def forward_outputs(
        self,
        batch: ExecutionBatch,
        cache: Any = None,
        *,
        heads: Sequence[str] | None = None,
        head_positions: Mapping[str, tensorplay.Tensor | Sequence[int]] | None = None,
        return_hidden: bool = False,
    ) -> dict[str, tensorplay.Tensor]:
        return self.model.forward_outputs(
            batch,
            cache or self.cache,
            heads=heads,
            head_positions=head_positions,
            return_hidden=return_hidden,
        )

    @tensorplay.inference_mode()
    def run_program(
        self,
        program_name: str,
        batch: ExecutionBatch | None = None,
        cache: Any = None,
        *,
        inputs: Mapping[str, tensorplay.Tensor] | None = None,
    ) -> dict[str, tensorplay.Tensor]:
        return self.model.run_program(
            program_name,
            batch,
            cache or self.cache,
            inputs=inputs,
        )


__all__ = ["ManifestModel", "ManifestRuntime"]
