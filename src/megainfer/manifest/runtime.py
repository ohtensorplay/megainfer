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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import tensorplay
import tensorplay.nn.functional as F
from tensorplay import nn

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
from megainfer.contracts.quant import dequantize_fp8_blockwise as _dequantize_fp8_blockwise
from megainfer.contracts.rotary import RotaryCache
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
    """Sparse active-expert W4A16 MoE fallback (CPU / non-Triton exact parity)."""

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


@dataclass(frozen=True, slots=True)
class _LoweredProgram:
    """Flat, immutable launch list for one execution phase (prefill / decode)."""

    name: str
    num_slots: int
    input_slot: int
    output_slot: int
    steps: tuple[_LaunchStep, ...]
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
    if weight_name.endswith(
        (
            ".self_attn.sinks",
            ".mlp.fc1.weight",
            ".mlp.fc1.bias",
        )
    ):
        return "col_dim0"
    if weight_name.endswith(
        (
            ".mlp.gate_up.weight",
            ".mlp.gate_up.bias",
            ".mlp.shared_expert.gate_up.weight",
        )
    ):
        return "gate_up_dim0"
    if weight_name.endswith(
        (
            ".self_attn.o_proj.weight",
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
    if kind in {"qkv", "col_dim0", "gate_up_dim0"}:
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
) -> tensorplay.Tensor:
    """Portable TensorPlay paged SDPA with optional sliding window & GPT-OSS sinks."""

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
        if repeats > 1:
            k_pages = k_pages.repeat_interleave(repeats, dim=1)
            v_pages = v_pages.repeat_interleave(repeats, dim=1)
        k_seq = k_pages.transpose(0, 1).unsqueeze(0)  # [1, H, KV, D]
        v_seq = v_pages.transpose(0, 1).unsqueeze(0)
        q_pos = tensorplay.arange(
            context_len, total_len, device=query.device
        ).unsqueeze(1)
        kv_pos = tensorplay.arange(total_len, device=query.device).unsqueeze(0)
        mask = kv_pos <= q_pos
        if sliding_window > 0:
            mask = mask & (kv_pos > (q_pos - sliding_window))
        if sinks is not None:
            # GPT-OSS attention sinks: append per-head sink logit before softmax,
            # then drop the sink column before multiplying V.
            scores = (q_seq.float() @ k_seq.float().transpose(-2, -1)) * scale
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
            attn = F.scaled_dot_product_attention(
                q_seq,
                k_seq,
                v_seq,
                attn_mask=mask,
                scale=scale,
            )
        outputs.append(attn.squeeze(0).transpose(0, 1))  # [Q, H, D]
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
) -> tensorplay.Tensor:
    """Exact TensorPlay-native routed SwiGLU / GPT-OSS MoE (portable across all backends)."""

    router_logits = F.linear(hidden, gate_weight, router_bias)
    if scoring_func == "sigmoid":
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
    output = tensorplay.zeros_like(hidden)
    num_experts = gate_up_weight.shape[0]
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
    ) -> None:
        super().__init__()
        if tp_size <= 0 or not (0 <= tp_rank < tp_size):
            raise ManifestError(
                f"invalid TP geometry: tp_size={tp_size}, tp_rank={tp_rank}"
            )
        if tp_size > 1:
            _tp_div(manifest.metadata.num_attention_heads, tp_size, "num_attention_heads")
            _tp_div(manifest.metadata.num_key_value_heads, tp_size, "num_key_value_heads")
            for prog in manifest.programs:
                for call in prog.calls:
                    if call.op in {"mla_attention", "gated_delta_net", "short_conv1d"}:
                        raise ManifestError(
                            f"TP>1 is not supported for manifest op {call.op!r} yet"
                        )
            for decl in manifest.weights:
                if decl.name.endswith((".self_attn.q_gate_proj.weight", ".self_attn.kv.weight")):
                    raise ManifestError(
                        f"TP>1 is not supported for split gated-attention weight {decl.name!r} yet"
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
        # Weights known to be INT4-packed skip dense FP16/BF16 allocation so
        # quantized checkpoints never spike VRAM during model construction.
        self._weight_map: dict[str, nn.Parameter] = {}
        self._weight_params = nn.ParameterDict()
        self._int4_linears = nn.ModuleDict()
        self._int4_moe_weights: dict[str, _Int4MoEWeights] = {}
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
            local_shape = (
                (0,)
                if decl.name in int4_targets
                else _tp_local_shape(decl.name, decl.shape, self.tp_size)
            )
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
        self.multimodal_geometry: Any = None
        self._init_mtp_state(dtype=self.dtype, device=self.device)

        # Lower programs once into flat launch lists (zero hot-path dict lookups).
        self._programs: dict[str, _LoweredProgram] = {}
        self._relower_programs()

    def _relower_programs(self) -> None:
        self._programs = {
            prog.name: self._lower_program(prog) for prog in self.manifest.programs
        }
        self._prefill_program = self._programs["prefill"]
        self._decode_program = self._programs["decode"]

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
        _already_verified: bool = False,
    ) -> tuple[ManifestModel, WeightLoadReport]:
        pkg_root = Path(package_root)
        if not pkg_root.is_dir():
            pkg_root = pkg_root.parent
        if not _already_verified:
            manifest, _report = verify_manifest(
                manifest, pkg_root, check_weights=True
            )
        from megainfer.contracts.geometry import read_safetensors_shapes

        raw_shapes = read_safetensors_shapes(pkg_root)
        int4_targets: set[str] = set()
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
        )
        load_report = model.load_weights(pkg_root)
        model._attach_multimodal_towers(pkg_root)
        if enable_mtp:
            from megainfer.manifest.mtp import ManifestMultiTokenPredictor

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
        from megainfer.contracts.multimodal import MultimodalGeometry

        mm = MultimodalGeometry.from_checkpoint(
            pkg_root, text_hidden_size=self.manifest.metadata.hidden_size
        )
        if mm is None or not mm.is_multimodal:
            return
        from megainfer.contracts.multimodal_modules import (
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

        if self.vision_tower is not None or self.audio_tower is not None:
            self.multimodal_geometry = mm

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
        return self.vision_tower.encode_images(pixel_values, grid_thw)

    def encode_audios(
        self,
        input_features: tensorplay.Tensor,
        feature_lengths: Sequence[int],
    ) -> tuple[tensorplay.Tensor, tuple[int, ...]]:
        if self.audio_tower is None:
            raise ManifestError("loaded manifest model has no audio tower")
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
        """Expose dense projection geometry for ``LoRAManager.bind_model``."""

        meta = self.manifest.metadata
        if meta.num_experts > 0:
            return None
        geometry: dict[int, dict[str, tuple[int, int, int]]] = {}
        for i in range(meta.num_layers):
            lp = f"layers.{i}"
            qkv_d = self._linear_dims(f"{lp}.self_attn.qkv.weight")
            o_d = self._linear_dims(f"{lp}.self_attn.o_proj.weight")
            gu_d = self._linear_dims(f"{lp}.mlp.gate_up.weight")
            d_d = self._linear_dims(f"{lp}.mlp.down_proj.weight")
            if qkv_d is None or o_d is None or gu_d is None or d_d is None:
                return None
            geometry[i] = {
                "qkv_proj": (qkv_d[0], qkv_d[1], 3 * max_rank),
                "o_proj": (o_d[0], o_d[1], max_rank),
                "gate_up_proj": (gu_d[0], gu_d[1], 2 * max_rank),
                "down_proj": (d_d[0], d_d[1], max_rank),
            }
        return geometry

    def bind_lora(self, lora_state: Any) -> None:
        """Bind a ``LoRAState`` and re-lower linear launch ops with LoRA hooks."""

        self._lora = lora_state
        self._relower_programs()

    def configure_moe_workspace(self, max_batched_tokens: int) -> int:
        meta = self.manifest.metadata
        if not self.kernel_policy.use_triton or meta.num_experts <= 0:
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
            k_w = meta.linear_num_key_heads * meta.linear_key_head_dim
            v_w = meta.linear_num_value_heads * meta.linear_value_head_dim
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
                        if kind in {"qkv", "gate_up_dim0", "col_dim0", "experts_gate_up_dim1"}:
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

        def _consume(name: str, tensor: tensorplay.Tensor) -> None:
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
                fp8_w = pending_fp8.pop(base, None)
                if fp8_w is not None:
                    deq = _dequantize_fp8_blockwise(
                        fp8_w, tensor, device=self.device, dtype=self.dtype
                    )
                    _apply_tensor(base, deq)
                else:
                    pending_scales[base] = tensor.detach().clone()
                return
            if "float8" in str(tensor.dtype).lower():
                scale_inv = pending_scales.pop(name, None)
                if scale_inv is not None:
                    deq = _dequantize_fp8_blockwise(
                        tensor, scale_inv, device=self.device, dtype=self.dtype
                    )
                    _apply_tensor(name, deq)
                else:
                    pending_fp8[name] = tensor.detach().clone()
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
        if not partial:
            expected_targets = (
                len(identity_targets)
                + len(expected_slice_counts)
                + len(staged_decls)
                + len(int4_only_targets)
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

    def _lower_program(self, program: ProgramDecl) -> _LoweredProgram:
        slot_index = {
            buf.name: idx for idx, buf in enumerate(self.manifest.buffers)
        }
        steps = tuple(self._lower_call(call, slot_index) for call in program.calls)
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
                    layer_end_step[current_layer] = call_idx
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
            hidden_slot=hidden_slot,
            aux_tap_count=aux_tap_count,
            aux_tap_by_step=aux_tap_by_step,
        )

    def _lower_call(
        self,
        call: ProgramCall,
        slot_index: dict[str, int],
    ) -> _LaunchStep:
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
                    fn = (
                        lambda batch, cache, x, _ns=norm_shape, _w=weight, _e=eps: F.rms_norm(
                            x, _ns, _w, _e
                        )
                    )
        elif call.op == "fused_add_rms_norm":
            weight = bound_weights[0]
            eps = float(attrs.get("eps", self.manifest.metadata.rms_norm_eps))
            if self.kernel_policy.use_triton:
                fused_fn = core.fused_add_rms_norm
                fn = lambda batch, cache, x, res, _w=weight, _e=eps, _f=fused_fn: _f(
                    x, res, _w, _e
                )
            else:
                norm_shape = (int(weight.shape[-1]),)

                def _portable_fused(
                    batch: ExecutionBatch,
                    cache: PagedKVCache,
                    x: tensorplay.Tensor,
                    res: tensorplay.Tensor,
                    _ns=norm_shape,
                    _w=weight,
                    _e=eps,
                ) -> tuple[tensorplay.Tensor, tensorplay.Tensor]:
                    updated = res + x
                    return F.rms_norm(updated, _ns, _w, _e), updated

                fn = _portable_fused
        elif call.op == "linear":
            weight = bound_weights[0]
            bias = bound_weights[1] if len(bound_weights) > 1 else None
            int4_mod = self._int4_linear_for(call.weights[0])
            linear_fn = core.linear
            lora_binding = self._resolve_lora_linear_target(call.weights[0])
            needs_tp_reduce = (
                self.tp_size > 1 and _tp_shard_kind(call.weights[0]) == "row_dim1"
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
            elif bias is None:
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
            if kind in {"gelu_pytorch_tanh", "gelu_new", "gelu_fast"}:
                fn = lambda batch, cache, x: F.gelu(x, approximate="tanh")
            elif kind == "gelu":
                fn = lambda batch, cache, x: F.gelu(x, approximate="none")
            elif kind == "relu":
                fn = lambda batch, cache, x: F.relu(x)
            else:
                fn = lambda batch, cache, x: F.silu(x)
        elif call.op == "paged_attention":
            layer_idx = int(attrs["layer_index"])
            head_dim = int(attrs["head_dim"])
            sliding_window = int(attrs.get("sliding_window", 0))
            sinks_w = bound_weights[0] if bound_weights else None
            scale = (
                self.manifest.metadata.attention_multiplier
                or (head_dim**-0.5)
            )
            paged_decode = core.paged_decode_attention
            paged_prefill = core.paged_prefill_attention

            def _run_attn(
                batch: ExecutionBatch,
                cache: PagedKVCache,
                query: tensorplay.Tensor,
                _li=layer_idx,
                _sc=scale,
                _sw=sliding_window,
                _sk=sinks_w,
                _pd=paged_decode,
                _pp=paged_prefill,
            ) -> tensorplay.Tensor:
                kv_arena = cache.kv if hasattr(cache, "kv") else cache
                k_cache, v_cache = kv_arena.layer(_li)
                if _sw > 0 or _sk is not None:
                    out = _mixed_attention_portable(
                        query,
                        k_cache,
                        v_cache,
                        batch,
                        scale=_sc,
                        sliding_window=_sw,
                        sinks=_sk,
                    )
                elif batch.all_decode:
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

            fn = _run_attn
        elif call.op == "silu_mul":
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
            scoring_func = str(attrs.get("scoring_func", "softmax")).lower()
            route_scale = float(attrs.get("routed_scaling_factor", 1.0))
            swiglu_limit = float(attrs.get("swiglu_limit", 0.0))
            swiglu_alpha = float(attrs.get("swiglu_alpha", 1.702))
            use_portable_moe = (
                not self.kernel_policy.use_triton
                or router_bias is not None
                or gate_up_bias is not None
                or swiglu_limit > 0.0
            )
            gu_int4 = self._int4_moe_weights.get(call.weights[1])
            dn_int4 = self._int4_moe_weights.get(call.weights[2])
            if gu_int4 is not None and dn_int4 is not None:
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
                                use_gelu=(
                                    self.manifest.metadata.hidden_act
                                    in {"gelu", "gelu_pytorch_tanh", "gelu_new", "gelu_fast"}
                                ),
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
                        if self.tp_size > 1:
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
                        if self.tp_size > 1:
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
                    if self.tp_size > 1:
                        self._all_reduce(out)
                    return out

                fn = _run_triton_moe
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
                    )
                    out = out * _rs if _rs != 1.0 else out
                    if self.tp_size > 1:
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
                gdn_li = int(attrs.get("layer_index", 0))
                n_kh = int(attrs["num_key_heads"])
                n_vh = int(attrs["num_value_heads"])
                k_hd = int(attrs["key_head_dim"])
                v_hd = int(attrs["value_head_dim"])
                conv_k = int(attrs.get("conv_kernel_dim", 4))
                gdn_eps = float(attrs.get("eps", self.manifest.metadata.rms_norm_eps))
                k_width = n_kh * k_hd
                v_width = n_vh * v_hd
                conv_width = 2 * k_width + v_width
                key_repeat = n_vh // n_kh
                gdn_scale = k_hd**-0.5
                use_triton_gdn = self.kernel_policy.use_triton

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

                def _run_gdn(
                    batch: ExecutionBatch,
                    cache: Any,
                    x: tensorplay.Tensor,
                    _li=gdn_li,
                    _qkvz=qkvz_w,
                    _ba=ba_w,
                    _cw=conv_w,
                    _al=a_log,
                    _db=dt_bias,
                    _nw=gdn_norm_w,
                    _ow=out_w,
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
                ) -> tensorplay.Tensor:
                    state_indices = batch.gdn_state_indices
                    if state_indices is None or not hasattr(cache, "gdn"):
                        raise ManifestError("GDN layer requires HybridCache with gdn_state_indices")
                    qkvz = F.linear(x, _qkvz)
                    ba = F.linear(x, _ba)
                    mixed_qkv, z = qkvz.split((_cwid, _vwid), dim=-1)
                    b, a = ba.chunk(2, dim=-1)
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
                            gdn_core, z.view(int(x.shape[0]), _nvh, _vhd), _nw, _eps
                        ).reshape(int(x.shape[0]), _vwid)
                    else:
                        nf = gdn_core.reshape(-1, _vhd).float()
                        nf = nf * tensorplay.rsqrt(nf.square().mean(dim=-1, keepdim=True) + _eps)
                        nf = nf * _nw.float()
                        gated = (nf * F.silu(z.reshape(-1, _vhd).float())).to(x.dtype).reshape(
                            int(x.shape[0]), _vwid
                        )
                    return F.linear(gated, _ow)

                fn = _run_gdn
            else:
                fn = lambda batch, cache, q, k, v, g, b: _portable_gated_delta_net(
                    q, k, v, g, b
                )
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
                return hidden.index_select(0, batch.sample_indices)

            fn = _run_sample
        elif call.op == "all_reduce":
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

    def forward(
        self,
        batch: ExecutionBatch,
        cache: PagedKVCache,
    ) -> tensorplay.Tensor:
        program = self._decode_program if batch.all_decode else self._prefill_program
        slots: list[Any] = [None] * program.num_slots
        slots[program.input_slot] = batch.input_ids
        if not program.aux_tap_by_step:
            for step in program.steps:
                args = tuple(slots[idx] for idx in step.in_slots)
                result = step.fn(batch, cache, *args)
                if len(step.out_slots) == 1:
                    slots[step.out_slots[0]] = result
                else:
                    for idx, value in zip(step.out_slots, result, strict=True):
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
    ) -> None:
        self.model = model
        self.manifest = model.manifest
        self.page_size = page_size
        self.cache = PagedKVCache(
            num_layers=model.num_kv_cache_layers,
            num_pages=max_pages,
            page_size=page_size,
            num_kv_heads=model.config.num_key_value_heads,
            head_dim=model.config.head_dim,
            dtype=model.dtype,
            device=model.device,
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

    @tensorplay.inference_mode()
    def forward(
        self,
        batch: ExecutionBatch,
        cache: PagedKVCache | None = None,
    ) -> tensorplay.Tensor:
        return self.model(batch, cache or self.cache)


__all__ = ["ManifestModel", "ManifestRuntime"]
