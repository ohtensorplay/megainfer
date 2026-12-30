from __future__ import annotations

import tensorplay
import tensorplay.nn.functional as F

from megainfer.kernels import ops as kernel_ops
from megainfer.kernels.ops import (
    GroupedMoEWorkspace,
    KernelPolicy,
)

_PORTABLE_POLICY = KernelPolicy(use_triton=False)


def rms_norm(
    x: tensorplay.Tensor,
    weight: tensorplay.Tensor,
    eps: float,
) -> tensorplay.Tensor:
    return kernel_ops.rms_norm(x, weight, eps, policy=_PORTABLE_POLICY)


def fused_add_rms_norm(
    x: tensorplay.Tensor,
    residual: tensorplay.Tensor,
    weight: tensorplay.Tensor,
    eps: float,
) -> tuple[tensorplay.Tensor, tensorplay.Tensor]:
    return kernel_ops.fused_add_rms_norm(
        x, residual, weight, eps, policy=_PORTABLE_POLICY
    )


def offset_rms_norm(
    x: tensorplay.Tensor,
    weight: tensorplay.Tensor,
    eps: float,
) -> tensorplay.Tensor:
    return kernel_ops.offset_rms_norm(x, weight, eps, policy=_PORTABLE_POLICY)


def fused_add_offset_rms_norm(
    x: tensorplay.Tensor,
    residual: tensorplay.Tensor,
    weight: tensorplay.Tensor,
    eps: float,
) -> tuple[tensorplay.Tensor, tensorplay.Tensor]:
    return kernel_ops.fused_add_offset_rms_norm(
        x, residual, weight, eps, policy=_PORTABLE_POLICY
    )


def silu_and_mul(gate_up: tensorplay.Tensor) -> tensorplay.Tensor:
    return kernel_ops.silu_and_mul(gate_up, policy=_PORTABLE_POLICY)


def paged_decode_attention(
    query: tensorplay.Tensor,
    key_cache: tensorplay.Tensor,
    value_cache: tensorplay.Tensor,
    block_tables: tensorplay.Tensor,
    sequence_lengths: tensorplay.Tensor,
    page_size: int,
    *,
    seqused_k_host: tuple[int, ...] | None = None,
) -> tensorplay.Tensor:
    return kernel_ops.paged_decode_attention(
        query,
        key_cache,
        value_cache,
        block_tables,
        sequence_lengths,
        page_size,
        seqused_k_host=seqused_k_host,
        policy=_PORTABLE_POLICY,
    )


def fused_qkv_norm_rope_cache_write(
    qkv: tensorplay.Tensor,
    q_norm_weight: tensorplay.Tensor,
    k_norm_weight: tensorplay.Tensor,
    eps: float,
    positions: tensorplay.Tensor,
    slot_mapping: tensorplay.Tensor,
    cos_cache: tensorplay.Tensor,
    sin_cache: tensorplay.Tensor,
    key_cache: tensorplay.Tensor,
    value_cache: tensorplay.Tensor,
    active: tensorplay.Tensor,
    *,
    num_query_heads: int,
    num_kv_heads: int,
) -> tensorplay.Tensor:
    return kernel_ops.fused_qkv_norm_rope_cache_write(
        qkv,
        q_norm_weight,
        k_norm_weight,
        eps,
        positions,
        slot_mapping,
        cos_cache,
        sin_cache,
        key_cache,
        value_cache,
        active,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        policy=_PORTABLE_POLICY,
    )


def moe_top1(
    router_logits: tensorplay.Tensor,
    *,
    normalize: bool,
    output: tuple[tensorplay.Tensor, tensorplay.Tensor] | None = None,
) -> tuple[tensorplay.Tensor, tensorplay.Tensor]:
    return kernel_ops.moe_top1(
        router_logits,
        normalize=normalize,
        policy=_PORTABLE_POLICY,
        output=output,
    )


def moe_top1_from_hidden(
    hidden_states: tensorplay.Tensor,
    gate_weight: tensorplay.Tensor,
    *,
    normalize: bool,
    output: tuple[tensorplay.Tensor, tensorplay.Tensor] | None = None,
) -> tuple[tensorplay.Tensor, tensorplay.Tensor]:
    return kernel_ops.moe_top1_from_hidden(
        hidden_states,
        gate_weight,
        normalize=normalize,
        policy=_PORTABLE_POLICY,
        output=output,
    )


def routed_moe_grouped(
    hidden_states: tensorplay.Tensor,
    gate_up_weight: tensorplay.Tensor,
    down_weight: tensorplay.Tensor,
    topk_ids: tensorplay.Tensor,
    topk_weights: tensorplay.Tensor,
    *,
    workspace: GroupedMoEWorkspace | None = None,
) -> tensorplay.Tensor:
    return kernel_ops.routed_moe_grouped_tensorcore(
        hidden_states,
        gate_up_weight,
        down_weight,
        topk_ids,
        topk_weights,
        policy=_PORTABLE_POLICY,
        workspace=workspace,
    )


def routed_moe_grouped_from_hidden(
    hidden_states: tensorplay.Tensor,
    router_weight: tensorplay.Tensor,
    gate_up_weight: tensorplay.Tensor,
    down_weight: tensorplay.Tensor,
    *,
    normalize: bool,
    workspace: GroupedMoEWorkspace | None = None,
) -> tensorplay.Tensor:
    topk_weights, topk_ids = moe_top1(
        F.linear(hidden_states, router_weight),
        normalize=normalize,
    )
    return routed_moe_grouped(
        hidden_states,
        gate_up_weight,
        down_weight,
        topk_ids,
        topk_weights,
        workspace=workspace,
    )


__all__ = [
    "fused_add_offset_rms_norm",
    "fused_add_rms_norm",
    "fused_qkv_norm_rope_cache_write",
    "moe_top1",
    "moe_top1_from_hidden",
    "offset_rms_norm",
    "paged_decode_attention",
    "rms_norm",
    "routed_moe_grouped",
    "routed_moe_grouped_from_hidden",
    "silu_and_mul",
]
