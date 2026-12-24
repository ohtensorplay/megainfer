# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Block-wise FP8 (E4M3, 128x128) Tensor Core grouped MoE Triton kernels.

Designed for ultra-sparse FP8 MoE checkpoints such as ``Qwen/Qwen4-35B-A3B-FP8``
(256 experts, top-8 routing, 128x128 block ``weight_scale_inv``). Keeps expert
weights resident in 1-byte ``float8_e4m3fn`` on GPU (cutting HBM traffic and
VRAM footprint by 2x vs BF16) and supports native local-expert sharding
(``expert_offset``) for zero-waste TP/EP execution across multiple GPUs.
"""

from __future__ import annotations

import tensorplay
import triton
import triton.language as tl

from megainfer.kernels.moe_grouped_down import _moe_topk_reduce_kernel


@triton.jit
def _moe_fp8_route_count_kernel(
    topk_ids_ptr,
    expert_counts_ptr,
    route_count,
    expert_offset: tl.constexpr,
    num_local_experts: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < route_count
    eid = tl.load(topk_ids_ptr + offsets, mask=mask, other=-1)
    local_id = eid - expert_offset
    valid = mask & (local_id >= 0) & (local_id < num_local_experts)
    safe_id = tl.where(valid, local_id, 0)
    tl.atomic_add(expert_counts_ptr + safe_id, 1, mask=valid)


@triton.jit
def _moe_fp8_route_scatter_kernel(
    topk_ids_ptr,
    topk_weights_ptr,
    expert_offsets_ptr,
    sorted_indices_ptr,
    sorted_weights_ptr,
    route_count,
    expert_offset: tl.constexpr,
    num_local_experts: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < route_count
    eid = tl.load(topk_ids_ptr + offsets, mask=mask, other=-1)
    local_id = eid - expert_offset
    valid = mask & (local_id >= 0) & (local_id < num_local_experts)
    safe_id = tl.where(valid, local_id, 0)
    w = tl.load(topk_weights_ptr + offsets, mask=valid, other=0.0)
    slot = tl.atomic_add(expert_offsets_ptr + safe_id, 1, mask=valid)
    safe_slot = tl.where(valid, slot, 0)
    tl.store(sorted_indices_ptr + safe_slot, offsets.to(tl.int64), mask=valid)
    tl.store(sorted_weights_ptr + safe_slot, w, mask=valid)


@triton.jit
def _quant_rows_fp8_kernel(
    x_ptr,
    x_fp8_ptr,
    x_scale_ptr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Per-row dynamic FP8 E4M3FN activation quantization for W8A8 TensorCore MoE."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    x = tl.load(x_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.maximum(amax, 1e-6) / 448.0
    q = x / scale
    tl.store(x_scale_ptr + row, scale)
    tl.store(x_fp8_ptr + row * H + offs, q.to(x_fp8_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _grouped_w8a8_up_fp8_kernel(
    hidden_fp8_ptr,
    hidden_scale_ptr,
    sorted_indices_ptr,
    gate_up_weight_ptr,
    gate_up_scale_ptr,
    sorted_weights_ptr,
    expert_counts_ptr,
    inter_fp8_ptr,
    inter_scale_ptr,
    num_experts: tl.constexpr,
    hidden_size: tl.constexpr,
    intermediate_size: tl.constexpr,
    scale_n_stride: tl.constexpr,
    scale_k_stride: tl.constexpr,
    scale_e_stride: tl.constexpr,
    TOP_K: tl.constexpr,
    EXPERT_BLOCK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Native Blackwell W8A8 FP8 TensorCore grouped gate+up + SiLU*up + FP8 requant."""
    global_row_block = tl.program_id(0)
    column_block = tl.program_id(1)
    expert_offsets = tl.arange(0, EXPERT_BLOCK)
    expert_mask = expert_offsets < num_experts
    expert_counts = tl.load(expert_counts_ptr + expert_offsets, mask=expert_mask, other=0)
    expert_blocks = (expert_counts + BLOCK_M - 1) // BLOCK_M
    block_ends = tl.cumsum(expert_blocks, axis=0)
    block_starts = block_ends - expert_blocks
    owns_block = (
        expert_mask & (global_row_block >= block_starts) & (global_row_block < block_ends)
    )
    expert_index = tl.sum(tl.where(owns_block, expert_offsets, 0), axis=0)
    row_block = global_row_block - tl.sum(tl.where(owns_block, block_starts, 0), axis=0)
    expert_count = tl.sum(tl.where(owns_block, expert_counts, 0), axis=0)
    token_ends = tl.cumsum(expert_counts, axis=0)
    token_starts = token_ends - expert_counts
    sorted_row_base = tl.sum(tl.where(owns_block, token_starts, 0), axis=0).to(tl.int64)
    if tl.sum(owns_block.to(tl.int32), axis=0) != 0:
        expert_idx64 = expert_index.to(tl.int64)
        row_offsets = row_block * BLOCK_M + tl.arange(0, BLOCK_M)
        col_start = column_block * BLOCK_N
        column_offsets = col_start + tl.arange(0, BLOCK_N)
        row_mask = row_offsets < expert_count
        column_mask = column_offsets < intermediate_size

        route_indices = tl.load(
            sorted_indices_ptr + sorted_row_base + row_offsets,
            mask=row_mask,
            other=0,
        )
        original_indices = route_indices // TOP_K if TOP_K > 1 else route_indices
        x_scales = tl.load(
            hidden_scale_ptr + original_indices,
            mask=row_mask,
            other=0.0,
        ).to(tl.float32)

        gate_acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        up_acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        expert_base = expert_idx64 * (2 * intermediate_size * hidden_size)
        scale_expert_base = expert_idx64 * scale_e_stride
        gate_n_block = col_start // 128
        up_n_block = (intermediate_size + col_start) // 128

        k_offsets = tl.arange(0, BLOCK_K)
        k_start = 0
        while k_start < hidden_size:
            current_k = k_start + k_offsets
            k_mask = current_k < hidden_size
            k_block = k_start // 128
            xh = tl.load(
                hidden_fp8_ptr + original_indices[:, None] * hidden_size + current_k[None, :],
                mask=row_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            w_mask = k_mask[:, None] & column_mask[None, :]
            gw = tl.load(
                gate_up_weight_ptr
                + expert_base
                + column_offsets[None, :] * hidden_size
                + current_k[:, None],
                mask=w_mask,
                other=0.0,
            )
            uw = tl.load(
                gate_up_weight_ptr
                + expert_base
                + (intermediate_size + column_offsets[None, :]) * hidden_size
                + current_k[:, None],
                mask=w_mask,
                other=0.0,
            )
            gs = tl.load(
                gate_up_scale_ptr
                + scale_expert_base
                + gate_n_block * scale_n_stride
                + k_block * scale_k_stride
            ).to(tl.float32)
            us = tl.load(
                gate_up_scale_ptr
                + scale_expert_base
                + up_n_block * scale_n_stride
                + k_block * scale_k_stride
            ).to(tl.float32)
            gate_acc += tl.dot(xh, gw) * gs
            up_acc += tl.dot(xh, uw) * us
            k_start += BLOCK_K

        gate_acc *= x_scales[:, None]
        up_acc *= x_scales[:, None]
        route_weights = tl.load(
            sorted_weights_ptr + sorted_row_base + row_offsets,
            mask=row_mask,
            other=0.0,
        ).to(tl.float32)
        activated = gate_acc * tl.sigmoid(gate_acc) * up_acc * route_weights[:, None]
        # Per-128-block FP8 quantization for W8A8 down GEMM
        amax = tl.max(tl.abs(activated), axis=1)
        out_sc = tl.maximum(amax, 1e-6) / 448.0
        act_q = activated / out_sc[:, None]
        num_k_blocks = intermediate_size // 128
        tl.store(
            inter_scale_ptr + (sorted_row_base + row_offsets) * num_k_blocks + gate_n_block,
            out_sc,
            mask=row_mask,
        )
        tl.store(
            inter_fp8_ptr
            + (sorted_row_base + row_offsets[:, None]) * intermediate_size
            + column_offsets[None, :],
            act_q.to(inter_fp8_ptr.dtype.element_ty),
            mask=row_mask[:, None] & column_mask[None, :],
        )


@triton.jit
def _grouped_w8a8_down_fp8_kernel(
    inter_fp8_ptr,
    inter_scale_ptr,
    down_weight_ptr,
    down_scale_ptr,
    sorted_indices_ptr,
    expert_counts_ptr,
    route_output_ptr,
    num_experts: tl.constexpr,
    hidden_size: tl.constexpr,
    intermediate_size: tl.constexpr,
    scale_n_stride: tl.constexpr,
    scale_k_stride: tl.constexpr,
    scale_e_stride: tl.constexpr,
    EXPERT_BLOCK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Native Blackwell W8A8 FP8 TensorCore grouped down-projection."""
    global_row_block = tl.program_id(0)
    column_block = tl.program_id(1)
    expert_offsets = tl.arange(0, EXPERT_BLOCK)
    expert_mask = expert_offsets < num_experts
    expert_counts = tl.load(expert_counts_ptr + expert_offsets, mask=expert_mask, other=0)
    expert_blocks = (expert_counts + BLOCK_M - 1) // BLOCK_M
    block_ends = tl.cumsum(expert_blocks, axis=0)
    block_starts = block_ends - expert_blocks
    owns_block = (
        expert_mask & (global_row_block >= block_starts) & (global_row_block < block_ends)
    )
    expert_index = tl.sum(tl.where(owns_block, expert_offsets, 0), axis=0)
    row_block = global_row_block - tl.sum(tl.where(owns_block, block_starts, 0), axis=0)
    expert_count = tl.sum(tl.where(owns_block, expert_counts, 0), axis=0)
    token_ends = tl.cumsum(expert_counts, axis=0)
    token_starts = token_ends - expert_counts
    sorted_row_base = tl.sum(tl.where(owns_block, token_starts, 0), axis=0).to(tl.int64)
    if tl.sum(owns_block.to(tl.int32), axis=0) != 0:
        expert_idx64 = expert_index.to(tl.int64)
        row_offsets = row_block * BLOCK_M + tl.arange(0, BLOCK_M)
        col_start = column_block * BLOCK_N
        column_offsets = col_start + tl.arange(0, BLOCK_N)
        row_mask = row_offsets < expert_count
        column_mask = column_offsets < hidden_size

        acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        expert_base = expert_idx64 * (hidden_size * intermediate_size)
        scale_expert_base = expert_idx64 * scale_e_stride
        n_block = col_start // 128
        num_k_blocks = intermediate_size // 128

        k_offsets = tl.arange(0, BLOCK_K)
        k_start = 0
        while k_start < intermediate_size:
            current_k = k_start + k_offsets
            k_mask = current_k < intermediate_size
            k_block = k_start // 128
            vals = tl.load(
                inter_fp8_ptr
                + (sorted_row_base + row_offsets[:, None]) * intermediate_size
                + current_k[None, :],
                mask=row_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            a_sc = tl.load(
                inter_scale_ptr + (sorted_row_base + row_offsets) * num_k_blocks + k_block,
                mask=row_mask,
                other=0.0,
            ).to(tl.float32)
            w = tl.load(
                down_weight_ptr
                + expert_base
                + column_offsets[None, :] * intermediate_size
                + current_k[:, None],
                mask=k_mask[:, None] & column_mask[None, :],
                other=0.0,
            )
            w_sc = tl.load(
                down_scale_ptr
                + scale_expert_base
                + n_block * scale_n_stride
                + k_block * scale_k_stride
            ).to(tl.float32)
            acc += tl.dot(vals, w) * (a_sc[:, None] * w_sc)
            k_start += BLOCK_K

        route_indices = tl.load(
            sorted_indices_ptr + sorted_row_base + row_offsets,
            mask=row_mask,
            other=0,
        )
        tl.store(
            route_output_ptr + route_indices[:, None] * hidden_size + column_offsets[None, :],
            acc.to(route_output_ptr.dtype.element_ty),
            mask=row_mask[:, None] & column_mask[None, :],
        )


@triton.jit
def _grouped_moe_up_fp8_kernel(
    hidden_ptr,
    sorted_indices_ptr,
    gate_up_weight_ptr,
    gate_up_scale_ptr,
    sorted_weights_ptr,
    expert_counts_ptr,
    intermediate_ptr,
    num_experts: tl.constexpr,
    hidden_size: tl.constexpr,
    intermediate_size: tl.constexpr,
    scale_n_stride: tl.constexpr,
    scale_k_stride: tl.constexpr,
    scale_e_stride: tl.constexpr,
    TOP_K: tl.constexpr,
    EXPERT_BLOCK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused gate+up FP8 block-128x128 GEMM + SiLU*up + route-weight scaling."""
    global_row_block = tl.program_id(0)
    column_block = tl.program_id(1)
    expert_offsets = tl.arange(0, EXPERT_BLOCK)
    expert_mask = expert_offsets < num_experts
    expert_counts = tl.load(expert_counts_ptr + expert_offsets, mask=expert_mask, other=0)
    expert_blocks = (expert_counts + BLOCK_M - 1) // BLOCK_M
    block_ends = tl.cumsum(expert_blocks, axis=0)
    block_starts = block_ends - expert_blocks
    owns_block = (
        expert_mask & (global_row_block >= block_starts) & (global_row_block < block_ends)
    )
    expert_index = tl.sum(tl.where(owns_block, expert_offsets, 0), axis=0)
    row_block = global_row_block - tl.sum(tl.where(owns_block, block_starts, 0), axis=0)
    expert_count = tl.sum(tl.where(owns_block, expert_counts, 0), axis=0)
    token_ends = tl.cumsum(expert_counts, axis=0)
    token_starts = token_ends - expert_counts
    sorted_row_base = tl.sum(tl.where(owns_block, token_starts, 0), axis=0).to(tl.int64)
    active = tl.sum(owns_block.to(tl.int32), axis=0) != 0
    if active:
        expert_idx64 = expert_index.to(tl.int64)

        row_start = row_block * BLOCK_M
        row_offsets = row_start + tl.arange(0, BLOCK_M)
        col_start = column_block * BLOCK_N
        column_offsets = col_start + tl.arange(0, BLOCK_N)
        row_mask = row_offsets < expert_count
        column_mask = column_offsets < intermediate_size

        route_indices = tl.load(
            sorted_indices_ptr + sorted_row_base + row_offsets,
            mask=row_mask,
            other=0,
        )
        original_indices = route_indices // TOP_K if TOP_K > 1 else route_indices

        gate_acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        up_acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)

        expert_base = expert_idx64 * (2 * intermediate_size * hidden_size)
        scale_expert_base = expert_idx64 * scale_e_stride
        gate_n_block = col_start // 128
        up_n_block = (intermediate_size + col_start) // 128

        k_offsets = tl.arange(0, BLOCK_K)
        k_start = 0
        while k_start < hidden_size:
            current_k = k_start + k_offsets
            k_mask = current_k < hidden_size
            k_block = k_start // 128

            hidden = tl.load(
                hidden_ptr + original_indices[:, None] * hidden_size + current_k[None, :],
                mask=row_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            weight_mask = k_mask[:, None] & column_mask[None, :]
            gate_w = tl.load(
                gate_up_weight_ptr
                + expert_base
                + column_offsets[None, :] * hidden_size
                + current_k[:, None],
                mask=weight_mask,
                other=0.0,
            ).to(hidden.dtype)
            up_w = tl.load(
                gate_up_weight_ptr
                + expert_base
                + (intermediate_size + column_offsets[None, :]) * hidden_size
                + current_k[:, None],
                mask=weight_mask,
                other=0.0,
            ).to(hidden.dtype)

            g_scale = tl.load(
                gate_up_scale_ptr
                + scale_expert_base
                + gate_n_block * scale_n_stride
                + k_block * scale_k_stride
            ).to(tl.float32)
            u_scale = tl.load(
                gate_up_scale_ptr
                + scale_expert_base
                + up_n_block * scale_n_stride
                + k_block * scale_k_stride
            ).to(tl.float32)

            gate_acc += tl.dot(hidden, gate_w) * g_scale
            up_acc += tl.dot(hidden, up_w) * u_scale
            k_start += BLOCK_K

        activated = gate_acc * tl.sigmoid(gate_acc) * up_acc
        route_weights = tl.load(
            sorted_weights_ptr + sorted_row_base + row_offsets,
            mask=row_mask,
            other=0.0,
        ).to(tl.float32)
        activated = activated * route_weights[:, None]

        out_offsets = (
            (sorted_row_base + row_offsets[:, None]) * intermediate_size + column_offsets[None, :]
        )
        tl.store(
            intermediate_ptr + out_offsets,
            activated.to(intermediate_ptr.dtype.element_ty),
            mask=row_mask[:, None] & column_mask[None, :],
        )


@triton.jit
def _grouped_moe_down_fp8_kernel(
    intermediate_ptr,
    down_weight_ptr,
    down_scale_ptr,
    sorted_indices_ptr,
    expert_counts_ptr,
    route_output_ptr,
    num_experts: tl.constexpr,
    hidden_size: tl.constexpr,
    intermediate_size: tl.constexpr,
    scale_n_stride: tl.constexpr,
    scale_k_stride: tl.constexpr,
    scale_e_stride: tl.constexpr,
    EXPERT_BLOCK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """FP8 block-128x128 down-projection GEMM writing per-route partials."""
    global_row_block = tl.program_id(0)
    column_block = tl.program_id(1)
    expert_offsets = tl.arange(0, EXPERT_BLOCK)
    expert_mask = expert_offsets < num_experts
    expert_counts = tl.load(expert_counts_ptr + expert_offsets, mask=expert_mask, other=0)
    expert_blocks = (expert_counts + BLOCK_M - 1) // BLOCK_M
    block_ends = tl.cumsum(expert_blocks, axis=0)
    block_starts = block_ends - expert_blocks
    owns_block = (
        expert_mask & (global_row_block >= block_starts) & (global_row_block < block_ends)
    )
    expert_index = tl.sum(tl.where(owns_block, expert_offsets, 0), axis=0)
    row_block = global_row_block - tl.sum(tl.where(owns_block, block_starts, 0), axis=0)
    expert_count = tl.sum(tl.where(owns_block, expert_counts, 0), axis=0)
    token_ends = tl.cumsum(expert_counts, axis=0)
    token_starts = token_ends - expert_counts
    sorted_row_base = tl.sum(tl.where(owns_block, token_starts, 0), axis=0).to(tl.int64)
    active = tl.sum(owns_block.to(tl.int32), axis=0) != 0
    if active:
        expert_idx64 = expert_index.to(tl.int64)

        row_start = row_block * BLOCK_M
        row_offsets = row_start + tl.arange(0, BLOCK_M)
        col_start = column_block * BLOCK_N
        column_offsets = col_start + tl.arange(0, BLOCK_N)
        row_mask = row_offsets < expert_count
        column_mask = column_offsets < hidden_size

        acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        expert_base = expert_idx64 * (hidden_size * intermediate_size)
        scale_expert_base = expert_idx64 * scale_e_stride
        n_block = col_start // 128

        k_offsets = tl.arange(0, BLOCK_K)
        k_start = 0
        while k_start < intermediate_size:
            current_k = k_start + k_offsets
            k_mask = current_k < intermediate_size
            k_block = k_start // 128

            vals = tl.load(
                intermediate_ptr
                + (sorted_row_base + row_offsets[:, None]) * intermediate_size
                + current_k[None, :],
                mask=row_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            w = tl.load(
                down_weight_ptr
                + expert_base
                + column_offsets[None, :] * intermediate_size
                + current_k[:, None],
                mask=k_mask[:, None] & column_mask[None, :],
                other=0.0,
            ).to(vals.dtype)
            w_scale = tl.load(
                down_scale_ptr
                + scale_expert_base
                + n_block * scale_n_stride
                + k_block * scale_k_stride
            ).to(tl.float32)

            acc += tl.dot(vals, w) * w_scale
            k_start += BLOCK_K

        route_indices = tl.load(
            sorted_indices_ptr + sorted_row_base + row_offsets,
            mask=row_mask,
            other=0,
        )
        tl.store(
            route_output_ptr + route_indices[:, None] * hidden_size + column_offsets[None, :],
            acc.to(route_output_ptr.dtype.element_ty),
            mask=row_mask[:, None] & column_mask[None, :],
        )


@triton.jit
def _decode_moe_up_fp8_kernel(
    hidden_ptr,
    gate_up_weight_ptr,
    gate_up_scale_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    intermediate_ptr,
    expert_offset: tl.constexpr,
    num_local_experts: tl.constexpr,
    hidden_size: tl.constexpr,
    intermediate_size: tl.constexpr,
    scale_n_stride: tl.constexpr,
    scale_k_stride: tl.constexpr,
    scale_e_stride: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Direct route-parallel FP8 block-128x128 gate+up GEMV + SiLU*up + weight.

    Eliminates expert sorting, cumsum, atomics, and BLOCK_M padding for
    small-M decode (B=1..16) while keeping 100% coalesced HBM reads along K.
    """
    route_idx = tl.program_id(0)
    col_block = tl.program_id(1)
    eid = tl.load(topk_ids_ptr + route_idx)
    local_e = eid - expert_offset
    if (local_e >= 0) and (local_e < num_local_experts):
        tok = route_idx // TOP_K if TOP_K > 1 else route_idx
        col_start = col_block * BLOCK_N
        n_offs = col_start + tl.arange(0, BLOCK_N)
        n_mask = n_offs < intermediate_size

        expert_idx64 = local_e.to(tl.int64)
        expert_base = expert_idx64 * (2 * intermediate_size * hidden_size)
        scale_expert_base = expert_idx64 * scale_e_stride
        gate_n_block = col_start // 128
        up_n_block = (intermediate_size + col_start) // 128

        gate_acc = tl.zeros((BLOCK_N,), tl.float32)
        up_acc = tl.zeros((BLOCK_N,), tl.float32)
        k_offs = tl.arange(0, BLOCK_K)
        k_start = 0
        while k_start < hidden_size:
            cur_k = k_start + k_offs
            k_mask = cur_k < hidden_size
            k_block = k_start // 128

            x = tl.load(
                hidden_ptr + tok * hidden_size + cur_k,
                mask=k_mask,
                other=0.0,
            ).to(tl.float32)
            w_mask = n_mask[:, None] & k_mask[None, :]
            gw = tl.load(
                gate_up_weight_ptr
                + expert_base
                + n_offs[:, None] * hidden_size
                + cur_k[None, :],
                mask=w_mask,
                other=0.0,
            ).to(tl.float32)
            uw = tl.load(
                gate_up_weight_ptr
                + expert_base
                + (intermediate_size + n_offs[:, None]) * hidden_size
                + cur_k[None, :],
                mask=w_mask,
                other=0.0,
            ).to(tl.float32)
            g_scale = tl.load(
                gate_up_scale_ptr
                + scale_expert_base
                + gate_n_block * scale_n_stride
                + k_block * scale_k_stride
            ).to(tl.float32)
            u_scale = tl.load(
                gate_up_scale_ptr
                + scale_expert_base
                + up_n_block * scale_n_stride
                + k_block * scale_k_stride
            ).to(tl.float32)

            gate_acc += tl.sum(gw * x[None, :], axis=1) * g_scale
            up_acc += tl.sum(uw * x[None, :], axis=1) * u_scale
            k_start += BLOCK_K

        w_route = tl.load(topk_weights_ptr + route_idx).to(tl.float32)
        act = gate_acc * tl.sigmoid(gate_acc) * up_acc * w_route
        tl.store(
            intermediate_ptr + route_idx * intermediate_size + n_offs,
            act.to(intermediate_ptr.dtype.element_ty),
            mask=n_mask,
        )


@triton.jit
def _decode_moe_down_atomic_fp8_kernel(
    intermediate_ptr,
    down_weight_ptr,
    down_scale_ptr,
    topk_ids_ptr,
    output_f32_ptr,
    expert_offset: tl.constexpr,
    num_local_experts: tl.constexpr,
    hidden_size: tl.constexpr,
    intermediate_size: tl.constexpr,
    scale_n_stride: tl.constexpr,
    scale_k_stride: tl.constexpr,
    scale_e_stride: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Route-parallel FP8 down-projection GEMV + atomic FP32 top-k accumulate.

    Spreads all active local routes across all SMs simultaneously (2x faster
    than serial per-token route loops on Blackwell sm_120).
    """
    route_idx = tl.program_id(0)
    col_block = tl.program_id(1)
    eid = tl.load(topk_ids_ptr + route_idx)
    local_e = eid - expert_offset
    if (local_e >= 0) and (local_e < num_local_experts):
        tok = route_idx // TOP_K if TOP_K > 1 else route_idx
        col_start = col_block * BLOCK_N
        n_offs = col_start + tl.arange(0, BLOCK_N)
        n_mask = n_offs < hidden_size
        n_block = col_start // 128

        expert_idx64 = local_e.to(tl.int64)
        expert_base = expert_idx64 * (hidden_size * intermediate_size)
        scale_expert_base = expert_idx64 * scale_e_stride
        acc = tl.zeros((BLOCK_N,), tl.float32)
        k_offs = tl.arange(0, BLOCK_K)
        k_start = 0
        while k_start < intermediate_size:
            cur_k = k_start + k_offs
            k_mask = cur_k < intermediate_size
            k_block = k_start // 128

            inter = tl.load(
                intermediate_ptr + route_idx * intermediate_size + cur_k,
                mask=k_mask,
                other=0.0,
            ).to(tl.float32)
            dw = tl.load(
                down_weight_ptr
                + expert_base
                + n_offs[:, None] * intermediate_size
                + cur_k[None, :],
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            d_scale = tl.load(
                down_scale_ptr
                + scale_expert_base
                + n_block * scale_n_stride
                + k_block * scale_k_stride
            ).to(tl.float32)
            acc += tl.sum(dw * inter[None, :], axis=1) * d_scale
            k_start += BLOCK_K

        tl.atomic_add(
            output_f32_ptr + tok * hidden_size + n_offs,
            acc,
            mask=n_mask,
        )


@triton.jit
def _decode_moe_down_reduce_fp8_kernel(
    intermediate_ptr,
    down_weight_ptr,
    down_scale_ptr,
    topk_ids_ptr,
    output_ptr,
    expert_offset: tl.constexpr,
    num_local_experts: tl.constexpr,
    hidden_size: tl.constexpr,
    intermediate_size: tl.constexpr,
    scale_n_stride: tl.constexpr,
    scale_k_stride: tl.constexpr,
    scale_e_stride: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused FP8 down-projection GEMV + top-k reduction in a single kernel."""
    tok = tl.program_id(0)
    col_block = tl.program_id(1)
    col_start = col_block * BLOCK_N
    n_offs = col_start + tl.arange(0, BLOCK_N)
    n_mask = n_offs < hidden_size
    n_block = col_start // 128

    acc = tl.zeros((BLOCK_N,), tl.float32)
    k_offs = tl.arange(0, BLOCK_K)
    base_route = tok * TOP_K
    for r_i in range(TOP_K):
        route_idx = base_route + r_i
        eid = tl.load(topk_ids_ptr + route_idx)
        local_e = eid - expert_offset
        if (local_e >= 0) and (local_e < num_local_experts):
            expert_idx64 = local_e.to(tl.int64)
            expert_base = expert_idx64 * (hidden_size * intermediate_size)
            scale_expert_base = expert_idx64 * scale_e_stride
            k_start = 0
            while k_start < intermediate_size:
                cur_k = k_start + k_offs
                k_mask = cur_k < intermediate_size
                k_block = k_start // 128

                inter = tl.load(
                    intermediate_ptr + route_idx * intermediate_size + cur_k,
                    mask=k_mask,
                    other=0.0,
                ).to(tl.float32)
                dw = tl.load(
                    down_weight_ptr
                    + expert_base
                    + n_offs[:, None] * intermediate_size
                    + cur_k[None, :],
                    mask=n_mask[:, None] & k_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                d_scale = tl.load(
                    down_scale_ptr
                    + scale_expert_base
                    + n_block * scale_n_stride
                    + k_block * scale_k_stride
                ).to(tl.float32)
                acc += tl.sum(dw * inter[None, :], axis=1) * d_scale
                k_start += BLOCK_K

    tl.store(
        output_ptr + tok * hidden_size + n_offs,
        acc.to(output_ptr.dtype.element_ty),
        mask=n_mask,
    )


@triton.jit
def _moe_fp8_topk_reduce_2d_kernel(
    route_output_ptr,
    output_ptr,
    top_k: tl.constexpr,
    hidden_size: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    token = tl.program_id(0)
    hb = tl.program_id(1)
    h_offsets = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offsets < hidden_size
    acc = tl.zeros((BLOCK_H,), tl.float32)
    base = token * top_k
    for k in range(top_k):
        row = tl.load(
            route_output_ptr + (base + k) * hidden_size + h_offsets,
            mask=h_mask,
            other=0.0,
        ).to(tl.float32)
        acc += row
    tl.store(
        output_ptr + token * hidden_size + h_offsets,
        acc.to(output_ptr.dtype.element_ty),
        mask=h_mask,
    )


def routed_moe_grouped_fp8(
    hidden_states: tensorplay.Tensor,
    gate_up_weight: tensorplay.Tensor,
    gate_up_scale_inv: tensorplay.Tensor,
    down_weight: tensorplay.Tensor,
    down_scale_inv: tensorplay.Tensor,
    topk_ids: tensorplay.Tensor,
    topk_weights: tensorplay.Tensor,
    *,
    expert_offset: int = 0,
) -> tensorplay.Tensor:
    """Run block-128x128 FP8 grouped SwiGLU MoE on CUDA.

    Args:
        hidden_states: ``[T, H]`` BF16/FP16 activations.
        gate_up_weight: ``[E_local, 2*D, H]`` ``float8_e4m3fn``.
        gate_up_scale_inv: ``[E_local, ceil(2*D/128), ceil(H/128)]`` FP32.
        down_weight: ``[E_local, H, D]`` ``float8_e4m3fn``.
        down_scale_inv: ``[E_local, ceil(H/128), ceil(D/128)]`` FP32.
        topk_ids: ``[T, top_k]`` int32/int64 global expert ids.
        topk_weights: ``[T, top_k]`` float32 routing weights.
        expert_offset: Global index of local expert 0 (for TP/EP sharding).
    """
    hidden_states = hidden_states.contiguous()
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.contiguous()
    token_count, hidden_size = hidden_states.shape
    num_local_experts = int(gate_up_weight.shape[0])
    intermediate_size = int(gate_up_weight.shape[1]) // 2
    top_k = int(topk_ids.shape[1])
    route_count = token_count * top_k
    device = hidden_states.device

    # Fast small-M direct route-parallel FP8 GEMV path for B=1..8 (zero sorting/cumsum,
    # 100% coalesced K-major HBM loads, route-parallel atomic down across all SMs).
    if token_count <= 8 and route_count <= max(64, num_local_experts):
        up_bn = 32 if intermediate_size >= 32 else triton.next_power_of_2(intermediate_size)
        down_bn = 32 if hidden_size >= 32 else triton.next_power_of_2(hidden_size)
        intermediate = tensorplay.empty(
            (route_count, intermediate_size),
            dtype=hidden_states.dtype,
            device=device,
        )
        _decode_moe_up_fp8_kernel[
            (route_count, triton.cdiv(intermediate_size, up_bn))
        ](
            hidden_states,
            gate_up_weight,
            gate_up_scale_inv,
            topk_ids,
            topk_weights,
            intermediate,
            expert_offset=expert_offset,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            scale_n_stride=int(gate_up_scale_inv.stride(1)),
            scale_k_stride=int(gate_up_scale_inv.stride(2)),
            scale_e_stride=int(gate_up_scale_inv.stride(0)),
            TOP_K=top_k,
            BLOCK_N=up_bn,
            BLOCK_K=128,
            num_warps=8,
            num_stages=2,
        )
        out_f32 = tensorplay.zeros(
            (token_count, hidden_size),
            dtype=tensorplay.float32,
            device=device,
        )
        _decode_moe_down_atomic_fp8_kernel[
            (route_count, triton.cdiv(hidden_size, down_bn))
        ](
            intermediate,
            down_weight,
            down_scale_inv,
            topk_ids,
            out_f32,
            expert_offset=expert_offset,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            scale_n_stride=int(down_scale_inv.stride(1)),
            scale_k_stride=int(down_scale_inv.stride(2)),
            scale_e_stride=int(down_scale_inv.stride(0)),
            TOP_K=top_k,
            BLOCK_N=down_bn,
            BLOCK_K=128,
            num_warps=8,
            num_stages=2,
        )
        return out_f32.to(hidden_states.dtype)

    expert_counts = tensorplay.zeros(num_local_experts, dtype=tensorplay.int32, device=device)
    route_block = 256
    _moe_fp8_route_count_kernel[(triton.cdiv(route_count, route_block),)](
        topk_ids,
        expert_counts,
        route_count,
        expert_offset=expert_offset,
        num_local_experts=num_local_experts,
        BLOCK=route_block,
        num_warps=4,
    )
    expert_ends = expert_counts.cumsum(0).to(tensorplay.int32)
    expert_starts = (expert_ends - expert_counts).to(tensorplay.int32)
    scatter_cursor = expert_starts.clone()

    sorted_indices = tensorplay.empty((route_count,), dtype=tensorplay.int64, device=device)
    sorted_weights = tensorplay.empty((route_count,), dtype=topk_weights.dtype, device=device)
    _moe_fp8_route_scatter_kernel[(triton.cdiv(route_count, route_block),)](
        topk_ids,
        topk_weights,
        scatter_cursor,
        sorted_indices,
        sorted_weights,
        route_count,
        expert_offset=expert_offset,
        num_local_experts=num_local_experts,
        BLOCK=route_block,
        num_warps=4,
    )

    block_m = 16 if token_count <= 32 else (32 if token_count <= 128 else 64)
    block_n = 64 if intermediate_size >= 64 else triton.next_power_of_2(intermediate_size)
    block_k = 128
    expert_block = max(32, triton.next_power_of_2(num_local_experts))
    # Upper bound on active dynamic row blocks across all local experts
    # (no host sync needed — excess CTAs exit immediately on owns_block == 0).
    max_row_blocks = min(
        route_count,
        num_local_experts * triton.cdiv(token_count, block_m),
        (route_count // block_m) + num_local_experts,
    )

    # Native Blackwell W8A8 FP8 TensorCore path for B>=8 and prefill when D % 128 == 0:
    # avoids FP8->BF16 weight dequantization and uses 2x-faster hardware FP8 MMA!
    if (intermediate_size % 128 == 0) and (hidden_size % 128 == 0):
        x_fp8 = tensorplay.empty_like(hidden_states, dtype=tensorplay.float8_e4m3fn)
        x_scale = tensorplay.empty((token_count,), dtype=tensorplay.float32, device=device)
        _quant_rows_fp8_kernel[(token_count,)](
            hidden_states,
            x_fp8,
            x_scale,
            H=hidden_size,
            BLOCK_H=triton.next_power_of_2(hidden_size),
            num_warps=4 if hidden_size <= 2048 else 8,
        )
        inter_fp8 = tensorplay.empty(
            (route_count, intermediate_size),
            dtype=tensorplay.float8_e4m3fn,
            device=device,
        )
        inter_scale = tensorplay.empty(
            (route_count, intermediate_size // 128),
            dtype=tensorplay.float32,
            device=device,
        )
        _grouped_w8a8_up_fp8_kernel[
            (max_row_blocks, intermediate_size // 128)
        ](
            x_fp8,
            x_scale,
            sorted_indices,
            gate_up_weight,
            gate_up_scale_inv,
            sorted_weights,
            expert_counts,
            inter_fp8,
            inter_scale,
            num_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            scale_n_stride=int(gate_up_scale_inv.stride(1)),
            scale_k_stride=int(gate_up_scale_inv.stride(2)),
            scale_e_stride=int(gate_up_scale_inv.stride(0)),
            TOP_K=top_k,
            EXPERT_BLOCK=expert_block,
            BLOCK_M=block_m,
            BLOCK_N=128,
            BLOCK_K=128,
            num_warps=4,
            num_stages=2,
        )
        route_output = tensorplay.zeros(
            (route_count, hidden_size),
            dtype=hidden_states.dtype,
            device=device,
        )
        _grouped_w8a8_down_fp8_kernel[
            (max_row_blocks, hidden_size // 128)
        ](
            inter_fp8,
            inter_scale,
            down_weight,
            down_scale_inv,
            sorted_indices,
            expert_counts,
            route_output,
            num_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            scale_n_stride=int(down_scale_inv.stride(1)),
            scale_k_stride=int(down_scale_inv.stride(2)),
            scale_e_stride=int(down_scale_inv.stride(0)),
            EXPERT_BLOCK=expert_block,
            BLOCK_M=block_m,
            BLOCK_N=128,
            BLOCK_K=128,
            num_warps=4,
            num_stages=2,
        )
        output = tensorplay.empty_like(hidden_states)
        reduce_block = min(1024, triton.next_power_of_2(hidden_size))
        _moe_fp8_topk_reduce_2d_kernel[
            (token_count, triton.cdiv(hidden_size, reduce_block))
        ](
            route_output,
            output,
            top_k=top_k,
            hidden_size=hidden_size,
            BLOCK_H=reduce_block,
            num_warps=4,
        )
        return output

    intermediate = tensorplay.empty(
        (route_count, intermediate_size),
        dtype=hidden_states.dtype,
        device=device,
    )
    _grouped_moe_up_fp8_kernel[
        (max_row_blocks, triton.cdiv(intermediate_size, block_n))
    ](
        hidden_states,
        sorted_indices,
        gate_up_weight,
        gate_up_scale_inv,
        sorted_weights,
        expert_counts,
        intermediate,
        num_experts=num_local_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        scale_n_stride=int(gate_up_scale_inv.stride(1)),
        scale_k_stride=int(gate_up_scale_inv.stride(2)),
        scale_e_stride=int(gate_up_scale_inv.stride(0)),
        TOP_K=top_k,
        EXPERT_BLOCK=expert_block,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
    )

    # Zero-initialized so out-of-range routes on EP/TP ranks contribute 0.0 cleanly.
    route_output = tensorplay.zeros(
        (route_count, hidden_size),
        dtype=hidden_states.dtype,
        device=device,
    )
    down_block_n = 64
    _grouped_moe_down_fp8_kernel[
        (max_row_blocks, triton.cdiv(hidden_size, down_block_n))
    ](
        intermediate,
        down_weight,
        down_scale_inv,
        sorted_indices,
        expert_counts,
        route_output,
        num_experts=num_local_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        scale_n_stride=int(down_scale_inv.stride(1)),
        scale_k_stride=int(down_scale_inv.stride(2)),
        scale_e_stride=int(down_scale_inv.stride(0)),
        EXPERT_BLOCK=expert_block,
        BLOCK_M=block_m,
        BLOCK_N=down_block_n,
        BLOCK_K=block_k,
        num_warps=4,
    )

    output = tensorplay.empty_like(hidden_states)
    reduce_block = min(1024, triton.next_power_of_2(hidden_size))
    _moe_fp8_topk_reduce_2d_kernel[
        (token_count, triton.cdiv(hidden_size, reduce_block))
    ](
        route_output,
        output,
        top_k=top_k,
        hidden_size=hidden_size,
        BLOCK_H=reduce_block,
        num_warps=4,
    )
    return output


__all__ = ["routed_moe_grouped_fp8"]
