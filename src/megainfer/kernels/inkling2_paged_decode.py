"""Paged relative attention with a zero-value sink for Inkling-2 decode."""

from __future__ import annotations

import tensorplay
import triton
import triton.language as tl

from megainfer.kernels.kv_quant_triton import (
    load_dequant_kv,
    rht_enabled,
    rht_output,
    rht_query,
)
from megainfer.runtime.kv_quant import (
    KVQuantMode,
    dequant_kernel_kwargs,
    head_scale_tensor,
    kv_quant_of,
    kv_scale_of,
)


@triton.jit
def _attention_scores(
    query,
    keys,
    relative,
    tables,
    lengths,
    positions,
    active,
    scores,
    statistics,
    HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    CAPACITY: tl.constexpr,
    REL_EXTENT: tl.constexpr,
    WINDOW: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SPLITS: tl.constexpr,
    QUANT: tl.constexpr,
    ROUND_KV: tl.constexpr,
    key_scale,
    head_scale_k,
    stride_slot,
    stride_head,
    ss_page,
    ss_pos,
    ss_head,
    MODE: tl.constexpr,
    SCALAR_SCALE,
    GLOBAL_SCALE,
    FP8_DTYPE: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    block = tl.program_id(2)
    head_row = row * HEADS + head
    kv_head = head // (HEADS // KV_HEADS)
    length = tl.where(tl.load(active + row), tl.load(lengths + row), 0)
    start = tl.maximum(0, length - WINDOW) if WINDOW else 0
    count = length - start
    position = tl.load(positions + row)
    if SPLITS > 1:
        span = tl.cdiv(count, SPLITS * BLOCK_T) * BLOCK_T
        begin = block * span
        end = tl.minimum(begin + span, count)
        maximum = tl.full((), -float("inf"), tl.float32)
        denominator = tl.full((), 0.0, tl.float32)
    else:
        begin = block * BLOCK_T
        end = tl.minimum(begin + BLOCK_T, count)
    for first in range(begin, end, BLOCK_T):
        offsets = first + tl.arange(0, BLOCK_T)
        valid = offsets < end
        logical = start + offsets
        pages = tl.load(tables + row * TABLE_WIDTH + logical // PAGE, valid, 0)
        slots = pages * PAGE + logical % PAGE
        dim = tl.arange(0, BLOCK_D)
        q = tl.load(query + head_row * DIM + dim, dim < DIM, 0).to(tl.float32)
        mask = valid[:, None] & (dim[None, :] < DIM)
        if QUANT:
            k = load_dequant_kv(
                keys,
                key_scale,
                head_scale_k,
                slots,
                kv_head,
                dim,
                stride_slot,
                stride_head,
                ss_page,
                ss_pos,
                ss_head,
                mask,
                PAGE,
                DIM,
                MODE,
                SCALAR_SCALE,
                GLOBAL_SCALE,
                FP8_DTYPE,
            )
        else:
            addresses = (slots[:, None] * KV_HEADS + kv_head) * DIM + dim[None, :]
            k = tl.load(keys + addresses, mask, 0)
        dtype: tl.constexpr = query.dtype.element_ty
        if ROUND_KV:
            k = k.to(dtype)
        # Match the model dtype rounding after the dot, scale and bias addition.
        dot = tl.sum(k.to(tl.float32) * q[None, :], axis=1).to(dtype)
        scaled = (dot.to(tl.float32) * SCALE).to(dtype)
        distance = position - logical
        bias = tl.load(
            relative + head_row.to(tl.int64) * REL_EXTENT + distance,
            valid & (distance >= 0) & (distance < REL_EXTENT),
            0,
        )
        logits = (scaled.to(tl.float32) + bias.to(tl.float32)).to(dtype)
        tl.store(scores + head_row.to(tl.int64) * CAPACITY + offsets, logits, valid)
        if SPLITS > 1:
            logits = tl.where(valid, logits.to(tl.float32), -float("inf"))
            new_max = tl.maximum(maximum, tl.max(logits, axis=0))
            safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
            denominator = denominator * tl.exp(maximum - safe_max) + tl.sum(
                tl.exp(logits - safe_max), axis=0
            )
            maximum = new_max
    if SPLITS > 1:
        partial_idx = head_row * (2 * SPLITS) + block
        tl.store(statistics + partial_idx, maximum)
        tl.store(statistics + partial_idx + SPLITS, denominator)


@triton.jit
def _attention_normalizer(
    statistics,
    sink,
    normalizer,
    SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    head_row = tl.program_id(0)
    split = tl.arange(0, BLOCK_S)
    partial = head_row * (2 * SPLITS) + split
    maxima = tl.load(statistics + partial, split < SPLITS, -float("inf"))
    sums = tl.load(statistics + partial + SPLITS, split < SPLITS, 0.0)
    sink_score = tl.load(sink + head_row).to(tl.float32)
    maximum = tl.maximum(tl.max(maxima, axis=0), sink_score)
    maximum = tl.where(maximum == -float("inf"), 0.0, maximum)
    denominator = tl.sum(sums * tl.exp(maxima - maximum), axis=0)
    denominator += tl.exp(sink_score - maximum)
    tl.store(normalizer + head_row * 2, maximum)
    tl.store(normalizer + head_row * 2 + 1, denominator)


@triton.jit
def _attention_probabilities(
    scores,
    sink,
    lengths,
    active,
    probabilities,
    HEADS: tl.constexpr,
    CAPACITY: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    if tl.load(active + row):
        length = tl.load(lengths + row)
        count = tl.minimum(length, WINDOW) if WINDOW else length
        offsets = tl.arange(0, BLOCK)
        addresses = (row * HEADS + head) * CAPACITY + offsets
        sink_score = tl.load(sink + row * HEADS + head).to(tl.float32)
        logits = tl.load(scores + addresses, offsets < count, -float("inf"))
        logits = logits.to(tl.float32)
        maximum = tl.maximum(tl.max(logits, axis=0), sink_score)
        exponents = tl.exp(logits - maximum)
        denominator = tl.sum(exponents, axis=0) + tl.exp(sink_score - maximum)
        # Store rounded probabilities, including the sink in the denominator.
        tl.store(
            probabilities + addresses,
            tl.div_rn(exponents, denominator),
            offsets < count,
        )


@triton.jit
def _attention_values(
    values,
    tables,
    lengths,
    active,
    scores_or_weights,
    normalizer,
    output,
    HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    CAPACITY: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SPLITS: tl.constexpr,
    DIM_BLOCKS: tl.constexpr,
    QUANT: tl.constexpr,
    ROUND_KV: tl.constexpr,
    value_scale,
    head_scale_v,
    stride_slot,
    stride_head,
    ss_page,
    ss_pos,
    ss_head,
    MODE: tl.constexpr,
    SCALAR_SCALE,
    GLOBAL_SCALE,
    FP8_DTYPE: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    head_row = row * HEADS + head
    split = tl.program_id(2) // DIM_BLOCKS
    dims = (tl.program_id(2) % DIM_BLOCKS) * BLOCK_D + tl.arange(0, BLOCK_D)
    length = tl.where(tl.load(active + row), tl.load(lengths + row), 0)
    start = tl.maximum(0, length - WINDOW) if WINDOW else 0
    count = length - start
    if SPLITS > 1:
        span = tl.cdiv(count, SPLITS * BLOCK_T) * BLOCK_T
        begin = split * span
        end = tl.minimum(begin + span, count)
        maximum = tl.load(normalizer + head_row * 2)
        denominator = tl.load(normalizer + head_row * 2 + 1)
    else:
        begin = 0
        end = count
    kv_head = head // (HEADS // KV_HEADS)
    accumulator = tl.full((BLOCK_T, BLOCK_D), 0.0, tl.float32)
    for first in range(begin, end, BLOCK_T):
        offsets = first + tl.arange(0, BLOCK_T)
        valid = offsets < end
        logical = start + offsets
        pages = tl.load(tables + row * TABLE_WIDTH + logical // PAGE, valid, 0)
        slots = pages * PAGE + logical % PAGE
        mask = valid[:, None] & (dims[None, :] < DIM)
        if QUANT:
            value = load_dequant_kv(
                values,
                value_scale,
                head_scale_v,
                slots,
                kv_head,
                dims,
                stride_slot,
                stride_head,
                ss_page,
                ss_pos,
                ss_head,
                mask,
                PAGE,
                DIM,
                MODE,
                SCALAR_SCALE,
                GLOBAL_SCALE,
                FP8_DTYPE,
            )
            value = tl.where(mask, value, 0.0)
        else:
            addresses = (slots[:, None] * KV_HEADS + kv_head) * DIM + dims[None, :]
            value = tl.load(values + addresses, mask, 0)
        addresses = scores_or_weights + head_row.to(tl.int64) * CAPACITY + offsets
        if SPLITS > 1:
            logits = tl.load(addresses, valid, -float("inf")).to(tl.float32)
            # Round globally normalized probabilities before multiplying by V.
            dtype: tl.constexpr = scores_or_weights.dtype.element_ty
            weight = tl.div_rn(tl.exp(logits - maximum), denominator).to(dtype)
        else:
            weight = tl.load(addresses, valid, 0)
        if ROUND_KV:
            value = value.to(scores_or_weights.dtype.element_ty)
        accumulator += weight[:, None].to(tl.float32) * value.to(tl.float32)
    tl.store(
        output + (head_row * SPLITS + split) * DIM + dims,
        tl.sum(accumulator, axis=0),
        dims < DIM,
    )


@triton.jit
def _attention_merge_values(
    partial,
    output,
    DIM: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    head_row = tl.program_id(0)
    splits = tl.arange(0, BLOCK_S)
    dims = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    addresses = (head_row * SPLITS + splits[:, None]) * DIM + dims[None, :]
    values = tl.load(
        partial + addresses, (splits[:, None] < SPLITS) & (dims[None, :] < DIM), 0
    )
    tl.store(output + head_row * DIM + dims, tl.sum(values, axis=0), dims < DIM)


_SPLIT_DECODE_MIN_TOKENS = 4096


def inkling2_paged_decode(
    query: tensorplay.Tensor,
    keys: tensorplay.Tensor,
    values: tensorplay.Tensor,
    relative: tensorplay.Tensor,
    sink: tensorplay.Tensor,
    tables: tensorplay.Tensor,
    lengths: tensorplay.Tensor,
    positions: tensorplay.Tensor,
    active: tensorplay.Tensor,
    *,
    window: int,
    scale: float,
) -> tensorplay.Tensor:
    """Attend directly over cache pages for one query per sequence."""

    rows, heads, dim = query.shape
    _, page_size, kv_heads, _ = keys.shape
    table_width = tables.shape[1]
    capacity = table_width * page_size
    if window:
        capacity = min(capacity, window)
    scores = tensorplay.empty(
        (rows, heads, capacity), device=query.device, dtype=query.dtype
    )
    output = tensorplay.empty_like(query)
    quant = kv_quant_of(keys)
    use_rht = rht_enabled(quant)
    if use_rht:
        query = rht_query(query, quant, dim)
        scale = scale / dim
    key_scale = kv_scale_of(keys)
    value_scale = kv_scale_of(values)
    head_scale_k = head_scale_tensor(quant, "key", query.device, keys)
    head_scale_v = head_scale_tensor(quant, "value", query.device, values)
    if key_scale is None:
        key_scale = keys
        value_scale = values
    k_kwargs = dequant_kernel_kwargs(quant, "key")
    v_kwargs = dequant_kernel_kwargs(quant, "value")
    common = {
        "stride_slot": keys.stride(1),
        "stride_head": keys.stride(2),
        "ss_page": key_scale.stride(0),
        "ss_pos": key_scale.stride(1),
        "ss_head": key_scale.stride(2),
        "MODE": 0 if quant is None else quant.triton_mode,
        "GLOBAL_SCALE": k_kwargs["GLOBAL_SCALE"],
        "FP8_DTYPE": k_kwargs["FP8_DTYPE"],
    }
    token_block = 32
    dim_block = 32
    splits = 1
    statistics = normalizer = None
    if capacity >= _SPLIT_DECODE_MIN_TOKENS:
        # The launch geometry is fixed for graph replay. Each row divides
        # its current device-side length across these splits.
        splits = min(64, max(32, triton.cdiv(capacity, 256)))
        token_block = 64
        dim_block = 64
        if (
            quant is not None
            and quant.mode == KVQuantMode.INT4_PER_TOKEN_HEAD
            and dim <= 128
        ):
            token_block = 128
        statistics = tensorplay.empty(
            (rows, heads, 2, splits), device=query.device, dtype=tensorplay.float32
        )
    score_blocks = splits if splits > 1 else triton.cdiv(capacity, token_block)
    # Match the dense path's dequantization dtype. The RHT path keeps
    # K and V in the rotated space until the attention output is restored.
    round_kv = splits > 1 and quant is not None and not use_rht
    _attention_scores[(rows, heads, score_blocks)](
        query,
        keys,
        relative,
        tables,
        lengths,
        positions,
        active,
        scores,
        statistics,
        heads,
        kv_heads,
        dim,
        page_size,
        table_width,
        capacity,
        relative.shape[-1],
        window,
        scale,
        token_block,
        triton.next_power_of_2(dim),
        splits,
        QUANT=quant is not None,
        ROUND_KV=round_kv,
        key_scale=key_scale,
        head_scale_k=head_scale_k,
        SCALAR_SCALE=k_kwargs["SCALAR_SCALE"],
        **common,
        num_warps=4,
        enable_fp_fusion=False,
    )
    if splits > 1:
        normalizer = tensorplay.empty(
            (rows, heads, 2), device=query.device, dtype=tensorplay.float32
        )
        _attention_normalizer[(rows * heads,)](
            statistics,
            sink,
            normalizer,
            splits,
            triton.next_power_of_2(splits),
            num_warps=4,
        )
        scores_or_weights = scores
        value_output = tensorplay.empty(
            (rows, heads, splits, dim), device=query.device, dtype=tensorplay.float32
        )
    else:
        scores_or_weights = tensorplay.empty_like(scores)
        _attention_probabilities[(rows, heads)](
            scores,
            sink,
            lengths,
            active,
            scores_or_weights,
            heads,
            capacity,
            window,
            triton.next_power_of_2(capacity),
            num_warps=4,
        )
        value_output = output
    dim_blocks = triton.cdiv(dim, dim_block)
    _attention_values[(rows, heads, splits * dim_blocks)](
        values,
        tables,
        lengths,
        active,
        scores_or_weights,
        normalizer,
        value_output,
        heads,
        kv_heads,
        dim,
        page_size,
        table_width,
        capacity,
        window,
        token_block,
        dim_block,
        splits,
        dim_blocks,
        QUANT=quant is not None,
        ROUND_KV=round_kv,
        value_scale=value_scale,
        head_scale_v=head_scale_v,
        SCALAR_SCALE=v_kwargs["SCALAR_SCALE"],
        **common,
        num_warps=4,
        enable_fp_fusion=False,
    )
    if splits > 1:
        _attention_merge_values[(rows * heads, triton.cdiv(dim, 32))](
            value_output,
            output,
            dim,
            splits,
            triton.next_power_of_2(splits),
            32,
            num_warps=4,
        )
    return rht_output(output, quant, dim)
