# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Fused Triton kernels for multi-stream Hyper-Connections (HC).

Replaces ~15 separate elementwise/reduction ops per HC block with 3 fused
kernels:
1. ``hc_grouped_rms_norm``: per-stream RMSNorm with optional offset ``(1 + w)``.
2. ``hc_gated_stream_mean``: ``mean_c(xn[c] * sigmoid(gate[c]))``.
3. ``hc_combine_fused``: ``streams[c] + block_out * (2 * sigmoid(inject[c] / hc))``.
"""

from __future__ import annotations

import tensorplay
import triton
import triton.language as tl


@triton.jit
def _hc_grouped_rms_norm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    hc: tl.constexpr,
    H: tl.constexpr,
    eps: tl.constexpr,
    OFFSET: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)  # t * hc + c
    c = row % hc
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    x = tl.load(x_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + c * H + offs, mask=mask, other=0.0).to(tl.float32)
    if OFFSET:
        w = w + 1.0
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / H + eps)
    y = x * inv_rms * w
    tl.store(out_ptr + row * H + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


def hc_grouped_rms_norm(
    streams: tensorplay.Tensor,
    w_norm: tensorplay.Tensor,
    eps: float,
    *,
    offset: bool = True,
) -> tensorplay.Tensor:
    """Grouped per-stream RMSNorm: ``[T, hc, H] -> [T, hc * H]``."""

    t_len, hc, h_dim = int(streams.shape[0]), int(streams.shape[1]), int(streams.shape[2])
    x = streams.contiguous()
    w = w_norm.contiguous()
    out = tensorplay.empty((t_len, hc * h_dim), dtype=x.dtype, device=x.device)
    block_h = triton.next_power_of_2(h_dim)
    _hc_grouped_rms_norm_kernel[(t_len * hc,)](
        x,
        w,
        out,
        hc=hc,
        H=h_dim,
        eps=eps,
        OFFSET=offset,
        BLOCK_H=block_h,
        num_warps=4 if block_h <= 1024 else 8,
    )
    return out


@triton.jit
def _hc_gated_stream_mean_kernel(
    xn_ptr,
    gate_ptr,
    out_ptr,
    hc: tl.constexpr,
    H: tl.constexpr,
    INV_HC: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0)
    hb = tl.program_id(1)
    offs = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    base = t * (hc * H)
    for c in tl.static_range(hc):
        idx = base + c * H + offs
        xv = tl.load(xn_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        gv = tl.load(gate_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        acc += xv * tl.sigmoid(gv)
    acc *= INV_HC
    tl.store(out_ptr + t * H + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


def hc_gated_stream_mean(
    xn: tensorplay.Tensor,
    gate: tensorplay.Tensor,
    hc: int,
) -> tensorplay.Tensor:
    """Fused ``(xn * sigmoid(gate)).view(T, hc, H).mean(dim=1)``."""

    t_len = int(xn.shape[0])
    h_dim = int(xn.shape[1]) // hc
    xn_c = xn.contiguous()
    g_c = gate.contiguous()
    out = tensorplay.empty((t_len, h_dim), dtype=xn_c.dtype, device=xn_c.device)
    block_h = min(512, triton.next_power_of_2(h_dim))
    _hc_gated_stream_mean_kernel[(t_len, triton.cdiv(h_dim, block_h))](
        xn_c,
        g_c,
        out,
        hc=hc,
        H=h_dim,
        INV_HC=1.0 / float(hc),
        BLOCK_H=block_h,
        num_warps=4,
    )
    return out


@triton.jit
def _hc_combine_fused_kernel(
    streams_ptr,
    block_out_ptr,
    inject_ptr,
    out_ptr,
    hc: tl.constexpr,
    H: tl.constexpr,
    INV_HC: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)  # t * hc + c
    hb = tl.program_id(1)
    t = row // hc
    offs = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H
    inj = tl.load(inject_ptr + row).to(tl.float32)
    w = 2.0 * tl.sigmoid(inj * INV_HC)
    s = tl.load(streams_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(block_out_ptr + t * H + offs, mask=mask, other=0.0).to(tl.float32)
    y = s + b * w
    tl.store(out_ptr + row * H + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


def hc_combine_fused(
    streams: tensorplay.Tensor,
    block_out: tensorplay.Tensor,
    inject: tensorplay.Tensor,
) -> tensorplay.Tensor:
    """Fused ``streams + block_out.unsqueeze(1) * (2 * sigmoid(inject / hc)).unsqueeze(-1)``."""

    t_len, hc, h_dim = int(streams.shape[0]), int(streams.shape[1]), int(streams.shape[2])
    s_c = streams.contiguous()
    b_c = block_out.contiguous()
    i_c = inject.contiguous()
    out = tensorplay.empty_like(s_c)
    block_h = min(512, triton.next_power_of_2(h_dim))
    _hc_combine_fused_kernel[(t_len * hc, triton.cdiv(h_dim, block_h))](
        s_c,
        b_c,
        i_c,
        out,
        hc=hc,
        H=h_dim,
        INV_HC=1.0 / float(hc),
        BLOCK_H=block_h,
        num_warps=4,
    )
    return out


@triton.jit
def _ple_dilated_conv_decode_kernel(
    normed_ptr,
    conv_buf_ptr,
    weight_ptr,
    slots_ptr,
    token_active_ptr,
    out_ptr,
    D: tl.constexpr,
    HIST: tl.constexpr,
    CONV_K: tl.constexpr,
    DIL: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """CUDA-Graph-safe 1-token dilated causal depthwise conv1d + SiLU + ring shift."""
    seq = tl.program_id(0)
    db = tl.program_id(1)
    active = tl.load(token_active_ptr + seq).to(tl.int1)
    if active:
        slot = tl.load(slots_ptr + seq).to(tl.int64)
        offs = db * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs < D
        cur = tl.load(normed_ptr + seq * D + offs, mask=mask, other=0.0).to(tl.float32)

        buf_base = conv_buf_ptr + slot * (HIST * D)
        # Compute dilated causal conv over [buf[0..HIST-1], cur]
        # tap k_i (0..CONV_K-1) reads index (HIST - (CONV_K - 1 - k_i) * DIL)
        acc = cur * tl.load(
            weight_ptr + offs * CONV_K + (CONV_K - 1), mask=mask, other=0.0
        ).to(tl.float32)
        for k_i in tl.static_range(CONV_K - 1):
            tap_idx = HIST - (CONV_K - 1 - k_i) * DIL
            tap_val = tl.load(
                buf_base + tap_idx * D + offs, mask=mask, other=0.0
            ).to(tl.float32)
            w_val = tl.load(
                weight_ptr + offs * CONV_K + k_i, mask=mask, other=0.0
            ).to(tl.float32)
            acc += tap_val * w_val

        # Shift history left by 1 and write cur at HIST - 1
        for h_i in tl.static_range(HIST - 1):
            nxt = tl.load(
                buf_base + (h_i + 1) * D + offs, mask=mask, other=0.0
            )
            tl.store(buf_base + h_i * D + offs, nxt, mask=mask)
        tl.store(buf_base + (HIST - 1) * D + offs, cur, mask=mask)

        y = acc * tl.sigmoid(acc)
        tl.store(out_ptr + seq * D + offs, y, mask=mask)


def ple_dilated_conv_decode(
    normed: tensorplay.Tensor,
    conv_arena: tensorplay.Tensor,
    weight: tensorplay.Tensor,
    slots: tensorplay.Tensor,
    token_active: tensorplay.Tensor,
    *,
    conv_k: int,
    dilation: int,
) -> tensorplay.Tensor:
    """CUDA-Graph-safe decode step for PLE dilated causal depthwise conv1d."""
    b_size, d_dim = int(normed.shape[0]), int(normed.shape[1])
    hist_len = int(conv_arena.shape[1])
    normed_c = normed.contiguous()
    w_c = weight.reshape(d_dim, conv_k).contiguous()
    out = tensorplay.empty((b_size, d_dim), dtype=tensorplay.float32, device=normed.device)
    block_d = min(256, triton.next_power_of_2(d_dim))
    _ple_dilated_conv_decode_kernel[(b_size, triton.cdiv(d_dim, block_d))](
        normed_c,
        conv_arena,
        w_c,
        slots,
        token_active,
        out,
        D=d_dim,
        HIST=hist_len,
        CONV_K=conv_k,
        DIL=dilation,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out


@triton.jit
def _qsa_k_cache_write_kernel(
    k_ptr,
    slots_ptr,
    positions_ptr,
    token_active_ptr,
    arena_ptr,
    max_len: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """CUDA-Graph-safe scatter of QSA indexer K vectors into static GPU arena."""
    seq = tl.program_id(0)
    active = tl.load(token_active_ptr + seq).to(tl.int1)
    pos = tl.load(positions_ptr + seq).to(tl.int64)
    in_bounds = (pos >= 0) & (pos < max_len)
    if active & in_bounds:
        slot = tl.load(slots_ptr + seq).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        kv = tl.load(k_ptr + seq * D + offs, mask=mask, other=0.0)
        tl.store(
            arena_ptr + (slot * max_len + pos) * D + offs,
            kv,
            mask=mask,
        )


def qsa_k_cache_write(
    k_raw: tensorplay.Tensor,
    slots: tensorplay.Tensor,
    positions: tensorplay.Tensor,
    token_active: tensorplay.Tensor,
    arena: tensorplay.Tensor,
) -> None:
    """Write ``[B, D]`` indexer keys into ``[max_slots, max_len, D]`` arena."""
    b_size, d_dim = int(k_raw.shape[0]), int(k_raw.shape[1])
    max_len = int(arena.shape[1])
    k_c = k_raw.contiguous()
    block_d = triton.next_power_of_2(d_dim)
    _qsa_k_cache_write_kernel[(b_size,)](
        k_c,
        slots,
        positions,
        token_active,
        arena,
        max_len=max_len,
        D=d_dim,
        BLOCK_D=block_d,
        num_warps=4,
    )


@triton.jit
def _hc_silu_up_gated_mean_kernel(
    xn_ptr,
    di_ptr,
    wu_ptr,
    out_ptr,
    di_stride: tl.constexpr,
    hc: tl.constexpr,
    H: tl.constexpr,
    LR: tl.constexpr,
    INV_HC: tl.constexpr,
    BH: tl.constexpr,
):
    """Fused ``silu(di[:, :LR] * inv_hc) @ w_up^T`` + ``mean_c(xn[c] * sigmoid(gate[c]))``.

    Eliminates 3 separate kernel launches and 100% of ``[B, hc * H]`` gate HBM traffic.
    """
    t = tl.program_id(0)
    hb = tl.program_id(1)
    ho = hb * BH + tl.arange(0, BH)
    hm = ho < H
    lo_o = tl.arange(0, LR)
    di_v = tl.load(di_ptr + t * di_stride + lo_o).to(tl.float32) * INV_HC
    lo = di_v * tl.sigmoid(di_v)
    acc = tl.zeros((BH,), dtype=tl.float32)
    xn_base = t * (hc * H)
    for c in tl.static_range(hc):
        row_idx = c * H + ho
        w_blk = tl.load(
            wu_ptr + row_idx[:, None] * LR + lo_o[None, :],
            mask=hm[:, None],
            other=0.0,
        ).to(tl.float32)
        g = tl.sum(w_blk * lo[None, :], axis=1)
        xv = tl.load(xn_ptr + xn_base + row_idx, mask=hm, other=0.0).to(tl.float32)
        acc += xv * tl.sigmoid(g)
    tl.store(
        out_ptr + t * H + ho,
        (acc * INV_HC).to(out_ptr.dtype.element_ty),
        mask=hm,
    )


def hc_silu_up_gated_mean_fused(
    xn: tensorplay.Tensor,
    di: tensorplay.Tensor,
    w_up: tensorplay.Tensor,
    *,
    hc: int,
    lowrank: int,
) -> tensorplay.Tensor:
    """Fused low-rank SiLU + up-projection + sigmoid-gated stream mean for decode."""
    t_len = int(xn.shape[0])
    h_dim = int(xn.shape[1]) // hc
    xn_c = xn.contiguous()
    di_c = di.contiguous()
    wu_c = w_up.contiguous()
    out = tensorplay.empty((t_len, h_dim), dtype=xn_c.dtype, device=xn_c.device)
    if t_len <= 2:
        bh, nw = 8, 4
    else:
        bh, nw = 32, 8
    if h_dim < bh:
        bh = triton.next_power_of_2(h_dim)
    _hc_silu_up_gated_mean_kernel[(t_len, triton.cdiv(h_dim, bh))](
        xn_c,
        di_c,
        wu_c,
        out,
        di_stride=int(di_c.stride(0)),
        hc=hc,
        H=h_dim,
        LR=lowrank,
        INV_HC=1.0 / float(hc),
        BH=bh,
        num_warps=nw,
    )
    return out


@triton.jit
def _hc_combine_and_norm_kernel(
    streams_ptr,
    block_out_ptr,
    inject_ptr,
    w_norm_ptr,
    out_streams_ptr,
    out_xn_ptr,
    hc: tl.constexpr,
    H: tl.constexpr,
    INV_HC: tl.constexpr,
    eps: tl.constexpr,
    OFFSET: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused ``hc_combine`` + next ``hc_grouped_rms_norm`` in a single pass.

    Eliminates one full read+write of ``[B, hc, H]`` streams and 80 kernel
    launches per token on 40-layer HC models.
    """
    row = tl.program_id(0)  # t * hc + c
    t = row // hc
    c = row % hc
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    inj = tl.load(inject_ptr + row).to(tl.float32)
    inj_w = 2.0 * tl.sigmoid(inj * INV_HC)
    s = tl.load(streams_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(block_out_ptr + t * H + offs, mask=mask, other=0.0).to(tl.float32)
    combined = s + b * inj_w
    tl.store(
        out_streams_ptr + row * H + offs,
        combined.to(out_streams_ptr.dtype.element_ty),
        mask=mask,
    )
    w = tl.load(w_norm_ptr + c * H + offs, mask=mask, other=0.0).to(tl.float32)
    if OFFSET:
        w = w + 1.0
    # Match BF16 round-trip semantics of separate hc_combine -> hc_grouped_rms_norm
    c_rt = combined.to(out_streams_ptr.dtype.element_ty).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(c_rt * c_rt, axis=0) / H + eps)
    xn = c_rt * inv_rms * w
    tl.store(
        out_xn_ptr + row * H + offs,
        xn.to(out_xn_ptr.dtype.element_ty),
        mask=mask,
    )


def hc_combine_and_norm_fused(
    streams: tensorplay.Tensor,
    block_out: tensorplay.Tensor,
    inject: tensorplay.Tensor,
    w_norm: tensorplay.Tensor,
    eps: float,
    *,
    offset: bool = True,
) -> tuple[tensorplay.Tensor, tensorplay.Tensor]:
    """Fused ``hc_combine`` + ``hc_grouped_rms_norm`` returning ``(new_streams, xn)``."""
    t_len, hc, h_dim = int(streams.shape[0]), int(streams.shape[1]), int(streams.shape[2])
    s_c = streams.contiguous()
    b_c = block_out.contiguous()
    i_c = inject.contiguous()
    w_c = w_norm.contiguous()
    out_streams = tensorplay.empty_like(s_c)
    out_xn = tensorplay.empty((t_len, hc * h_dim), dtype=s_c.dtype, device=s_c.device)
    block_h = triton.next_power_of_2(h_dim)
    _hc_combine_and_norm_kernel[(t_len * hc,)](
        s_c,
        b_c,
        i_c,
        w_c,
        out_streams,
        out_xn,
        hc=hc,
        H=h_dim,
        INV_HC=1.0 / float(hc),
        eps=eps,
        OFFSET=offset,
        BLOCK_H=block_h,
        num_warps=4 if block_h <= 1024 else 8,
    )
    return out_streams, out_xn


@triton.jit
def _fused_sigmoid_mul_add_kernel(
    base_ptr,
    gate_ptr,
    x_ptr,
    out_ptr,
    H: tl.constexpr,
    GATE_SCALAR: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused ``base + sigmoid(gate) * x`` in one pass."""
    t = tl.program_id(0)
    hb = tl.program_id(1)
    offs = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H
    b = tl.load(base_ptr + t * H + offs, mask=mask, other=0.0).to(tl.float32)
    xv = tl.load(x_ptr + t * H + offs, mask=mask, other=0.0).to(tl.float32)
    if GATE_SCALAR:
        g = tl.load(gate_ptr + t).to(tl.float32)
    else:
        g = tl.load(gate_ptr + t * H + offs, mask=mask, other=0.0).to(tl.float32)
    y = b + tl.sigmoid(g) * xv
    tl.store(out_ptr + t * H + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


def fused_sigmoid_mul_add(
    base: tensorplay.Tensor,
    gate: tensorplay.Tensor,
    x: tensorplay.Tensor,
) -> tensorplay.Tensor:
    """Compute ``base + sigmoid(gate) * x`` in a single Triton kernel."""
    t_len, h_dim = int(base.shape[0]), int(base.shape[1])
    b_c = base.contiguous()
    g_c = gate.contiguous()
    x_c = x.contiguous()
    out = tensorplay.empty_like(b_c)
    gate_scalar = int(g_c.shape[-1]) == 1
    block_h = min(512, triton.next_power_of_2(h_dim))
    _fused_sigmoid_mul_add_kernel[(t_len, triton.cdiv(h_dim, block_h))](
        b_c,
        g_c,
        x_c,
        out,
        H=h_dim,
        GATE_SCALAR=gate_scalar,
        BLOCK_H=block_h,
        num_warps=4,
    )
    return out


__all__ = [
    "fused_sigmoid_mul_add",
    "hc_combine_and_norm_fused",
    "hc_combine_fused",
    "hc_gated_stream_mean",
    "hc_grouped_rms_norm",
    "hc_silu_up_gated_mean_fused",
    "ple_dilated_conv_decode",
    "qsa_k_cache_write",
]
