# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Fused NF4 weight-only GEMM for quantized linear layers.

Keeps the frozen base weight in packed 4-bit storage and unpacks nibbles inside
the GEMM tile, so a step streams only packed bytes without materializing a dense
bf16 weight:

* ``nf4_linear`` is a TensorPlay ``Function``: forward streams P/Q/S/C into one
  tiled matmul; backward recomputes the dequantised tile on the fly for
  ``grad_x = grad_out @ W``.  No dense weight is saved for backward, keeping
  peak device memory at the packed-weight level.
* Non-CUDA or Triton-free devices delegate directly to Layer 0
  ``tensorplay.ops.mega.dequantize_nf4`` + ``F.linear``.

Storage contract (canonical Layer 0 ``tensorplay.ops.mega.quantize_nf4``):

* ``packed``: ``[N, K // 2]`` uint8, high nibble = code of even k, low = odd k;
* ``qscalers``: ``[N, K // 64]`` int8, double-quantised block absmax;
* ``qfactor``: ``[N, K // (64 * SB)]`` fp32 factor (ones if not double quant);
* ``mean``: scalar fp32 offset;
* ``codebook``: ``[16]`` fp32 NF4 values indexed by the nibble.

Tiling constants are compile-time specialisations; no host sync on the hot path.
"""

from __future__ import annotations

import tensorplay
from tensorplay.autograd import Function
from tensorplay.ops.mega import dequantize_nf4 as _mega_dequantize_nf4

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - non-CUDA hosts without Triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def _triton_jit(fn):
    return triton.jit(fn) if _HAS_TRITON else fn

__all__ = [
    "nf4_linear", "nf4_gemm_forward", "nf4_gemm_backward", "nf4_linear_scratch",
]


@_triton_jit
def _dequant_tile(
    P, QS, QF, MEAN, CB,
    n_offs, k_start,
    K: tl.constexpr, NB: tl.constexpr, NB_SB: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP: tl.constexpr, SB: tl.constexpr, DOUBLE_QUANT: tl.constexpr,
    n_mask,
):
    """Return the dequantised ``[BLOCK_N, BLOCK_K]`` weight tile at ``k_start``."""
    half: tl.constexpr = BLOCK_K // 2
    n_groups: tl.constexpr = BLOCK_K // GROUP
    k_off = tl.arange(0, BLOCK_K)

    byte_tile = tl.load(
        P + n_offs[:, None] * (K // 2) + k_start // 2 + tl.arange(0, half)[None, :],
        mask=n_mask[:, None],
        other=0,
    )
    high = ((byte_tile >> 4) & 0x0F).to(tl.int32)
    low = (byte_tile & 0x0F).to(tl.int32)
    # packed byte holds [code(2j), code(2j+1)]; interleave -> k-major order.
    codes = tl.interleave(high, low)
    values = tl.load(CB + codes, mask=n_mask[:, None], other=0.0).to(tl.float32)

    groups = k_start // GROUP + tl.arange(0, n_groups)
    qs = tl.load(
        QS + n_offs[:, None] * NB + groups[None, :],
        mask=n_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    if DOUBLE_QUANT:
        qf = tl.load(
            QF + n_offs[:, None] * NB_SB + (groups // SB)[None, :],
            mask=n_mask[:, None],
            other=1.0,
        ).to(tl.float32)
        absmax = qs / qf + tl.load(MEAN).to(tl.float32)
    else:
        absmax = qs
    absmax = tl.maximum(absmax, 1.0e-8)

    weight = tl.reshape(
        tl.reshape(values, (BLOCK_N, n_groups, GROUP)) * absmax[:, :, None],
        (BLOCK_N, BLOCK_K),
    )
    # Dequantise straight to the activation dtype, matching int4_gemm's
    # DEQUANT_BF16 path: (codebook value * absmax) rounds once to bf16 and
    # halves the tiled weight's shared-memory footprint.
    return weight.to(tl.bfloat16), k_off


@_triton_jit
def _nf4_fwd_kernel(
    X, P, QS, QF, MEAN, CB, Y,
    m_size,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    NB: tl.constexpr, NB_SB: tl.constexpr,
    GROUP: tl.constexpr, SB: tl.constexpr, DOUBLE_QUANT: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_mask = n_offs < N
    m_mask = m_offs < m_size

    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for k_start in range(0, K, BLOCK_K):
        x = tl.load(
            X + m_offs[:, None] * K + k_start + tl.arange(0, BLOCK_K)[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        weight, _ = _dequant_tile(
            P, QS, QF, MEAN, CB, n_offs, k_start,
            K, NB, NB_SB, BLOCK_N, BLOCK_K, GROUP, SB, DOUBLE_QUANT, n_mask,
        )
        acc = tl.dot(x, tl.trans(weight), acc)
    tl.store(
        Y + m_offs[:, None] * N + n_offs[None, :],
        acc.to(Y.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )


@_triton_jit
def _nf4_bwd_kernel(
    DY, P, QS, QF, MEAN, CB, DX,
    m_size,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    NB: tl.constexpr, NB_SB: tl.constexpr,
    GROUP: tl.constexpr, SB: tl.constexpr, DOUBLE_QUANT: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """``grad_x[M,K] = grad_out[M,N] @ W[N,K]`` with on-the-fly dequant."""
    pid_k = tl.program_id(0)
    pid_m = tl.program_id(1)
    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    k_mask = k_offs < K
    m_mask = m_offs < m_size

    acc = tl.zeros((BLOCK_M, BLOCK_K), tl.float32)
    for n_start in range(0, N, BLOCK_N):
        dy = tl.load(
            DY + m_offs[:, None] * N + n_start + tl.arange(0, BLOCK_N)[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        n_offs = n_start + tl.arange(0, BLOCK_N)
        weight, _ = _dequant_tile(
            P, QS, QF, MEAN, CB, n_offs, pid_k * BLOCK_K,
            K, NB, NB_SB, BLOCK_N, BLOCK_K, GROUP, SB, DOUBLE_QUANT,
            n_offs < N,
        )
        acc = tl.dot(dy, weight, acc)
    tl.store(
        DX + m_offs[:, None] * K + k_offs[None, :],
        acc.to(DX.dtype.element_ty),
        mask=m_mask[:, None] & k_mask[None, :],
    )


def _validate(x, packed, qscalers, qfactor, codebook, block, sb, double_quant):
    if x.ndim != 2 or packed.ndim != 2:
        raise ValueError("nf4 GEMM expects 2-D activations and packed weights")
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(packed.shape[0])
    if int(packed.shape[1]) * 2 != k:
        raise ValueError("packed NF4 width must be K / 2")
    if k % block or (double_quant and (k // block) % sb):
        raise ValueError("NF4 block/scaler geometry does not match K")
    if tuple(qscalers.shape) != (n, k // block):
        raise ValueError("qscalers shape does not match [N, K / block]")
    if tuple(qfactor.shape) != (n, k // block // sb if double_quant else k // block):
        raise ValueError("qfactor shape does not match [N, K / (block*sb)]")
    if tuple(codebook.shape) != (16,):
        raise ValueError("NF4 codebook must hold 16 values")
    return m, n, k


def nf4_gemm_forward(
    x, packed, qscalers, qfactor, mean, codebook,
    *, block: int = 64, sb: int = 16, double_quant: bool = True,
):
    """``x @ W.T`` with the frozen weight resident as packed NF4."""
    m, n, k = _validate(x, packed, qscalers, qfactor, codebook, block, sb, double_quant)
    if not _HAS_TRITON or x.device.type != "cuda" or k % 128:
        import tensorplay.nn.functional as F
        state = dict(
            packed=packed, quantized_scalers=qscalers, quantization_factor=qfactor,
            scaler_mean=mean, in_features=k, out_features=n, block_size=block,
            scaler_block_size=sb, double_quant=double_quant,
        )
        return F.linear(x, _mega_dequantize_nf4(state, dtype=x.dtype))
    out = tensorplay.empty((m, n), dtype=x.dtype, device=x.device)
    bm, bn, bk = 128, 128, 64
    _nf4_fwd_kernel[(triton.cdiv(n, bn), triton.cdiv(m, bm))](
        x, packed, qscalers, qfactor, mean, codebook, out,
        m, M=m, N=n, K=k, NB=k // block, NB_SB=k // block // sb if double_quant else k // block,
        GROUP=block, SB=sb, DOUBLE_QUANT=double_quant,
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
        num_warps=8, num_stages=3,
    )
    return out


def nf4_gemm_backward(
    grad_out, packed, qscalers, qfactor, mean, codebook,
    *, block: int = 64, sb: int = 16, double_quant: bool = True,
):
    """``grad_out @ W`` with the frozen weight dequantised inside the tile."""
    n = int(packed.shape[0])
    k = int(packed.shape[1]) * 2
    m = int(grad_out.shape[0])
    if tuple(grad_out.shape) != (m, n):
        raise ValueError("grad_out shape must be [M, N] of the forward pass")
    if int(packed.shape[1]) * 2 != k:
        raise ValueError("packed NF4 width must be K / 2")
    if k % block or (double_quant and (k // block) % sb):
        raise ValueError("NF4 block/scaler geometry does not match K")
    if tuple(qscalers.shape) != (n, k // block):
        raise ValueError("qscalers shape does not match [N, K / block]")
    if tuple(qfactor.shape) != (n, k // block // sb if double_quant else k // block):
        raise ValueError("qfactor shape does not match [N, K / (block*sb)]")
    if tuple(codebook.shape) != (16,):
        raise ValueError("NF4 codebook must hold 16 values")
    if not _HAS_TRITON or grad_out.device.type != "cuda" or k % 128:
        state = dict(
            packed=packed, quantized_scalers=qscalers, quantization_factor=qfactor,
            scaler_mean=mean, in_features=k, out_features=n, block_size=block,
            scaler_block_size=sb, double_quant=double_quant,
        )
        return grad_out @ _mega_dequantize_nf4(state, dtype=grad_out.dtype)
    dx = tensorplay.empty((m, k), dtype=grad_out.dtype, device=grad_out.device)
    bm, bn, bk = 64, 64, 64
    _nf4_bwd_kernel[(triton.cdiv(k, bk), triton.cdiv(m, bm))](
        grad_out, packed, qscalers, qfactor, mean, codebook, dx,
        m, M=m, N=n, K=k, NB=k // block, NB_SB=k // block // sb if double_quant else k // block,
        GROUP=block, SB=sb, DOUBLE_QUANT=double_quant,
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
        num_warps=4, num_stages=3,
    )
    return dx


class _NF4LinearFn(Function):
    """Autograd wrapper: fused NF4 matmul in both directions, no dense weight."""

    @staticmethod
    def forward(ctx, x, packed, qscalers, qfactor, mean, codebook, block, sb, dq):
        ctx.save_for_backward(packed, qscalers, qfactor, mean, codebook)
        ctx.block, ctx.sb, ctx.dq = block, sb, dq
        return nf4_gemm_forward(
            x, packed, qscalers, qfactor, mean, codebook,
            block=block, sb=sb, double_quant=dq,
        )

    @staticmethod
    def backward(ctx, grad_output):
        packed, qscalers, qfactor, mean, codebook = ctx.saved_tensors
        grad_x = nf4_gemm_backward(
            grad_output.contiguous(), packed, qscalers, qfactor, mean, codebook,
            block=ctx.block, sb=ctx.sb, double_quant=ctx.dq,
        )
        return grad_x, None, None, None, None, None, None, None, None


def _is_tracing_or_compiling(*values) -> bool:
    compiler = getattr(tensorplay, "compiler", None)
    if compiler is not None and (compiler.is_compiling() or compiler.is_exporting()):
        return True
    try:
        from tensorplay.graph.proxy import Proxy
    except Exception:
        return False
    return any(isinstance(v, Proxy) for v in values)


def _dequant_nf4_pure(
    packed, qscalers, qfactor, mean, codebook,
    *, block: int, sb: int, double_quant: bool, dtype,
):
    """Pure TensorPlay NF4 weight reconstruction safe for graph capture."""
    n = int(packed.shape[0])
    k = int(packed.shape[1]) * 2
    n_blocks = k // block
    if double_quant:
        n_sb = n_blocks // sb
        scales = qscalers.to(tensorplay.float32).reshape(n, n_sb, sb) / qfactor.unsqueeze(-1)
        absmax = (scales.reshape(n, n_blocks) + mean).clamp(min=1.0e-8)
    else:
        absmax = qscalers.to(tensorplay.float32).clamp(min=1.0e-8)
    p = packed.reshape(n, n_blocks, block // 2)
    codes = tensorplay.stack(((p >> 4), (p & 15)), dim=-1).reshape(n, n_blocks, block).long()
    values = tensorplay.nn.functional.embedding(codes, codebook.unsqueeze(-1)).squeeze(-1)
    dense = (values * absmax.unsqueeze(-1)).reshape(n, k)
    return dense if dtype is None or dense.dtype == dtype else dense.to(dtype)


def nf4_linear(
    x, packed, qscalers, qfactor, mean, codebook,
    *, block: int = 64, sb: int = 16, double_quant: bool = True,
):
    """Differentiable ``x @ W.T`` with ``W`` held in packed NF4 form."""
    if _is_tracing_or_compiling(x, packed):
        import tensorplay.nn.functional as F

        weight = _dequant_nf4_pure(
            packed, qscalers, qfactor, mean, codebook,
            block=block, sb=sb, double_quant=double_quant, dtype=x.dtype,
        )
        return F.linear(x, weight)
    return _NF4LinearFn.apply(
        x, packed, qscalers, qfactor, mean, codebook, block, sb, double_quant
    )


# ---------------------------------------------------------------------------
# Shared-scratch path: dequantise into one grow-only buffer, then use cuBLAS.
# ---------------------------------------------------------------------------
@_triton_jit
def _nf4_dequant_kernel(
    P, QS, QF, MEAN, CB, OUT,
    N: tl.constexpr, K: tl.constexpr, NB: tl.constexpr, NB_SB: tl.constexpr,
    GROUP: tl.constexpr, SB: tl.constexpr, DOUBLE_QUANT: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    weight, _ = _dequant_tile(
        P, QS, QF, MEAN, CB, n_offs, pid_k * BLOCK_K,
        K, NB, NB_SB, BLOCK_N, BLOCK_K, GROUP, SB, DOUBLE_QUANT,
        n_offs < N,
    )
    tl.store(
        OUT + n_offs[:, None] * K + k_offs[None, :],
        weight,
        mask=(n_offs[:, None] < N),
    )


_SCRATCH: dict[str, tensorplay.Tensor] = {}


def _scratch(numel: int, device, dtype):
    """One grow-only dense buffer per (device, dtype), reused by every layer."""
    key = f"{device}|{dtype}"
    buf = _SCRATCH.get(key)
    if buf is None or int(buf.numel()) < numel:
        buf = tensorplay.empty((numel,), dtype=dtype, device=device)
        _SCRATCH[key] = buf
    return buf[:numel]


def _dequant_into(packed, qscalers, qfactor, mean, codebook, out,
                  *, block, sb, double_quant):
    n = int(packed.shape[0])
    k = int(packed.shape[1]) * 2
    if out.numel() < n * k:
        raise ValueError("NF4 scratch buffer is too small")
    if not _HAS_TRITON or packed.device.type != "cuda":
        state = dict(
            packed=packed, quantized_scalers=qscalers, quantization_factor=qfactor,
            scaler_mean=mean, in_features=k, out_features=n, block_size=block,
            scaler_block_size=sb, double_quant=double_quant,
        )
        out[: n * k] = _mega_dequantize_nf4(state, dtype=out.dtype).reshape(-1)
        return out[: n * k].view(n, k)
    bn, bk = 64, 256
    _nf4_dequant_kernel[(triton.cdiv(n, bn), triton.cdiv(k, bk))](
        packed, qscalers, qfactor, mean, codebook, out,
        N=n, K=k, NB=k // block, NB_SB=k // block // sb if double_quant else k // block,
        GROUP=block, SB=sb, DOUBLE_QUANT=double_quant,
        BLOCK_N=bn, BLOCK_K=bk,
        num_warps=4, num_stages=2,
    )
    return out[: n * k].view(n, k)


class _NF4ScratchFn(Function):
    """Dequantise into shared scratch + cuBLAS GEMM; re-dequantise in backward.

    ``Function.forward`` runs without graph tracking, so the scratch tensor is
    never captured by autograd: peak VRAM holds only the packed base plus one
    grow-only dense buffer (the largest projection), not 168 dense weights.
    """

    @staticmethod
    def forward(ctx, x, packed, qscalers, qfactor, mean, codebook, block, sb, dq):
        import tensorplay.nn.functional as F

        ctx.save_for_backward(packed, qscalers, qfactor, mean, codebook)
        ctx.block, ctx.sb, ctx.dq = block, sb, dq
        n = int(packed.shape[0])
        k = int(packed.shape[1]) * 2
        scratch = _scratch(n * k, packed.device, x.dtype)
        weight = _dequant_into(
            packed, qscalers, qfactor, mean, codebook, scratch,
            block=block, sb=sb, double_quant=dq,
        )
        return F.linear(x, weight)

    @staticmethod
    def backward(ctx, grad_output):
        packed, qscalers, qfactor, mean, codebook = ctx.saved_tensors
        n = int(packed.shape[0])
        k = int(packed.shape[1]) * 2
        scratch = _scratch(n * k, packed.device, grad_output.dtype)
        weight = _dequant_into(
            packed, qscalers, qfactor, mean, codebook, scratch,
            block=ctx.block, sb=ctx.sb, double_quant=ctx.dq,
        )
        return grad_output @ weight, None, None, None, None, None, None, None, None


def nf4_linear_scratch(
    x, packed, qscalers, qfactor, mean, codebook,
    *, block: int = 64, sb: int = 16, double_quant: bool = True,
):
    """``x @ W.T`` via shared dense scratch + cuBLAS, differentiable."""
    if _is_tracing_or_compiling(x, packed):
        import tensorplay.nn.functional as F

        weight = _dequant_nf4_pure(
            packed, qscalers, qfactor, mean, codebook,
            block=block, sb=sb, double_quant=double_quant, dtype=x.dtype,
        )
        return F.linear(x, weight)
    return _NF4ScratchFn.apply(
        x, packed, qscalers, qfactor, mean, codebook, block, sb, double_quant
    )
