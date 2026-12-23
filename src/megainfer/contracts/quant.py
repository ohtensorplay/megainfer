# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Single Source of Truth for FP8 block-wise weight dequantization on load.

Shared by ``megaInfer`` and ``megaTrain`` so FP8 checkpoints (``F8_E4M3`` +
``*_scale_inv`` as shipped by DeepSeek-V3/R1, Qwen3-FP8, Llama-4-FP8, Kimi-K2)
load natively on Ampere GPUs and CPUs with zero duplicated dequantization code.
"""

from __future__ import annotations

from typing import Any

import tensorplay as tp


def dequantize_fp8_blockwise(
    weight: tp.Tensor,
    scale_inv: tp.Tensor,
    *,
    device: Any = None,
    dtype: Any = None,
) -> tp.Tensor:
    """Dequantize block-wise, per-channel, or per-tensor FP8 weight tensors."""

    w = weight.to(device=device, dtype=tp.float32) if device is not None else weight.float()
    s = scale_inv.to(device=device, dtype=tp.float32) if device is not None else scale_inv.float()
    if s.ndim == 0 or s.numel() == 1:
        out = w * s
    elif w.ndim == 2 and s.ndim == 2:
        bh = (int(w.shape[0]) + int(s.shape[0]) - 1) // int(s.shape[0])
        bw = (int(w.shape[1]) + int(s.shape[1]) - 1) // int(s.shape[1])
        expanded = s.repeat_interleave(bh, dim=0).repeat_interleave(bw, dim=1)[
            : int(w.shape[0]), : int(w.shape[1])
        ]
        out = w * expanded
    elif w.ndim == 3 and s.ndim == 3:
        bh = (int(w.shape[1]) + int(s.shape[1]) - 1) // int(s.shape[1])
        bw = (int(w.shape[2]) + int(s.shape[2]) - 1) // int(s.shape[2])
        expanded = s.repeat_interleave(bh, dim=1).repeat_interleave(bw, dim=2)[
            :, : int(w.shape[1]), : int(w.shape[2])
        ]
        out = w * expanded
    else:
        out = w * s
    return out.to(dtype) if dtype is not None else out


__all__ = ["dequantize_fp8_blockwise"]
