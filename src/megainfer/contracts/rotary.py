# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Single Source of Truth for RoPE cos/sin tables across megaInfer and megaTrain.

Depends ONLY on ``tensorplay`` (zero Triton, CUDA kernel, Engine, or serving
model imports). Supports NeoX, partial, interleaved, Linear, Llama-3, YaRN,
and MiniCPM LongRoPE layouts, exposing both raw ``cos``/``sin``/``permutation``
buffers (for fused serving kernels) and an autograd-friendly ``apply()`` method
(for training).
"""

from __future__ import annotations

import math
from typing import Any

import tensorplay as tp
import tensorplay.nn as nn


def _yarn_find_correction_dim(
    num_rotations: float,
    dim: int,
    base: float,
    max_position_embeddings: int,
) -> float:
    return (
        dim
        * math.log(max_position_embeddings / (num_rotations * 2.0 * math.pi))
        / (2.0 * math.log(base))
    )


def _yarn_mscale(scale: float, mscale: float = 1.0) -> float:
    if scale <= 1.0:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


class RotaryCache(nn.Module):
    """Paged & training RoPE cache covering Base, Linear, Llama-3, YaRN & LongRoPE."""

    def __init__(
        self,
        config: Any,
        *,
        device: Any,
    ) -> None:
        super().__init__()
        dev = tp.device(device)
        mla_rope_dim = int(getattr(config, "qk_rope_head_dim", 0) or 0)
        if mla_rope_dim > 0:
            head_dim = mla_rope_dim
            rotary_dim = mla_rope_dim
        else:
            head_dim = int(config.head_dim)
            partial_factor = float(getattr(config, "partial_rotary_factor", 1.0))
            rotary_dim = int(head_dim * partial_factor)
        half_head = head_dim // 2
        half_rotary = rotary_dim // 2
        max_positions = int(config.max_position_embeddings)
        rope_theta = float(config.rope_theta)
        rope_type = str(getattr(config, "rope_type", "default")).lower()

        inverse_frequency = 1.0 / (
            rope_theta
            ** (
                tp.arange(0, rotary_dim, 2, dtype=tp.float32, device=dev)
                / rotary_dim
            )
        )
        positions = tp.arange(max_positions, dtype=tp.float32, device=dev)
        short_factor = tuple(getattr(config, "rope_short_factor", ()))
        long_factor = tuple(getattr(config, "rope_long_factor", ()))
        rope_scale = 1.0

        if short_factor and long_factor:
            # MiniCPM LongRoPE
            original = int(getattr(config, "rope_original_max_positions", 0))
            rope_scale = math.sqrt(
                1.0 + math.log(max_positions / original) / math.log(original)
            )
            short_inverse = inverse_frequency / tp.tensor(
                short_factor, dtype=tp.float32, device=dev
            )
            if original < max_positions and short_factor != long_factor:
                long_inverse = inverse_frequency / tp.tensor(
                    long_factor, dtype=tp.float32, device=dev
                )
                short_positions = tp.arange(original, dtype=tp.float32, device=dev)
                long_positions = tp.arange(
                    original, max_positions, dtype=tp.float32, device=dev
                )
                frequencies = tp.cat(
                    (
                        tp.outer(short_positions, short_inverse),
                        tp.outer(long_positions, long_inverse),
                    ),
                    dim=0,
                )
            else:
                frequencies = tp.outer(positions, short_inverse)
        elif rope_type == "linear":
            factor = float(getattr(config, "rope_factor", 1.0)) or 1.0
            frequencies = tp.outer(positions, inverse_frequency / factor)
        elif rope_type == "llama3":
            factor = float(getattr(config, "rope_factor", 8.0)) or 1.0
            low_f = float(getattr(config, "rope_low_freq_factor", 1.0))
            high_f = float(getattr(config, "rope_high_freq_factor", 4.0))
            orig_max = int(
                getattr(config, "rope_original_max_positions", 8192) or 8192
            )
            low_wavelen = orig_max / low_f
            high_wavelen = orig_max / high_f
            inv_vals = inverse_frequency.to("cpu").tolist()
            adjusted: list[float] = []
            for inv in inv_vals:
                wavelen = (2.0 * math.pi) / inv
                if wavelen < high_wavelen:
                    adjusted.append(inv)
                elif wavelen > low_wavelen:
                    adjusted.append(inv / factor)
                else:
                    smooth = (orig_max / wavelen - low_f) / (high_f - low_f)
                    adjusted.append((1.0 - smooth) * inv / factor + smooth * inv)
            adj_inv = tp.tensor(adjusted, dtype=tp.float32, device=dev)
            frequencies = tp.outer(positions, adj_inv)
        elif rope_type == "yarn":
            factor = float(getattr(config, "rope_factor", 1.0)) or 1.0
            beta_fast = float(getattr(config, "rope_beta_fast", 32.0))
            beta_slow = float(getattr(config, "rope_beta_slow", 1.0))
            mscale = float(getattr(config, "rope_mscale", 1.0))
            mscale_all_dim = float(getattr(config, "rope_mscale_all_dim", 0.0))
            attn_factor = float(getattr(config, "rope_attention_factor", 0.0))
            orig_max = int(
                getattr(config, "rope_original_max_positions", 0)
                or max(1, int(max_positions / max(factor, 1.0)))
            )
            low = max(
                0,
                math.floor(
                    _yarn_find_correction_dim(
                        beta_fast, rotary_dim, rope_theta, orig_max
                    )
                ),
            )
            high = min(
                half_rotary - 1,
                math.ceil(
                    _yarn_find_correction_dim(
                        beta_slow, rotary_dim, rope_theta, orig_max
                    )
                ),
            )
            denom = max(float(high - low), 1e-3)
            inv_vals = inverse_frequency.to("cpu").tolist()
            adjusted = []
            for idx, inv in enumerate(inv_vals):
                ramp = min(1.0, max(0.0, (idx - low) / denom))
                extrapolation_factor = 1.0 - ramp
                adjusted.append(
                    (inv / factor) * (1.0 - extrapolation_factor)
                    + inv * extrapolation_factor
                )
            adj_inv = tp.tensor(adjusted, dtype=tp.float32, device=dev)
            if attn_factor > 0.0:
                rope_scale = attn_factor
            elif mscale_all_dim > 0.0:
                rope_scale = _yarn_mscale(factor, mscale) / _yarn_mscale(
                    factor, mscale_all_dim
                )
            else:
                rope_scale = _yarn_mscale(factor, mscale)
            frequencies = tp.outer(positions, adj_inv)
        else:
            frequencies = tp.outer(positions, inverse_frequency)

        cos = tp.cat(
            (
                frequencies.cos(),
                tp.ones(
                    (max_positions, half_head - half_rotary),
                    dtype=tp.float32,
                    device=dev,
                ),
            ),
            dim=-1,
        )
        sin = tp.cat(
            (
                frequencies.sin(),
                tp.zeros(
                    (max_positions, half_head - half_rotary),
                    dtype=tp.float32,
                    device=dev,
                ),
            ),
            dim=-1,
        )
        if rope_scale != 1.0:
            cos = cos * rope_scale
            sin = sin * rope_scale

        self._head_dim = head_dim
        self._rotary_dim = rotary_dim
        self._rotary_style = str(getattr(config, "rotary_style", "neox"))
        self.register_buffer("cos", cos.contiguous(), persistent=False)
        self.register_buffer("sin", sin.contiguous(), persistent=False)
        permutation = rope_permutation(
            head_dim,
            rotary_dim,
            self._rotary_style,
        )
        if permutation is None:
            self.register_buffer("permutation", None, persistent=False)
            self.register_buffer("inv_permutation", None, persistent=False)
        else:
            perm_dev = permutation.to(device=dev)
            self.register_buffer("permutation", perm_dev, persistent=False)
            self.register_buffer(
                "inv_permutation",
                tp.argsort(perm_dev),
                persistent=False,
            )

    def _resolve_cos_sin(
        self,
        dtype: Any,
        batch: int,
        seq_len: int,
        half: int,
        position_ids: tp.Tensor | None,
        start_pos: int | None = None,
    ) -> tuple[tp.Tensor, tp.Tensor]:
        if start_pos is not None:
            cos = self.cos[start_pos : start_pos + seq_len]
            sin = self.sin[start_pos : start_pos + seq_len]
            if cos.dtype != dtype:
                cos = cos.to(dtype)
                sin = sin.to(dtype)
            shape = (1, 1, seq_len, half)
            return cos.reshape(shape), sin.reshape(shape)
        assert position_ids is not None
        positions = position_ids.reshape(-1)
        cos = self.cos.index_select(0, positions)
        sin = self.sin.index_select(0, positions)
        if cos.dtype != dtype:
            cos = cos.to(dtype)
            sin = sin.to(dtype)
        shape = (batch, 1, seq_len, half)
        return cos.reshape(shape), sin.reshape(shape)

    def _rotate_with_cos_sin(
        self, x: tp.Tensor, cos: tp.Tensor, sin: tp.Tensor
    ) -> tp.Tensor:
        half = x.shape[-1] // 2
        if self.permutation is not None:
            if (
                self._rotary_style == "neox"
                and 0 < self._rotary_dim < self._head_dim
                and int(x.shape[-1]) == self._head_dim
            ):
                half_rot = self._rotary_dim // 2
                cos_r = cos[..., :half_rot]
                sin_r = sin[..., :half_rot]
                x_rot = x[..., : self._rotary_dim]
                first, second = x_rot[..., :half_rot], x_rot[..., half_rot:]
                rotated = tp.cat(
                    (first * cos_r - second * sin_r, second * cos_r + first * sin_r),
                    dim=-1,
                )
                return tp.cat((rotated, x[..., self._rotary_dim :]), dim=-1)
            perm = self.permutation
            permuted = x.index_select(-1, perm)
            first, second = permuted[..., :half], permuted[..., half:]
            rotated = tp.cat(
                (first * cos - second * sin, second * cos + first * sin),
                dim=-1,
            )
            inv = (
                self.inv_permutation
                if self.inv_permutation is not None
                else tp.argsort(perm)
            )
            return rotated.index_select(-1, inv)
        first, second = x[..., :half], x[..., half:]
        return tp.cat(
            (first * cos - second * sin, second * cos + first * sin),
            dim=-1,
        )

    def apply(
        self,
        x: tp.Tensor,
        position_ids: tp.Tensor | None,
        *,
        start_pos: int | None = None,
    ) -> tp.Tensor:
        """Apply RoPE in an autograd-friendly way to ``[B, H, L, D]``."""
        half = x.shape[-1] // 2
        cos, sin = self._resolve_cos_sin(
            x.dtype, x.shape[0], x.shape[-2], half, position_ids, start_pos=start_pos
        )
        return self._rotate_with_cos_sin(x, cos, sin)

    def apply_qk(
        self,
        q: tp.Tensor,
        k: tp.Tensor,
        position_ids: tp.Tensor | None,
        *,
        start_pos: int | None = None,
    ) -> tuple[tp.Tensor, tp.Tensor]:
        """Apply RoPE to both ``q`` and ``k`` sharing a single cos/sin lookup."""
        half = q.shape[-1] // 2
        cos, sin = self._resolve_cos_sin(
            q.dtype, q.shape[0], q.shape[-2], half, position_ids, start_pos=start_pos
        )
        return (
            self._rotate_with_cos_sin(q, cos, sin),
            self._rotate_with_cos_sin(k, cos, sin),
        )


def rope_permutation(
    head_dim: int,
    rotary_dim: int,
    style: str,
) -> tp.Tensor | None:
    if rotary_dim == head_dim and style == "neox":
        return None
    tail = tp.arange(rotary_dim, head_dim, dtype=tp.long)
    padding = head_dim // 2 - rotary_dim // 2
    if style == "interleaved":
        first = tp.cat((tp.arange(0, rotary_dim, 2, dtype=tp.long), tail[:padding]))
        second = tp.cat((tp.arange(1, rotary_dim, 2, dtype=tp.long), tail[padding:]))
    else:
        half_rotary = rotary_dim // 2
        first = tp.cat((tp.arange(0, half_rotary, dtype=tp.long), tail[:padding]))
        second = tp.cat(
            (tp.arange(half_rotary, rotary_dim, dtype=tp.long), tail[padding:])
        )
    return tp.cat((first, second))


__all__ = ["RotaryCache", "rope_permutation"]
