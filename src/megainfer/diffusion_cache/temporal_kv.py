# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Rolling Temporal KV-Cache for streaming Video-DiT & Talking Avatars.

Inspired by CausVid / Self-Forcing / Rolling Forcing:
* Commits denoised chunk ``(K, V)`` states into a bounded sliding window per
  DiT self-attention layer.
* Preserves the first ``sink_tokens`` (reference identity / anchor frames)
  permanently at the front of the window so infinite-length streaming avatars
  never drift in identity or lighting while keeping attention cost strictly
  bounded by ``max_window_tokens``.
"""

from __future__ import annotations

import tensorplay as tp

from megainfer.diffusion_cache.base import CacheTelemetry
from megainfer.diffusion_cache.config import RollingTemporalCacheConfig


class RollingTemporalKVCache:
    """Per-layer sliding-window + sink-token temporal KV-Cache for streaming DiT."""

    def __init__(
        self,
        num_layers: int,
        config: RollingTemporalCacheConfig | None = None,
        *,
        telemetry: CacheTelemetry | None = None,
    ) -> None:
        self.config = config or RollingTemporalCacheConfig()
        self.config.validate()
        self.num_layers = int(num_layers)
        self.telemetry = telemetry if telemetry is not None else CacheTelemetry()
        self._k: list[tp.Tensor | None] = [None] * self.num_layers
        self._v: list[tp.Tensor | None] = [None] * self.num_layers

    def reset(self) -> None:
        self._k = [None] * self.num_layers
        self._v = [None] * self.num_layers

    @property
    def cached_tokens(self) -> int:
        k0 = self._k[0]
        return 0 if k0 is None else int(k0.shape[2])

    def attend_kv(
        self,
        layer_index: int,
        k_cur: tp.Tensor,
        v_cur: tp.Tensor,
    ) -> tuple[tp.Tensor, tp.Tensor]:
        """Prepend historical window ``(K_hist, V_hist)`` to current chunk ``(K, V)``."""

        kh = self._k[layer_index]
        vh = self._v[layer_index]
        if kh is None or vh is None:
            return k_cur, v_cur
        if layer_index == 0:
            self.telemetry.temporal_kv_tokens_reused += int(kh.shape[2])
        return tp.cat((kh, k_cur), dim=2), tp.cat((vh, v_cur), dim=2)

    def commit_chunk(
        self,
        layer_index: int,
        k_chunk: tp.Tensor,
        v_chunk: tp.Tensor,
    ) -> None:
        """Append freshly denoised chunk ``(K, V)`` and evict middle tokens past budget."""

        kc = k_chunk.detach()
        vc = v_chunk.detach()
        prev_k = self._k[layer_index]
        prev_v = self._v[layer_index]
        if prev_k is None or prev_v is None:
            cat_k, cat_v = kc, vc
        else:
            cat_k = tp.cat((prev_k, kc), dim=2)
            cat_v = tp.cat((prev_v, vc), dim=2)

        budget = self.config.max_window_tokens
        total = int(cat_k.shape[2])
        if total > budget:
            sinks = self.config.sink_tokens
            tail = budget - sinks
            if sinks > 0:
                cat_k = tp.cat((cat_k[:, :, :sinks], cat_k[:, :, -tail:]), dim=2)
                cat_v = tp.cat((cat_v[:, :, :sinks], cat_v[:, :, -tail:]), dim=2)
            else:
                cat_k = cat_k[:, :, -budget:]
                cat_v = cat_v[:, :, -budget:]
        self._k[layer_index] = cat_k.contiguous()
        self._v[layer_index] = cat_v.contiguous()


__all__ = ["RollingTemporalKVCache"]
