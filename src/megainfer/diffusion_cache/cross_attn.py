# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Lossless Cross-Attention KV-Cache, FasterCache CFG Cache, and unified DiTCacheSession."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import tensorplay as tp

from megainfer.diffusion_cache.base import CacheTelemetry
from megainfer.diffusion_cache.config import CFGCacheConfig, DiTCacheConfig
from megainfer.diffusion_cache.dbcache import DBCacheContext, TeaCacheContext


class CrossAttnKVCache:
    """100% lossless per-layer K/V cache for static conditioning tokens.

    In DiT / Video-DiT / Avatar-DiT denoising, the cross-attention conditioning
    sequence (text prompt, reference identity, or chunk audio features) does not
    change across denoising steps ``t = K ... 1``. Computing ``(K, V)`` once on
    step 0 and reusing it on steps ``1 ... K-1`` produces bit-identical output
    with zero quality loss.
    """

    def __init__(self, *, telemetry: CacheTelemetry | None = None) -> None:
        self.telemetry = telemetry if telemetry is not None else CacheTelemetry()
        self._entries: dict[tuple[str, int], tuple[int, tp.Tensor, tp.Tensor]] = {}

    def reset(self) -> None:
        self._entries.clear()

    def get_or_compute(
        self,
        *,
        stream: str,
        layer_index: int,
        context: tp.Tensor,
        compute_kv: Callable[[tp.Tensor], tuple[tp.Tensor, tp.Tensor]],
    ) -> tuple[tp.Tensor, tp.Tensor]:
        key = (stream, layer_index)
        ctx_id = id(context)
        cached = self._entries.get(key)
        if cached is not None and cached[0] == ctx_id:
            self.telemetry.cross_attn_kv_hits += 1
            return cached[1], cached[2]
        k, v = compute_kv(context)
        self._entries[key] = (ctx_id, k.detach(), v.detach())
        self.telemetry.cross_attn_kv_misses += 1
        return k, v


class CFGCache:
    """FasterCache-style unconditional branch reuse for Classifier-Free Guidance.

    Instead of evaluating the unconditional branch on every denoising step,
    reuses the cached ``(v_uncond - v_cond)`` guidance delta for ``interval - 1``
    steps after ``warmup_steps``.
    """

    def __init__(
        self,
        config: CFGCacheConfig,
        *,
        telemetry: CacheTelemetry | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self.telemetry = telemetry if telemetry is not None else CacheTelemetry()
        self._step: int = -1
        self._cached_delta: tp.Tensor | None = None

    def reset(self) -> None:
        self._step = -1
        self._cached_delta = None

    def should_skip_uncond(self) -> bool:
        self._step += 1
        if not self.config.enabled or self._cached_delta is None:
            return False
        if self._step < self.config.warmup_steps:
            return False
        return (self._step - self.config.warmup_steps) % self.config.interval != 0

    def record(self, v_cond: tp.Tensor, v_uncond: tp.Tensor) -> None:
        self._cached_delta = (v_uncond - v_cond).detach()

    def estimate_uncond(self, v_cond: tp.Tensor) -> tp.Tensor:
        assert self._cached_delta is not None
        self.telemetry.cfg_uncond_skips += 1
        return v_cond + self._cached_delta


class DiTCacheSession:
    """Unified, model-agnostic caching facade for any DiT / Video-DiT / Avatar-DiT."""

    def __init__(self, config: DiTCacheConfig) -> None:
        config.validate()
        self.config = config
        self.telemetry = CacheTelemetry()
        self.dbcache: DBCacheContext | None = (
            DBCacheContext(
                config.dbcache,
                calibrator_config=config.calibrator,
                telemetry=self.telemetry,
            )
            if config.strategy == "dbcache"
            else None
        )
        self.teacache: TeaCacheContext | None = (
            TeaCacheContext(
                config.teacache,
                calibrator_config=config.calibrator,
                telemetry=self.telemetry,
            )
            if config.strategy == "teacache"
            else None
        )
        self.cross_attn_kv: CrossAttnKVCache | None = (
            CrossAttnKVCache(telemetry=self.telemetry)
            if config.enable_cross_attn_kv_cache
            else None
        )
        self.cfg_cache: CFGCache | None = (
            CFGCache(config.cfg_cache, telemetry=self.telemetry)
            if config.cfg_cache.enabled
            else None
        )

    def reset(self) -> None:
        self.telemetry.reset()
        if self.dbcache is not None:
            self.dbcache.reset()
        if self.teacache is not None:
            self.teacache.reset()
        if self.cross_attn_kv is not None:
            self.cross_attn_kv.reset()
        if self.cfg_cache is not None:
            self.cfg_cache.reset()

    def run_blocks(
        self,
        x: tp.Tensor,
        blocks: Sequence[Callable[[tp.Tensor], tp.Tensor]],
        *,
        mod_probe: tp.Tensor | None = None,
        stream: str = "cond",
    ) -> tp.Tensor:
        if self.dbcache is not None:
            return self.dbcache.run_blocks(x, blocks, stream=stream)
        if self.teacache is not None and mod_probe is not None:
            return self.teacache.run_blocks(
                x, blocks, mod_probe=mod_probe, stream=stream
            )
        h = x
        for block in blocks:
            h = block(h)
        self.telemetry.total_steps += 1
        self.telemetry.computed_steps += 1
        self.telemetry.total_block_evals += len(blocks)
        return h


def build_dit_cache(config: DiTCacheConfig | None) -> DiTCacheSession | None:
    if config is None:
        return None
    config.validate()
    if (
        config.strategy == "none"
        and not config.enable_cross_attn_kv_cache
        and not config.cfg_cache.enabled
    ):
        return None
    return DiTCacheSession(config)


__all__ = [
    "CFGCache",
    "CrossAttnKVCache",
    "DiTCacheSession",
    "build_dit_cache",
]
