# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""GPU-free configuration contracts for ``megainfer.diffusion_cache``.

Pure Python standard library — safe to import on cold paths, controllers,
CLI planners, and ``megaTrain`` / ``megaRL`` without pulling in TensorPlay.
"""

from __future__ import annotations

from dataclasses import dataclass

MAX_HICACHE_ORDER = 4


class DiffusionCacheError(ValueError):
    """Raised when a diffusion cache configuration or runtime invariant is invalid."""


@dataclass(frozen=True, slots=True)
class CalibratorConfig:
    """Forecasting calibrator for skipped DiT blocks (TaylorSeer / HiCache)."""

    kind: str = "none"  # "none" | "taylorseer" | "hicache"
    order: int = 2  # Number of finite-difference derivatives retained
    max_warmup_steps: int = 2
    skip_interval_steps: int = 1
    hicache_sigma: float = 0.5  # Damped-Hermite scale in (0, 1] for HiCache

    def validate(self) -> None:
        if self.kind not in {"none", "taylorseer", "hicache"}:
            raise DiffusionCacheError(f"unsupported calibrator kind {self.kind!r}")
        if self.order < 0:
            raise DiffusionCacheError("calibrator order must be non-negative")
        if self.kind == "hicache":
            if not 0.0 < self.hicache_sigma <= 1.0:
                raise DiffusionCacheError("hicache_sigma must be in (0, 1]")
            if self.order > MAX_HICACHE_ORDER:
                raise DiffusionCacheError(
                    f"hicache order cannot exceed {MAX_HICACHE_ORDER}"
                )
        if self.max_warmup_steps < 0 or self.skip_interval_steps <= 0:
            raise DiffusionCacheError("calibrator warmup/interval parameters are invalid")


@dataclass(frozen=True, slots=True)
class DBCacheConfig:
    """Dual-Block Cache (Fn/Bn) configuration inspired by cache-dit & ParaAttention.

    ``fn_compute_blocks=1, bn_compute_blocks=0`` recovers First-Block Cache (FBCache).
    """

    fn_compute_blocks: int = 1
    bn_compute_blocks: int = 0
    residual_diff_threshold: float = 0.12
    max_accumulated_diff: float | None = None
    max_warmup_steps: int = 2
    max_cached_steps: int = -1
    max_continuous_cached_steps: int = 3
    enable_separate_cfg: bool = True
    steps_computation_mask: tuple[int, ...] = ()

    def validate(self) -> None:
        if self.fn_compute_blocks <= 0:
            raise DiffusionCacheError("fn_compute_blocks must be positive")
        if self.bn_compute_blocks < 0:
            raise DiffusionCacheError("bn_compute_blocks must be non-negative")
        if self.residual_diff_threshold < 0.0:
            raise DiffusionCacheError("residual_diff_threshold must be non-negative")
        if self.max_warmup_steps < 0:
            raise DiffusionCacheError("max_warmup_steps must be non-negative")


@dataclass(frozen=True, slots=True)
class TeaCacheConfig:
    """Timestep-Embedding-Aware Cache (CVPR 2025 TeaCache) configuration."""

    rel_l1_threshold: float = 0.2
    max_warmup_steps: int = 1
    enable_separate_cfg: bool = True

    def validate(self) -> None:
        if self.rel_l1_threshold < 0.0 or self.max_warmup_steps < 0:
            raise DiffusionCacheError("TeaCache threshold/warmup must be non-negative")


@dataclass(frozen=True, slots=True)
class CFGCacheConfig:
    """FasterCache-style unconditional CFG branch reuse configuration."""

    enabled: bool = False
    interval: int = 2
    warmup_steps: int = 2

    def validate(self) -> None:
        if self.interval <= 0 or self.warmup_steps < 0:
            raise DiffusionCacheError("CFGCache interval/warmup invalid")


@dataclass(frozen=True, slots=True)
class DiTCacheConfig:
    """Top-level unified DiT caching policy combining orthogonal accelerators."""

    strategy: str = "dbcache"  # "none" | "dbcache" | "teacache"
    dbcache: DBCacheConfig = DBCacheConfig()
    teacache: TeaCacheConfig = TeaCacheConfig()
    calibrator: CalibratorConfig = CalibratorConfig()
    enable_cross_attn_kv_cache: bool = True  # 100% lossless static cond K/V cache
    cfg_cache: CFGCacheConfig = CFGCacheConfig()

    def validate(self) -> None:
        if self.strategy not in {"none", "dbcache", "teacache"}:
            raise DiffusionCacheError(f"unsupported DiT cache strategy {self.strategy!r}")
        self.dbcache.validate()
        self.teacache.validate()
        self.calibrator.validate()
        self.cfg_cache.validate()


@dataclass(frozen=True, slots=True)
class DLLMCacheConfig:
    """Fast-dLLM style Prefix KV-Cache + DualCache configuration for Block dLLMs."""

    enable_prefix_cache: bool = True
    enable_dual_cache: bool = False  # Also cache frozen suffix K/V outside active block
    refresh_interval: int = 0  # 0 = refresh only on block advance; >0 = periodic refresh

    def validate(self) -> None:
        if self.refresh_interval < 0:
            raise DiffusionCacheError("refresh_interval must be non-negative")


@dataclass(frozen=True, slots=True)
class RollingTemporalCacheConfig:
    """CausVid / Self-Forcing style rolling temporal KV-Cache for streaming Video/Avatar."""

    max_window_tokens: int = 64
    sink_tokens: int = 4  # Keep first N identity/anchor tokens permanently in window

    def validate(self) -> None:
        if self.max_window_tokens <= 0:
            raise DiffusionCacheError("max_window_tokens must be positive")
        if self.sink_tokens < 0 or self.sink_tokens >= self.max_window_tokens:
            raise DiffusionCacheError("sink_tokens must be in [0, max_window_tokens)")


@dataclass(frozen=True, slots=True)
class UNetStageCacheConfig:
    """DeepCache / residual-gated deep-branch cache for 2D Latent Diffusion UNets.

    Always evaluates the shallowest ``branch_depth`` encoder and decoder stages
    so high-frequency spatial skip connections stay fresh, while caching/calibrating
    the deep branch (``down_blocks[branch_depth:] -> mid_block -> up_blocks[:-branch_depth]``)
    across adjacent denoising steps.
    """

    enabled: bool = True
    branch_depth: int = 1
    cache_interval: int = 2
    warmup_steps: int = 1
    residual_diff_threshold: float | None = None
    max_continuous_cached_steps: int = 2
    calibrator: CalibratorConfig = CalibratorConfig()

    def validate(self) -> None:
        if self.branch_depth <= 0:
            raise DiffusionCacheError("UNetStageCache branch_depth must be positive")
        if self.cache_interval <= 0:
            raise DiffusionCacheError("UNetStageCache cache_interval must be positive")
        if self.warmup_steps < 0:
            raise DiffusionCacheError("UNetStageCache warmup_steps must be non-negative")
        if self.residual_diff_threshold is not None and self.residual_diff_threshold < 0.0:
            raise DiffusionCacheError("UNetStageCache residual_diff_threshold must be non-negative")
        if self.max_continuous_cached_steps < 0:
            raise DiffusionCacheError("UNetStageCache max_continuous_cached_steps must be non-negative")
        self.calibrator.validate()


__all__ = [
    "CFGCacheConfig",
    "CalibratorConfig",
    "DBCacheConfig",
    "DLLMCacheConfig",
    "DiTCacheConfig",
    "DiffusionCacheError",
    "MAX_HICACHE_ORDER",
    "RollingTemporalCacheConfig",
    "TeaCacheConfig",
    "UNetStageCacheConfig",
]
