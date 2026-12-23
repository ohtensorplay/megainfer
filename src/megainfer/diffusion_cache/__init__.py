# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Independent, TensorPlay-native Diffusion Cache package for MegaInfer.

Pure-stdlib configuration contracts and telemetry are imported eagerly (100%
GPU-free cold import). TensorPlay-backed cache engines (DBCache, TaylorSeer,
HiCache, TeaCache, CrossAttnKVCache, CFGCache, DLLMKVCache,
RollingTemporalKVCache) are loaded lazily on access.
"""

from __future__ import annotations

import importlib

from megainfer.diffusion_cache.base import CacheTelemetry, CalibratorBase
from megainfer.diffusion_cache.config import (
    MAX_HICACHE_ORDER,
    CFGCacheConfig,
    CalibratorConfig,
    DBCacheConfig,
    DiffusionCacheError,
    DiTCacheConfig,
    DLLMCacheConfig,
    RollingTemporalCacheConfig,
    TeaCacheConfig,
    UNetStageCacheConfig,
)

_LAZY_EXPORTS = {
    "CFGCache": ".cross_attn",
    "ContiguousPrefixKVCache": ".dllm_cache",
    "CrossAttnKVCache": ".cross_attn",
    "DBCacheContext": ".dbcache",
    "DLLMKVCache": ".dllm_cache",
    "DiTCacheSession": ".cross_attn",
    "HiCacheCalibrator": ".calibrators",
    "HiCacheState": ".calibrators",
    "RollingTemporalKVCache": ".temporal_kv",
    "TaylorSeerCalibrator": ".calibrators",
    "TaylorSeerState": ".calibrators",
    "TeaCacheContext": ".dbcache",
    "UNetStageCacheContext": ".unet_cache",
    "build_calibrator": ".calibrators",
    "build_dit_cache": ".cross_attn",
}


def __getattr__(name: str):
    module = _LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(module, __name__), name)


__all__ = [
    "CFGCache",
    "CFGCacheConfig",
    "CacheTelemetry",
    "CalibratorBase",
    "CalibratorConfig",
    "ContiguousPrefixKVCache",
    "CrossAttnKVCache",
    "DBCacheConfig",
    "DBCacheContext",
    "DLLMCacheConfig",
    "DLLMKVCache",
    "DiTCacheConfig",
    "DiTCacheSession",
    "DiffusionCacheError",
    "HiCacheCalibrator",
    "HiCacheState",
    "MAX_HICACHE_ORDER",
    "RollingTemporalCacheConfig",
    "RollingTemporalKVCache",
    "TaylorSeerCalibrator",
    "TaylorSeerState",
    "TeaCacheConfig",
    "TeaCacheContext",
    "UNetStageCacheConfig",
    "UNetStageCacheContext",
    "build_calibrator",
    "build_dit_cache",
]
