"""Single-process Replica runtime."""

from megainfer.runtime.batch import BatchPhase, ExecutionBatch
from megainfer.runtime.cache import CacheAdmission, CacheStats, KVCacheManager, PagedKVCache
from megainfer.runtime.diffusion_engine import (
    AvatarStreamRequest,
    DiffusionEngine,
    DiffusionEngineError,
    DiffusionEngineMetrics,
    DiffusionGenerationRequest,
    DiffusionGenerationResult,
    DLLMDenoiseRequest,
    DLLMDenoiseResult,
)
from megainfer.runtime.physics import (
    FieldStreamCodec,
    FieldStreamError,
    PhysicsFieldRuntime,
    PhysicsRuntimeConfig,
)
from megainfer.runtime.radix_cache import (
    RadixCacheStats,
    RadixKey,
    RadixKeyBuilder,
    RadixPrefixCache,
)

__all__ = [
    "AvatarStreamRequest",
    "BatchPhase",
    "CacheAdmission",
    "CacheStats",
    "DLLMDenoiseRequest",
    "DLLMDenoiseResult",
    "DiffusionEngine",
    "DiffusionEngineError",
    "DiffusionEngineMetrics",
    "DiffusionGenerationRequest",
    "DiffusionGenerationResult",
    "ExecutionBatch",
    "FieldStreamCodec",
    "FieldStreamError",
    "KVCacheManager",
    "PagedKVCache",
    "PhysicsFieldRuntime",
    "PhysicsRuntimeConfig",
    "RadixCacheStats",
    "RadixKey",
    "RadixKeyBuilder",
    "RadixPrefixCache",
]
