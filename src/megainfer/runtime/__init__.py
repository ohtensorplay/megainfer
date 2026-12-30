# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Single-process Replica runtime for TokenRuntime."""

from megainfer.runtime.batch import BatchPhase, ExecutionBatch
from megainfer.runtime.batch_rollout import (
    BatchRolloutConfig,
    BatchRolloutStats,
    run_batched_rollout,
)
from megainfer.runtime.cache import CacheAdmission, CacheStats, KVCacheManager, PagedKVCache
from megainfer.runtime.radix_cache import (
    RadixCacheStats,
    RadixKey,
    RadixKeyBuilder,
    RadixPrefixCache,
)

__all__ = [
    "BatchPhase",
    "BatchRolloutConfig",
    "BatchRolloutStats",
    "CacheAdmission",
    "CacheStats",
    "ExecutionBatch",
    "KVCacheManager",
    "PagedKVCache",
    "RadixCacheStats",
    "RadixKey",
    "RadixKeyBuilder",
    "RadixPrefixCache",
    "run_batched_rollout",
]
