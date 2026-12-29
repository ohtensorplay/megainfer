# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Inference-runtime contracts owned by MegaInfer (TokenRuntime).

Shared model/geometry/domain schemas live in ``mega_spec``; search & evidence
contracts live in ``tp_observability.search``.
"""

from __future__ import annotations

from megainfer.contracts.cache import (
    CacheAllocation,
    CacheHandle,
    CacheKind,
    LogicalCacheDirectory,
)
from megainfer.contracts.lora import (
    LoRAAdapterSpec,
    LoRAConfig,
    LoRARequest,
)
from megainfer.contracts.model import (
    AttentionKind,
    FeedForwardKind,
    GatedDeltaNetSpec,
    ModelSpec,
    StateKind,
)
from megainfer.contracts.plan import ExecutionPlan
from megainfer.contracts.request import (
    EngineEvent,
    InferenceRequest,
    RequestState,
    RequestStateMachine,
)

__all__ = [
    "AttentionKind",
    "CacheAllocation",
    "CacheHandle",
    "CacheKind",
    "EngineEvent",
    "ExecutionPlan",
    "FeedForwardKind",
    "GatedDeltaNetSpec",
    "InferenceRequest",
    "LoRAAdapterSpec",
    "LoRAConfig",
    "LoRARequest",
    "LogicalCacheDirectory",
    "ModelSpec",
    "RequestState",
    "RequestStateMachine",
    "StateKind",
]
