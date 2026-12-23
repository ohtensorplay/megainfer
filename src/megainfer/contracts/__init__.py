"""Stable, protocol-independent contracts shared across megaInfer, megaTrain, and megaRL.

All eager exports in this package are pure Python stdlib (zero TensorPlay,
Triton, FastAPI, or runtime imports). TensorPlay-backed helpers such as
:class:`RotaryCache` are loaded lazily on access.
"""

from __future__ import annotations

import importlib

from megainfer.contracts.cache import (
    CacheAllocation,
    CacheHandle,
    CacheKind,
    LogicalCacheDirectory,
)
from megainfer.contracts.digest import (
    PARAMETER_DIGEST_DOMAIN,
    TP_DIGEST_DOMAIN,
    combine_tp_digests,
    hash_named_tensor_bytes,
    update_digest_str,
    update_tensor_record,
)
from megainfer.contracts.diffusion import (
    BlockDiffusionLMGeometry,
    DiffusionConfigError,
    AvatarGeometry,
    DiTGeometry,
)
from megainfer.contracts.geometry import (
    CausalLMGeometry,
    GeometryError,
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
from megainfer.contracts.multimodal import (
    AudioTowerGeometry,
    MultimodalConfigError,
    MultimodalGeometry,
    VisionTowerGeometry,
)
from megainfer.contracts.plan import ExecutionPlan
from megainfer.contracts.qwen4 import (
    Qwen4ConfigError,
    Qwen4TextConfig,
)
from megainfer.contracts.request import (
    EngineEvent,
    InferenceRequest,
    RequestState,
    RequestStateMachine,
)

_LAZY_EXPORTS = {
    "RotaryCache": ".rotary",
    "rope_permutation": ".rotary",
}


def __getattr__(name: str):
    module = _LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(module, __name__), name)


__all__ = [
    "AttentionKind",
    "AudioTowerGeometry",
    "BlockDiffusionLMGeometry",
    "CacheAllocation",
    "CacheHandle",
    "CacheKind",
    "CausalLMGeometry",
    "DiTGeometry",
    "DiffusionConfigError",
    "AvatarGeometry",
    "EngineEvent",
    "ExecutionPlan",
    "FeedForwardKind",
    "GatedDeltaNetSpec",
    "GeometryError",
    "InferenceRequest",
    "LoRAAdapterSpec",
    "LoRAConfig",
    "LoRARequest",
    "LogicalCacheDirectory",
    "ModelSpec",
    "MultimodalConfigError",
    "MultimodalGeometry",
    "PARAMETER_DIGEST_DOMAIN",
    "Qwen4ConfigError",
    "Qwen4TextConfig",
    "RequestState",
    "RequestStateMachine",
    "RotaryCache",
    "StateKind",
    "TP_DIGEST_DOMAIN",
    "VisionTowerGeometry",
    "combine_tp_digests",
    "hash_named_tensor_bytes",
    "rope_permutation",
    "update_digest_str",
    "update_tensor_record",
]
