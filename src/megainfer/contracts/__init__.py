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
from megainfer.contracts.cua import (
    CUAAction,
    CUAActionSpaceSpec,
    CUAConfigError,
    CUADeploymentParityBundle,
    CUAGoldenSample,
    CUAObservationFrame,
    CUASafetyPolicy,
    CUAToolProfile,
    CUA_COORD_DIGEST_DOMAIN,
    CUA_PARITY_BUNDLE_DOMAIN,
    CoordinateSpaceSpec,
    ScreenGeometry,
    parse_cua_actions,
    smart_resize_dimensions,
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
    AutoencoderKLGeometry,
    AvatarGeometry,
    BlockDiffusionLMGeometry,
    DiTGeometry,
    DiffusionConfigError,
    DiffusionSchedulerSpec,
    UNet2DGeometry,
)
from megainfer.contracts.embodied import (
    ActionSafetyEnvelope,
    ActionSpaceSpec,
    DeploymentParityBundle,
    EMBODIED_NORM_DIGEST_DOMAIN,
    EMBODIED_PARITY_BUNDLE_DOMAIN,
    EmbodiedConfigError,
    EmbodiedPolicyFrame,
    EmbodimentNormStats,
    GoldenIOSample,
    JEPAGeometry,
    LocomotionPolicyGeometry,
    ProprioSpec,
    RUAToolProfile,
    TypedRobotJobSpec,
    VLAGeometry,
    WorldModelGeometry,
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
from megainfer.contracts.physics import (
    PHYSICS_NORM_DIGEST_DOMAIN,
    PHYSICS_VERIFY_BUNDLE_DOMAIN,
    NeuralOperatorGeometry,
    PhysicalFieldSpec,
    PhysicsConfigError,
    PhysicsFieldFrame,
    PhysicsGoldenSample,
    PhysicsNormStats,
    PhysicsVerificationBundle,
    PhysicsWorldModelGeometry,
)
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
from megainfer.contracts.search import (
    EVIDENCE_LOCK_DOMAIN,
    EVIDENCE_SCHEMA_VERSION,
    EvidenceError,
    EvidenceLedger,
    EvidenceLockEntry,
    GateCheck,
    HardwareTarget,
    OptimizationEvidenceLock,
    PinnedArtifact,
    SEARCH_CONTRACT_VERSION,
    SEARCH_SPACE_DOMAIN,
    SearchContractError,
    SearchDimension,
    SearchSpaceSpec,
    TRIAL_LEDGER_DOMAIN,
    TrialEvidence,
    VerificationGate,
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
    "ActionSafetyEnvelope",
    "ActionSpaceSpec",
    "AttentionKind",
    "AudioTowerGeometry",
    "AutoencoderKLGeometry",
    "AvatarGeometry",
    "BlockDiffusionLMGeometry",
    "CacheAllocation",
    "CacheHandle",
    "CacheKind",
    "CausalLMGeometry",
    "CUAAction",
    "CUAActionSpaceSpec",
    "CUAConfigError",
    "CUADeploymentParityBundle",
    "CUAGoldenSample",
    "CUAObservationFrame",
    "CUASafetyPolicy",
    "CUAToolProfile",
    "CUA_COORD_DIGEST_DOMAIN",
    "CUA_PARITY_BUNDLE_DOMAIN",
    "CoordinateSpaceSpec",
    "DeploymentParityBundle",
    "DiTGeometry",
    "DiffusionConfigError",
    "DiffusionSchedulerSpec",
    "UNet2DGeometry",
    "EMBODIED_NORM_DIGEST_DOMAIN",
    "EMBODIED_PARITY_BUNDLE_DOMAIN",
    "EmbodiedConfigError",
    "EmbodiedPolicyFrame",
    "EmbodimentNormStats",
    "EngineEvent",
    "ExecutionPlan",
    "FeedForwardKind",
    "GatedDeltaNetSpec",
    "GeometryError",
    "GoldenIOSample",
    "InferenceRequest",
    "JEPAGeometry",
    "LoRAAdapterSpec",
    "LoRAConfig",
    "LoRARequest",
    "LocomotionPolicyGeometry",
    "LogicalCacheDirectory",
    "ModelSpec",
    "MultimodalConfigError",
    "MultimodalGeometry",
    "NeuralOperatorGeometry",
    "PARAMETER_DIGEST_DOMAIN",
    "PHYSICS_NORM_DIGEST_DOMAIN",
    "PHYSICS_VERIFY_BUNDLE_DOMAIN",
    "PhysicalFieldSpec",
    "PhysicsConfigError",
    "PhysicsFieldFrame",
    "PhysicsGoldenSample",
    "PhysicsNormStats",
    "PhysicsVerificationBundle",
    "PhysicsWorldModelGeometry",
    "ProprioSpec",
    "Qwen4ConfigError",
    "Qwen4TextConfig",
    "RUAToolProfile",
    "RequestState",
    "RequestStateMachine",
    "RotaryCache",
    "SEARCH_CONTRACT_VERSION",
    "SEARCH_SPACE_DOMAIN",
    "ScreenGeometry",
    "SearchContractError",
    "SearchDimension",
    "SearchSpaceSpec",
    "StateKind",
    "TP_DIGEST_DOMAIN",
    "TRIAL_LEDGER_DOMAIN",
    "TrialEvidence",
    "TypedRobotJobSpec",
    "VLAGeometry",
    "VerificationGate",
    "VisionTowerGeometry",
    "WorldModelGeometry",
    "EVIDENCE_LOCK_DOMAIN",
    "EVIDENCE_SCHEMA_VERSION",
    "EvidenceError",
    "EvidenceLedger",
    "EvidenceLockEntry",
    "GateCheck",
    "HardwareTarget",
    "OptimizationEvidenceLock",
    "PinnedArtifact",
    "combine_tp_digests",
    "hash_named_tensor_bytes",
    "parse_cua_actions",
    "rope_permutation",
    "smart_resize_dimensions",
    "update_digest_str",
    "update_tensor_record",
]
