"""MegaInfer inference runtime."""

from megainfer.contracts.cache import CacheHandle
from megainfer.contracts.model import ModelSpec
from megainfer.contracts.plan import ExecutionPlan
from megainfer.contracts.request import EngineEvent, InferenceRequest

__all__ = [
    "CacheHandle",
    "EngineEvent",
    "ExecutionPlan",
    "InferenceRequest",
    "ModelSpec",
]

__version__ = "0.2.0"
