# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""SSOT searchable optimization contracts shared across megaInfer, megaTrain, and megaRL.

Pure Python stdlib + ``tp_observability.evidence`` (zero TensorPlay, Triton,
FastAPI, or serving-runtime imports). Defines the typed search spaces,
hardware fingerprints, black-box verification gates, and re-exports the
tamper-evident trial ledger and evidence lock primitives.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

from tp_observability.evidence import (
    EVIDENCE_LOCK_DOMAIN,
    EVIDENCE_SCHEMA_VERSION,
    EvidenceError,
    EvidenceLedger,
    EvidenceLockEntry,
    GateCheck,
    OptimizationEvidenceLock,
    PinnedArtifact,
    TRIAL_LEDGER_DOMAIN,
    TrialEvidence,
    VALID_DIRECTIONS,
    canonical_digest,
    canonical_json,
    sha256_bytes,
    sha256_file,
)

SEARCH_CONTRACT_VERSION = 1
SEARCH_SPACE_DOMAIN = "megainfer-search-space-v1"
VALID_DIMENSION_KINDS = frozenset(
    {"categorical", "int_range", "float_range", "bool", "artifact_path"}
)
VALID_TARGET_KINDS = frozenset(
    {
        "training_recipe",
        "inference_kernel",
        "fused_op",
        "rl_sync_pipeline",
        "custom",
    }
)


class SearchContractError(ValueError):
    """Raised when a search space, candidate, or verification gate is invalid."""


def _slug(value: str) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() else "_" for ch in value.strip())
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_") or "unknown"


@dataclass(frozen=True, slots=True)
class HardwareTarget:
    """Normalized hardware identity used to key sealed evidence locks."""

    accelerator: str
    device_name: str = "generic"
    compute_capability: str = ""
    world_size: int = 1
    memory_mib: int = 0

    def __post_init__(self) -> None:
        if not self.accelerator:
            raise SearchContractError("HardwareTarget requires accelerator")
        if self.world_size < 1:
            raise SearchContractError("HardwareTarget world_size must be >= 1")
        if self.memory_mib < 0:
            raise SearchContractError("HardwareTarget memory_mib must be >= 0")

    @property
    def fingerprint(self) -> str:
        parts = [_slug(self.accelerator)]
        if self.compute_capability:
            parts.append(_slug(self.compute_capability))
        parts.append(_slug(self.device_name))
        parts.append(str(self.world_size))
        return ":".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "accelerator": self.accelerator,
            "compute_capability": self.compute_capability,
            "device_name": self.device_name,
            "fingerprint": self.fingerprint,
            "memory_mib": self.memory_mib,
            "world_size": self.world_size,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> HardwareTarget:
        return cls(
            accelerator=str(payload["accelerator"]),
            device_name=str(payload.get("device_name", "generic")),
            compute_capability=str(payload.get("compute_capability", "")),
            world_size=int(payload.get("world_size", 1)),
            memory_mib=int(payload.get("memory_mib", 0)),
        )


@dataclass(frozen=True, slots=True)
class SearchDimension:
    """One typed tunable parameter inside a :class:`SearchSpaceSpec`."""

    name: str
    kind: str
    choices: tuple[Any, ...] = ()
    low: float | int | None = None
    high: float | int | None = None
    step: float | int | None = None
    default: Any = None
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            raise SearchContractError("SearchDimension requires non-empty name")
        if self.kind not in VALID_DIMENSION_KINDS:
            raise SearchContractError(f"unsupported dimension kind: {self.kind!r}")
        if self.kind == "categorical" and not self.choices:
            raise SearchContractError(
                f"categorical dimension {self.name!r} requires non-empty choices"
            )
        if self.kind in ("int_range", "float_range"):
            if self.low is None or self.high is None:
                raise SearchContractError(
                    f"range dimension {self.name!r} requires low and high"
                )
            if self.low > self.high:
                raise SearchContractError(
                    f"range dimension {self.name!r} has low > high"
                )
            if self.step is not None and self.step <= 0:
                raise SearchContractError(
                    f"range dimension {self.name!r} step must be > 0"
                )
        if self.default is not None:
            self.validate(self.default)

    def validate(self, value: Any) -> Any:
        if self.kind == "bool":
            if not isinstance(value, bool):
                raise SearchContractError(
                    f"dimension {self.name!r} expects bool, got {type(value).__name__}"
                )
            return value
        if self.kind == "categorical":
            if value not in self.choices:
                raise SearchContractError(
                    f"dimension {self.name!r} value {value!r} not in {self.choices!r}"
                )
            return value
        if self.kind == "int_range":
            if isinstance(value, bool) or not isinstance(value, int):
                raise SearchContractError(
                    f"dimension {self.name!r} expects int, got {type(value).__name__}"
                )
            assert self.low is not None and self.high is not None
            if value < self.low or value > self.high:
                raise SearchContractError(
                    f"dimension {self.name!r} value {value} outside [{self.low}, {self.high}]"
                )
            if self.step is not None and (value - int(self.low)) % int(self.step) != 0:
                raise SearchContractError(
                    f"dimension {self.name!r} value {value} does not align with step {self.step}"
                )
            return value
        if self.kind == "float_range":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise SearchContractError(
                    f"dimension {self.name!r} expects float, got {type(value).__name__}"
                )
            fval = float(value)
            assert self.low is not None and self.high is not None
            if not math.isfinite(fval) or fval < float(self.low) or fval > float(self.high):
                raise SearchContractError(
                    f"dimension {self.name!r} value {value!r} outside [{self.low}, {self.high}]"
                )
            return fval
        if self.kind == "artifact_path":
            if not isinstance(value, str) or not value or ".." in value.split("/"):
                raise SearchContractError(
                    f"dimension {self.name!r} expects safe relative artifact path"
                )
            return value
        raise SearchContractError(f"unhandled dimension kind {self.kind!r}")

    def discrete_values(self) -> tuple[Any, ...]:
        """Enumerate discrete values for grid/random proposal generation."""

        if self.kind == "bool":
            return (False, True)
        if self.kind == "categorical":
            return self.choices
        if self.kind == "int_range":
            assert self.low is not None and self.high is not None
            step = int(self.step) if self.step is not None else 1
            return tuple(range(int(self.low), int(self.high) + 1, step))
        return (self.default,) if self.default is not None else ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "choices": list(self.choices),
            "default": self.default,
            "description": self.description,
            "high": self.high,
            "kind": self.kind,
            "low": self.low,
            "name": self.name,
            "step": self.step,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SearchDimension:
        return cls(
            name=str(payload["name"]),
            kind=str(payload["kind"]),
            choices=tuple(payload.get("choices", ())),
            low=payload.get("low"),
            high=payload.get("high"),
            step=payload.get("step"),
            default=payload.get("default"),
            description=str(payload.get("description", "")),
        )


@dataclass(frozen=True, slots=True)
class SearchSpaceSpec:
    """Declarative specification of a searchable optimization space."""

    name: str
    target_kind: str
    dimensions: tuple[SearchDimension, ...]
    primary_metric: str
    direction: str = "maximize"
    description: str = ""
    schema_version: int = SEARCH_CONTRACT_VERSION

    def __post_init__(self) -> None:
        if not self.name or not self.primary_metric:
            raise SearchContractError("SearchSpaceSpec requires name and primary_metric")
        if self.target_kind not in VALID_TARGET_KINDS:
            raise SearchContractError(f"unsupported target_kind {self.target_kind!r}")
        if self.direction not in VALID_DIRECTIONS:
            raise SearchContractError(f"unsupported direction {self.direction!r}")
        names = [dim.name for dim in self.dimensions]
        if len(names) != len(set(names)):
            raise SearchContractError("SearchSpaceSpec dimensions must have unique names")

    @property
    def dimension_map(self) -> dict[str, SearchDimension]:
        return {dim.name: dim for dim in self.dimensions}

    @property
    def space_digest(self) -> str:
        return canonical_digest(self.to_dict(), domain=SEARCH_SPACE_DOMAIN)

    def default_params(self) -> dict[str, Any]:
        return {
            dim.name: dim.default
            for dim in self.dimensions
            if dim.default is not None
        }

    def validate_params(self, params: Mapping[str, Any]) -> dict[str, Any]:
        dims = self.dimension_map
        unknown = sorted(set(params) - set(dims))
        if unknown:
            raise SearchContractError(f"unknown search parameters: {unknown}")
        resolved = self.default_params()
        for key, value in params.items():
            resolved[key] = dims[key].validate(value)
        return dict(sorted(resolved.items()))

    def candidate_digest(self, params: Mapping[str, Any]) -> str:
        validated = self.validate_params(params)
        return canonical_digest(
            {"params": validated, "space_digest": self.space_digest},
            domain=SEARCH_SPACE_DOMAIN,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "description": self.description,
            "dimensions": [dim.to_dict() for dim in self.dimensions],
            "direction": self.direction,
            "name": self.name,
            "primary_metric": self.primary_metric,
            "schema_version": self.schema_version,
            "target_kind": self.target_kind,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SearchSpaceSpec:
        return cls(
            name=str(payload["name"]),
            target_kind=str(payload["target_kind"]),
            dimensions=tuple(
                SearchDimension.from_dict(d) for d in payload.get("dimensions", ())
            ),
            primary_metric=str(payload["primary_metric"]),
            direction=str(payload.get("direction", "maximize")),
            description=str(payload.get("description", "")),
            schema_version=int(payload.get("schema_version", SEARCH_CONTRACT_VERSION)),
        )


@dataclass(frozen=True, slots=True)
class VerificationGate:
    """Hard black-box acceptance constraints every candidate must satisfy."""

    max_abs_diff: float | None = None
    max_rel_diff: float | None = None
    min_cosine: float | None = None
    max_loss_delta: float | None = None
    max_grad_norm_rel_diff: float | None = None
    max_peak_memory_mib: float | None = None
    min_speedup_ratio: float | None = None
    require_finite: bool = True
    require_cuda_graph_safe: bool = False
    require_quiet_gpu: bool = False

    def evaluate(
        self,
        observations: Mapping[str, Any],
        *,
        is_baseline: bool = False,
    ) -> tuple[bool, tuple[GateCheck, ...]]:
        """Evaluate all configured gates against black-box observations."""

        checks: list[GateCheck] = []

        if self.require_finite:
            finite_ok = bool(observations.get("finite", True))
            checks.append(
                GateCheck(
                    name="finite_outputs",
                    passed=finite_ok,
                    observed=finite_ok,
                    threshold=True,
                    message="ok" if finite_ok else "non-finite loss, grad, or output",
                )
            )

        if self.require_quiet_gpu and "gpu_quiet" in observations:
            quiet_ok = bool(observations["gpu_quiet"])
            checks.append(
                GateCheck(
                    name="quiet_gpu",
                    passed=quiet_ok,
                    observed=quiet_ok,
                    threshold=True,
                    message="ok" if quiet_ok else "GPU busy during timed measurement",
                )
            )

        if self.require_cuda_graph_safe and "cuda_graph_safe" in observations:
            graph_ok = bool(observations["cuda_graph_safe"])
            checks.append(
                GateCheck(
                    name="cuda_graph_safe",
                    passed=graph_ok,
                    observed=graph_ok,
                    threshold=True,
                    message="ok" if graph_ok else "failed CUDA Graph static capture",
                )
            )

        def _check_upper(gate_name: str, obs_key: str, limit: float | None) -> None:
            if limit is None or obs_key not in observations or observations[obs_key] is None:
                return
            val = float(observations[obs_key])
            ok = math.isfinite(val) and val <= limit
            checks.append(
                GateCheck(
                    name=gate_name,
                    passed=ok,
                    observed=val,
                    threshold=limit,
                    message="ok" if ok else f"{obs_key}={val:.6g} exceeds limit {limit:.6g}",
                )
            )

        def _check_lower(gate_name: str, obs_key: str, floor: float | None) -> None:
            if floor is None or obs_key not in observations or observations[obs_key] is None:
                return
            val = float(observations[obs_key])
            ok = math.isfinite(val) and val >= floor
            checks.append(
                GateCheck(
                    name=gate_name,
                    passed=ok,
                    observed=val,
                    threshold=floor,
                    message="ok" if ok else f"{obs_key}={val:.6g} below floor {floor:.6g}",
                )
            )

        _check_upper("max_abs_diff", "max_abs_diff", self.max_abs_diff)
        _check_upper("max_rel_diff", "max_rel_diff", self.max_rel_diff)
        _check_lower("min_cosine", "cosine_sim", self.min_cosine)
        _check_upper("max_loss_delta", "loss_delta", self.max_loss_delta)
        _check_upper(
            "max_grad_norm_rel_diff",
            "grad_norm_rel_diff",
            self.max_grad_norm_rel_diff,
        )
        _check_upper("max_peak_memory_mib", "peak_memory_mib", self.max_peak_memory_mib)
        if not is_baseline:
            _check_lower(
                "min_speedup_ratio",
                "speedup_vs_baseline",
                self.min_speedup_ratio,
            )

        result_tuple = tuple(checks)
        return all(c.passed for c in result_tuple), result_tuple

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_abs_diff": self.max_abs_diff,
            "max_grad_norm_rel_diff": self.max_grad_norm_rel_diff,
            "max_loss_delta": self.max_loss_delta,
            "max_peak_memory_mib": self.max_peak_memory_mib,
            "max_rel_diff": self.max_rel_diff,
            "min_cosine": self.min_cosine,
            "min_speedup_ratio": self.min_speedup_ratio,
            "require_cuda_graph_safe": self.require_cuda_graph_safe,
            "require_finite": self.require_finite,
            "require_quiet_gpu": self.require_quiet_gpu,
        }


__all__ = [
    "EVIDENCE_LOCK_DOMAIN",
    "EVIDENCE_SCHEMA_VERSION",
    "EvidenceError",
    "EvidenceLedger",
    "EvidenceLockEntry",
    "GateCheck",
    "HardwareTarget",
    "OptimizationEvidenceLock",
    "PinnedArtifact",
    "SEARCH_CONTRACT_VERSION",
    "SEARCH_SPACE_DOMAIN",
    "SearchContractError",
    "SearchDimension",
    "SearchSpaceSpec",
    "TRIAL_LEDGER_DOMAIN",
    "TrialEvidence",
    "VALID_DIMENSION_KINDS",
    "VALID_DIRECTIONS",
    "VALID_TARGET_KINDS",
    "VerificationGate",
    "canonical_digest",
    "canonical_json",
    "sha256_bytes",
    "sha256_file",
]
