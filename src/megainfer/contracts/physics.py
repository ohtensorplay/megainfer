# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""GPU-free SSOT contracts for General Physics Foundation Models & Neural Operators.

Shared across ``megaInfer`` (continuous-field serving & binary field wire codec),
``megaTrain`` (domain-parallel neural operator training with manifest-locked
normalization stats), and ``megaRL`` (physics-grounded world model rollouts &
Physics-RLVR verifiable rewards) with zero TensorPlay or runtime imports.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from megainfer.contracts.digest import update_digest_str

PHYSICS_NORM_DIGEST_DOMAIN = b"megainfer-physics-norm-stats-v1"
PHYSICS_VERIFY_BUNDLE_DOMAIN = b"megainfer-physics-verify-bundle-v1"

VALID_GEOMETRY_KINDS = frozenset(
    {
        "unstructured_mesh",
        "point_cloud",
        "structured_grid",
        "hybrid",
    }
)
VALID_OPERATOR_TYPES = frozenset(
    {
        "transolver",
        "transolver_pp",
        "walrus_dit",
        "fno",
        "domino_point",
    }
)
VALID_FIELD_DTYPES = frozenset({"float32", "float64"})


class PhysicsConfigError(ValueError):
    """Raised when a physics operator geometry, norm stats, or wire frame is invalid."""


@dataclass(frozen=True, slots=True)
class PhysicalFieldSpec:
    """Declarative specification for continuous physical field channels."""

    field_names: tuple[str, ...]
    units: tuple[str, ...] = ()
    min_bounds: tuple[float | None, ...] = ()
    max_bounds: tuple[float | None, ...] = ()

    @property
    def num_channels(self) -> int:
        return len(self.field_names)

    def validate(self) -> None:
        if not self.field_names or any(not n for n in self.field_names):
            raise PhysicsConfigError("field_names must be a non-empty tuple of non-empty strings")
        n = len(self.field_names)
        if self.units and len(self.units) != n:
            raise PhysicsConfigError(f"units length {len(self.units)} != field count {n}")
        if self.min_bounds and len(self.min_bounds) != n:
            raise PhysicsConfigError(f"min_bounds length {len(self.min_bounds)} != field count {n}")
        if self.max_bounds and len(self.max_bounds) != n:
            raise PhysicsConfigError(f"max_bounds length {len(self.max_bounds)} != field count {n}")
        for i in range(n):
            lo = self.min_bounds[i] if self.min_bounds else None
            hi = self.max_bounds[i] if self.max_bounds else None
            if lo is not None and not math.isfinite(lo):
                raise PhysicsConfigError(f"non-finite min_bound at channel {i}")
            if hi is not None and not math.isfinite(hi):
                raise PhysicsConfigError(f"non-finite max_bound at channel {i}")
            if lo is not None and hi is not None and lo > hi:
                raise PhysicsConfigError(f"min_bound {lo} > max_bound {hi} at channel {i}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "field_names": list(self.field_names),
            "units": list(self.units),
            "min_bounds": list(self.min_bounds),
            "max_bounds": list(self.max_bounds),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PhysicalFieldSpec:
        spec = cls(
            field_names=tuple(str(x) for x in raw["field_names"]),
            units=tuple(str(x) for x in raw.get("units", ())),
            min_bounds=tuple(
                None if v is None else float(v) for v in raw.get("min_bounds", ())
            ),
            max_bounds=tuple(
                None if v is None else float(v) for v in raw.get("max_bounds", ())
            ),
        )
        spec.validate()
        return spec


@dataclass(frozen=True, slots=True)
class PhysicsNormStats:
    """Manifest-locked normalization stats for continuous physical fields.

    Hashed into checkpoint manifests via :meth:`digest` so ``megaTrain``,
    ``megaRL``, and ``megaInfer`` guarantee identical physical scaling.
    """

    domain_id: str
    mode: str = "mean_std"  # "mean_std" | "min_max"
    input_mean: tuple[float, ...] = ()
    input_std: tuple[float, ...] = ()
    output_mean: tuple[float, ...] = ()
    output_std: tuple[float, ...] = ()
    input_min: tuple[float, ...] = ()
    input_max: tuple[float, ...] = ()
    output_min: tuple[float, ...] = ()
    output_max: tuple[float, ...] = ()
    eps: float = 1e-6

    def validate(self) -> None:
        if not self.domain_id:
            raise PhysicsConfigError("domain_id must be non-empty")
        if self.mode not in {"mean_std", "min_max"}:
            raise PhysicsConfigError(f"unsupported norm mode: {self.mode!r}")
        if self.eps <= 0.0 or not math.isfinite(self.eps):
            raise PhysicsConfigError("eps must be finite and positive")
        if self.mode == "mean_std":
            if not self.output_mean or len(self.output_mean) != len(self.output_std):
                raise PhysicsConfigError(
                    "mean_std mode requires matching non-empty output_mean and output_std"
                )
            if any(s < 0.0 or not math.isfinite(s) for s in self.output_std):
                raise PhysicsConfigError("output_std entries must be finite and >= 0")
            if self.input_mean and len(self.input_mean) != len(self.input_std):
                raise PhysicsConfigError("input_mean and input_std length mismatch")
        else:
            if not self.output_min or len(self.output_min) != len(self.output_max):
                raise PhysicsConfigError(
                    "min_max mode requires matching non-empty output_min and output_max"
                )
            if self.input_min and len(self.input_min) != len(self.input_max):
                raise PhysicsConfigError("input_min and input_max length mismatch")

    @property
    def in_channels(self) -> int:
        return len(self.input_mean) if self.mode == "mean_std" else len(self.input_min)

    @property
    def out_channels(self) -> int:
        return len(self.output_mean) if self.mode == "mean_std" else len(self.output_min)

    def normalize_input(self, values: Sequence[float]) -> tuple[float, ...]:
        self.validate()
        if self.in_channels == 0:
            return tuple(float(v) for v in values)
        if len(values) != self.in_channels:
            raise PhysicsConfigError(f"expected {self.in_channels} input channels, got {len(values)}")
        if self.mode == "mean_std":
            return tuple(
                (float(v) - m) / max(s, self.eps)
                for v, m, s in zip(values, self.input_mean, self.input_std)
            )
        return tuple(
            2.0 * (float(v) - lo) / max(hi - lo, self.eps) - 1.0
            for v, lo, hi in zip(values, self.input_min, self.input_max)
        )

    def normalize_output(self, values: Sequence[float]) -> tuple[float, ...]:
        self.validate()
        if len(values) != self.out_channels:
            raise PhysicsConfigError(
                f"expected {self.out_channels} output channels, got {len(values)}"
            )
        if self.mode == "mean_std":
            return tuple(
                (float(v) - m) / max(s, self.eps)
                for v, m, s in zip(values, self.output_mean, self.output_std)
            )
        return tuple(
            2.0 * (float(v) - lo) / max(hi - lo, self.eps) - 1.0
            for v, lo, hi in zip(values, self.output_min, self.output_max)
        )

    def denormalize_output(self, values: Sequence[float]) -> tuple[float, ...]:
        self.validate()
        if len(values) != self.out_channels:
            raise PhysicsConfigError(
                f"expected {self.out_channels} output channels, got {len(values)}"
            )
        if self.mode == "mean_std":
            return tuple(
                float(v) * max(s, self.eps) + m
                for v, m, s in zip(values, self.output_mean, self.output_std)
            )
        return tuple(
            0.5 * (float(v) + 1.0) * max(hi - lo, self.eps) + lo
            for v, lo, hi in zip(values, self.output_min, self.output_max)
        )

    def digest(self) -> str:
        self.validate()
        hasher = hashlib.sha256()
        hasher.update(PHYSICS_NORM_DIGEST_DOMAIN)
        update_digest_str(hasher, self.domain_id)
        update_digest_str(hasher, self.mode)
        hasher.update(struct.pack("<d", float(self.eps)))
        for seq in (
            self.input_mean,
            self.input_std,
            self.output_mean,
            self.output_std,
            self.input_min,
            self.input_max,
            self.output_min,
            self.output_max,
        ):
            hasher.update(struct.pack("<Q", len(seq)))
            for val in seq:
                hasher.update(struct.pack("<d", float(val)))
        return hasher.hexdigest()

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "domain_id": self.domain_id,
            "mode": self.mode,
            "input_mean": list(self.input_mean),
            "input_std": list(self.input_std),
            "output_mean": list(self.output_mean),
            "output_std": list(self.output_std),
            "input_min": list(self.input_min),
            "input_max": list(self.input_max),
            "output_min": list(self.output_min),
            "output_max": list(self.output_max),
            "eps": self.eps,
            "digest": self.digest(),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PhysicsNormStats:
        stats = cls(
            domain_id=str(raw["domain_id"]),
            mode=str(raw.get("mode", "mean_std")),
            input_mean=tuple(float(v) for v in raw.get("input_mean", ())),
            input_std=tuple(float(v) for v in raw.get("input_std", ())),
            output_mean=tuple(float(v) for v in raw.get("output_mean", ())),
            output_std=tuple(float(v) for v in raw.get("output_std", ())),
            input_min=tuple(float(v) for v in raw.get("input_min", ())),
            input_max=tuple(float(v) for v in raw.get("input_max", ())),
            output_min=tuple(float(v) for v in raw.get("output_min", ())),
            output_max=tuple(float(v) for v in raw.get("output_max", ())),
            eps=float(raw.get("eps", 1e-6)),
        )
        stats.validate()
        return stats


@dataclass(frozen=True, slots=True)
class NeuralOperatorGeometry:
    """Architecture-agnostic geometry for continuous-field physics foundation models."""

    coord_dim: int = 3
    in_channels: int = 4
    out_channels: int = 4
    hidden_dim: int = 256
    num_layers: int = 8
    num_heads: int = 8
    num_slices: int = 64
    mlp_ratio: float = 4.0
    geometry_kind: str = "unstructured_mesh"
    use_physics_prompt: bool = False
    physics_prompt_dim: int = 0
    time_conditioned: bool = False
    fp32_slice_reduce: bool = True
    slice_temperature: float = 1.0
    dropout: float = 0.0
    model_type: str = "transolver"

    @property
    def head_dim(self) -> int:
        return self.hidden_dim // self.num_heads

    def validate(self) -> None:
        if self.coord_dim <= 0 or self.in_channels <= 0 or self.out_channels <= 0:
            raise PhysicsConfigError("coord_dim, in_channels, and out_channels must be positive")
        if self.hidden_dim <= 0 or self.num_layers <= 0 or self.num_heads <= 0:
            raise PhysicsConfigError("hidden_dim, num_layers, and num_heads must be positive")
        if self.hidden_dim % self.num_heads != 0:
            raise PhysicsConfigError(
                f"hidden_dim ({self.hidden_dim}) must be divisible by num_heads ({self.num_heads})"
            )
        if self.num_slices <= 0:
            raise PhysicsConfigError("num_slices must be positive")
        if self.mlp_ratio <= 0.0 or not math.isfinite(self.mlp_ratio):
            raise PhysicsConfigError("mlp_ratio must be finite and positive")
        if self.geometry_kind not in VALID_GEOMETRY_KINDS:
            raise PhysicsConfigError(
                f"unsupported geometry_kind {self.geometry_kind!r}; "
                f"expected one of {sorted(VALID_GEOMETRY_KINDS)}"
            )
        if self.model_type not in VALID_OPERATOR_TYPES:
            raise PhysicsConfigError(
                f"unsupported model_type {self.model_type!r}; "
                f"expected one of {sorted(VALID_OPERATOR_TYPES)}"
            )
        if self.use_physics_prompt and self.physics_prompt_dim <= 0:
            raise PhysicsConfigError("physics_prompt_dim must be positive when use_physics_prompt=True")
        if self.slice_temperature <= 0.0 or not math.isfinite(self.slice_temperature):
            raise PhysicsConfigError("slice_temperature must be finite and positive")
        if not 0.0 <= self.dropout < 1.0:
            raise PhysicsConfigError("dropout must be in [0, 1)")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "coord_dim": self.coord_dim,
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "num_slices": self.num_slices,
            "mlp_ratio": self.mlp_ratio,
            "geometry_kind": self.geometry_kind,
            "use_physics_prompt": self.use_physics_prompt,
            "physics_prompt_dim": self.physics_prompt_dim,
            "time_conditioned": self.time_conditioned,
            "fp32_slice_reduce": self.fp32_slice_reduce,
            "slice_temperature": self.slice_temperature,
            "dropout": self.dropout,
            "model_type": self.model_type,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> NeuralOperatorGeometry:
        geom = cls(
            coord_dim=int(raw.get("coord_dim", 3)),
            in_channels=int(raw.get("in_channels", 4)),
            out_channels=int(raw.get("out_channels", 4)),
            hidden_dim=int(raw.get("hidden_dim", 256)),
            num_layers=int(raw.get("num_layers", 8)),
            num_heads=int(raw.get("num_heads", 8)),
            num_slices=int(raw.get("num_slices", 64)),
            mlp_ratio=float(raw.get("mlp_ratio", 4.0)),
            geometry_kind=str(raw.get("geometry_kind", "unstructured_mesh")),
            use_physics_prompt=bool(raw.get("use_physics_prompt", False)),
            physics_prompt_dim=int(raw.get("physics_prompt_dim", 0)),
            time_conditioned=bool(raw.get("time_conditioned", False)),
            fp32_slice_reduce=bool(raw.get("fp32_slice_reduce", True)),
            slice_temperature=float(raw.get("slice_temperature", 1.0)),
            dropout=float(raw.get("dropout", 0.0)),
            model_type=str(raw.get("model_type", "transolver")),
        )
        geom.validate()
        return geom


@dataclass(frozen=True, slots=True)
class PhysicsWorldModelGeometry:
    """Unified contract bridging explicit continuous-field operators and world models.

    Steps a continuous spatial physical field forward under embodied control
    actions (or boundary control parameters), optionally predicting scalar
    reward and termination logits for RL rollouts.
    """

    operator: NeuralOperatorGeometry
    action_dim: int
    dt_default: float = 0.02
    residual_step: bool = True
    predict_reward: bool = True
    predict_done: bool = True
    model_type: str = "physics_world_model"

    def validate(self) -> None:
        self.operator.validate()
        if self.action_dim <= 0:
            raise PhysicsConfigError("action_dim must be positive")
        if self.dt_default <= 0.0 or not math.isfinite(self.dt_default):
            raise PhysicsConfigError("dt_default must be finite and positive")
        if self.residual_step and self.operator.in_channels != self.operator.out_channels:
            raise PhysicsConfigError(
                "residual_step=True requires operator.in_channels == operator.out_channels"
            )

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "operator": self.operator.to_dict(),
            "action_dim": self.action_dim,
            "dt_default": self.dt_default,
            "residual_step": self.residual_step,
            "predict_reward": self.predict_reward,
            "predict_done": self.predict_done,
            "model_type": self.model_type,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PhysicsWorldModelGeometry:
        op_raw = raw["operator"]
        op = (
            op_raw
            if isinstance(op_raw, NeuralOperatorGeometry)
            else NeuralOperatorGeometry.from_dict(op_raw)
        )
        geom = cls(
            operator=op,
            action_dim=int(raw["action_dim"]),
            dt_default=float(raw.get("dt_default", 0.02)),
            residual_step=bool(raw.get("residual_step", True)),
            predict_reward=bool(raw.get("predict_reward", True)),
            predict_done=bool(raw.get("predict_done", True)),
            model_type=str(raw.get("model_type", "physics_world_model")),
        )
        geom.validate()
        return geom


@dataclass(frozen=True, slots=True)
class PhysicsFieldFrame:
    """Time-stamped continuous physical field wire frame for binary serving."""

    geometry_id: str
    num_points: int
    coord_dim: int
    out_channels: int
    coords: tuple[tuple[float, ...], ...]   # [num_points, coord_dim]
    values: tuple[tuple[float, ...], ...]   # [num_points, out_channels]
    field_names: tuple[str, ...] = ()
    obs_ts_ns: int = 0
    infer_done_ts_ns: int = 0
    model_version: int = 0
    norm_digest: str = ""
    dtype: str = "float32"

    def validate(self) -> None:
        if not self.geometry_id:
            raise PhysicsConfigError("geometry_id must be non-empty")
        if self.num_points <= 0 or self.coord_dim <= 0 or self.out_channels <= 0:
            raise PhysicsConfigError("num_points, coord_dim, and out_channels must be positive")
        if self.dtype not in VALID_FIELD_DTYPES:
            raise PhysicsConfigError(f"unsupported field dtype: {self.dtype!r}")
        if len(self.coords) != self.num_points:
            raise PhysicsConfigError(f"coords len {len(self.coords)} != num_points {self.num_points}")
        if len(self.values) != self.num_points:
            raise PhysicsConfigError(f"values len {len(self.values)} != num_points {self.num_points}")
        if self.field_names and len(self.field_names) != self.out_channels:
            raise PhysicsConfigError("field_names length must match out_channels")
        for i, row in enumerate(self.coords):
            if len(row) != self.coord_dim:
                raise PhysicsConfigError(f"coords[{i}] dim {len(row)} != {self.coord_dim}")
        for i, row in enumerate(self.values):
            if len(row) != self.out_channels:
                raise PhysicsConfigError(f"values[{i}] dim {len(row)} != {self.out_channels}")

    @property
    def infer_latency_ms(self) -> float:
        return max(0.0, (self.infer_done_ts_ns - self.obs_ts_ns) / 1e6)


@dataclass(frozen=True, slots=True)
class PhysicsGoldenSample:
    """Golden field sample for deployment numerical verification."""

    sample_id: str
    coords: tuple[tuple[float, ...], ...]
    features: tuple[tuple[float, ...], ...]
    expected_values: tuple[tuple[float, ...], ...]
    max_rel_l2_tol: float = 1e-3

    def validate(self) -> None:
        if not self.sample_id:
            raise PhysicsConfigError("sample_id must be non-empty")
        if not self.coords or len(self.coords) != len(self.features) or len(self.coords) != len(self.expected_values):
            raise PhysicsConfigError("coords, features, and expected_values must share non-empty point count")
        if self.max_rel_l2_tol <= 0.0 or not math.isfinite(self.max_rel_l2_tol):
            raise PhysicsConfigError("max_rel_l2_tol must be finite and positive")


@dataclass(frozen=True, slots=True)
class PhysicsVerificationBundle:
    """Tamper-evident release bundle locking physics weights, norm stats, and golden fields."""

    model_type: str
    domain_id: str
    parameter_digest: str
    norm_stats: PhysicsNormStats
    field_spec: PhysicalFieldSpec
    golden_samples: tuple[PhysicsGoldenSample, ...] = ()

    def validate(self) -> None:
        if not self.model_type or not self.domain_id or not self.parameter_digest:
            raise PhysicsConfigError("model_type, domain_id, and parameter_digest must be non-empty")
        self.norm_stats.validate()
        self.field_spec.validate()
        if self.norm_stats.domain_id != self.domain_id:
            raise PhysicsConfigError("norm_stats.domain_id must match bundle domain_id")
        if self.norm_stats.out_channels != self.field_spec.num_channels:
            raise PhysicsConfigError("norm_stats.out_channels must match field_spec.num_channels")
        for sample in self.golden_samples:
            sample.validate()

    def digest(self) -> str:
        self.validate()
        hasher = hashlib.sha256()
        hasher.update(PHYSICS_VERIFY_BUNDLE_DOMAIN)
        update_digest_str(hasher, self.model_type)
        update_digest_str(hasher, self.domain_id)
        update_digest_str(hasher, self.parameter_digest)
        update_digest_str(hasher, self.norm_stats.digest())
        update_digest_str(hasher, json.dumps(self.field_spec.to_dict(), sort_keys=True))
        hasher.update(struct.pack("<Q", len(self.golden_samples)))
        for s in self.golden_samples:
            update_digest_str(hasher, s.sample_id)
            hasher.update(struct.pack("<d", float(s.max_rel_l2_tol)))
        return hasher.hexdigest()

    def verify_fields(self, predict_fn: Any) -> tuple[bool, list[str]]:
        """Run every golden sample through ``predict_fn(coords, features) -> values``."""
        self.validate()
        failures: list[str] = []
        for sample in self.golden_samples:
            got = predict_fn(sample.coords, sample.features)
            if len(got) != len(sample.expected_values):
                failures.append(f"{sample.sample_id}: point count mismatch")
                continue
            err_sq = 0.0
            ref_sq = 0.0
            for pt_got, pt_ref in zip(got, sample.expected_values):
                for a, b in zip(pt_got, pt_ref):
                    fa, fb = float(a), float(b)
                    if not math.isfinite(fa):
                        failures.append(f"{sample.sample_id}: non-finite prediction")
                        break
                    err_sq += (fa - fb) ** 2
                    ref_sq += fb ** 2
            rel_l2 = math.sqrt(err_sq) / max(math.sqrt(ref_sq), 1e-12)
            if rel_l2 > sample.max_rel_l2_tol:
                failures.append(
                    f"{sample.sample_id}: rel_l2={rel_l2:.6g} > tol={sample.max_rel_l2_tol:.6g}"
                )
        return (len(failures) == 0), failures


__all__ = [
    "PHYSICS_NORM_DIGEST_DOMAIN",
    "PHYSICS_VERIFY_BUNDLE_DOMAIN",
    "VALID_FIELD_DTYPES",
    "VALID_GEOMETRY_KINDS",
    "VALID_OPERATOR_TYPES",
    "NeuralOperatorGeometry",
    "PhysicalFieldSpec",
    "PhysicsConfigError",
    "PhysicsFieldFrame",
    "PhysicsGoldenSample",
    "PhysicsNormStats",
    "PhysicsVerificationBundle",
    "PhysicsWorldModelGeometry",
]
