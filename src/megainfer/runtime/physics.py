# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Continuous physical field serving runtime and compact binary wire codec for megaInfer.

Design boundaries:
* Owns manifest-locked :class:`PhysicsNormStats` enforcement, model version
  tracking, FP32/FP64 precision guarding, and a zero-dependency binary wire
  codec (:class:`FieldStreamCodec`, magic ``b"MGPH"``) for streaming 3D mesh,
  point-cloud, and continuous field predictions.
* Never imports CAD kernels, VTK/ParaView, or external CFD solvers into the
  serving runtime; upstream engineering tools talk strictly via
  :class:`PhysicsFieldFrame` / :class:`FieldStreamCodec`.
"""

from __future__ import annotations

import json
import struct
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import tensorplay as tp

from megainfer.contracts.physics import (
    PhysicsConfigError,
    PhysicsFieldFrame,
    PhysicsNormStats,
)
from megainfer.contracts.physics_modules import UniversalNeuralOperator

_FIELD_MAGIC = b"MGPH"
_FIELD_VERSION = 1
_HEADER_STRUCT = struct.Struct("<4sHIII")  # magic, version, meta_len, coords_bytes, values_bytes


class FieldStreamError(ValueError):
    """Raised on malformed or mismatched continuous-field wire frames."""


class FieldStreamCodec:
    """Compact zero-dependency binary codec for :class:`PhysicsFieldFrame`.

    Wire layout:
    * 18-byte header: ``b"MGPH"`` | uint16 version | uint32 meta_len |
      uint32 coords_nbytes | uint32 values_nbytes
    * UTF-8 JSON metadata (geometry_id, shapes, timestamps, dtype, norm_digest)
    * Raw little-endian float32/float64 coordinates ``[num_points, coord_dim]``
    * Raw little-endian float32/float64 field values ``[num_points, out_channels]``
    """

    @staticmethod
    def encode(frame: PhysicsFieldFrame) -> bytes:
        frame.validate()
        fmt_char = "d" if frame.dtype == "float64" else "f"
        meta = {
            "geometry_id": frame.geometry_id,
            "num_points": frame.num_points,
            "coord_dim": frame.coord_dim,
            "out_channels": frame.out_channels,
            "field_names": list(frame.field_names),
            "obs_ts_ns": frame.obs_ts_ns,
            "infer_done_ts_ns": frame.infer_done_ts_ns,
            "model_version": frame.model_version,
            "norm_digest": frame.norm_digest,
            "dtype": frame.dtype,
        }
        meta_bytes = json.dumps(meta, separators=(",", ":"), sort_keys=True).encode("utf-8")
        flat_c = [float(v) for row in frame.coords for v in row]
        flat_v = [float(v) for row in frame.values for v in row]
        coords_bytes = struct.pack(f"<{len(flat_c)}{fmt_char}", *flat_c)
        values_bytes = struct.pack(f"<{len(flat_v)}{fmt_char}", *flat_v)
        header = _HEADER_STRUCT.pack(
            _FIELD_MAGIC,
            _FIELD_VERSION,
            len(meta_bytes),
            len(coords_bytes),
            len(values_bytes),
        )
        return header + meta_bytes + coords_bytes + values_bytes

    @staticmethod
    def decode(buf: bytes | memoryview) -> PhysicsFieldFrame:
        view = memoryview(buf)
        if len(view) < _HEADER_STRUCT.size:
            raise FieldStreamError("truncated physics field frame header")
        magic, version, meta_len, coords_len, values_len = _HEADER_STRUCT.unpack_from(view, 0)
        if magic != _FIELD_MAGIC:
            raise FieldStreamError(f"invalid field frame magic: {bytes(magic)!r}")
        if version != _FIELD_VERSION:
            raise FieldStreamError(f"unsupported field frame version: {version}")
        total = _HEADER_STRUCT.size + meta_len + coords_len + values_len
        if len(view) != total:
            raise FieldStreamError(f"field frame length mismatch: expected {total}, got {len(view)}")
        meta_start = _HEADER_STRUCT.size
        meta_end = meta_start + meta_len
        try:
            meta = json.loads(bytes(view[meta_start:meta_end]).decode("utf-8"))
        except Exception as exc:
            raise FieldStreamError(f"malformed field frame metadata: {exc}") from exc

        dtype = str(meta.get("dtype", "float32"))
        if dtype not in {"float32", "float64"}:
            raise FieldStreamError(f"unsupported field frame dtype: {dtype!r}")
        elem_size = 8 if dtype == "float64" else 4
        fmt_char = "d" if dtype == "float64" else "f"

        n_pts = int(meta["num_points"])
        c_dim = int(meta["coord_dim"])
        o_dim = int(meta["out_channels"])
        exp_c = n_pts * c_dim * elem_size
        exp_v = n_pts * o_dim * elem_size
        if coords_len != exp_c or values_len != exp_v:
            raise FieldStreamError(
                f"payload size mismatch: got ({coords_len}, {values_len}), expected ({exp_c}, {exp_v})"
            )

        coords_raw = struct.unpack_from(f"<{n_pts * c_dim}{fmt_char}", view, meta_end)
        values_raw = struct.unpack_from(f"<{n_pts * o_dim}{fmt_char}", view, meta_end + coords_len)
        coords = tuple(tuple(coords_raw[i * c_dim : (i + 1) * c_dim]) for i in range(n_pts))
        values = tuple(tuple(values_raw[i * o_dim : (i + 1) * o_dim]) for i in range(n_pts))
        frame = PhysicsFieldFrame(
            geometry_id=str(meta["geometry_id"]),
            num_points=n_pts,
            coord_dim=c_dim,
            out_channels=o_dim,
            coords=coords,
            values=values,
            field_names=tuple(str(x) for x in meta.get("field_names", ())),
            obs_ts_ns=int(meta.get("obs_ts_ns", 0)),
            infer_done_ts_ns=int(meta.get("infer_done_ts_ns", 0)),
            model_version=int(meta.get("model_version", 0)),
            norm_digest=str(meta.get("norm_digest", "")),
            dtype=dtype,
        )
        frame.validate()
        return frame


@dataclass(slots=True)
class PhysicsRuntimeConfig:
    """Configuration for :class:`PhysicsFieldRuntime`."""

    output_dtype: str = "float32"  # "float32" | "float64"
    field_names: tuple[str, ...] = ()


class PhysicsFieldRuntime:
    """Thread-safe inference runtime for continuous-field neural operators."""

    def __init__(
        self,
        model: UniversalNeuralOperator,
        *,
        norm_stats: Mapping[str, PhysicsNormStats] | PhysicsNormStats | None = None,
        config: PhysicsRuntimeConfig | None = None,
        model_version: int = 0,
    ) -> None:
        self.model = model
        self.config = config or PhysicsRuntimeConfig()
        self._lock = threading.RLock()
        self._model_version = int(model_version)
        self._stats: dict[str, PhysicsNormStats] = {}
        if isinstance(norm_stats, PhysicsNormStats):
            norm_stats.validate()
            self._stats[norm_stats.domain_id] = norm_stats
        elif norm_stats is not None:
            for k, v in norm_stats.items():
                v.validate()
                self._stats[str(k)] = v

    @property
    def model_version(self) -> int:
        with self._lock:
            return self._model_version

    def bump_model_version(self, version: int) -> None:
        if version < 0:
            raise PhysicsConfigError("model_version must be non-negative")
        with self._lock:
            self._model_version = int(version)

    def register_norm_stats(self, stats: PhysicsNormStats) -> None:
        stats.validate()
        with self._lock:
            self._stats[stats.domain_id] = stats

    def predict_frame(
        self,
        coords: tp.Tensor | Sequence[Sequence[float]],
        features: tp.Tensor | Sequence[Sequence[float]],
        *,
        geometry_id: str = "default",
        domain_id: str | None = None,
        physics_prompt: tp.Tensor | None = None,
        t: tp.Tensor | None = None,
        obs_ts_ns: int | None = None,
    ) -> PhysicsFieldFrame:
        """Evaluate the operator and emit a signed :class:`PhysicsFieldFrame`."""
        ts_start = time.time_ns() if obs_ts_ns is None else int(obs_ts_ns)
        with self._lock:
            version = self._model_version
            stats = self._stats.get(domain_id or geometry_id)

        dev = next(self.model.parameters()).device
        dty = next(self.model.parameters()).dtype
        c_t = coords if isinstance(coords, tp.Tensor) else tp.tensor(coords, dtype=dty, device=dev)
        f_t = features if isinstance(features, tp.Tensor) else tp.tensor(features, dtype=dty, device=dev)
        if c_t.dim() == 2:
            c_t = c_t.unsqueeze(0)
        if f_t.dim() == 2:
            f_t = f_t.unsqueeze(0)

        if stats is not None and stats.in_channels > 0:
            f_rows = f_t[0].detach().to("cpu", dtype=tp.float64).tolist()
            f_norm = [stats.normalize_input(row) for row in f_rows]
            f_t = tp.tensor(f_norm, dtype=dty, device=dev).unsqueeze(0)

        with tp.inference_mode():
            pred = self.model(c_t, f_t, physics_prompt=physics_prompt, t=t)

        pred_rows = pred[0].detach().to("cpu", dtype=tp.float64).tolist()
        if stats is not None:
            pred_rows = [list(stats.denormalize_output(row)) for row in pred_rows]
        coord_rows = c_t[0].detach().to("cpu", dtype=tp.float64).tolist()
        ts_done = time.time_ns()

        frame = PhysicsFieldFrame(
            geometry_id=str(geometry_id),
            num_points=len(coord_rows),
            coord_dim=len(coord_rows[0]),
            out_channels=len(pred_rows[0]),
            coords=tuple(tuple(float(x) for x in r) for r in coord_rows),
            values=tuple(tuple(float(x) for x in r) for r in pred_rows),
            field_names=self.config.field_names,
            obs_ts_ns=ts_start,
            infer_done_ts_ns=ts_done,
            model_version=version,
            norm_digest=stats.digest() if stats is not None else "",
            dtype=self.config.output_dtype,
        )
        frame.validate()
        return frame


__all__ = [
    "FieldStreamCodec",
    "FieldStreamError",
    "PhysicsFieldRuntime",
    "PhysicsRuntimeConfig",
]
