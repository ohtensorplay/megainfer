# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Dual-system low-latency VLA policy runtime & binary wire codec for megaInfer.

Design boundaries:
* Owns System-2 prefix snapshot caching, System-1 RTC action chunk generation,
  per-embodiment norm-stats enforcement, staleness/safety-epoch checks, and a
  compact binary frame codec (zero-dependency length-prefixed header + raw
  little-endian float32 action matrix).
* Never imports ROS 2, hardware SDKs, or physics simulators; edge clients
  (``openpi-client`` / Hebbian System-1 / ROS 2 bridges) talk to this runtime
  strictly through :class:`EmbodiedPolicyFrame` / :class:`PolicyStreamCodec`.
"""

from __future__ import annotations

import json
import struct
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import tensorplay as tp

from megainfer.contracts.embodied import (
    EmbodiedConfigError,
    EmbodiedPolicyFrame,
    EmbodimentNormStats,
)
from megainfer.contracts.embodied_modules import (
    PrefixContextSnapshot,
    UniversalVLAModel,
)

_FRAME_MAGIC = b"MGEM"
_FRAME_VERSION = 1
_HEADER_STRUCT = struct.Struct("<4sHII")  # magic, version, meta_len, actions_nbytes


class PolicyStreamError(ValueError):
    """Raised on malformed, stale, or mismatched embodied policy wire frames."""


class PolicyStreamCodec:
    """Compact binary codec for :class:`EmbodiedPolicyFrame` (zero external deps).

    Wire layout:
    * 14-byte header: ``b"MGEM"`` | uint16 version | uint32 json_meta_len | uint32 float32_bytes
    * UTF-8 JSON metadata (timestamps, policy_version, embodiment_id, RTC metadata, norm_digest)
    * Raw little-endian float32 payload of shape ``[chunk_horizon, action_dim]``
    """

    @staticmethod
    def encode(frame: EmbodiedPolicyFrame) -> bytes:
        frame.validate()
        meta = {
            "embodiment_id": frame.embodiment_id,
            "obs_ts_ns": frame.obs_ts_ns,
            "infer_done_ts_ns": frame.infer_done_ts_ns,
            "policy_version": frame.policy_version,
            "chunk_horizon": frame.chunk_horizon,
            "action_dim": frame.action_dim,
            "frozen_prefix_steps": frame.frozen_prefix_steps,
            "safety_epoch": frame.safety_epoch,
            "source": frame.source,
            "norm_digest": frame.norm_digest,
        }
        meta_bytes = json.dumps(meta, separators=(",", ":"), sort_keys=True).encode("utf-8")
        flat: list[float] = []
        for row in frame.actions:
            flat.extend(float(v) for v in row)
        payload = struct.pack(f"<{len(flat)}f", *flat)
        header = _HEADER_STRUCT.pack(_FRAME_MAGIC, _FRAME_VERSION, len(meta_bytes), len(payload))
        return header + meta_bytes + payload

    @staticmethod
    def decode(buf: bytes | memoryview) -> EmbodiedPolicyFrame:
        view = memoryview(buf)
        if len(view) < _HEADER_STRUCT.size:
            raise PolicyStreamError("truncated embodied policy frame header")
        magic, version, meta_len, payload_len = _HEADER_STRUCT.unpack_from(view, 0)
        if magic != _FRAME_MAGIC:
            raise PolicyStreamError(f"invalid frame magic: {bytes(magic)!r}")
        if version != _FRAME_VERSION:
            raise PolicyStreamError(f"unsupported frame version: {version}")
        total = _HEADER_STRUCT.size + meta_len + payload_len
        if len(view) != total:
            raise PolicyStreamError(f"frame length mismatch: expected {total}, got {len(view)}")
        meta_start = _HEADER_STRUCT.size
        meta_end = meta_start + meta_len
        try:
            meta = json.loads(bytes(view[meta_start:meta_end]).decode("utf-8"))
        except Exception as exc:
            raise PolicyStreamError(f"malformed frame metadata: {exc}") from exc

        horizon = int(meta["chunk_horizon"])
        dim = int(meta["action_dim"])
        expected_bytes = horizon * dim * 4
        if payload_len != expected_bytes:
            raise PolicyStreamError(
                f"action payload size mismatch: expected {expected_bytes}, got {payload_len}"
            )
        floats = struct.unpack_from(f"<{horizon * dim}f", view, meta_end)
        actions = tuple(
            tuple(floats[i * dim : (i + 1) * dim]) for i in range(horizon)
        )
        frame = EmbodiedPolicyFrame(
            embodiment_id=str(meta["embodiment_id"]),
            obs_ts_ns=int(meta["obs_ts_ns"]),
            infer_done_ts_ns=int(meta["infer_done_ts_ns"]),
            policy_version=int(meta["policy_version"]),
            chunk_horizon=horizon,
            action_dim=dim,
            actions=actions,
            frozen_prefix_steps=int(meta.get("frozen_prefix_steps", 0)),
            safety_epoch=int(meta.get("safety_epoch", 0)),
            source=str(meta.get("source", "policy")),
            norm_digest=str(meta.get("norm_digest", "")),
        )
        frame.validate()
        return frame


@dataclass(slots=True)
class DualSystemRuntimeConfig:
    """Configuration for :class:`DualSystemPolicyRuntime`."""

    max_prefix_age_ms: float = 2000.0
    default_num_steps: int | None = None
    default_rtc_schedule: str = "exp"
    default_max_guidance_weight: float = 5.0
    enable_cuda_graph: bool = False


class DualSystemPolicyRuntime:
    """Thread-safe System-2 (VLM prefix) + System-1 (ActionFlow + RTC) runtime.

    * Slow loop calls :meth:`update_prefix` whenever fresh camera frames or a new
      task instruction arrives (0.5–5 Hz).
    * Fast loop calls :meth:`step_action_chunk` at control rate (10–50 Hz) with
      real-time proprioception and the previous unexecuted chunk tail for RTC.
    * Safety epoch bumps (:meth:`bump_safety_epoch`) invalidate stale chunks on
      e-stop / human takeover so System-0 never replays pre-estop motions.
    """

    def __init__(
        self,
        model: UniversalVLAModel,
        *,
        norm_stats: Mapping[str, EmbodimentNormStats] | EmbodimentNormStats | None = None,
        config: DualSystemRuntimeConfig | None = None,
        policy_version: int = 0,
    ) -> None:
        self.model = model
        self.config = config or DualSystemRuntimeConfig()
        self._lock = threading.RLock()
        self._policy_version = int(policy_version)
        self._safety_epoch = 0
        self._prefixes: dict[str, PrefixContextSnapshot] = {}
        self._stats: dict[str, EmbodimentNormStats] = {}
        if isinstance(norm_stats, EmbodimentNormStats):
            norm_stats.validate()
            self._stats[norm_stats.embodiment_id] = norm_stats
        elif norm_stats is not None:
            for key, st in norm_stats.items():
                st.validate()
                self._stats[str(key)] = st

    @property
    def policy_version(self) -> int:
        with self._lock:
            return self._policy_version

    @property
    def safety_epoch(self) -> int:
        with self._lock:
            return self._safety_epoch

    def register_norm_stats(self, stats: EmbodimentNormStats) -> None:
        stats.validate()
        with self._lock:
            self._stats[stats.embodiment_id] = stats

    def bump_policy_version(self, new_version: int) -> None:
        if new_version < 0:
            raise EmbodiedConfigError("policy_version must be non-negative")
        with self._lock:
            self._policy_version = int(new_version)

    def bump_safety_epoch(self) -> int:
        """Advance safety epoch (e.g., on e-stop or human intervention) and clear stale prefixes."""
        with self._lock:
            self._safety_epoch += 1
            self._prefixes.clear()
            return self._safety_epoch

    def update_prefix(
        self,
        *,
        embodiment_id: str | None = None,
        pixel_values: tp.Tensor | None = None,
        text_context: tp.Tensor | None = None,
        obs_ts_ns: int | None = None,
    ) -> PrefixContextSnapshot:
        """Slow System-2 path: encode visual/language context and publish an immutable snapshot."""
        eid = embodiment_id or self.model.config.action_space.embodiment_id
        ts = time.time_ns() if obs_ts_ns is None else int(obs_ts_ns)
        with self._lock:
            version = self._policy_version
        with tp.inference_mode():
            snap = self.model.encode_prefix_context(
                pixel_values=pixel_values,
                text_context=text_context,
                obs_ts_ns=ts,
                policy_version=version,
                embodiment_id=eid,
            )
        with self._lock:
            self._prefixes[eid] = snap
        return snap

    def step_action_chunk(
        self,
        proprio: tp.Tensor,
        *,
        embodiment_id: str | None = None,
        embodiment_idx: tp.Tensor | None = None,
        obs_ts_ns: int | None = None,
        prev_action_chunk: tp.Tensor | None = None,
        inference_delay: int = 0,
        prefix_attention_horizon: int | None = None,
        num_steps: int | None = None,
    ) -> EmbodiedPolicyFrame:
        """Fast System-1 path: generate a time-stamped action chunk with optional RTC."""
        eid = embodiment_id or self.model.config.action_space.embodiment_id
        now_ns = time.time_ns() if obs_ts_ns is None else int(obs_ts_ns)
        with self._lock:
            snap = self._prefixes.get(eid)
            if snap is None:
                raise PolicyStreamError(
                    f"no System-2 PrefixContextSnapshot cached for embodiment {eid!r}"
                )
            age_ms = (now_ns - snap.obs_ts_ns) / 1e6
            if self.config.max_prefix_age_ms > 0.0 and age_ms > self.config.max_prefix_age_ms:
                raise PolicyStreamError(
                    f"System-2 prefix for {eid!r} is stale ({age_ms:.1f} ms > "
                    f"{self.config.max_prefix_age_ms:.1f} ms)"
                )
            stats = self._stats.get(eid)
            version = self._policy_version
            epoch = self._safety_epoch

        out = self.model.predict_action_chunk(
            proprio,
            snap,
            embodiment_idx=embodiment_idx,
            num_steps=num_steps or self.config.default_num_steps,
            prev_action_chunk=prev_action_chunk,
            inference_delay=inference_delay,
            prefix_attention_horizon=prefix_attention_horizon,
            rtc_schedule=self.config.default_rtc_schedule,
            max_guidance_weight=self.config.default_max_guidance_weight,
            norm_stats=stats,
            enable_cuda_graph=self.config.enable_cuda_graph,
        )
        done_ns = time.time_ns()
        active_dim = self.model.config.action_space.action_dim
        tensor = out.physical_actions if out.physical_actions is not None else out.actions[:, :, :active_dim]
        rows = tensor[0].float().cpu().tolist()
        actions = tuple(tuple(float(v) for v in row) for row in rows)
        frame = EmbodiedPolicyFrame(
            embodiment_id=eid,
            obs_ts_ns=now_ns,
            infer_done_ts_ns=max(done_ns, now_ns),
            policy_version=version,
            chunk_horizon=len(actions),
            action_dim=active_dim,
            actions=actions,
            frozen_prefix_steps=out.frozen_prefix_steps,
            safety_epoch=epoch,
            source="policy",
            norm_digest=stats.digest() if stats is not None else "",
        )
        frame.validate()
        return frame


__all__ = [
    "DualSystemPolicyRuntime",
    "DualSystemRuntimeConfig",
    "PolicyStreamCodec",
    "PolicyStreamError",
]
