# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Next-Gen CUA 2.0 serving session runtime, visual-context window, & binary wire codec.

Design boundaries:
* Owns per-session visual-context window management (sliding screenshot budget +
  initial-frame pinning + content-addressed identical-frame deduplication),
  canonical multi-dialect action decoding & coordinate projection, fail-closed
  safety gating, safety-epoch invalidation, and a compact binary wire codec
  (``MGCU`` framing, zero external dependencies).
* Never imports PyAutoGUI, Playwright, X11, VNC, or VM SDKs: external desktop /
  browser drivers (Cua Driver MCP, OSWorld daemon, E2B Desktop, Chrome CDP)
  communicate strictly via :class:`CUAActionPacket` / :class:`CUAFrameCodec`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import struct
import threading
import time
from collections.abc import Sequence
from typing import Any

from megainfer.contracts.cua import (
    CUAAction,
    CUAActionSpaceSpec,
    CUAConfigError,
    CUAObservationFrame,
    CUASafetyPolicy,
    CoordinateSpaceSpec,
    ScreenGeometry,
    parse_cua_actions,
)

_CUA_FRAME_MAGIC = b"MGCU"
_CUA_FRAME_VERSION = 1
_HEADER_STRUCT = struct.Struct("<4sHII")  # magic, version, meta_len, payload_len


class CUAStreamError(ValueError):
    """Raised on malformed, stale, or digest-mismatched CUA wire frames."""


@dataclasses.dataclass(frozen=True, slots=True)
class CUAActionPacket:
    """One timestamped, safety-epoch-guarded batch of executable CUA actions."""

    session_id: str
    turn: int
    obs_ts_ns: int
    infer_done_ts_ns: int
    policy_version: int
    safety_epoch: int
    coord_digest: str
    screen: ScreenGeometry
    actions: tuple[CUAAction, ...]
    media_payload: bytes = b""

    def validate(self) -> None:
        if not self.session_id:
            raise CUAStreamError("session_id must be non-empty")
        if self.turn < 0 or self.obs_ts_ns < 0 or self.infer_done_ts_ns < 0:
            raise CUAStreamError("turn and timestamps must be non-negative")
        if self.policy_version < 0 or self.safety_epoch < 0:
            raise CUAStreamError("policy_version and safety_epoch must be non-negative")
        if not self.coord_digest:
            raise CUAStreamError("coord_digest must be non-empty")
        self.screen.validate()
        for act in self.actions:
            act.validate()


class CUAFrameCodec:
    """Compact zero-dependency binary wire codec for :class:`CUAActionPacket`.

    Layout:
    * 14-byte header: ``b"MGCU"`` | uint16 version | uint32 json_meta_len | uint32 media_bytes
    * UTF-8 JSON metadata (session/turn/timestamps/coord_digest/actions)
    * Optional raw binary media payload (PNG/WebP/RGB screenshot or visual delta)
    """

    @staticmethod
    def encode(packet: CUAActionPacket) -> bytes:
        packet.validate()
        meta = {
            "session_id": packet.session_id,
            "turn": packet.turn,
            "obs_ts_ns": packet.obs_ts_ns,
            "infer_done_ts_ns": packet.infer_done_ts_ns,
            "policy_version": packet.policy_version,
            "safety_epoch": packet.safety_epoch,
            "coord_digest": packet.coord_digest,
            "screen": packet.screen.to_dict(),
            "actions": [a.to_dict() for a in packet.actions],
        }
        meta_bytes = json.dumps(meta, separators=(",", ":"), sort_keys=True).encode("utf-8")
        payload = bytes(packet.media_payload)
        header = _HEADER_STRUCT.pack(
            _CUA_FRAME_MAGIC, _CUA_FRAME_VERSION, len(meta_bytes), len(payload)
        )
        return header + meta_bytes + payload

    @staticmethod
    def decode(buf: bytes | memoryview) -> CUAActionPacket:
        view = memoryview(buf)
        if len(view) < _HEADER_STRUCT.size:
            raise CUAStreamError("truncated CUA frame header")
        magic, version, meta_len, payload_len = _HEADER_STRUCT.unpack_from(view, 0)
        if magic != _CUA_FRAME_MAGIC:
            raise CUAStreamError(f"invalid CUA frame magic: {bytes(magic)!r}")
        if version != _CUA_FRAME_VERSION:
            raise CUAStreamError(f"unsupported CUA frame version: {version}")
        total = _HEADER_STRUCT.size + meta_len + payload_len
        if len(view) != total:
            raise CUAStreamError(f"CUA frame length mismatch: expected {total}, got {len(view)}")
        meta_start = _HEADER_STRUCT.size
        meta_end = meta_start + meta_len
        try:
            meta = json.loads(bytes(view[meta_start:meta_end]).decode("utf-8"))
        except Exception as exc:
            raise CUAStreamError(f"malformed CUA frame metadata: {exc}") from exc
        actions = tuple(CUAAction.from_dict(item) for item in meta.get("actions", ()))
        packet = CUAActionPacket(
            session_id=str(meta["session_id"]),
            turn=int(meta["turn"]),
            obs_ts_ns=int(meta["obs_ts_ns"]),
            infer_done_ts_ns=int(meta["infer_done_ts_ns"]),
            policy_version=int(meta["policy_version"]),
            safety_epoch=int(meta["safety_epoch"]),
            coord_digest=str(meta["coord_digest"]),
            screen=ScreenGeometry.from_dict(meta["screen"]),
            actions=actions,
            media_payload=bytes(view[meta_end:]),
        )
        packet.validate()
        return packet


@dataclasses.dataclass(slots=True)
class VisualContextWindow:
    """Sliding visual-history manager with content-addressed deduplication.

    Long-horizon CUA episodes (30–100 turns) cannot keep every historical 1080p
    screenshot in active VLM context. This tracker:
    * Deduplicates identical consecutive frames via SHA-256 content hash and
      counts consecutive ``unchanged_streak`` steps (no-op / stuck detection);
    * Keeps full visual tokens active only for the most recent
      ``max_active_frames`` screenshots (plus optionally pinning turn 0);
    * Marks evicted historical frames with ``evicted=True`` so callers and
      ``AgentTrajectory.media_attachments`` retain exact provenance without
      blowing KV cache memory.
    """

    max_active_frames: int = 4
    pin_initial_frame: bool = True
    frames: list[CUAObservationFrame] = dataclasses.field(default_factory=list)
    cache_hits: int = 0
    unchanged_streak: int = 0
    _seen_hashes: set[str] = dataclasses.field(default_factory=set)

    def __post_init__(self) -> None:
        if self.max_active_frames <= 0:
            raise CUAConfigError("max_active_frames must be positive")

    def ingest(
        self,
        *,
        screen: ScreenGeometry,
        content_hash: str | None = None,
        raw_bytes: bytes | None = None,
        turn: int | None = None,
        obs_ts_ns: int | None = None,
        axtree_digest: str = "",
        active_app: str = "",
        active_url: str = "",
        media_handle: int | None = None,
        tokens_per_patch: int = 1,
    ) -> CUAObservationFrame:
        """Record a new screenshot observation and evict stale frames beyond budget."""
        screen.validate()
        if content_hash is None:
            if raw_bytes is None:
                raise CUAConfigError("ingest requires either content_hash or raw_bytes")
            content_hash = hashlib.sha256(raw_bytes).hexdigest()

        prev_hash = self.frames[-1].content_hash if self.frames else None
        unchanged = prev_hash == content_hash
        if content_hash in self._seen_hashes:
            self.cache_hits += 1
        self._seen_hashes.add(content_hash)
        self.unchanged_streak = self.unchanged_streak + 1 if unchanged else 0

        grid_hw = screen.patch_grid_hw()
        num_tokens = max(1, grid_hw[0] * grid_hw[1] * max(1, int(tokens_per_patch)))
        frame = CUAObservationFrame(
            obs_ts_ns=time.time_ns() if obs_ts_ns is None else int(obs_ts_ns),
            screen=screen,
            content_hash=str(content_hash),
            grid_hw=grid_hw,
            num_visual_tokens=num_tokens,
            turn=len(self.frames) if turn is None else int(turn),
            axtree_digest=axtree_digest,
            active_app=active_app,
            active_url=active_url,
            media_handle=media_handle,
            evicted=False,
            screen_unchanged=unchanged,
        )
        frame.validate()
        self.frames.append(frame)
        self._enforce_budget()
        return self.frames[-1]

    def _enforce_budget(self) -> None:
        active_indices = [i for i, f in enumerate(self.frames) if not f.evicted]
        if len(active_indices) <= self.max_active_frames:
            return
        pinned = {0} if (self.pin_initial_frame and self.frames) else set()
        evictable = [i for i in active_indices if i not in pinned]
        need_evict = len(active_indices) - self.max_active_frames
        for idx in evictable[:need_evict]:
            old = self.frames[idx]
            self.frames[idx] = dataclasses.replace(old, evicted=True)

    def active_frames(self) -> list[CUAObservationFrame]:
        return [f for f in self.frames if not f.evicted]

    def active_visual_tokens(self) -> int:
        return sum(f.num_visual_tokens for f in self.frames if not f.evicted)

    def evicted_count(self) -> int:
        return sum(1 for f in self.frames if f.evicted)

    def clone(self) -> VisualContextWindow:
        """Deep copy for Co-Fork branching without mutating sibling state."""
        cloned = VisualContextWindow(
            max_active_frames=self.max_active_frames,
            pin_initial_frame=self.pin_initial_frame,
            frames=list(self.frames),
            cache_hits=self.cache_hits,
            unchanged_streak=self.unchanged_streak,
        )
        cloned._seen_hashes = set(self._seen_hashes)
        return cloned


@dataclasses.dataclass(slots=True)
class CUARuntimeConfig:
    """Configuration for :class:`CUARuntimeSession`."""

    max_active_frames: int = 4
    pin_initial_frame: bool = True
    max_obs_age_ms: float = 30_000.0
    project_to_native_pixels: bool = True


class CUARuntimeSession:
    """Thread-safe CUA serving session: visual window + parser + coord projection + safety gate."""

    def __init__(
        self,
        session_id: str,
        *,
        action_space: CUAActionSpaceSpec | None = None,
        safety_policy: CUASafetyPolicy | None = None,
        config: CUARuntimeConfig | None = None,
        policy_version: int = 0,
    ) -> None:
        if not session_id:
            raise CUAConfigError("session_id must be non-empty")
        self.session_id = str(session_id)
        self.action_space = action_space or CUAActionSpaceSpec()
        self.action_space.validate()
        self.safety_policy = safety_policy or CUASafetyPolicy()
        self.safety_policy.validate()
        self.config = config or CUARuntimeConfig()
        self._lock = threading.RLock()
        self._policy_version = int(policy_version)
        self._safety_epoch = 0
        self._turn = 0
        self._window = VisualContextWindow(
            max_active_frames=self.config.max_active_frames,
            pin_initial_frame=self.config.pin_initial_frame,
        )
        self.rejected_actions = 0

    @property
    def policy_version(self) -> int:
        with self._lock:
            return self._policy_version

    @property
    def safety_epoch(self) -> int:
        with self._lock:
            return self._safety_epoch

    @property
    def coord_spec(self) -> CoordinateSpaceSpec:
        return self.action_space.coord_spec

    @property
    def visual_window(self) -> VisualContextWindow:
        return self._window

    def bump_policy_version(self, new_version: int) -> None:
        if new_version < 0:
            raise CUAConfigError("policy_version must be non-negative")
        with self._lock:
            self._policy_version = int(new_version)

    def bump_safety_epoch(self) -> int:
        """Invalidate in-flight actions (e.g., on human takeover or security alert)."""
        with self._lock:
            self._safety_epoch += 1
            return self._safety_epoch

    def ingest_observation(
        self,
        *,
        screen: ScreenGeometry | None = None,
        content_hash: str | None = None,
        raw_bytes: bytes | None = None,
        obs_ts_ns: int | None = None,
        axtree_digest: str = "",
        active_app: str = "",
        active_url: str = "",
        media_handle: int | None = None,
    ) -> CUAObservationFrame:
        with self._lock:
            scr = screen or self.action_space.coord_spec.screen
            return self._window.ingest(
                screen=scr,
                content_hash=content_hash,
                raw_bytes=raw_bytes,
                turn=self._turn,
                obs_ts_ns=obs_ts_ns,
                axtree_digest=axtree_digest,
                active_app=active_app,
                active_url=active_url,
                media_handle=media_handle,
            )

    def decode_and_guard_actions(
        self,
        raw_model_output: str,
        *,
        expected_safety_epoch: int | None = None,
        target_screen: ScreenGeometry | None = None,
    ) -> tuple[CUAActionPacket | None, list[str]]:
        """Parse model output, check safety fail-closed, project coordinates, emit packet."""
        with self._lock:
            if expected_safety_epoch is not None and expected_safety_epoch != self._safety_epoch:
                return None, [
                    f"stale safety_epoch {expected_safety_epoch} != active {self._safety_epoch}"
                ]
            try:
                parsed = parse_cua_actions(raw_model_output)
            except CUAConfigError as exc:
                self.rejected_actions += 1
                return None, [str(exc)]

            if len(parsed) > self.action_space.max_actions_per_turn:
                self.rejected_actions += 1
                return None, [
                    f"turn emitted {len(parsed)} actions > max_actions_per_turn "
                    f"{self.action_space.max_actions_per_turn}"
                ]

            errors: list[str] = []
            for act in parsed:
                ok, reason = self.safety_policy.check_action(
                    act,
                    coord_spec=self.action_space.coord_spec,
                    profile=self.action_space.tool_profile,
                )
                if not ok:
                    errors.append(reason)
            if errors:
                self.rejected_actions += len(errors)
                return None, errors

            latest_obs = self._window.frames[-1] if self._window.frames else None
            scr = target_screen or (
                latest_obs.screen if latest_obs is not None else self.action_space.coord_spec.screen
            )
            obs_ts_ns = latest_obs.obs_ts_ns if latest_obs is not None else time.time_ns()
            projected: list[CUAAction] = (
                [act.to_native_pixels(self.action_space.coord_spec, target_screen=scr) for act in parsed]
                if self.config.project_to_native_pixels
                else list(parsed)
            )
            packet = CUAActionPacket(
                session_id=self.session_id,
                turn=self._turn,
                obs_ts_ns=obs_ts_ns,
                infer_done_ts_ns=time.time_ns(),
                policy_version=self._policy_version,
                safety_epoch=self._safety_epoch,
                coord_digest=self.action_space.coord_spec.digest(),
                screen=scr,
                actions=tuple(projected),
            )
            self._turn += 1
            return packet, []


__all__ = [
    "CUAActionPacket",
    "CUAFrameCodec",
    "CUARuntimeConfig",
    "CUARuntimeSession",
    "CUAStreamError",
    "VisualContextWindow",
]
