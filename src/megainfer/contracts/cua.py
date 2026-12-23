# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""GPU-free SSOT contracts for Next-Gen Computer-Use Agents (CUA 2.0).

Shared across ``megaInfer`` (multi-turn VLM serving, visual-context caching,
multi-dialect action canonicalization, fail-closed safety gating),
``megaTrain`` (interleaved GUI/grounding SFT & resolution-jitter training with
manifest-locked coordinate contracts), and ``megaRL`` (multimodal Token-First
Agentic RL, KV × VM/Desktop Co-Forking, RLVR verifiable rewards, and Behavior
Best-of-N reranking) with zero TensorPlay, PyAutoGUI, Playwright, or VM SDK
imports.

Design redlines:
* No desktop automation driver (PyAutoGUI, Playwright, X11, VNC, Docker, VMware)
  ever enters this package. Execution backends sit behind narrow wire protocols.
* Coordinate & smart-resize semantics (:class:`CoordinateSpaceSpec`) hash into
  a canonical SHA-256 digest locked into checkpoint manifests so training, RL
  rollouts, and inference serving cannot silently drift click coordinates.
* Hybrid GUI + Programmatic API/Code actions (Agent S3 / Cua Driver / ComputerRL
  pattern) share one typed contract (:class:`CUAAction`) governed by declarative
  :class:`CUAToolProfile` and fail-closed :class:`CUASafetyPolicy`.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from megainfer.contracts.digest import update_digest_str

CUA_COORD_DIGEST_DOMAIN = b"megainfer-cua-coord-spec-v1"
CUA_PARITY_BUNDLE_DOMAIN = b"megainfer-cua-parity-bundle-v1"

VALID_COORD_MODES = frozenset(
    {
        "normalized_1000",
        "normalized_unit",
        "smart_resized_pixels",
        "native_pixels",
    }
)
VALID_CUA_PLATFORMS = frozenset(
    {
        "linux",
        "macos",
        "windows",
        "browser",
        "android",
        "ios",
        "hybrid",
    }
)
VALID_CUA_PROFILES = frozenset(
    {
        "gui_only",
        "gui_axtree",
        "hybrid_code",
        "browser_dom",
        "mobile_touch",
        "readonly",
    }
)
VALID_CUA_ACTION_KINDS = frozenset(
    {
        "click",
        "double_click",
        "triple_click",
        "right_click",
        "middle_click",
        "move",
        "mouse_down",
        "mouse_up",
        "drag",
        "scroll",
        "type",
        "key",
        "hotkey",
        "wait",
        "swipe",
        "long_press",
        "open_url",
        "screenshot",
        "exec_bash",
        "exec_python",
        "browser_eval",
        "mcp_call",
        "done",
        "fail",
    }
)
VALID_MOUSE_BUTTONS = frozenset({"left", "right", "middle"})

_UI_TARS_ALIAS: dict[str, str] = {
    "click": "click",
    "left_single": "click",
    "left_double": "double_click",
    "double_click": "double_click",
    "right_single": "right_click",
    "right_click": "right_click",
    "middle_click": "middle_click",
    "drag": "drag",
    "left_drag": "drag",
    "hotkey": "hotkey",
    "key": "key",
    "press": "key",
    "type": "type",
    "write": "type",
    "scroll": "scroll",
    "wait": "wait",
    "move": "move",
    "mouse_move": "move",
    "move_to": "move",
    "swipe": "swipe",
    "long_press": "long_press",
    "finished": "done",
    "finish": "done",
    "done": "done",
    "call_user": "fail",
    "fail": "fail",
    "screenshot": "screenshot",
    "bash": "exec_bash",
    "exec_bash": "exec_bash",
    "python": "exec_python",
    "exec_python": "exec_python",
    "open_url": "open_url",
    "navigate": "open_url",
    "browser_eval": "browser_eval",
    "mcp_call": "mcp_call",
}

_DEFAULT_BLOCKED_COMMANDS: tuple[str, ...] = (
    r"\brm\s+-(?:rf|fr)\s+/(?:\s|$)",
    r"\bmkfs(?:\.\w+)?\b",
    r"\bdd\s+if=",
    r":\(\)\s*\{\s*:\|:\s*&\s*\}\s*;",
    r"\bshutdown\b",
    r"\breboot\b",
    r"\bpoweroff\b",
    r"\bcurl\b.*\|\s*(?:sh|bash)\b",
    r"\bwget\b.*\|\s*(?:sh|bash)\b",
)


class CUAConfigError(ValueError):
    """Raised when a CUA geometry, coordinate spec, safety policy, or action is invalid."""


def _round_by_factor(number: float, factor: int) -> int:
    return round(number / factor) * factor


def _floor_by_factor(number: float, factor: int) -> int:
    return math.floor(number / factor) * factor


def _ceil_by_factor(number: float, factor: int) -> int:
    return math.ceil(number / factor) * factor


def smart_resize_dimensions(
    height: int,
    width: int,
    *,
    factor: int = 28,
    min_pixels: int = 100 * 28 * 28,
    max_pixels: int = 16384 * 28 * 28,
    max_ratio: float = 200.0,
) -> tuple[int, int]:
    """Qwen2.5-VL / Qwen3-VL / UI-TARS canonical smart-resize ``(h_bar, w_bar)``."""
    if height <= 0 or width <= 0:
        raise CUAConfigError(f"screen dimensions must be positive, got ({width}, {height})")
    if factor <= 0:
        raise CUAConfigError("smart_resize factor must be positive")
    if min_pixels <= 0 or max_pixels < min_pixels:
        raise CUAConfigError("invalid min_pixels/max_pixels bounds")
    ratio = max(height, width) / min(height, width)
    if ratio > max_ratio:
        raise CUAConfigError(f"aspect ratio {ratio:.2f} exceeds max_ratio {max_ratio}")
    h_bar = max(factor, _round_by_factor(height, factor))
    w_bar = max(factor, _round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, _floor_by_factor(height / beta, factor))
        w_bar = max(factor, _floor_by_factor(width / beta, factor))
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = max(factor, _ceil_by_factor(height / beta, factor))
        w_bar = max(factor, _ceil_by_factor(width / beta, factor))
    return int(h_bar), int(w_bar)


@dataclass(frozen=True, slots=True)
class ScreenGeometry:
    """Display / viewport geometry contract (logical + backing DPI + VLM resize grid)."""

    width: int = 1920
    height: int = 1080
    scale_factor: float = 1.0
    smart_resize_factor: int = 28
    min_pixels: int = 100 * 28 * 28
    max_pixels: int = 16384 * 28 * 28

    def validate(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise CUAConfigError("ScreenGeometry width and height must be positive")
        if self.scale_factor <= 0.0 or not math.isfinite(self.scale_factor):
            raise CUAConfigError("scale_factor must be finite and positive")
        if self.smart_resize_factor <= 0:
            raise CUAConfigError("smart_resize_factor must be positive")
        if self.min_pixels <= 0 or self.max_pixels < self.min_pixels:
            raise CUAConfigError("invalid min_pixels/max_pixels range")

    def smart_resized_hw(self) -> tuple[int, int]:
        self.validate()
        return smart_resize_dimensions(
            self.height,
            self.width,
            factor=self.smart_resize_factor,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )

    def patch_grid_hw(self) -> tuple[int, int]:
        h_bar, w_bar = self.smart_resized_hw()
        return h_bar // self.smart_resize_factor, w_bar // self.smart_resize_factor

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "scale_factor": self.scale_factor,
            "smart_resize_factor": self.smart_resize_factor,
            "min_pixels": self.min_pixels,
            "max_pixels": self.max_pixels,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ScreenGeometry:
        spec = cls(
            width=int(raw.get("width", 1920)),
            height=int(raw.get("height", 1080)),
            scale_factor=float(raw.get("scale_factor", 1.0)),
            smart_resize_factor=int(raw.get("smart_resize_factor", 28)),
            min_pixels=int(raw.get("min_pixels", 100 * 28 * 28)),
            max_pixels=int(raw.get("max_pixels", 16384 * 28 * 28)),
        )
        spec.validate()
        return spec


@dataclass(frozen=True, slots=True)
class CoordinateSpaceSpec:
    """Manifest-locked coordinate space contract eliminating train/RL/serving drift.

    Supports all four major CUA conventions:
    * ``normalized_1000`` — UI-TARS / Qwen3-VL / OpenCUA ``[0, 1000]`` integer/float grid
    * ``normalized_unit`` — ``[0.0, 1.0]`` unit square
    * ``smart_resized_pixels`` — Qwen2.5-VL resized pixel coordinates ``[0, w_bar] × [0, h_bar]``
    * ``native_pixels`` — raw logical screen pixels ``[0, width] × [0, height]``
    """

    mode: str = "normalized_1000"
    screen: ScreenGeometry = field(default_factory=ScreenGeometry)
    origin: str = "top_left"
    clamp_to_bounds: bool = True

    def validate(self) -> None:
        if self.mode not in VALID_COORD_MODES:
            raise CUAConfigError(
                f"unsupported coordinate mode {self.mode!r}; expected one of {sorted(VALID_COORD_MODES)}"
            )
        if self.origin != "top_left":
            raise CUAConfigError(f"unsupported coordinate origin {self.origin!r}")
        self.screen.validate()

    def _bounds_wh(self) -> tuple[float, float]:
        if self.mode == "normalized_1000":
            return 1000.0, 1000.0
        if self.mode == "normalized_unit":
            return 1.0, 1.0
        if self.mode == "smart_resized_pixels":
            h_bar, w_bar = self.screen.smart_resized_hw()
            return float(w_bar), float(h_bar)
        return float(self.screen.width), float(self.screen.height)

    def to_unit_xy(self, x: float, y: float) -> tuple[float, float]:
        self.validate()
        if not (math.isfinite(x) and math.isfinite(y)):
            raise CUAConfigError(f"non-finite coordinates: ({x}, {y})")
        max_x, max_y = self._bounds_wh()
        ux = float(x) / max_x
        uy = float(y) / max_y
        if self.clamp_to_bounds:
            ux = max(0.0, min(1.0, ux))
            uy = max(0.0, min(1.0, uy))
        return ux, uy

    def from_unit_xy(self, ux: float, uy: float) -> tuple[float, float]:
        self.validate()
        if not (math.isfinite(ux) and math.isfinite(uy)):
            raise CUAConfigError(f"non-finite unit coordinates: ({ux}, {uy})")
        if self.clamp_to_bounds:
            ux = max(0.0, min(1.0, float(ux)))
            uy = max(0.0, min(1.0, float(uy)))
        max_x, max_y = self._bounds_wh()
        return ux * max_x, uy * max_y

    def to_native_xy(
        self, x: float, y: float, *, target_screen: ScreenGeometry | None = None
    ) -> tuple[int, int]:
        """Project a point in this coordinate space to integer native screen pixels."""
        ux, uy = self.to_unit_xy(x, y)
        scr = target_screen or self.screen
        scr.validate()
        px = int(round(ux * (scr.width - 1)))
        py = int(round(uy * (scr.height - 1)))
        if self.clamp_to_bounds:
            px = max(0, min(scr.width - 1, px))
            py = max(0, min(scr.height - 1, py))
        return px, py

    def from_native_xy(
        self, px: float, py: float, *, source_screen: ScreenGeometry | None = None
    ) -> tuple[float, float]:
        """Convert raw pixel coordinates into this canonical coordinate space."""
        scr = source_screen or self.screen
        scr.validate()
        ux = float(px) / max(1.0, float(scr.width - 1))
        uy = float(py) / max(1.0, float(scr.height - 1))
        return self.from_unit_xy(ux, uy)

    def convert_point(
        self, x: float, y: float, target: CoordinateSpaceSpec
    ) -> tuple[float, float]:
        ux, uy = self.to_unit_xy(x, y)
        return target.from_unit_xy(ux, uy)

    def convert_box(
        self,
        box: tuple[float, float, float, float],
        target: CoordinateSpaceSpec,
    ) -> tuple[float, float, float, float]:
        x1, y1 = self.convert_point(box[0], box[1], target)
        x2, y2 = self.convert_point(box[2], box[3], target)
        return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

    def digest(self) -> str:
        """Canonical SHA-256 digest locked into checkpoint manifests and wire frames."""
        self.validate()
        hasher = hashlib.sha256()
        hasher.update(CUA_COORD_DIGEST_DOMAIN)
        update_digest_str(hasher, self.mode)
        update_digest_str(hasher, self.origin)
        hasher.update(struct.pack("<B", 1 if self.clamp_to_bounds else 0))
        hasher.update(
            struct.pack(
                "<IIdIQQ",
                self.screen.width,
                self.screen.height,
                float(self.screen.scale_factor),
                self.screen.smart_resize_factor,
                self.screen.min_pixels,
                self.screen.max_pixels,
            )
        )
        return hasher.hexdigest()

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "mode": self.mode,
            "screen": self.screen.to_dict(),
            "origin": self.origin,
            "clamp_to_bounds": self.clamp_to_bounds,
            "coord_digest": self.digest(),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CoordinateSpaceSpec:
        spec = cls(
            mode=str(raw.get("mode", "normalized_1000")),
            screen=ScreenGeometry.from_dict(raw.get("screen", {})),
            origin=str(raw.get("origin", "top_left")),
            clamp_to_bounds=bool(raw.get("clamp_to_bounds", True)),
        )
        spec.validate()
        expected = raw.get("coord_digest")
        if expected is not None and str(expected) != spec.digest():
            raise CUAConfigError(
                f"CoordinateSpaceSpec digest mismatch: expected {expected}, got {spec.digest()}"
            )
        return spec


@dataclass(frozen=True, slots=True)
class CUAToolProfile:
    """Declarative capability profile governing GUI vs programmatic/API actions."""

    profile: str = "hybrid_code"
    allowed_actions: tuple[str, ...] = ()
    allowed_mcp_tools: tuple[str, ...] | None = None

    @classmethod
    def default_for(cls, profile: str) -> CUAToolProfile:
        if profile not in VALID_CUA_PROFILES:
            raise CUAConfigError(
                f"unsupported CUA profile {profile!r}; expected one of {sorted(VALID_CUA_PROFILES)}"
            )
        gui_base = (
            "click",
            "double_click",
            "triple_click",
            "right_click",
            "middle_click",
            "move",
            "mouse_down",
            "mouse_up",
            "drag",
            "scroll",
            "type",
            "key",
            "hotkey",
            "wait",
            "screenshot",
            "done",
            "fail",
        )
        if profile == "gui_only":
            return cls(profile=profile, allowed_actions=gui_base)
        if profile == "gui_axtree":
            return cls(profile=profile, allowed_actions=gui_base + ("open_url",))
        if profile == "hybrid_code":
            return cls(
                profile=profile,
                allowed_actions=gui_base
                + ("open_url", "exec_bash", "exec_python", "browser_eval", "mcp_call"),
            )
        if profile == "browser_dom":
            return cls(
                profile=profile,
                allowed_actions=(
                    "click",
                    "double_click",
                    "right_click",
                    "move",
                    "drag",
                    "scroll",
                    "type",
                    "key",
                    "hotkey",
                    "wait",
                    "open_url",
                    "screenshot",
                    "browser_eval",
                    "mcp_call",
                    "done",
                    "fail",
                ),
            )
        if profile == "mobile_touch":
            return cls(
                profile=profile,
                allowed_actions=(
                    "click",
                    "long_press",
                    "swipe",
                    "drag",
                    "type",
                    "key",
                    "wait",
                    "screenshot",
                    "done",
                    "fail",
                ),
            )
        # readonly
        return cls(
            profile="readonly",
            allowed_actions=("screenshot", "wait", "done", "fail"),
        )

    def validate(self) -> None:
        if self.profile not in VALID_CUA_PROFILES:
            raise CUAConfigError(f"unsupported CUA profile: {self.profile!r}")
        for action in self.allowed_actions:
            if action not in VALID_CUA_ACTION_KINDS:
                raise CUAConfigError(f"unknown CUA action kind in profile: {action!r}")

    def is_action_allowed(self, kind: str, *, mcp_tool_name: str | None = None) -> bool:
        if self.allowed_actions and kind not in self.allowed_actions:
            return False
        if (
            kind == "mcp_call"
            and self.allowed_mcp_tools is not None
            and mcp_tool_name is not None
            and mcp_tool_name not in self.allowed_mcp_tools
        ):
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "allowed_actions": list(self.allowed_actions),
            "allowed_mcp_tools": (
                None if self.allowed_mcp_tools is None else list(self.allowed_mcp_tools)
            ),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CUAToolProfile:
        prof = cls(
            profile=str(raw.get("profile", "hybrid_code")),
            allowed_actions=tuple(str(a) for a in raw.get("allowed_actions", ())),
            allowed_mcp_tools=(
                None
                if raw.get("allowed_mcp_tools") is None
                else tuple(str(t) for t in raw["allowed_mcp_tools"])
            ),
        )
        prof.validate()
        return prof


@dataclass(frozen=True, slots=True)
class CUAAction:
    """Canonical typed CUA action covering GUI primitives + programmatic escapes."""

    kind: str
    x: float | None = None
    y: float | None = None
    end_x: float | None = None
    end_y: float | None = None
    button: str = "left"
    text: str = ""
    keys: tuple[str, ...] = ()
    delta_x: float = 0.0
    delta_y: float = 0.0
    duration_ms: int = 0
    url: str = ""
    command: str = ""
    tool_name: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    thought: str = ""
    raw_text: str = ""

    def validate(self) -> None:
        if self.kind not in VALID_CUA_ACTION_KINDS:
            raise CUAConfigError(
                f"unsupported CUA action kind {self.kind!r}; expected one of {sorted(VALID_CUA_ACTION_KINDS)}"
            )
        if self.button not in VALID_MOUSE_BUTTONS:
            raise CUAConfigError(f"unsupported mouse button: {self.button!r}")
        for name, val in (
            ("x", self.x),
            ("y", self.y),
            ("end_x", self.end_x),
            ("end_y", self.end_y),
            ("delta_x", self.delta_x),
            ("delta_y", self.delta_y),
        ):
            if val is not None and not math.isfinite(float(val)):
                raise CUAConfigError(f"non-finite {name}: {val!r}")
        if self.duration_ms < 0:
            raise CUAConfigError("duration_ms must be >= 0")
        if self.kind in {"drag", "swipe"}:
            if None in (self.x, self.y, self.end_x, self.end_y):
                raise CUAConfigError(f"{self.kind} requires x, y, end_x, end_y")
        if self.kind == "hotkey" and not self.keys:
            raise CUAConfigError("hotkey action requires non-empty keys")
        if self.kind == "key" and not (self.keys or self.text):
            raise CUAConfigError("key action requires keys or text")
        if self.kind in {"exec_bash", "exec_python", "browser_eval"} and not self.command:
            raise CUAConfigError(f"{self.kind} requires non-empty command")
        if self.kind == "open_url" and not self.url:
            raise CUAConfigError("open_url requires non-empty url")

    def to_native_pixels(
        self,
        coord_spec: CoordinateSpaceSpec,
        *,
        target_screen: ScreenGeometry | None = None,
    ) -> CUAAction:
        """Return a copy whose spatial coordinates are projected to native pixels."""
        self.validate()
        nx = self.x
        ny = self.y
        nex = self.end_x
        ney = self.end_y
        if nx is not None and ny is not None:
            px, py = coord_spec.to_native_xy(nx, ny, target_screen=target_screen)
            nx, ny = float(px), float(py)
        if nex is not None and ney is not None:
            epx, epy = coord_spec.to_native_xy(nex, ney, target_screen=target_screen)
            nex, ney = float(epx), float(epy)
        return CUAAction(
            kind=self.kind,
            x=nx,
            y=ny,
            end_x=nex,
            end_y=ney,
            button=self.button,
            text=self.text,
            keys=self.keys,
            delta_x=self.delta_x,
            delta_y=self.delta_y,
            duration_ms=self.duration_ms,
            url=self.url,
            command=self.command,
            tool_name=self.tool_name,
            arguments=dict(self.arguments),
            thought=self.thought,
            raw_text=self.raw_text,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "x": self.x,
            "y": self.y,
            "end_x": self.end_x,
            "end_y": self.end_y,
            "button": self.button,
            "text": self.text,
            "keys": list(self.keys),
            "delta_x": self.delta_x,
            "delta_y": self.delta_y,
            "duration_ms": self.duration_ms,
            "url": self.url,
            "command": self.command,
            "tool_name": self.tool_name,
            "arguments": dict(self.arguments),
            "thought": self.thought,
            "raw_text": self.raw_text,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CUAAction:
        kind_raw = str(raw.get("kind") or raw.get("type") or raw.get("action") or "").strip().lower()
        kind = _UI_TARS_ALIAS.get(kind_raw, kind_raw)
        keys_raw = raw.get("keys", ())
        if isinstance(keys_raw, str):
            keys = tuple(k.strip() for k in re.split(r"[\s+]+", keys_raw) if k.strip())
        else:
            keys = tuple(str(k) for k in keys_raw)
        action = cls(
            kind=kind,
            x=None if raw.get("x") is None else float(raw["x"]),
            y=None if raw.get("y") is None else float(raw["y"]),
            end_x=None if raw.get("end_x") is None else float(raw["end_x"]),
            end_y=None if raw.get("end_y") is None else float(raw["end_y"]),
            button=str(raw.get("button", "left")),
            text=str(raw.get("text", raw.get("content", ""))),
            keys=keys,
            delta_x=float(raw.get("delta_x", 0.0)),
            delta_y=float(raw.get("delta_y", 0.0)),
            duration_ms=int(raw.get("duration_ms", 0)),
            url=str(raw.get("url", "")),
            command=str(raw.get("command", raw.get("code", ""))),
            tool_name=str(raw.get("tool_name", "")),
            arguments=dict(raw.get("arguments", {})),
            thought=str(raw.get("thought", "")),
            raw_text=str(raw.get("raw_text", "")),
        )
        action.validate()
        return action


@dataclass(frozen=True, slots=True)
class CUAActionSpaceSpec:
    """Complete CUA environment action & coordinate contract."""

    platform: str = "linux"
    coord_spec: CoordinateSpaceSpec = field(default_factory=CoordinateSpaceSpec)
    tool_profile: CUAToolProfile = field(
        default_factory=lambda: CUAToolProfile.default_for("hybrid_code")
    )
    max_actions_per_turn: int = 4

    def validate(self) -> None:
        if self.platform not in VALID_CUA_PLATFORMS:
            raise CUAConfigError(
                f"unsupported CUA platform {self.platform!r}; expected one of {sorted(VALID_CUA_PLATFORMS)}"
            )
        self.coord_spec.validate()
        self.tool_profile.validate()
        if self.max_actions_per_turn <= 0:
            raise CUAConfigError("max_actions_per_turn must be positive")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "platform": self.platform,
            "coord_spec": self.coord_spec.to_dict(),
            "tool_profile": self.tool_profile.to_dict(),
            "max_actions_per_turn": self.max_actions_per_turn,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CUAActionSpaceSpec:
        spec = cls(
            platform=str(raw.get("platform", "linux")),
            coord_spec=CoordinateSpaceSpec.from_dict(raw.get("coord_spec", {})),
            tool_profile=CUAToolProfile.from_dict(
                raw.get("tool_profile", CUAToolProfile.default_for("hybrid_code").to_dict())
            ),
            max_actions_per_turn=int(raw.get("max_actions_per_turn", 4)),
        )
        spec.validate()
        return spec


@dataclass(frozen=True, slots=True)
class CUASafetyPolicy:
    """Fail-closed CUA safety envelope evaluated before any action hits an OS/VM."""

    allowed_domains: tuple[str, ...] = ()
    blocked_domains: tuple[str, ...] = ()
    blocked_command_patterns: tuple[str, ...] = _DEFAULT_BLOCKED_COMMANDS
    blocked_hotkeys: tuple[tuple[str, ...], ...] = (
        ("ctrl", "alt", "delete"),
        ("cmd", "q"),
        ("alt", "f4"),
    )
    blocked_path_prefixes: tuple[str, ...] = ("/etc/shadow", "/etc/passwd", "~/.ssh")
    protected_regions_unit: tuple[tuple[float, float, float, float], ...] = ()
    max_text_chars: int = 8192
    require_confirmation_actions: tuple[str, ...] = ()

    def validate(self) -> None:
        if self.max_text_chars <= 0:
            raise CUAConfigError("max_text_chars must be positive")
        for pat in self.blocked_command_patterns:
            try:
                re.compile(pat)
            except re.error as exc:
                raise CUAConfigError(f"invalid safety regex {pat!r}: {exc}") from exc
        for box in self.protected_regions_unit:
            if len(box) != 4:
                raise CUAConfigError("protected_regions_unit entries must be 4-tuples")
            x1, y1, x2, y2 = box
            if not (0.0 <= x1 <= x2 <= 1.0 and 0.0 <= y1 <= y2 <= 1.0):
                raise CUAConfigError(f"invalid unit protected region: {box!r}")

    def check_action(
        self,
        action: CUAAction,
        *,
        coord_spec: CoordinateSpaceSpec | None = None,
        profile: CUAToolProfile | None = None,
    ) -> tuple[bool, str]:
        """Validate ``action`` fail-closed; returns ``(ok, reason)``."""
        try:
            action.validate()
        except CUAConfigError as exc:
            return False, str(exc)

        if profile is not None and not profile.is_action_allowed(
            action.kind, mcp_tool_name=action.tool_name or None
        ):
            return False, f"action {action.kind!r} disallowed by profile {profile.profile!r}"

        if action.kind in self.require_confirmation_actions:
            return False, f"action {action.kind!r} requires explicit human confirmation"

        if len(action.text) > self.max_text_chars:
            return False, f"typed text length {len(action.text)} exceeds max_text_chars {self.max_text_chars}"

        if action.kind == "hotkey":
            norm_keys = tuple(sorted(k.lower().strip() for k in action.keys))
            for blocked in self.blocked_hotkeys:
                if norm_keys == tuple(sorted(k.lower().strip() for k in blocked)):
                    return False, f"hotkey {'+'.join(action.keys)!r} is blocked by safety policy"

        if action.kind == "open_url" and action.url:
            host_match = re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://([^/:?#]+)", action.url.strip())
            host = host_match.group(1).lower() if host_match else ""
            if not host:
                return False, f"malformed or non-URL target: {action.url!r}"
            for bad in self.blocked_domains:
                bad_l = bad.lower().lstrip(".")
                if host == bad_l or host.endswith("." + bad_l):
                    return False, f"domain {host!r} is blocked by safety policy"
            if self.allowed_domains:
                if not any(
                    host == d.lower().lstrip(".") or host.endswith("." + d.lower().lstrip("."))
                    for d in self.allowed_domains
                ):
                    return False, f"domain {host!r} is not in allowed_domains"

        if action.kind in {"exec_bash", "exec_python", "browser_eval"}:
            for pat in self.blocked_command_patterns:
                if re.search(pat, action.command, flags=re.IGNORECASE):
                    return False, f"command matched blocked safety pattern {pat!r}"
            for prefix in self.blocked_path_prefixes:
                if prefix in action.command:
                    return False, f"command touches protected path prefix {prefix!r}"

        if coord_spec is not None and action.x is not None and action.y is not None:
            ux, uy = coord_spec.to_unit_xy(action.x, action.y)
            for bx1, by1, bx2, by2 in self.protected_regions_unit:
                if bx1 <= ux <= bx2 and by1 <= uy <= by2:
                    return False, f"point ({ux:.3f}, {uy:.3f}) falls inside protected UI region"

        return True, ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed_domains": list(self.allowed_domains),
            "blocked_domains": list(self.blocked_domains),
            "blocked_command_patterns": list(self.blocked_command_patterns),
            "blocked_hotkeys": [list(hk) for hk in self.blocked_hotkeys],
            "blocked_path_prefixes": list(self.blocked_path_prefixes),
            "protected_regions_unit": [list(r) for r in self.protected_regions_unit],
            "max_text_chars": self.max_text_chars,
            "require_confirmation_actions": list(self.require_confirmation_actions),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CUASafetyPolicy:
        policy = cls(
            allowed_domains=tuple(str(d) for d in raw.get("allowed_domains", ())),
            blocked_domains=tuple(str(d) for d in raw.get("blocked_domains", ())),
            blocked_command_patterns=tuple(
                str(p) for p in raw.get("blocked_command_patterns", _DEFAULT_BLOCKED_COMMANDS)
            ),
            blocked_hotkeys=tuple(
                tuple(str(k) for k in hk) for hk in raw.get("blocked_hotkeys", ())
            ),
            blocked_path_prefixes=tuple(
                str(p) for p in raw.get("blocked_path_prefixes", ("/etc/shadow", "/etc/passwd", "~/.ssh"))
            ),
            protected_regions_unit=tuple(
                (float(r[0]), float(r[1]), float(r[2]), float(r[3]))
                for r in raw.get("protected_regions_unit", ())
            ),
            max_text_chars=int(raw.get("max_text_chars", 8192)),
            require_confirmation_actions=tuple(
                str(a) for a in raw.get("require_confirmation_actions", ())
            ),
        )
        policy.validate()
        return policy


@dataclass(frozen=True, slots=True)
class CUAObservationFrame:
    """Metadata frame for one desktop/browser visual observation (pixels travel out of band)."""

    obs_ts_ns: int
    screen: ScreenGeometry
    content_hash: str
    grid_hw: tuple[int, int]
    num_visual_tokens: int
    turn: int = 0
    axtree_digest: str = ""
    active_app: str = ""
    active_url: str = ""
    media_handle: int | None = None
    evicted: bool = False
    screen_unchanged: bool = False

    def validate(self) -> None:
        if self.obs_ts_ns < 0:
            raise CUAConfigError("obs_ts_ns must be >= 0")
        self.screen.validate()
        if not self.content_hash:
            raise CUAConfigError("content_hash must be non-empty")
        if self.grid_hw[0] <= 0 or self.grid_hw[1] <= 0:
            raise CUAConfigError("grid_hw dimensions must be positive")
        if self.num_visual_tokens <= 0:
            raise CUAConfigError("num_visual_tokens must be positive")
        if self.turn < 0:
            raise CUAConfigError("turn must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "obs_ts_ns": self.obs_ts_ns,
            "screen": self.screen.to_dict(),
            "content_hash": self.content_hash,
            "grid_hw": list(self.grid_hw),
            "num_visual_tokens": self.num_visual_tokens,
            "turn": self.turn,
            "axtree_digest": self.axtree_digest,
            "active_app": self.active_app,
            "active_url": self.active_url,
            "media_handle": self.media_handle,
            "evicted": self.evicted,
            "screen_unchanged": self.screen_unchanged,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CUAObservationFrame:
        gh, gw = raw["grid_hw"]
        frame = cls(
            obs_ts_ns=int(raw["obs_ts_ns"]),
            screen=ScreenGeometry.from_dict(raw["screen"]),
            content_hash=str(raw["content_hash"]),
            grid_hw=(int(gh), int(gw)),
            num_visual_tokens=int(raw["num_visual_tokens"]),
            turn=int(raw.get("turn", 0)),
            axtree_digest=str(raw.get("axtree_digest", "")),
            active_app=str(raw.get("active_app", "")),
            active_url=str(raw.get("active_url", "")),
            media_handle=(
                None if raw.get("media_handle") is None else int(raw["media_handle"])
            ),
            evicted=bool(raw.get("evicted", False)),
            screen_unchanged=bool(raw.get("screen_unchanged", False)),
        )
        frame.validate()
        return frame


# ---------------------------------------------------------------------------
# Multi-dialect CUA action parser (UI-TARS / OpenAI / Anthropic / cua-bench / JSON)
# ---------------------------------------------------------------------------

_POINT_TAG_RE = re.compile(r"<point>\s*(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s*</point>")
_BOX_NUMS_RE = re.compile(r"-?\d+(?:\.\d+)?")
_THOUGHT_RE = re.compile(r"(?:Thought|Reflection)\s*:\s*(.+?)(?=\s*Action\s*:|$)", re.DOTALL)


def _extract_xy(val: Any) -> tuple[float, float] | None:
    if isinstance(val, (list, tuple)) and len(val) >= 2:
        if len(val) == 4:
            x1, y1, x2, y2 = (float(v) for v in val)
            return (x1 + x2) * 0.5, (y1 + y2) * 0.5
        return float(val[0]), float(val[1])
    if isinstance(val, str):
        nums = [float(n) for n in _BOX_NUMS_RE.findall(val)]
        if len(nums) == 2:
            return nums[0], nums[1]
        if len(nums) >= 4:
            return (nums[0] + nums[2]) * 0.5, (nums[1] + nums[3]) * 0.5
    return None


def _parse_uitars_call(expr: str, *, thought: str = "") -> CUAAction:
    clean = _POINT_TAG_RE.sub(lambda m: f"({m.group(1)},{m.group(2)})", expr.strip())
    try:
        tree = ast.parse(clean, mode="eval")
    except SyntaxError as exc:
        raise CUAConfigError(f"cannot parse CUA action call {expr!r}: {exc}") from exc
    if not isinstance(tree.body, ast.Call):
        raise CUAConfigError(f"CUA action expression is not a function call: {expr!r}")
    fn = tree.body.func
    if isinstance(fn, ast.Name):
        fn_name = fn.id.lower()
    elif isinstance(fn, ast.Attribute):
        fn_name = fn.attr.lower()
    else:
        raise CUAConfigError(f"unsupported callable in CUA action: {expr!r}")

    kind = _UI_TARS_ALIAS.get(fn_name, fn_name)
    kwargs: dict[str, Any] = {}
    for kw in tree.body.keywords:
        if kw.arg is None:
            continue
        try:
            kwargs[kw.arg] = ast.literal_eval(kw.value)
        except Exception as exc:
            raise CUAConfigError(f"non-literal argument {kw.arg!r} in {expr!r}") from exc

    x = kwargs.get("x")
    y = kwargs.get("y")
    end_x = kwargs.get("end_x")
    end_y = kwargs.get("end_y")

    for key in ("start_box", "start_point", "point", "coordinate"):
        if key in kwargs and (x is None or y is None):
            pt = _extract_xy(kwargs[key])
            if pt is not None:
                x, y = pt
    for key in ("end_box", "end_point"):
        if key in kwargs and (end_x is None or end_y is None):
            pt = _extract_xy(kwargs[key])
            if pt is not None:
                end_x, end_y = pt

    delta_x = float(kwargs.get("delta_x", 0.0))
    delta_y = float(kwargs.get("delta_y", 0.0))
    direction = str(kwargs.get("direction", "")).lower().strip()
    if kind == "scroll" and delta_x == 0.0 and delta_y == 0.0 and direction:
        step = float(kwargs.get("amount", 5.0))
        if direction == "down":
            delta_y = -step
        elif direction == "up":
            delta_y = step
        elif direction == "left":
            delta_x = -step
        elif direction == "right":
            delta_x = step

    keys: tuple[str, ...] = ()
    raw_key = kwargs.get("keys", kwargs.get("key", ""))
    if isinstance(raw_key, str) and raw_key.strip():
        keys = tuple(k.strip() for k in re.split(r"[\s+]+", raw_key.strip()) if k.strip())
    elif isinstance(raw_key, (list, tuple)):
        keys = tuple(str(k) for k in raw_key)

    action = CUAAction(
        kind=kind,
        x=None if x is None else float(x),
        y=None if y is None else float(y),
        end_x=None if end_x is None else float(end_x),
        end_y=None if end_y is None else float(end_y),
        button=str(kwargs.get("button", "right" if kind == "right_click" else "left")),
        text=str(kwargs.get("content", kwargs.get("text", ""))),
        keys=keys,
        delta_x=delta_x,
        delta_y=delta_y,
        duration_ms=int(kwargs.get("duration_ms", kwargs.get("duration", 0))),
        url=str(kwargs.get("url", "")),
        command=str(kwargs.get("command", kwargs.get("code", ""))),
        tool_name=str(kwargs.get("tool_name", kwargs.get("name", ""))),
        arguments=dict(kwargs.get("arguments", {}))
        if isinstance(kwargs.get("arguments"), Mapping)
        else {},
        thought=thought,
        raw_text=expr.strip(),
    )
    action.validate()
    return action


def _from_json_action_obj(obj: Mapping[str, Any], *, thought: str = "") -> CUAAction:
    """Convert OpenAI computer_use / Anthropic computer / cua-bench / generic JSON."""
    # Unwrap {"name": "...", "arguments": {...}} tool-call envelope.
    if "name" in obj and isinstance(obj.get("arguments"), Mapping):
        tool_name = str(obj["name"])
        args = dict(obj["arguments"])
        if tool_name in {"computer", "computer_use", "gui_action"} and "action" in args:
            return _from_json_action_obj(args, thought=thought)
        mapped = _UI_TARS_ALIAS.get(tool_name.lower())
        if mapped is not None:
            merged = dict(args)
            merged["kind"] = mapped
            return _from_json_action_obj(merged, thought=thought)
        return CUAAction(
            kind="mcp_call",
            tool_name=tool_name,
            arguments=args,
            thought=thought,
            raw_text=json.dumps(obj, sort_keys=True),
        )

    raw_kind = str(obj.get("kind") or obj.get("action") or obj.get("type") or "").strip().lower()
    # Anthropic computer_2025 aliases
    anthropic_map = {
        "left_click": "click",
        "double_click": "double_click",
        "triple_click": "triple_click",
        "right_click": "right_click",
        "middle_click": "middle_click",
        "mouse_move": "move",
        "left_click_drag": "drag",
        "key": "hotkey",
        "type": "type",
        "scroll": "scroll",
        "screenshot": "screenshot",
        "wait": "wait",
    }
    kind = anthropic_map.get(raw_kind, _UI_TARS_ALIAS.get(raw_kind, raw_kind))
    x = obj.get("x")
    y = obj.get("y")
    end_x = obj.get("end_x")
    end_y = obj.get("end_y")

    if "coordinate" in obj and (x is None or y is None):
        pt = _extract_xy(obj["coordinate"])
        if pt is not None:
            x, y = pt
    if "start_coordinate" in obj and (x is None or y is None):
        pt = _extract_xy(obj["start_coordinate"])
        if pt is not None:
            x, y = pt
    if "end_coordinate" in obj and (end_x is None or end_y is None):
        pt = _extract_xy(obj["end_coordinate"])
        if pt is not None:
            end_x, end_y = pt

    raw_keys = obj.get("keys", obj.get("key", ()))
    if isinstance(raw_keys, str) and raw_keys.strip():
        keys = tuple(k.strip() for k in re.split(r"[\s+]+", raw_keys.strip()) if k.strip())
    elif isinstance(raw_keys, Sequence):
        keys = tuple(str(k) for k in raw_keys)
    else:
        keys = ()
    if kind == "hotkey" and len(keys) == 1:
        kind = "key"

    action = CUAAction(
        kind=kind,
        x=None if x is None else float(x),
        y=None if y is None else float(y),
        end_x=None if end_x is None else float(end_x),
        end_y=None if end_y is None else float(end_y),
        button=str(obj.get("button", "right" if kind == "right_click" else "left")),
        text=str(obj.get("text", obj.get("content", ""))),
        keys=keys,
        delta_x=float(obj.get("delta_x", obj.get("scroll_x", 0.0))),
        delta_y=float(obj.get("delta_y", obj.get("scroll_y", 0.0))),
        duration_ms=int(obj.get("duration_ms", 0)),
        url=str(obj.get("url", "")),
        command=str(obj.get("command", obj.get("code", ""))),
        tool_name=str(obj.get("tool_name", "")),
        arguments=dict(obj.get("arguments", {}))
        if isinstance(obj.get("arguments"), Mapping)
        else {},
        thought=thought or str(obj.get("thought", "")),
        raw_text=json.dumps(obj, sort_keys=True),
    )
    action.validate()
    return action


def parse_cua_actions(text: str) -> list[CUAAction]:
    """Parse one assistant turn across UI-TARS, JSON tool-call, or cua-bench dialects."""
    stripped = text.strip()
    if not stripped:
        return []

    thought = ""
    tm = _THOUGHT_RE.search(stripped)
    if tm:
        thought = tm.group(1).strip()

    # 1. Try fenced JSON or raw JSON object/array first.
    fenced_json = re.findall(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", stripped, flags=re.DOTALL)
    candidates = fenced_json if fenced_json else ([stripped] if stripped[0] in "{[" else [])
    for cand in candidates:
        try:
            parsed = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, Mapping):
            if isinstance(parsed.get("actions"), list):
                return [_from_json_action_obj(item, thought=thought) for item in parsed["actions"]]
            return [_from_json_action_obj(parsed, thought=thought)]
        if isinstance(parsed, list) and parsed and all(isinstance(x, Mapping) for x in parsed):
            return [_from_json_action_obj(item, thought=thought) for item in parsed]

    # 2. UI-TARS style: "Thought: ...\nAction: click(start_box='(500,300)')"
    if "Action:" in stripped:
        action_block = stripped.split("Action:", 1)[1].strip()
        lines = [ln.strip() for ln in action_block.splitlines() if ln.strip()]
        return [_parse_uitars_call(ln, thought=thought) for ln in lines]

    # 3. Single bare functional call e.g. click(x=100, y=200)
    if re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*\s*\(.*\)\s*$", stripped, flags=re.DOTALL):
        return [_parse_uitars_call(stripped, thought=thought)]

    raise CUAConfigError(f"could not parse CUA action from output: {stripped[:120]!r}")


# ---------------------------------------------------------------------------
# Tamper-evident CUA deployment parity bundle
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CUAGoldenSample:
    """One deterministic golden grounding/action vector for train-vs-serve parity."""

    sample_id: str
    raw_model_output: str
    expected_kind: str
    expected_native_xy: tuple[int, int] | None = None
    max_pixel_err: int = 1

    def validate(self) -> None:
        if not self.sample_id or not self.raw_model_output:
            raise CUAConfigError("CUAGoldenSample requires non-empty sample_id and raw_model_output")
        if self.expected_kind not in VALID_CUA_ACTION_KINDS:
            raise CUAConfigError(f"invalid expected_kind: {self.expected_kind!r}")
        if self.max_pixel_err < 0:
            raise CUAConfigError("max_pixel_err must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "raw_model_output": self.raw_model_output,
            "expected_kind": self.expected_kind,
            "expected_native_xy": (
                None if self.expected_native_xy is None else list(self.expected_native_xy)
            ),
            "max_pixel_err": self.max_pixel_err,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CUAGoldenSample:
        xy = raw.get("expected_native_xy")
        sample = cls(
            sample_id=str(raw["sample_id"]),
            raw_model_output=str(raw["raw_model_output"]),
            expected_kind=str(raw["expected_kind"]),
            expected_native_xy=None if xy is None else (int(xy[0]), int(xy[1])),
            max_pixel_err=int(raw.get("max_pixel_err", 1)),
        )
        sample.validate()
        return sample


@dataclass(frozen=True, slots=True)
class CUADeploymentParityBundle:
    """Tamper-evident bundle locking weights, coord space, safety policy, and golden vectors."""

    model_type: str
    platform: str
    parameter_digest: str
    coord_spec: CoordinateSpaceSpec
    tool_profile: CUAToolProfile
    safety_policy: CUASafetyPolicy
    golden_samples: tuple[CUAGoldenSample, ...] = ()

    def validate(self) -> None:
        if not self.model_type or not self.parameter_digest:
            raise CUAConfigError("model_type and parameter_digest must be non-empty")
        if self.platform not in VALID_CUA_PLATFORMS:
            raise CUAConfigError(f"unsupported platform: {self.platform!r}")
        self.coord_spec.validate()
        self.tool_profile.validate()
        self.safety_policy.validate()
        for sample in self.golden_samples:
            sample.validate()

    def digest(self) -> str:
        self.validate()
        hasher = hashlib.sha256()
        hasher.update(CUA_PARITY_BUNDLE_DOMAIN)
        update_digest_str(hasher, self.model_type)
        update_digest_str(hasher, self.platform)
        update_digest_str(hasher, self.parameter_digest)
        update_digest_str(hasher, self.coord_spec.digest())
        update_digest_str(hasher, json.dumps(self.tool_profile.to_dict(), sort_keys=True))
        update_digest_str(hasher, json.dumps(self.safety_policy.to_dict(), sort_keys=True))
        hasher.update(struct.pack("<Q", len(self.golden_samples)))
        for sample in self.golden_samples:
            update_digest_str(hasher, json.dumps(sample.to_dict(), sort_keys=True))
        return hasher.hexdigest()

    def verify_parity(self) -> tuple[bool, list[str]]:
        """Verify parser + coordinate projection + safety policy against every golden vector."""
        self.validate()
        failures: list[str] = []
        for sample in self.golden_samples:
            try:
                actions = parse_cua_actions(sample.raw_model_output)
            except Exception as exc:
                failures.append(f"{sample.sample_id}: parse error ({exc})")
                continue
            if not actions:
                failures.append(f"{sample.sample_id}: parsed zero actions")
                continue
            act = actions[0]
            if act.kind != sample.expected_kind:
                failures.append(
                    f"{sample.sample_id}: kind {act.kind!r} != {sample.expected_kind!r}"
                )
            ok, reason = self.safety_policy.check_action(
                act, coord_spec=self.coord_spec, profile=self.tool_profile
            )
            if not ok:
                failures.append(f"{sample.sample_id}: safety rejected ({reason})")
            if sample.expected_native_xy is not None:
                if act.x is None or act.y is None:
                    failures.append(f"{sample.sample_id}: missing coordinates")
                    continue
                px, py = self.coord_spec.to_native_xy(act.x, act.y)
                ex, ey = sample.expected_native_xy
                err = max(abs(px - ex), abs(py - ey))
                if err > sample.max_pixel_err:
                    failures.append(
                        f"{sample.sample_id}: pixel ({px},{py}) vs expected ({ex},{ey}), err={err}"
                    )
        return (len(failures) == 0), failures

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "model_type": self.model_type,
            "platform": self.platform,
            "parameter_digest": self.parameter_digest,
            "coord_spec": self.coord_spec.to_dict(),
            "tool_profile": self.tool_profile.to_dict(),
            "safety_policy": self.safety_policy.to_dict(),
            "golden_samples": [s.to_dict() for s in self.golden_samples],
            "bundle_digest": self.digest(),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CUADeploymentParityBundle:
        bundle = cls(
            model_type=str(raw["model_type"]),
            platform=str(raw["platform"]),
            parameter_digest=str(raw["parameter_digest"]),
            coord_spec=CoordinateSpaceSpec.from_dict(raw["coord_spec"]),
            tool_profile=CUAToolProfile.from_dict(raw["tool_profile"]),
            safety_policy=CUASafetyPolicy.from_dict(raw["safety_policy"]),
            golden_samples=tuple(
                CUAGoldenSample.from_dict(s) for s in raw.get("golden_samples", ())
            ),
        )
        bundle.validate()
        expected = raw.get("bundle_digest")
        if expected is not None and str(expected) != bundle.digest():
            raise CUAConfigError(
                f"CUADeploymentParityBundle digest mismatch: expected {expected}, got {bundle.digest()}"
            )
        return bundle


__all__ = [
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
    "ScreenGeometry",
    "VALID_COORD_MODES",
    "VALID_CUA_ACTION_KINDS",
    "VALID_CUA_PLATFORMS",
    "VALID_CUA_PROFILES",
    "VALID_MOUSE_BUTTONS",
    "parse_cua_actions",
    "smart_resize_dimensions",
]
