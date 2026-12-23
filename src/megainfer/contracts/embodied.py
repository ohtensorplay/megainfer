# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""GPU-free SSOT contracts for Embodied AI (RUA System 2 + Hybrid VLA System 1 + World Model).

Shared across ``megaInfer`` (dual-system VLA + Real-Time Chunking + World Model
serving), ``megaTrain`` (VLA / World-Model pretraining & SFT with manifest-locked
normalization stats), and ``megaRL`` (RUA Agentic RL, Flow-GRPO / DiffNFT, and
forkable sim / world-model rollouts) with zero TensorPlay or runtime imports.

Design redlines:
* No robot hardware drivers, ROS 2, URDF, or simulator imports ever enter this
  package. Hardware and physics simulators sit behind narrow wire contracts.
* Every model geometry composes existing SSOT contracts
  (:class:`MultimodalGeometry`, :class:`DiTGeometry`) rather than duplicating
  backbone schemas per paper.
* Per-embodiment normalization statistics (:class:`EmbodimentNormStats`) hash
  into the canonical parameter digest domain so training, RL, and deployment
  cannot silently drift.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from megainfer.contracts.diffusion import DiTGeometry
from megainfer.contracts.digest import update_digest_str
from megainfer.contracts.multimodal import (
    AudioTowerGeometry,
    MultimodalGeometry,
    VisionTowerGeometry,
)

EMBODIED_NORM_DIGEST_DOMAIN = b"megainfer-embodied-norm-stats-v1"
EMBODIED_PARITY_BUNDLE_DOMAIN = b"megainfer-embodied-parity-bundle-v1"

VALID_ACTION_REPRESENTATIONS = frozenset(
    {
        "joint_pos",
        "joint_vel",
        "torque",
        "ee_delta_pose",
        "ee_abs_pose",
        "relative_eef",
        "gripper",
        "base_vel",
        "hybrid",
    }
)
VALID_VLA_FUSION_MODES = frozenset(
    {
        "prefix_kv_cross_attn",
        "dual_system_async",
        "discrete_action_tokens",
    }
)
VALID_RUA_TOOL_PROFILES = frozenset(
    {
        "clean",
        "direct",
        "code_as_policy",
        "hybrid",
        "typed_job",
        "readonly",
    }
)
VALID_RTC_SCHEDULES = frozenset({"linear", "exp", "ones", "zeros"})


class EmbodiedConfigError(ValueError):
    """Raised when an embodied AI geometry, norm-stats, or wire contract is invalid."""


@dataclass(frozen=True, slots=True)
class ActionSpaceSpec:
    """Architecture-agnostic continuous / mixed action chunk contract."""

    action_dim: int
    chunk_horizon: int = 16
    control_hz: float = 20.0
    representation: str = "relative_eef"
    max_action_dim: int | None = None
    discrete_dims: tuple[int, ...] = ()
    embodiment_id: str = "default"

    @property
    def padded_action_dim(self) -> int:
        return self.action_dim if self.max_action_dim is None else self.max_action_dim

    def action_mask(self) -> tuple[float, ...]:
        """Binary validity mask of length ``padded_action_dim`` (1.0 active, 0.0 pad)."""
        pad_dim = self.padded_action_dim
        return tuple(1.0 if i < self.action_dim else 0.0 for i in range(pad_dim))

    def validate(self) -> None:
        if self.action_dim <= 0 or self.chunk_horizon <= 0:
            raise EmbodiedConfigError("action_dim and chunk_horizon must be positive")
        if self.control_hz <= 0.0 or not math.isfinite(self.control_hz):
            raise EmbodiedConfigError("control_hz must be finite and positive")
        if self.representation not in VALID_ACTION_REPRESENTATIONS:
            raise EmbodiedConfigError(
                f"unsupported action representation {self.representation!r}; "
                f"expected one of {sorted(VALID_ACTION_REPRESENTATIONS)}"
            )
        if self.max_action_dim is not None and self.max_action_dim < self.action_dim:
            raise EmbodiedConfigError("max_action_dim must be >= action_dim")
        for idx in self.discrete_dims:
            if not 0 <= int(idx) < self.action_dim:
                raise EmbodiedConfigError(
                    f"discrete_dims index {idx} out of range [0, {self.action_dim})"
                )
        if not self.embodiment_id:
            raise EmbodiedConfigError("embodiment_id must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_dim": self.action_dim,
            "chunk_horizon": self.chunk_horizon,
            "control_hz": self.control_hz,
            "representation": self.representation,
            "max_action_dim": self.max_action_dim,
            "discrete_dims": list(self.discrete_dims),
            "embodiment_id": self.embodiment_id,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ActionSpaceSpec:
        spec = cls(
            action_dim=int(raw["action_dim"]),
            chunk_horizon=int(raw.get("chunk_horizon", 16)),
            control_hz=float(raw.get("control_hz", 20.0)),
            representation=str(raw.get("representation", "relative_eef")),
            max_action_dim=(
                None if raw.get("max_action_dim") is None else int(raw["max_action_dim"])
            ),
            discrete_dims=tuple(int(i) for i in raw.get("discrete_dims", ())),
            embodiment_id=str(raw.get("embodiment_id", "default")),
        )
        spec.validate()
        return spec


@dataclass(frozen=True, slots=True)
class ProprioSpec:
    """Proprioceptive state vector specification (joint states, pose, wrench)."""

    state_dim: int
    max_state_dim: int | None = None
    history_steps: int = 1
    include_velocities: bool = False
    include_wrench: bool = False

    @property
    def padded_state_dim(self) -> int:
        return self.state_dim if self.max_state_dim is None else self.max_state_dim

    def validate(self) -> None:
        if self.state_dim <= 0 or self.history_steps <= 0:
            raise EmbodiedConfigError("state_dim and history_steps must be positive")
        if self.max_state_dim is not None and self.max_state_dim < self.state_dim:
            raise EmbodiedConfigError("max_state_dim must be >= state_dim")

    def to_dict(self) -> dict[str, Any]:
        return {
            "state_dim": self.state_dim,
            "max_state_dim": self.max_state_dim,
            "history_steps": self.history_steps,
            "include_velocities": self.include_velocities,
            "include_wrench": self.include_wrench,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ProprioSpec:
        spec = cls(
            state_dim=int(raw["state_dim"]),
            max_state_dim=(
                None if raw.get("max_state_dim") is None else int(raw["max_state_dim"])
            ),
            history_steps=int(raw.get("history_steps", 1)),
            include_velocities=bool(raw.get("include_velocities", False)),
            include_wrench=bool(raw.get("include_wrench", False)),
        )
        spec.validate()
        return spec


@dataclass(frozen=True, slots=True)
class EmbodimentNormStats:
    """Manifest-locked per-embodiment normalization stats (mean/std or quantile).

    Locked into checkpoint manifests via :meth:`digest` so ``megaTrain``,
    ``megaRL``, and ``megaInfer`` guarantee identical physical action scaling.
    """

    embodiment_id: str
    mode: str = "mean_std"  # "mean_std" | "quantile"
    action_mean: tuple[float, ...] = ()
    action_std: tuple[float, ...] = ()
    action_q01: tuple[float, ...] = ()
    action_q99: tuple[float, ...] = ()
    state_mean: tuple[float, ...] = ()
    state_std: tuple[float, ...] = ()
    state_q01: tuple[float, ...] = ()
    state_q99: tuple[float, ...] = ()
    eps: float = 1e-6

    def validate(self) -> None:
        if not self.embodiment_id:
            raise EmbodiedConfigError("embodiment_id must be non-empty")
        if self.mode not in {"mean_std", "quantile"}:
            raise EmbodiedConfigError(f"unsupported norm mode: {self.mode!r}")
        if self.eps <= 0.0 or not math.isfinite(self.eps):
            raise EmbodiedConfigError("eps must be finite and positive")

        if self.mode == "mean_std":
            if not self.action_mean or len(self.action_mean) != len(self.action_std):
                raise EmbodiedConfigError(
                    "mean_std mode requires matching non-empty action_mean and action_std"
                )
            if any(s < 0.0 or not math.isfinite(s) for s in self.action_std):
                raise EmbodiedConfigError("action_std entries must be finite and >= 0")
            if self.state_mean and len(self.state_mean) != len(self.state_std):
                raise EmbodiedConfigError("state_mean and state_std length mismatch")
        else:
            if not self.action_q01 or len(self.action_q01) != len(self.action_q99):
                raise EmbodiedConfigError(
                    "quantile mode requires matching non-empty action_q01 and action_q99"
                )
            if self.state_q01 and len(self.state_q01) != len(self.state_q99):
                raise EmbodiedConfigError("state_q01 and state_q99 length mismatch")

    @property
    def action_dim(self) -> int:
        return len(self.action_mean) if self.mode == "mean_std" else len(self.action_q01)

    @property
    def state_dim(self) -> int:
        return len(self.state_mean) if self.mode == "mean_std" else len(self.state_q01)

    def normalize_action(self, values: Sequence[float]) -> tuple[float, ...]:
        self.validate()
        dim = self.action_dim
        if len(values) < dim:
            raise EmbodiedConfigError(f"expected at least {dim} action dims, got {len(values)}")
        out: list[float] = []
        if self.mode == "mean_std":
            for i in range(dim):
                scale = max(self.action_std[i], self.eps)
                out.append((float(values[i]) - self.action_mean[i]) / scale)
        else:
            for i in range(dim):
                span = max(self.action_q99[i] - self.action_q01[i], self.eps)
                out.append(2.0 * (float(values[i]) - self.action_q01[i]) / span - 1.0)
        for i in range(dim, len(values)):
            out.append(float(values[i]))
        return tuple(out)

    def denormalize_action(self, values: Sequence[float]) -> tuple[float, ...]:
        self.validate()
        dim = self.action_dim
        if len(values) < dim:
            raise EmbodiedConfigError(f"expected at least {dim} action dims, got {len(values)}")
        out: list[float] = []
        if self.mode == "mean_std":
            for i in range(dim):
                scale = max(self.action_std[i], self.eps)
                out.append(float(values[i]) * scale + self.action_mean[i])
        else:
            for i in range(dim):
                span = max(self.action_q99[i] - self.action_q01[i], self.eps)
                out.append(((float(values[i]) + 1.0) * 0.5) * span + self.action_q01[i])
        for i in range(dim, len(values)):
            out.append(float(values[i]))
        return tuple(out)

    def normalize_state(self, values: Sequence[float]) -> tuple[float, ...]:
        self.validate()
        dim = self.state_dim
        if dim == 0:
            return tuple(float(v) for v in values)
        if len(values) < dim:
            raise EmbodiedConfigError(f"expected at least {dim} state dims, got {len(values)}")
        out: list[float] = []
        if self.mode == "mean_std":
            for i in range(dim):
                scale = max(self.state_std[i], self.eps)
                out.append((float(values[i]) - self.state_mean[i]) / scale)
        else:
            for i in range(dim):
                span = max(self.state_q99[i] - self.state_q01[i], self.eps)
                out.append(2.0 * (float(values[i]) - self.state_q01[i]) / span - 1.0)
        for i in range(dim, len(values)):
            out.append(float(values[i]))
        return tuple(out)

    def digest(self) -> str:
        """Canonical SHA-256 digest of these normalization statistics."""
        self.validate()
        hasher = hashlib.sha256()
        hasher.update(EMBODIED_NORM_DIGEST_DOMAIN)
        update_digest_str(hasher, self.embodiment_id)
        update_digest_str(hasher, self.mode)
        hasher.update(struct.pack("<d", float(self.eps)))
        for name, seq in (
            ("action_mean", self.action_mean),
            ("action_std", self.action_std),
            ("action_q01", self.action_q01),
            ("action_q99", self.action_q99),
            ("state_mean", self.state_mean),
            ("state_std", self.state_std),
            ("state_q01", self.state_q01),
            ("state_q99", self.state_q99),
        ):
            update_digest_str(hasher, name)
            hasher.update(struct.pack("<Q", len(seq)))
            for val in seq:
                hasher.update(struct.pack("<d", float(val)))
        return hasher.hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "embodiment_id": self.embodiment_id,
            "mode": self.mode,
            "action_mean": list(self.action_mean),
            "action_std": list(self.action_std),
            "action_q01": list(self.action_q01),
            "action_q99": list(self.action_q99),
            "state_mean": list(self.state_mean),
            "state_std": list(self.state_std),
            "state_q01": list(self.state_q01),
            "state_q99": list(self.state_q99),
            "eps": self.eps,
            "digest": self.digest(),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> EmbodimentNormStats:
        stats = cls(
            embodiment_id=str(raw["embodiment_id"]),
            mode=str(raw.get("mode", "mean_std")),
            action_mean=tuple(float(v) for v in raw.get("action_mean", ())),
            action_std=tuple(float(v) for v in raw.get("action_std", ())),
            action_q01=tuple(float(v) for v in raw.get("action_q01", ())),
            action_q99=tuple(float(v) for v in raw.get("action_q99", ())),
            state_mean=tuple(float(v) for v in raw.get("state_mean", ())),
            state_std=tuple(float(v) for v in raw.get("state_std", ())),
            state_q01=tuple(float(v) for v in raw.get("state_q01", ())),
            state_q99=tuple(float(v) for v in raw.get("state_q99", ())),
            eps=float(raw.get("eps", 1e-6)),
        )
        stats.validate()
        expected = raw.get("digest")
        if expected is not None and str(expected) != stats.digest():
            raise EmbodiedConfigError(
                f"EmbodimentNormStats digest mismatch for {stats.embodiment_id!r}: "
                f"expected {expected}, got {stats.digest()}"
            )
        return stats


@dataclass(frozen=True, slots=True)
class VLAGeometry:
    """Unified SSOT geometry for Vision-Language-Action (VLA) models.

    Covers both π0 / π0.5 (Gemma/PaliGemma + Flow-Matching Action Expert) and
    GR00T N1.7 (Qwen3-VL + DiT Action Head + relative EEF) by composing
    :class:`MultimodalGeometry` and :class:`DiTGeometry` without duplicating
    backbone definitions.
    """

    action_expert: DiTGeometry
    action_space: ActionSpaceSpec
    proprio: ProprioSpec
    multimodal: MultimodalGeometry | None = None
    prefix_cond_dim: int = 256
    num_embodiments: int = 1
    fusion_mode: str = "dual_system_async"
    default_num_denoise_steps: int = 8
    default_rtc_schedule: str = "exp"
    default_max_guidance_weight: float = 5.0
    model_type: str = "vla_flow"

    def validate(self) -> None:
        self.action_expert.validate()
        self.action_space.validate()
        self.proprio.validate()
        if self.multimodal is not None:
            if self.multimodal.vision is not None:
                self.multimodal.vision.validate()
            if self.multimodal.audio is not None:
                self.multimodal.audio.validate()
        if self.prefix_cond_dim <= 0 or self.num_embodiments <= 0:
            raise EmbodiedConfigError("prefix_cond_dim and num_embodiments must be positive")
        if self.fusion_mode not in VALID_VLA_FUSION_MODES:
            raise EmbodiedConfigError(
                f"unsupported fusion_mode {self.fusion_mode!r}; "
                f"expected one of {sorted(VALID_VLA_FUSION_MODES)}"
            )
        if self.default_num_denoise_steps <= 0:
            raise EmbodiedConfigError("default_num_denoise_steps must be positive")
        if self.default_rtc_schedule not in VALID_RTC_SCHEDULES:
            raise EmbodiedConfigError(
                f"unsupported default_rtc_schedule {self.default_rtc_schedule!r}"
            )
        if self.default_max_guidance_weight < 0.0:
            raise EmbodiedConfigError("default_max_guidance_weight must be non-negative")
        pad_dim = self.action_space.padded_action_dim
        if self.action_expert.in_channels != pad_dim or self.action_expert.out_channels != pad_dim:
            raise EmbodiedConfigError(
                f"action_expert channels ({self.action_expert.in_channels}, "
                f"{self.action_expert.out_channels}) must match padded_action_dim ({pad_dim})"
            )

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> VLAGeometry:
        action_space = ActionSpaceSpec.from_dict(raw["action_space"])
        proprio = ProprioSpec.from_dict(raw["proprio"])
        dit_raw = raw.get("action_expert") or raw.get("dit_config") or {}
        dit = DiTGeometry.from_dict(dit_raw)
        mm_raw = raw.get("multimodal")
        mm: MultimodalGeometry | None = None
        if isinstance(mm_raw, Mapping):
            prefix_dim = int(raw.get("prefix_cond_dim") or dit.cond_dim or 256)
            v_raw = mm_raw.get("vision") or mm_raw.get("vision_config")
            a_raw = mm_raw.get("audio") or mm_raw.get("audio_config")
            vision = (
                VisionTowerGeometry.from_dict(v_raw, text_hidden_size=prefix_dim)
                if isinstance(v_raw, Mapping)
                else None
            )
            audio = (
                AudioTowerGeometry.from_dict(a_raw, text_hidden_size=prefix_dim)
                if isinstance(a_raw, Mapping)
                else None
            )
            if vision is not None or audio is not None:
                mm = MultimodalGeometry(vision=vision, audio=audio)
        geom = cls(
            action_expert=dit,
            action_space=action_space,
            proprio=proprio,
            multimodal=mm,
            prefix_cond_dim=int(raw.get("prefix_cond_dim") or dit.cond_dim or 256),
            num_embodiments=int(raw.get("num_embodiments", 1)),
            fusion_mode=str(raw.get("fusion_mode", "dual_system_async")),
            default_num_denoise_steps=int(raw.get("default_num_denoise_steps", 8)),
            default_rtc_schedule=str(raw.get("default_rtc_schedule", "exp")),
            default_max_guidance_weight=float(raw.get("default_max_guidance_weight", 5.0)),
            model_type=str(raw.get("model_type", "vla_flow")),
        )
        geom.validate()
        return geom

    @classmethod
    def from_path(cls, path: str | Path) -> VLAGeometry:
        root = Path(path)
        cfg = root / "config.json" if root.is_dir() else root
        raw = json.loads(cfg.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise EmbodiedConfigError("VLA config must be a JSON object")
        return cls.from_dict(raw)


@dataclass(frozen=True, slots=True)
class WorldModelGeometry:
    """Action-conditioned latent / video World Model contract (Dreamer / Cosmos / FastWAM)."""

    dit: DiTGeometry
    action_dim: int
    latent_dim: int
    frame_chunk_size: int = 4
    context_frames: int = 2
    sink_frames: int = 1
    predict_reward: bool = True
    predict_done: bool = True
    model_type: str = "world_model_dit"

    def validate(self) -> None:
        self.dit.validate()
        if min(self.action_dim, self.latent_dim, self.frame_chunk_size, self.context_frames) <= 0:
            raise EmbodiedConfigError("world model dimensions must be positive")
        if self.sink_frames < 0:
            raise EmbodiedConfigError("sink_frames must be non-negative")
        if self.dit.in_channels != self.latent_dim or self.dit.out_channels != self.latent_dim:
            raise EmbodiedConfigError(
                f"dit channels ({self.dit.in_channels}, {self.dit.out_channels}) "
                f"must match latent_dim ({self.latent_dim})"
            )

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> WorldModelGeometry:
        dit_raw = raw.get("dit_config") or raw.get("dit") or raw
        dit = DiTGeometry.from_dict(dit_raw)
        geom = cls(
            dit=dit,
            action_dim=int(raw["action_dim"]),
            latent_dim=int(raw.get("latent_dim") or dit.in_channels),
            frame_chunk_size=int(raw.get("frame_chunk_size", 4)),
            context_frames=int(raw.get("context_frames", 2)),
            sink_frames=int(raw.get("sink_frames", 1)),
            predict_reward=bool(raw.get("predict_reward", True)),
            predict_done=bool(raw.get("predict_done", True)),
            model_type=str(raw.get("model_type", "world_model_dit")),
        )
        geom.validate()
        return geom


@dataclass(frozen=True, slots=True)
class RUAToolProfile:
    """Declarative System-2 Robot-Use Agent (RUA) tool & safety profile.

    Aligns Fast-RUA (3D perception + code-as-action), OpenRUA / uni-robot-agent
    (clean / direct / code_as_policy / hybrid with System-1 skill dispatch), and
    Hebbian-style typed-job safety compilation.
    """

    profile: str = "hybrid"
    allowed_tools: tuple[str, ...] = ("capture_scene", "move", "hold", "run_skill", "finish")
    enable_thinking: bool = False
    use_speculative_decoding: bool = True
    require_typed_job_validation: bool = True
    max_turns_per_episode: int = 32
    max_action_latency_ms: float = 500.0
    rgb_only: bool = False

    def validate(self) -> None:
        if self.profile not in VALID_RUA_TOOL_PROFILES:
            raise EmbodiedConfigError(
                f"unsupported RUA tool profile {self.profile!r}; "
                f"expected one of {sorted(VALID_RUA_TOOL_PROFILES)}"
            )
        if self.max_turns_per_episode <= 0 or self.max_action_latency_ms <= 0.0:
            raise EmbodiedConfigError("turn and latency budgets must be positive")
        if not self.allowed_tools:
            raise EmbodiedConfigError("allowed_tools must be non-empty")


@dataclass(frozen=True, slots=True)
class TypedRobotJobSpec:
    """Immutable System-2 -> System-1 typed robot job contract (Hebbian-style).

    System-2 (VLM / RUA) emits a typed job; the external System-1 safety
    compiler validates workspace bounds, velocity/force limits, and deadlines
    before System-0 executes any physical motion.
    """

    job_id: str
    kind: str  # e.g., "move_pose" | "gripper" | "run_vla_skill" | "stop"
    embodiment_id: str
    params: Mapping[str, Any] = field(default_factory=dict)
    obs_ts_ns: int = 0
    policy_version: int = 0
    deadline_ms: float = 2000.0
    safety_epoch: int = 0

    def validate(self) -> None:
        if not self.job_id or not self.kind or not self.embodiment_id:
            raise EmbodiedConfigError("job_id, kind, and embodiment_id must be non-empty")
        if self.obs_ts_ns < 0 or self.policy_version < 0 or self.safety_epoch < 0:
            raise EmbodiedConfigError("timestamps, policy_version, and safety_epoch must be >= 0")
        if self.deadline_ms <= 0.0 or not math.isfinite(self.deadline_ms):
            raise EmbodiedConfigError("deadline_ms must be finite and positive")


@dataclass(frozen=True, slots=True)
class EmbodiedPolicyFrame:
    """Time-stamped System-1 action chunk wire frame (openpi-client + RTC style)."""

    embodiment_id: str
    obs_ts_ns: int
    infer_done_ts_ns: int
    policy_version: int
    chunk_horizon: int
    action_dim: int
    actions: tuple[tuple[float, ...], ...]
    frozen_prefix_steps: int = 0
    safety_epoch: int = 0
    source: str = "policy"  # "policy" | "human" | "fallback"
    norm_digest: str = ""

    def validate(self) -> None:
        if not self.embodiment_id:
            raise EmbodiedConfigError("embodiment_id must be non-empty")
        if self.obs_ts_ns < 0 or self.infer_done_ts_ns < 0:
            raise EmbodiedConfigError("timestamps must be non-negative")
        if self.policy_version < 0 or self.safety_epoch < 0:
            raise EmbodiedConfigError("policy_version and safety_epoch must be non-negative")
        if self.chunk_horizon <= 0 or self.action_dim <= 0:
            raise EmbodiedConfigError("chunk_horizon and action_dim must be positive")
        if len(self.actions) != self.chunk_horizon:
            raise EmbodiedConfigError(
                f"actions length {len(self.actions)} != chunk_horizon {self.chunk_horizon}"
            )
        for step_idx, row in enumerate(self.actions):
            if len(row) != self.action_dim:
                raise EmbodiedConfigError(
                    f"actions[{step_idx}] dim {len(row)} != action_dim {self.action_dim}"
                )
        if not 0 <= self.frozen_prefix_steps <= self.chunk_horizon:
            raise EmbodiedConfigError("frozen_prefix_steps must be in [0, chunk_horizon]")
        if self.source not in {"policy", "human", "fallback"}:
            raise EmbodiedConfigError(f"unsupported frame source: {self.source!r}")

    @property
    def infer_latency_ms(self) -> float:
        return max(0.0, (self.infer_done_ts_ns - self.obs_ts_ns) / 1e6)


@dataclass(frozen=True, slots=True)
class LocomotionPolicyGeometry:
    """System-0.5 high-frequency (50–500 Hz) Legged / Whole-Body Control (WBC) contract.

    Aligns RSL-RL / Legged Gym / MuJoCo Playground / Unitree RL Gym:
    * Asymmetric Actor-Critic: ``actor_obs_dim`` receives deployable proprioception,
      while ``critic_obs_dim`` may include privileged simulator state (base linear
      velocity, contact forces, friction, terrain heightfield).
    * Compact MLP backbone suitable for 1–5 ms deterministic edge deployment and
      direct export to ``EmbodimentNormStats``.
    """

    actor_obs_dim: int
    action_dim: int
    critic_obs_dim: int | None = None
    actor_hidden_dims: tuple[int, ...] = (512, 256, 128)
    critic_hidden_dims: tuple[int, ...] = (512, 256, 128)
    activation: str = "elu"  # "elu" | "silu" | "gelu" | "relu" | "tanh"
    init_noise_std: float = 1.0
    min_noise_std: float = 0.05
    control_hz: float = 50.0
    use_obs_norm: bool = True
    embodiment_id: str = "quadruped"
    model_type: str = "locomotion_ac"

    @property
    def effective_critic_obs_dim(self) -> int:
        return self.actor_obs_dim if self.critic_obs_dim is None else self.critic_obs_dim

    def validate(self) -> None:
        if self.actor_obs_dim <= 0 or self.action_dim <= 0:
            raise EmbodiedConfigError("actor_obs_dim and action_dim must be positive")
        if self.critic_obs_dim is not None and self.critic_obs_dim <= 0:
            raise EmbodiedConfigError("critic_obs_dim must be positive when set")
        if not self.actor_hidden_dims or any(h <= 0 for h in self.actor_hidden_dims):
            raise EmbodiedConfigError("actor_hidden_dims must be non-empty positive ints")
        if not self.critic_hidden_dims or any(h <= 0 for h in self.critic_hidden_dims):
            raise EmbodiedConfigError("critic_hidden_dims must be non-empty positive ints")
        if self.activation not in {"elu", "silu", "gelu", "relu", "tanh"}:
            raise EmbodiedConfigError(f"unsupported activation: {self.activation!r}")
        if self.init_noise_std <= 0.0 or self.min_noise_std <= 0.0:
            raise EmbodiedConfigError("noise std bounds must be positive")
        if self.control_hz <= 0.0 or not math.isfinite(self.control_hz):
            raise EmbodiedConfigError("control_hz must be finite and positive")
        if not self.embodiment_id:
            raise EmbodiedConfigError("embodiment_id must be non-empty")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> LocomotionPolicyGeometry:
        geom = cls(
            actor_obs_dim=int(raw["actor_obs_dim"]),
            action_dim=int(raw["action_dim"]),
            critic_obs_dim=(
                None if raw.get("critic_obs_dim") is None else int(raw["critic_obs_dim"])
            ),
            actor_hidden_dims=tuple(int(h) for h in raw.get("actor_hidden_dims", (512, 256, 128))),
            critic_hidden_dims=tuple(
                int(h) for h in raw.get("critic_hidden_dims", (512, 256, 128))
            ),
            activation=str(raw.get("activation", "elu")),
            init_noise_std=float(raw.get("init_noise_std", 1.0)),
            min_noise_std=float(raw.get("min_noise_std", 0.05)),
            control_hz=float(raw.get("control_hz", 50.0)),
            use_obs_norm=bool(raw.get("use_obs_norm", True)),
            embodiment_id=str(raw.get("embodiment_id", "quadruped")),
            model_type=str(raw.get("model_type", "locomotion_ac")),
        )
        geom.validate()
        return geom


@dataclass(frozen=True, slots=True)
class ActionSafetyEnvelope:
    """Hardware-facing action bounds & per-step slew-rate guard (zero runtime deps)."""

    min_values: tuple[float, ...]
    max_values: tuple[float, ...]
    max_delta_per_step: tuple[float, ...] = ()

    def validate(self) -> None:
        if not self.min_values or len(self.min_values) != len(self.max_values):
            raise EmbodiedConfigError("min_values and max_values must be matching non-empty tuples")
        for i, (lo, hi) in enumerate(zip(self.min_values, self.max_values)):
            if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
                raise EmbodiedConfigError(f"invalid safety bounds at dim {i}: [{lo}, {hi}]")
        if self.max_delta_per_step:
            if len(self.max_delta_per_step) != len(self.min_values):
                raise EmbodiedConfigError("max_delta_per_step length must match action dim")
            if any(d <= 0.0 or not math.isfinite(d) for d in self.max_delta_per_step):
                raise EmbodiedConfigError("max_delta_per_step entries must be finite and positive")

    @property
    def action_dim(self) -> int:
        return len(self.min_values)

    def check_action(
        self,
        action: Sequence[float],
        prev_action: Sequence[float] | None = None,
    ) -> tuple[bool, str]:
        self.validate()
        if len(action) != self.action_dim:
            return False, f"action dim {len(action)} != envelope dim {self.action_dim}"
        for i, v in enumerate(action):
            fv = float(v)
            if not math.isfinite(fv):
                return False, f"non-finite action at dim {i}"
            if fv < self.min_values[i] or fv > self.max_values[i]:
                return (
                    False,
                    f"dim {i} value {fv:.4f} outside [{self.min_values[i]:.4f}, {self.max_values[i]:.4f}]",
                )
        if prev_action is not None and self.max_delta_per_step:
            if len(prev_action) != self.action_dim:
                return False, "prev_action dim mismatch"
            for i, (v, p) in enumerate(zip(action, prev_action)):
                delta = abs(float(v) - float(p))
                if delta > self.max_delta_per_step[i]:
                    return (
                        False,
                        f"dim {i} delta {delta:.4f} exceeds slew limit {self.max_delta_per_step[i]:.4f}",
                    )
        return True, "ok"

    def clamp_action(
        self,
        action: Sequence[float],
        prev_action: Sequence[float] | None = None,
    ) -> tuple[float, ...]:
        self.validate()
        if len(action) != self.action_dim:
            raise EmbodiedConfigError(f"action dim {len(action)} != envelope dim {self.action_dim}")
        out: list[float] = []
        for i, v in enumerate(action):
            fv = float(v)
            if prev_action is not None and self.max_delta_per_step:
                p = float(prev_action[i])
                lim = self.max_delta_per_step[i]
                fv = max(p - lim, min(p + lim, fv))
            fv = max(self.min_values[i], min(self.max_values[i], fv))
            out.append(fv)
        return tuple(out)

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_values": list(self.min_values),
            "max_values": list(self.max_values),
            "max_delta_per_step": list(self.max_delta_per_step),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ActionSafetyEnvelope:
        env = cls(
            min_values=tuple(float(v) for v in raw["min_values"]),
            max_values=tuple(float(v) for v in raw["max_values"]),
            max_delta_per_step=tuple(float(v) for v in raw.get("max_delta_per_step", ())),
        )
        env.validate()
        return env


@dataclass(frozen=True, slots=True)
class GoldenIOSample:
    """One deterministic golden input/output vector for sim-vs-edge frontend parity gating."""

    sample_id: str
    inputs: Mapping[str, tuple[float, ...]]
    expected_output: tuple[float, ...]
    max_abs_tol: float = 1e-4

    def validate(self) -> None:
        if not self.sample_id:
            raise EmbodiedConfigError("sample_id must be non-empty")
        if not self.inputs:
            raise EmbodiedConfigError("GoldenIOSample requires non-empty inputs")
        if not self.expected_output:
            raise EmbodiedConfigError("GoldenIOSample requires non-empty expected_output")
        if self.max_abs_tol <= 0.0 or not math.isfinite(self.max_abs_tol):
            raise EmbodiedConfigError("max_abs_tol must be finite and positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "inputs": {str(k): list(v) for k, v in sorted(self.inputs.items())},
            "expected_output": list(self.expected_output),
            "max_abs_tol": self.max_abs_tol,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> GoldenIOSample:
        sample = cls(
            sample_id=str(raw["sample_id"]),
            inputs={
                str(k): tuple(float(x) for x in vals)
                for k, vals in sorted(raw["inputs"].items())
            },
            expected_output=tuple(float(x) for x in raw["expected_output"]),
            max_abs_tol=float(raw.get("max_abs_tol", 1e-4)),
        )
        sample.validate()
        return sample


@dataclass(frozen=True, slots=True)
class DeploymentParityBundle:
    """Tamper-evident release bundle locking weights, norm stats, safety bounds, and golden I/O.

    Turns multi-round real-robot frontend/ONNX/C++ debugging into an automated
    pre-deployment gate: any target edge runtime runs :meth:`verify_parity`
    against the locked ``golden_samples`` and ``safety_envelope`` before motion
    is enabled.
    """

    model_type: str
    embodiment_id: str
    parameter_digest: str
    norm_stats: EmbodimentNormStats
    golden_samples: tuple[GoldenIOSample, ...] = ()
    safety_envelope: ActionSafetyEnvelope | None = None
    control_hz: float = 50.0

    def validate(self) -> None:
        if not self.model_type or not self.embodiment_id:
            raise EmbodiedConfigError("model_type and embodiment_id must be non-empty")
        if not self.parameter_digest:
            raise EmbodiedConfigError("parameter_digest must be non-empty")
        self.norm_stats.validate()
        if self.norm_stats.embodiment_id != self.embodiment_id:
            raise EmbodiedConfigError("norm_stats.embodiment_id must match bundle embodiment_id")
        if self.safety_envelope is not None:
            self.safety_envelope.validate()
        for sample in self.golden_samples:
            sample.validate()
        if self.control_hz <= 0.0 or not math.isfinite(self.control_hz):
            raise EmbodiedConfigError("control_hz must be finite and positive")

    def digest(self) -> str:
        self.validate()
        hasher = hashlib.sha256()
        hasher.update(EMBODIED_PARITY_BUNDLE_DOMAIN)
        update_digest_str(hasher, self.model_type)
        update_digest_str(hasher, self.embodiment_id)
        update_digest_str(hasher, self.parameter_digest)
        update_digest_str(hasher, self.norm_stats.digest())
        hasher.update(struct.pack("<d", float(self.control_hz)))
        if self.safety_envelope is not None:
            update_digest_str(hasher, json.dumps(self.safety_envelope.to_dict(), sort_keys=True))
        hasher.update(struct.pack("<Q", len(self.golden_samples)))
        for sample in self.golden_samples:
            update_digest_str(hasher, json.dumps(sample.to_dict(), sort_keys=True))
        return hasher.hexdigest()

    def verify_parity(
        self,
        predict_fn: Any,
        *,
        enforce_safety: bool = True,
    ) -> tuple[bool, list[str]]:
        """Run every golden vector through ``predict_fn(inputs) -> Sequence[float]``."""
        self.validate()
        failures: list[str] = []
        for sample in self.golden_samples:
            got = tuple(float(v) for v in predict_fn(sample.inputs))
            if len(got) != len(sample.expected_output):
                failures.append(
                    f"{sample.sample_id}: output len {len(got)} != {len(sample.expected_output)}"
                )
                continue
            max_err = max(abs(a - b) for a, b in zip(got, sample.expected_output))
            if max_err > sample.max_abs_tol or not math.isfinite(max_err):
                failures.append(
                    f"{sample.sample_id}: max_abs_err={max_err:.6g} > tol={sample.max_abs_tol:.6g}"
                )
            if enforce_safety and self.safety_envelope is not None:
                ok, reason = self.safety_envelope.check_action(got)
                if not ok:
                    failures.append(f"{sample.sample_id}: safety_envelope failed ({reason})")
        return (len(failures) == 0), failures

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "model_type": self.model_type,
            "embodiment_id": self.embodiment_id,
            "parameter_digest": self.parameter_digest,
            "norm_stats": self.norm_stats.to_dict(),
            "golden_samples": [s.to_dict() for s in self.golden_samples],
            "safety_envelope": (
                None if self.safety_envelope is None else self.safety_envelope.to_dict()
            ),
            "control_hz": self.control_hz,
            "bundle_digest": self.digest(),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> DeploymentParityBundle:
        bundle = cls(
            model_type=str(raw["model_type"]),
            embodiment_id=str(raw["embodiment_id"]),
            parameter_digest=str(raw["parameter_digest"]),
            norm_stats=EmbodimentNormStats.from_dict(raw["norm_stats"]),
            golden_samples=tuple(
                GoldenIOSample.from_dict(item) for item in raw.get("golden_samples", ())
            ),
            safety_envelope=(
                None
                if raw.get("safety_envelope") is None
                else ActionSafetyEnvelope.from_dict(raw["safety_envelope"])
            ),
            control_hz=float(raw.get("control_hz", 50.0)),
        )
        bundle.validate()
        expected = raw.get("bundle_digest")
        if expected is not None and str(expected) != bundle.digest():
            raise EmbodiedConfigError(
                f"DeploymentParityBundle digest mismatch: expected {expected}, got {bundle.digest()}"
            )
        return bundle


@dataclass(frozen=True, slots=True)
class JEPAGeometry:
    """Action-Conditioned Latent JEPA World Model contract (V-JEPA 2-AC / RoboJEPA).

    Predicts future visual/semantic latents in 1 deterministic forward pass (1 NFE)
    with a block-causal transformer predictor and frozen/EMA target encoder — zero
    pixel reconstruction, enabling fast Latent MPC / CEM zero-shot planning and
    high-throughput imagined RL rollouts.
    """

    latent_dim: int
    action_dim: int
    state_dim: int = 0  # 0 = action-only mode (RoboJEPA ACTION_ONLY_EMBODIMENTS)
    predictor_dim: int = 256
    predictor_layers: int = 6
    predictor_heads: int = 8
    mlp_ratio: float = 4.0
    tokens_per_frame: int = 4
    context_frames: int = 2
    frame_chunk_size: int = 1
    ema_decay: float = 0.996
    rollout_steps: int = 2
    loss_exp: float = 1.0  # 1.0 = L1 (V-JEPA 2-AC), 2.0 = L2
    vision: VisionTowerGeometry | None = None
    predict_reward: bool = False
    predict_done: bool = False
    model_type: str = "jepa_ac"

    @property
    def predictor_head_dim(self) -> int:
        return self.predictor_dim // self.predictor_heads

    @property
    def predictor_mlp_dim(self) -> int:
        return max(1, int(round(self.predictor_dim * self.mlp_ratio)))

    def validate(self) -> None:
        if min(
            self.latent_dim,
            self.action_dim,
            self.predictor_dim,
            self.predictor_layers,
            self.predictor_heads,
            self.tokens_per_frame,
            self.context_frames,
            self.frame_chunk_size,
        ) <= 0:
            raise EmbodiedConfigError("JEPA core dimensions must be positive")
        if self.state_dim < 0:
            raise EmbodiedConfigError("state_dim must be non-negative")
        if self.predictor_dim % self.predictor_heads != 0:
            raise EmbodiedConfigError("predictor_dim must be divisible by predictor_heads")
        if not 0.0 <= self.ema_decay <= 1.0:
            raise EmbodiedConfigError("ema_decay must be in [0, 1]")
        if self.rollout_steps < 0:
            raise EmbodiedConfigError("rollout_steps must be >= 0")
        if self.loss_exp <= 0.0 or not math.isfinite(self.loss_exp):
            raise EmbodiedConfigError("loss_exp must be finite and positive")
        if self.vision is not None:
            self.vision.validate()

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> JEPAGeometry:
        v_raw = raw.get("vision") or raw.get("vision_config")
        latent_dim = int(raw["latent_dim"])
        vision = (
            VisionTowerGeometry.from_dict(v_raw, text_hidden_size=latent_dim)
            if isinstance(v_raw, Mapping)
            else None
        )
        geom = cls(
            latent_dim=latent_dim,
            action_dim=int(raw["action_dim"]),
            state_dim=int(raw.get("state_dim", 0)),
            predictor_dim=int(raw.get("predictor_dim", 256)),
            predictor_layers=int(raw.get("predictor_layers", 6)),
            predictor_heads=int(raw.get("predictor_heads", 8)),
            mlp_ratio=float(raw.get("mlp_ratio", 4.0)),
            tokens_per_frame=int(raw.get("tokens_per_frame", 4)),
            context_frames=int(raw.get("context_frames", 2)),
            frame_chunk_size=int(raw.get("frame_chunk_size", 1)),
            ema_decay=float(raw.get("ema_decay", 0.996)),
            rollout_steps=int(raw.get("rollout_steps", 2)),
            loss_exp=float(raw.get("loss_exp", 1.0)),
            vision=vision,
            predict_reward=bool(raw.get("predict_reward", False)),
            predict_done=bool(raw.get("predict_done", False)),
            model_type=str(raw.get("model_type", "jepa_ac")),
        )
        geom.validate()
        return geom


__all__ = [
    "ActionSafetyEnvelope",
    "ActionSpaceSpec",
    "DeploymentParityBundle",
    "EMBODIED_NORM_DIGEST_DOMAIN",
    "EMBODIED_PARITY_BUNDLE_DOMAIN",
    "EmbodiedConfigError",
    "EmbodiedPolicyFrame",
    "EmbodimentNormStats",
    "GoldenIOSample",
    "JEPAGeometry",
    "LocomotionPolicyGeometry",
    "ProprioSpec",
    "RUAToolProfile",
    "TypedRobotJobSpec",
    "VALID_ACTION_REPRESENTATIONS",
    "VALID_RTC_SCHEDULES",
    "VALID_RUA_TOOL_PROFILES",
    "VALID_VLA_FUSION_MODES",
    "VLAGeometry",
    "WorldModelGeometry",
]
