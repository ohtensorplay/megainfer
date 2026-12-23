# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""GPU-free SSOT contracts for Diffusion (DiT / Video-DiT / Audio-DiT / dLLM) & Talking Avatars.

Shared across ``megaInfer`` (inference + CUDA Graph + TeaCache + streaming avatar),
``megaTrain`` (Flow-Matching & Masked-Diffusion pretraining/SFT), and ``megaRL``
(Flow-GRPO / DiffNFT / dLLM RL post-training) with zero TensorPlay or serving
runtime imports.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class DiffusionConfigError(ValueError):
    """Raised when a DiT, dLLM, or Talking Avatar geometry contract is invalid."""


@dataclass(frozen=True, slots=True)
class DiTGeometry:
    """Architecture-agnostic Flow-Matching DiT / MMDiT / Video-DiT / Audio-DiT contract.

    Covers:
    * Image DiT / MMDiT: Flux, SD3.5, Qwen-Image, PixArt, DiT-XL
    * Video DiT: Wan2.1 / Wan2.2, HunyuanVideo, CogVideoX, Seedance
    * Audio Flow-Matching DiT: F5-TTS, CosyVoice-2, Stable Audio
    * Talking Avatar Motion / Avatar Video DiT: OmniHuman, Hallo3, InfiniteTalk
    """

    model_type: str = "dit_flow"
    modality: str = "image"  # "image" | "video" | "audio" | "avatar_motion" | "avatar_video"
    in_channels: int = 16
    out_channels: int = 16
    hidden_size: int = 1024
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    mlp_ratio: float = 4.0
    patch_size: tuple[int, ...] = (2, 2)  # (P,) for 1D, (Ph, Pw) for 2D, (Pt, Ph, Pw) for 3D
    cond_dim: int = 0  # cross-attention conditioning width (text / audio / identity)
    pooled_cond_dim: int = 0  # global vector conditioning added to timestep embedding
    qk_norm: bool = True
    rms_norm_eps: float = 1e-6
    hidden_act: str = "silu"  # "silu" (SwiGLU) | "gelu" | "gelu_pytorch_tanh"
    mlp_gated: bool = True
    use_adaln_zero: bool = True
    timestep_scale: float = 1000.0
    default_num_steps: int = 20
    default_guidance_scale: float = 4.0
    teacache_threshold: float = 0.0  # >0 enables training-free TeaCache block skipping

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def intermediate_size(self) -> int:
        return max(1, int(round(self.hidden_size * self.mlp_ratio)))

    def validate(self) -> None:
        if min(
            self.in_channels,
            self.out_channels,
            self.hidden_size,
            self.num_hidden_layers,
            self.num_attention_heads,
        ) <= 0:
            raise DiffusionConfigError("DiT core dimensions must be positive")
        if self.hidden_size % self.num_attention_heads:
            raise DiffusionConfigError(
                "DiT hidden_size must be divisible by num_attention_heads"
            )
        if not self.patch_size or any(p <= 0 for p in self.patch_size):
            raise DiffusionConfigError("DiT patch_size entries must be positive")
        if self.cond_dim < 0 or self.pooled_cond_dim < 0:
            raise DiffusionConfigError("DiT conditioning dims must be non-negative")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> DiTGeometry:
        patch_raw = raw.get("patch_size", (2, 2))
        if isinstance(patch_raw, int):
            patch_size: tuple[int, ...] = (patch_raw, patch_raw)
        elif isinstance(patch_raw, (list, tuple)):
            patch_size = tuple(int(x) for x in patch_raw)
        else:
            patch_size = (2, 2)
        hidden = int(
            raw.get("hidden_size")
            or raw.get("dim")
            or (
                int(raw.get("num_attention_heads", 0))
                * int(raw.get("attention_head_dim", 0))
            )
            or 1024
        )
        heads = int(raw.get("num_attention_heads") or raw.get("num_heads") or 16)
        layers = int(raw.get("num_hidden_layers") or raw.get("num_layers") or raw.get("depth") or 12)
        in_ch = int(raw.get("in_channels") or raw.get("latent_channels") or 16)
        out_ch = int(raw.get("out_channels") or in_ch)
        geom = cls(
            model_type=str(raw.get("model_type") or "dit_flow"),
            modality=str(raw.get("modality") or ("video" if len(patch_size) == 3 else "image")),
            in_channels=in_ch,
            out_channels=out_ch,
            hidden_size=hidden,
            num_hidden_layers=layers,
            num_attention_heads=heads,
            mlp_ratio=float(raw.get("mlp_ratio") or 4.0),
            patch_size=patch_size,
            cond_dim=int(
                raw.get("cond_dim")
                or raw.get("joint_attention_dim")
                or raw.get("cross_attention_dim")
                or raw.get("text_dim")
                or 0
            ),
            pooled_cond_dim=int(raw.get("pooled_cond_dim") or raw.get("pooled_projection_dim") or 0),
            qk_norm=bool(raw.get("qk_norm", True)),
            rms_norm_eps=float(raw.get("rms_norm_eps") or raw.get("eps") or 1e-6),
            hidden_act=str(raw.get("hidden_act") or "silu").lower(),
            mlp_gated=bool(raw.get("mlp_gated", True)),
            use_adaln_zero=bool(raw.get("use_adaln_zero", True)),
            timestep_scale=float(raw.get("timestep_scale") or 1000.0),
            default_num_steps=int(raw.get("default_num_steps") or 20),
            default_guidance_scale=float(raw.get("default_guidance_scale") or 4.0),
            teacache_threshold=float(raw.get("teacache_threshold") or 0.0),
        )
        geom.validate()
        return geom

    @classmethod
    def from_path(cls, path: str | Path) -> DiTGeometry:
        root = Path(path)
        cfg = root / "config.json" if root.is_dir() else root
        raw = json.loads(cfg.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise DiffusionConfigError("DiT config must be a JSON object")
        return cls.from_dict(raw)


@dataclass(frozen=True, slots=True)
class BlockDiffusionLMGeometry:
    """Discrete Masked / Block Diffusion LLM (dLLM: LLaDA / Dream / Fast-dLLM)."""

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    mask_token_id: int
    block_size: int = 16
    num_denoise_steps: int = 8
    confidence_threshold: float = 0.85
    max_position_embeddings: int = 4096
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000.0
    tie_word_embeddings: bool = False

    def validate(self) -> None:
        if min(
            self.vocab_size,
            self.hidden_size,
            self.intermediate_size,
            self.num_hidden_layers,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.block_size,
            self.num_denoise_steps,
        ) <= 0:
            raise DiffusionConfigError("dLLM dimensions must be positive")
        if not 0 <= self.mask_token_id < self.vocab_size:
            raise DiffusionConfigError("mask_token_id must be within [0, vocab_size)")
        if self.num_attention_heads % self.num_key_value_heads:
            raise DiffusionConfigError("dLLM num_attention_heads must be divisible by kv heads")


@dataclass(frozen=True, slots=True)
class AvatarGeometry:
    """Real-time audio-driven Talking Avatar / Talking Avatar contract.

    Unifies both:
    * **Avatar Motion / Rig streaming** (52 ARKit blendshapes + 6-DoF head pose +
      gaze + body gestures -> real-time 3DGS / Unreal / Unity / Live2D renderers)
    * **Latent Portrait Video Diffusion** (OmniHuman / Hallo3 / InfiniteTalk style:
      reference portrait + streaming audio -> spatiotemporal video latents)
    """

    dit: DiTGeometry
    audio_dim: int = 64
    identity_dim: int = 64
    motion_dim: int = 64  # e.g., 52 blendshapes + 6 pose + 6 gaze/jaw
    fps: float = 25.0
    chunk_frames: int = 16
    overlap_frames: int = 4
    sampling_rate: int = 16_000
    num_mel_bins: int = 16
    n_fft: int = 256
    hop_length: int = 160
    model_type: str = "avatar_flow"

    @property
    def step_frames(self) -> int:
        return max(1, self.chunk_frames - self.overlap_frames)

    def validate(self) -> None:
        self.dit.validate()
        if min(self.audio_dim, self.identity_dim, self.motion_dim, self.chunk_frames) <= 0:
            raise DiffusionConfigError("talking avatar dimensions must be positive")
        if self.overlap_frames < 0 or self.overlap_frames >= self.chunk_frames:
            raise DiffusionConfigError("overlap_frames must be in [0, chunk_frames)")
        if self.fps <= 0:
            raise DiffusionConfigError("fps must be positive")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> AvatarGeometry:
        dit_raw = raw.get("dit_config") if isinstance(raw.get("dit_config"), Mapping) else raw
        dit = DiTGeometry.from_dict(dit_raw)
        geom = cls(
            dit=dit,
            audio_dim=int(raw.get("audio_dim") or dit.cond_dim or 64),
            identity_dim=int(raw.get("identity_dim") or dit.pooled_cond_dim or 64),
            motion_dim=int(raw.get("motion_dim") or dit.out_channels or 64),
            fps=float(raw.get("fps") or 25.0),
            chunk_frames=int(raw.get("chunk_frames") or 16),
            overlap_frames=int(raw.get("overlap_frames") or 4),
            sampling_rate=int(raw.get("sampling_rate") or 16_000),
            num_mel_bins=int(raw.get("num_mel_bins") or 16),
            n_fft=int(raw.get("n_fft") or 256),
            hop_length=int(raw.get("hop_length") or 160),
            model_type=str(raw.get("model_type") or "avatar_flow"),
        )
        geom.validate()
        return geom

    @classmethod
    def from_path(cls, path: str | Path) -> AvatarGeometry:
        root = Path(path)
        cfg = root / "config.json" if root.is_dir() else root
        raw = json.loads(cfg.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise DiffusionConfigError("Avatar config must be a JSON object")
        return cls.from_dict(raw)


__all__ = [
    "BlockDiffusionLMGeometry",
    "DiffusionConfigError",
    "AvatarGeometry",
    "DiTGeometry",
]
