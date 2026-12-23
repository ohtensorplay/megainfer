# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""GPU-free SSOT contracts for Diffusion (DiT / Video-DiT / Audio-DiT / dLLM) & Talking Avatars.

Shared across ``megaInfer`` (inference + CUDA Graph + ``megainfer.diffusion_cache`` +
streaming avatar), ``megaTrain`` (Flow-Matching & Masked-Diffusion pretraining/SFT),
and ``megaRL`` (Flow-GRPO / DiffNFT / dLLM RL post-training) with zero TensorPlay
or serving runtime imports.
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


@dataclass(frozen=True, slots=True)
class UNet2DGeometry:
    """Architecture-agnostic 2D Latent Diffusion UNet contract (DDPM / DDIM / SurvAD / SD-UNet).

    Covers 2D convolutional + self-attention UNets operating on spatial latents
    ``[B, in_channels, H, W] -> [B, out_channels, H, W]`` with sinusoidal timestep
    conditioning and optional channel-concatenated reference conditioning.
    """

    sample_size: int = 32
    in_channels: int = 4
    out_channels: int = 4
    layers_per_block: int = 2
    block_out_channels: tuple[int, ...] = (128, 256, 512, 512)
    down_block_types: tuple[str, ...] = (
        "DownBlock2D",
        "AttnDownBlock2D",
        "AttnDownBlock2D",
        "AttnDownBlock2D",
    )
    up_block_types: tuple[str, ...] = (
        "AttnUpBlock2D",
        "AttnUpBlock2D",
        "AttnUpBlock2D",
        "UpBlock2D",
    )
    attention_head_dim: int = 64
    norm_num_groups: int = 32
    norm_eps: float = 1e-5
    dropout: float = 0.0
    act_fn: str = "silu"
    mid_block_add_attention: bool = True
    model_type: str = "unet2d"

    @property
    def time_embed_dim(self) -> int:
        return self.block_out_channels[0] * 4

    def validate(self) -> None:
        if min(
            self.sample_size,
            self.in_channels,
            self.out_channels,
            self.layers_per_block,
            self.attention_head_dim,
            self.norm_num_groups,
        ) <= 0:
            raise DiffusionConfigError("UNet2D core dimensions must be positive")
        if not self.block_out_channels:
            raise DiffusionConfigError("UNet2D block_out_channels must be non-empty")
        if (
            len(self.down_block_types) != len(self.block_out_channels)
            or len(self.up_block_types) != len(self.block_out_channels)
        ):
            raise DiffusionConfigError(
                "UNet2D down_block_types and up_block_types must match block_out_channels length"
            )
        valid_down = {"DownBlock2D", "AttnDownBlock2D"}
        valid_up = {"UpBlock2D", "AttnUpBlock2D"}
        for ch in self.block_out_channels:
            if ch <= 0 or ch % self.norm_num_groups != 0:
                raise DiffusionConfigError(
                    f"UNet2D channel {ch} must be positive and divisible by norm_num_groups={self.norm_num_groups}"
                )
        for bt, ch in zip(self.down_block_types, self.block_out_channels):
            if bt not in valid_down:
                raise DiffusionConfigError(f"unsupported UNet2D down block type {bt!r}")
            if bt == "AttnDownBlock2D" and ch % self.attention_head_dim != 0:
                raise DiffusionConfigError(
                    f"AttnDownBlock2D channels {ch} not divisible by attention_head_dim={self.attention_head_dim}"
                )
        for bt, ch in zip(self.up_block_types, reversed(self.block_out_channels)):
            if bt not in valid_up:
                raise DiffusionConfigError(f"unsupported UNet2D up block type {bt!r}")
            if bt == "AttnUpBlock2D" and ch % self.attention_head_dim != 0:
                raise DiffusionConfigError(
                    f"AttnUpBlock2D channels {ch} not divisible by attention_head_dim={self.attention_head_dim}"
                )
        if self.dropout < 0.0 or self.dropout >= 1.0:
            raise DiffusionConfigError("UNet2D dropout must be in [0, 1)")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> UNet2DGeometry:
        ch_raw = raw.get("block_out_channels", (128, 256, 512, 512))
        block_out = tuple(int(c) for c in ch_raw)
        down_raw = raw.get(
            "down_block_types",
            ("DownBlock2D",) + ("AttnDownBlock2D",) * max(0, len(block_out) - 1),
        )
        up_raw = raw.get(
            "up_block_types",
            ("AttnUpBlock2D",) * max(0, len(block_out) - 1) + ("UpBlock2D",),
        )
        geom = cls(
            sample_size=int(raw.get("sample_size") or 32),
            in_channels=int(raw.get("in_channels") or 4),
            out_channels=int(raw.get("out_channels") or 4),
            layers_per_block=int(raw.get("layers_per_block") or 2),
            block_out_channels=block_out,
            down_block_types=tuple(str(x) for x in down_raw),
            up_block_types=tuple(str(x) for x in up_raw),
            attention_head_dim=int(raw.get("attention_head_dim") or 64),
            norm_num_groups=int(raw.get("norm_num_groups") or 32),
            norm_eps=float(raw.get("norm_eps") or 1e-5),
            dropout=float(raw.get("dropout") or 0.0),
            act_fn=str(raw.get("act_fn") or "silu").lower(),
            mid_block_add_attention=bool(raw.get("mid_block_add_attention", True)),
            model_type=str(raw.get("model_type") or "unet2d"),
        )
        geom.validate()
        return geom

    @classmethod
    def from_path(cls, path: str | Path) -> UNet2DGeometry:
        root = Path(path)
        cfg = root / "config.json" if root.is_dir() else root
        raw = json.loads(cfg.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise DiffusionConfigError("UNet2D config must be a JSON object")
        return cls.from_dict(raw)


@dataclass(frozen=True, slots=True)
class AutoencoderKLGeometry:
    """Architecture-agnostic Latent Diffusion VAE (SD-VAE / SDXL-VAE / Flux-VAE)."""

    in_channels: int = 3
    out_channels: int = 3
    latent_channels: int = 4
    block_out_channels: tuple[int, ...] = (128, 256, 512, 512)
    layers_per_block: int = 2
    norm_num_groups: int = 32
    norm_eps: float = 1e-6
    scaling_factor: float = 0.18215
    shift_factor: float = 0.0
    double_z: bool = True
    use_quant_conv: bool = True
    use_post_quant_conv: bool = True
    mid_block_add_attention: bool = True
    force_fp32: bool = True
    act_fn: str = "silu"
    model_type: str = "autoencoder_kl"

    @property
    def downsample_factor(self) -> int:
        return 2 ** max(0, len(self.block_out_channels) - 1)

    def validate(self) -> None:
        if min(
            self.in_channels,
            self.out_channels,
            self.latent_channels,
            self.layers_per_block,
            self.norm_num_groups,
        ) <= 0:
            raise DiffusionConfigError("AutoencoderKL core dimensions must be positive")
        if not self.block_out_channels:
            raise DiffusionConfigError("AutoencoderKL block_out_channels must be non-empty")
        for ch in self.block_out_channels:
            if ch <= 0 or ch % self.norm_num_groups != 0:
                raise DiffusionConfigError(
                    f"AutoencoderKL channel {ch} must be divisible by norm_num_groups={self.norm_num_groups}"
                )
        if self.scaling_factor <= 0.0:
            raise DiffusionConfigError("AutoencoderKL scaling_factor must be positive")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> AutoencoderKLGeometry:
        ch_raw = raw.get("block_out_channels", (128, 256, 512, 512))
        geom = cls(
            in_channels=int(raw.get("in_channels") or 3),
            out_channels=int(raw.get("out_channels") or 3),
            latent_channels=int(raw.get("latent_channels") or 4),
            block_out_channels=tuple(int(c) for c in ch_raw),
            layers_per_block=int(raw.get("layers_per_block") or 2),
            norm_num_groups=int(raw.get("norm_num_groups") or 32),
            norm_eps=float(raw.get("norm_eps") or 1e-6),
            scaling_factor=float(raw.get("scaling_factor") or 0.18215),
            shift_factor=float(raw.get("shift_factor") or 0.0),
            double_z=bool(raw.get("double_z", True)),
            use_quant_conv=bool(raw.get("use_quant_conv", True)),
            use_post_quant_conv=bool(raw.get("use_post_quant_conv", True)),
            mid_block_add_attention=bool(raw.get("mid_block_add_attention", True)),
            force_fp32=bool(raw.get("force_fp32", True)),
            act_fn=str(raw.get("act_fn") or "silu").lower(),
            model_type=str(raw.get("model_type") or "autoencoder_kl"),
        )
        geom.validate()
        return geom

    @classmethod
    def from_path(cls, path: str | Path) -> AutoencoderKLGeometry:
        root = Path(path)
        cfg = root / "config.json" if root.is_dir() else root
        raw = json.loads(cfg.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise DiffusionConfigError("AutoencoderKL config must be a JSON object")
        return cls.from_dict(raw)


@dataclass(frozen=True, slots=True)
class DiffusionSchedulerSpec:
    """Unified discrete/continuous diffusion noise schedule & sampler contract.

    Covers DDIM (deterministic ``eta=0``), DDPM (ancestral ``eta=1``),
    exposure-bias ``anchor`` baseline, and Flow-Matching Euler ODE under one
    GPU-free SSOT schema shared by inference, training, and RL distillation.
    """

    num_train_timesteps: int = 1000
    schedule: str = "cosine"  # "cosine" | "linear" | "flow_matching"
    prediction_type: str = "sample"  # "sample" (x0) | "epsilon" | "v_prediction" | "velocity"
    default_sampler: str = "ddim"  # "ddim" | "ddpm" | "anchor" | "euler"
    cosine_s: float = 0.008
    beta_start: float = 0.00085
    beta_end: float = 0.012
    beta_max: float = 0.999

    def validate(self) -> None:
        if self.num_train_timesteps <= 0:
            raise DiffusionConfigError("num_train_timesteps must be positive")
        if self.schedule not in {"cosine", "linear", "flow_matching"}:
            raise DiffusionConfigError(f"unsupported diffusion schedule {self.schedule!r}")
        if self.prediction_type not in {"sample", "epsilon", "v_prediction", "velocity"}:
            raise DiffusionConfigError(
                f"unsupported diffusion prediction_type {self.prediction_type!r}"
            )
        if self.default_sampler not in {"ddim", "ddpm", "anchor", "euler"}:
            raise DiffusionConfigError(
                f"unsupported diffusion sampler {self.default_sampler!r}"
            )
        if not 0.0 < self.beta_max < 1.0:
            raise DiffusionConfigError("beta_max must be in (0, 1)")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> DiffusionSchedulerSpec:
        spec = cls(
            num_train_timesteps=int(
                raw.get("num_train_timesteps") or raw.get("T") or 1000
            ),
            schedule=str(raw.get("schedule") or "cosine").lower(),
            prediction_type=str(raw.get("prediction_type") or "sample").lower(),
            default_sampler=str(
                raw.get("default_sampler") or raw.get("sampler") or "ddim"
            ).lower(),
            cosine_s=float(raw.get("cosine_s") or 0.008),
            beta_start=float(raw.get("beta_start") or 0.00085),
            beta_end=float(raw.get("beta_end") or 0.012),
            beta_max=float(raw.get("beta_max") or 0.999),
        )
        spec.validate()
        return spec


__all__ = [
    "AutoencoderKLGeometry",
    "AvatarGeometry",
    "BlockDiffusionLMGeometry",
    "DiffusionConfigError",
    "DiffusionSchedulerSpec",
    "DiTGeometry",
    "UNet2DGeometry",
]
