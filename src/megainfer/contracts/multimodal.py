# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""GPU-free Single Source of Truth (SSOT) multimodal geometry contracts.

Shared across ``megaInfer`` (Day-0 VLM/Audio/Omni inference), ``megaTrain``
(differentiable multimodal SFT/pretraining), and ``megaRL`` (multimodal RL
rollout & live weight sync) with zero serving-runtime or TensorPlay imports.

Auto-discovers Vision and Audio encoder + projector geometry from HuggingFace
``config.json`` and ``.safetensors`` headers across major open-source families:
* Vision: SigLIP / SigLIP-2, CLIP / OpenCLIP, Pixtral / Mistral-3, Gemma-3/4,
  Llama-4 Vision, InternViT, Qwen-VL / Qwen3-VL / Qwen3.5, LLaVA, MiniCPM-V,
  and unseen Day-0 ViT checkpoints.
* Audio: Whisper, Qwen2-Audio / Qwen2.5-Omni, Voxtral, Ultravox, Gemma-4 Audio,
  and unseen Day-0 Conv1D + Transformer audio encoders.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from megainfer.contracts.geometry import read_safetensors_shapes, unwrap_text_config

_VISION_PREFIX_CANDIDATES: tuple[str, ...] = (
    "vision_tower.vision_model.",
    "model.vision_tower.vision_model.",
    "vision_tower.",
    "model.vision_tower.",
    "vision_model.",
    "model.vision_model.",
    "visual.",
    "model.visual.",
    "thinker.visual.",
    "vision_encoder.",
)

_VISION_PROJ_CANDIDATES: tuple[str, ...] = (
    "multi_modal_projector.",
    "model.multi_modal_projector.",
    "mm_projector.",
    "model.mm_projector.",
    "visual.merger.",
    "model.visual.merger.",
    "mlp1.",
    "vision_projector.",
    "embed_vision.",
)

_AUDIO_PREFIX_CANDIDATES: tuple[str, ...] = (
    "audio_tower.",
    "model.audio_tower.",
    "audio_encoder.",
    "model.audio_encoder.",
    "thinker.audio_tower.",
    "audio_model.",
)

_AUDIO_PROJ_CANDIDATES: tuple[str, ...] = (
    "audio_projector.",
    "model.audio_projector.",
    "multi_modal_audio_projector.",
    "model.multi_modal_audio_projector.",
    "embed_audio.",
)


class MultimodalConfigError(ValueError):
    """Raised when a multimodal vision/audio geometry contract is invalid."""


@dataclass(frozen=True, slots=True)
class VisionTowerGeometry:
    """Architecture-agnostic Vision Transformer + Projector geometry."""

    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    patch_size: int
    image_size: int
    text_hidden_size: int
    num_channels: int = 3
    temporal_patch_size: int = 1
    spatial_merge_size: int = 1
    layer_norm_eps: float = 1e-6
    norm_type: str = "layer_norm"  # "layer_norm" | "rms_norm"
    hidden_act: str = "gelu"  # "gelu" | "gelu_pytorch_tanh" | "silu" | "quick_gelu"
    mlp_gated: bool = False
    has_class_token: bool = False
    has_post_layernorm: bool = True
    use_layer_scale: bool = False
    layer_scale_init_value: float = 1.0
    num_register_tokens: int = 0
    interpolate_pos_embed: bool = False
    interpolate_offset: float = 0.1
    interpolate_antialias: bool = False
    projector_type: str = "mlp_gelu"  # "none" | "identity" | "linear" | "mlp_gelu" | "mlp_silu"
    projector_hidden_size: int = 0
    image_mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
    image_std: tuple[float, float, float] = (0.5, 0.5, 0.5)
    vision_prefix: str = "vision_tower."
    projector_prefix: str = "multi_modal_projector."

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def grid_size(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        g = self.grid_size
        return g * g

    @property
    def num_output_tokens(self) -> int:
        g = self.grid_size // max(1, self.spatial_merge_size)
        return g * g

    def validate(self) -> None:
        if min(
            self.hidden_size,
            self.intermediate_size,
            self.num_hidden_layers,
            self.num_attention_heads,
            self.patch_size,
            self.image_size,
            self.text_hidden_size,
            self.num_channels,
            self.temporal_patch_size,
            self.spatial_merge_size,
        ) <= 0:
            raise MultimodalConfigError("vision tower dimensions must be positive")
        if self.hidden_size % self.num_attention_heads:
            raise MultimodalConfigError(
                "vision hidden_size must be divisible by num_attention_heads"
            )
        if self.image_size % self.patch_size:
            raise MultimodalConfigError(
                "vision image_size must be divisible by patch_size"
            )
        if self.grid_size % self.spatial_merge_size:
            raise MultimodalConfigError(
                "vision grid_size must be divisible by spatial_merge_size"
            )
        if self.num_register_tokens < 0:
            raise MultimodalConfigError("num_register_tokens must be non-negative")

    @classmethod
    def dinov2(
        cls,
        variant: str = "vits14",
        *,
        image_size: int = 518,
        num_register_tokens: int = 0,
        layer_norm_eps: float = 1e-6,
        vision_prefix: str = "",
    ) -> VisionTowerGeometry:
        """Preset geometry for standalone DINOv2 ViT backbones (no LLM projector)."""

        presets: dict[str, tuple[int, int, int, int]] = {
            "vits14": (384, 12, 6, 14),
            "vitb14": (768, 12, 12, 14),
            "vitl14": (1024, 24, 16, 14),
            "vitg14": (1536, 40, 24, 14),
        }
        key = variant.lower().replace("dinov2_", "")
        if key not in presets:
            raise MultimodalConfigError(f"unsupported DINOv2 variant {variant!r}")
        hidden, layers, heads, patch = presets[key]
        geom = cls(
            hidden_size=hidden,
            intermediate_size=hidden * 4,
            num_hidden_layers=layers,
            num_attention_heads=heads,
            patch_size=patch,
            image_size=image_size,
            text_hidden_size=hidden,
            num_channels=3,
            spatial_merge_size=1,
            layer_norm_eps=layer_norm_eps,
            norm_type="layer_norm",
            hidden_act="gelu",
            mlp_gated=False,
            has_class_token=True,
            has_post_layernorm=True,
            use_layer_scale=True,
            layer_scale_init_value=1.0,
            num_register_tokens=num_register_tokens,
            interpolate_pos_embed=True,
            interpolate_offset=0.1,
            interpolate_antialias=False,
            projector_type="none",
            projector_hidden_size=0,
            image_mean=(0.485, 0.456, 0.406),
            image_std=(0.229, 0.224, 0.225),
            vision_prefix=vision_prefix,
            projector_prefix="",
        )
        geom.validate()
        return geom

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
        *,
        text_hidden_size: int,
        parent: Mapping[str, Any] = (),  # type: ignore[assignment]
    ) -> VisionTowerGeometry:
        parent_map = dict(parent) if isinstance(parent, Mapping) else {}
        hidden = int(raw.get("hidden_size") or raw.get("embed_dim") or 0)
        heads = int(
            raw.get("num_attention_heads") or raw.get("num_heads") or 0
        )
        layers = int(
            raw.get("num_hidden_layers") or raw.get("depth") or 0
        )
        inter = int(
            raw.get("intermediate_size")
            or raw.get("mlp_dim")
            or (hidden * 4 if hidden else 0)
        )
        patch = int(raw.get("patch_size") or 14)
        temporal_patch = max(1, int(raw.get("temporal_patch_size") or 1))
        raw_image_size = int(raw.get("image_size") or 0)
        if raw_image_size > 0:
            image_size = raw_image_size
        else:
            n_pos = int(raw.get("num_position_embeddings") or 0)
            g_pos = int(round(math.sqrt(n_pos))) if n_pos > 0 else 0
            if g_pos > 0 and g_pos * g_pos == n_pos:
                image_size = g_pos * patch
            else:
                image_size = patch * 16
        channels = int(raw.get("num_channels") or raw.get("in_channels") or 3)
        merge = int(
            raw.get("spatial_merge_size")
            or raw.get("downsample_factor")
            or raw.get("pixel_shuffle_ratio")
            or parent_map.get("spatial_merge_size")
            or 1
        )
        eps = float(
            raw.get("layer_norm_eps")
            or raw.get("rms_norm_eps")
            or 1e-6
        )
        act = str(
            raw.get("hidden_act")
            or raw.get("hidden_activation")
            or "gelu"
        ).lower()
        norm_type = (
            "rms_norm"
            if str(raw.get("norm_type", "")).lower() == "rms_norm"
            or "rms_norm_eps" in raw
            and "layer_norm_eps" not in raw
            else "layer_norm"
        )
        mlp_gated = bool(
            raw.get("mlp_gated", act in {"silu", "swiglu", "geglu"})
        )
        proj_type = str(
            parent_map.get("projector_type")
            or raw.get("projector_type")
            or parent_map.get("projector_hidden_act")
            or "mlp_gelu"
        ).lower()
        if proj_type in {"gelu", "gelu_pytorch_tanh"}:
            proj_type = "mlp_gelu"
        elif proj_type in {"silu", "swiglu"}:
            proj_type = "mlp_silu"
        elif proj_type not in {"none", "identity", "linear", "mlp_gelu", "mlp_silu"}:
            proj_type = "mlp_gelu"
        proj_hidden = int(
            parent_map.get("projector_hidden_size")
            or raw.get("projector_hidden_size")
            or text_hidden_size
        )
        geom = cls(
            hidden_size=hidden,
            intermediate_size=inter,
            num_hidden_layers=layers,
            num_attention_heads=heads,
            patch_size=patch,
            image_size=image_size,
            text_hidden_size=text_hidden_size,
            num_channels=channels,
            temporal_patch_size=temporal_patch,
            spatial_merge_size=max(1, merge),
            layer_norm_eps=eps,
            norm_type=norm_type,
            hidden_act=act,
            mlp_gated=mlp_gated,
            has_class_token=bool(raw.get("has_class_token", False)),
            has_post_layernorm=bool(raw.get("has_post_layernorm", True)),
            use_layer_scale=bool(raw.get("use_layer_scale", False)),
            layer_scale_init_value=float(raw.get("layer_scale_init_value", 1.0)),
            num_register_tokens=int(raw.get("num_register_tokens", 0)),
            interpolate_pos_embed=bool(raw.get("interpolate_pos_embed", False)),
            interpolate_offset=float(raw.get("interpolate_offset", 0.1)),
            interpolate_antialias=bool(raw.get("interpolate_antialias", False)),
            projector_type=proj_type,
            projector_hidden_size=proj_hidden,
        )
        geom.validate()
        return geom


@dataclass(frozen=True, slots=True)
class AudioTowerGeometry:
    """Architecture-agnostic Conv1D + Transformer Audio Encoder + Projector."""

    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_mel_bins: int
    text_hidden_size: int
    max_source_positions: int = 1500
    conv_stride: int = 2
    sampling_rate: int = 16_000
    n_fft: int = 400
    hop_length: int = 160
    layer_norm_eps: float = 1e-5
    hidden_act: str = "gelu"
    projector_type: str = "mlp_gelu"  # "linear" | "mlp_gelu" | "mlp_silu"
    projector_hidden_size: int = 0
    audio_prefix: str = "audio_tower."
    projector_prefix: str = "audio_projector."

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    def output_length(self, mel_frames: int) -> int:
        if mel_frames <= 0:
            return 0
        stride = max(1, self.conv_stride)
        return max(1, (mel_frames + stride - 1) // stride)

    def validate(self) -> None:
        if min(
            self.hidden_size,
            self.intermediate_size,
            self.num_hidden_layers,
            self.num_attention_heads,
            self.num_mel_bins,
            self.text_hidden_size,
            self.max_source_positions,
            self.conv_stride,
        ) <= 0:
            raise MultimodalConfigError("audio tower dimensions must be positive")
        if self.hidden_size % self.num_attention_heads:
            raise MultimodalConfigError(
                "audio hidden_size must be divisible by num_attention_heads"
            )

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
        *,
        text_hidden_size: int,
        parent: Mapping[str, Any] = (),  # type: ignore[assignment]
    ) -> AudioTowerGeometry:
        parent_map = dict(parent) if isinstance(parent, Mapping) else {}
        hidden = int(raw.get("d_model") or raw.get("hidden_size") or 0)
        heads = int(
            raw.get("encoder_attention_heads")
            or raw.get("num_attention_heads")
            or 0
        )
        layers = int(
            raw.get("encoder_layers")
            or raw.get("num_hidden_layers")
            or 0
        )
        inter = int(
            raw.get("encoder_ffn_dim")
            or raw.get("intermediate_size")
            or (hidden * 4 if hidden else 0)
        )
        mels = int(raw.get("num_mel_bins") or raw.get("feature_size") or 80)
        max_pos = int(
            raw.get("max_source_positions")
            or raw.get("max_position_embeddings")
            or 1500
        )
        stride = int(raw.get("conv_stride") or 2)
        sr = int(raw.get("sampling_rate") or 16_000)
        n_fft = int(raw.get("n_fft") or 400)
        hop = int(raw.get("hop_length") or 160)
        eps = float(raw.get("layer_norm_eps") or 1e-5)
        act = str(
            raw.get("activation_function")
            or raw.get("hidden_act")
            or "gelu"
        ).lower()
        proj_type = str(
            parent_map.get("audio_projector_type")
            or raw.get("projector_type")
            or "mlp_gelu"
        ).lower()
        if proj_type not in {"linear", "mlp_gelu", "mlp_silu"}:
            proj_type = "mlp_gelu"
        proj_hidden = int(
            raw.get("projector_hidden_size") or text_hidden_size
        )
        geom = cls(
            hidden_size=hidden,
            intermediate_size=inter,
            num_hidden_layers=layers,
            num_attention_heads=heads,
            num_mel_bins=mels,
            text_hidden_size=text_hidden_size,
            max_source_positions=max_pos,
            conv_stride=stride,
            sampling_rate=sr,
            n_fft=n_fft,
            hop_length=hop,
            layer_norm_eps=eps,
            hidden_act=act,
            projector_type=proj_type,
            projector_hidden_size=proj_hidden,
        )
        geom.validate()
        return geom


@dataclass(frozen=True, slots=True)
class MultimodalGeometry:
    """Combined Day-0 multimodal (Vision + Audio + Omni) geometry contract."""

    vision: VisionTowerGeometry | None = None
    audio: AudioTowerGeometry | None = None
    image_token_id: int | None = None
    video_token_id: int | None = None
    audio_token_id: int | None = None
    uses_mrope: bool = False

    @property
    def has_vision(self) -> bool:
        return self.vision is not None

    @property
    def has_audio(self) -> bool:
        return self.audio is not None

    @property
    def is_multimodal(self) -> bool:
        return self.vision is not None or self.audio is not None

    @classmethod
    def from_checkpoint(
        cls,
        model_path: str | Path,
        *,
        text_hidden_size: int | None = None,
    ) -> MultimodalGeometry | None:
        """Detect vision/audio tower geometry from ``config.json`` + safetensors headers."""

        root = Path(model_path)
        cfg_path = root / "config.json" if root.is_dir() else root
        if not cfg_path.is_file():
            return None
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(raw, dict):
            return None

        container = _unwrap_multimodal_container(raw)
        text_cfg = unwrap_text_config(container)
        if text_hidden_size is None:
            text_hidden_size = int(text_cfg.get("hidden_size") or 0)
        if text_hidden_size <= 0:
            return None

        vision_raw = container.get("vision_config")
        audio_raw = container.get("audio_config")
        if not isinstance(vision_raw, dict) and not isinstance(audio_raw, dict):
            return None

        shapes = read_safetensors_shapes(root if root.is_dir() else root.parent)

        vision: VisionTowerGeometry | None = None
        if isinstance(vision_raw, dict) and (
            vision_raw.get("hidden_size") or vision_raw.get("embed_dim")
        ):
            vision = VisionTowerGeometry.from_dict(
                vision_raw, text_hidden_size=text_hidden_size, parent=container
            )
            if shapes:
                vision = _refine_vision_with_headers(vision, shapes)

        audio: AudioTowerGeometry | None = None
        if isinstance(audio_raw, dict) and (
            audio_raw.get("d_model") or audio_raw.get("hidden_size")
        ):
            audio = AudioTowerGeometry.from_dict(
                audio_raw, text_hidden_size=text_hidden_size, parent=container
            )
            if shapes:
                audio = _refine_audio_with_headers(audio, shapes)

        if vision is None and audio is None:
            return None

        def _opt_int(*keys: str) -> int | None:
            for src in (container, raw):
                for k in keys:
                    val = src.get(k)
                    if isinstance(val, int) and val >= 0:
                        return val
            return None

        rope_params = text_cfg.get("rope_parameters") or text_cfg.get("rope_scaling") or {}
        uses_mrope = bool(
            isinstance(rope_params, Mapping) and rope_params.get("mrope_section")
        )

        return cls(
            vision=vision,
            audio=audio,
            image_token_id=_opt_int("image_token_id", "image_token_index"),
            video_token_id=_opt_int("video_token_id", "video_token_index"),
            audio_token_id=_opt_int("audio_token_id", "audio_token_index"),
            uses_mrope=uses_mrope,
        )


def _unwrap_multimodal_container(
    raw: Mapping[str, Any], *, _depth: int = 0
) -> Mapping[str, Any]:
    """Recursively unwrap wrapper configs (e.g. ``backbone_config``) holding vision/audio configs."""

    if (
        isinstance(raw.get("vision_config"), Mapping)
        or isinstance(raw.get("audio_config"), Mapping)
        or _depth >= 6
    ):
        return raw
    for key in ("backbone_config", "backbone", "thinker_config", "model_config"):
        sub = raw.get(key)
        if isinstance(sub, Mapping):
            found = _unwrap_multimodal_container(sub, _depth=_depth + 1)
            if isinstance(found.get("vision_config"), Mapping) or isinstance(
                found.get("audio_config"), Mapping
            ):
                return found
    return raw


def _detect_prefix(
    shapes: Mapping[str, tuple[int, ...]],
    candidates: tuple[str, ...],
    default: str,
    *,
    anchor_tokens: tuple[str, ...] = (),
) -> str:
    for prefix in candidates:
        if any(k.startswith(prefix) for k in shapes):
            return prefix
    if anchor_tokens:
        matches: list[str] = []
        for tok in anchor_tokens:
            for key in shapes:
                if key.startswith(tok):
                    matches.append(tok)
                    break
                dot_tok = f".{tok}"
                idx = key.find(dot_tok)
                if idx != -1:
                    matches.append(key[: idx + len(dot_tok)])
                    break
            if matches:
                break
        if matches:
            matches.sort(key=lambda p: (len(p), p))
            return matches[0]
    return default


def _refine_vision_with_headers(
    vision: VisionTowerGeometry,
    shapes: Mapping[str, tuple[int, ...]],
) -> VisionTowerGeometry:
    vp = _detect_prefix(
        shapes,
        _VISION_PREFIX_CANDIDATES,
        vision.vision_prefix,
        anchor_tokens=(
            "vision_tower.vision_model.",
            "vision_tower.",
            "vision_model.",
            "visual.",
            "vision_encoder.",
        ),
    )
    pp = _detect_prefix(
        shapes,
        _VISION_PROJ_CANDIDATES,
        vision.projector_prefix,
        anchor_tokens=(
            "visual.merger.",
            "multi_modal_projector.",
            "mm_projector.",
            "vision_projector.",
            "embed_vision.",
        ),
    )

    has_cls = vision.has_class_token or any(
        f"{vp}{k}" in shapes
        for k in ("embeddings.class_embedding", "class_embedding", "cls_token")
    )
    has_post_ln = any(
        k in shapes
        for k in (
            f"{vp}post_layernorm.weight",
            f"{vp}post_ln.weight",
            f"{vp}ln_post.weight",
            f"{vp}layernorm.weight",
            f"{pp}norm.weight",
        )
    )
    mlp_gated = vision.mlp_gated or any(
        k.startswith(vp) and (".mlp.gate_proj.weight" in k or ".mlp.gate_up_proj.weight" in k)
        for k in shapes
    )
    # Refine 5D Conv3d / 4D Conv2d patch_embed and pos_embed geometry from headers.
    temporal_patch = vision.temporal_patch_size
    num_channels = vision.num_channels
    patch_size = vision.patch_size
    image_size = vision.image_size
    for pk in (
        f"{vp}patch_embed.proj.weight",
        f"{vp}embeddings.patch_embedding.weight",
        f"{vp}patch_embedding.weight",
    ):
        if pk in shapes:
            pshape = shapes[pk]
            if len(pshape) == 5:
                # Conv3d [D, C, T_p, P, P]
                num_channels = int(pshape[1])
                temporal_patch = int(pshape[2])
                patch_size = int(pshape[3])
            elif len(pshape) == 4:
                # Conv2d [D, C, P, P]
                num_channels = int(pshape[1])
                patch_size = int(pshape[2])
            break
    for pos_k in (
        f"{vp}pos_embed.weight",
        f"{vp}embeddings.position_embedding.weight",
        f"{vp}position_embedding.weight",
        f"{vp}pos_embed",
    ):
        if pos_k in shapes and len(shapes[pos_k]) == 2:
            n_pos = int(shapes[pos_k][0]) - (1 if has_cls else 0)
            g_pos = int(round(math.sqrt(n_pos))) if n_pos > 0 else 0
            if (
                g_pos > 0
                and g_pos * g_pos == n_pos
                and (g_pos % max(1, vision.spatial_merge_size) == 0)
            ):
                image_size = g_pos * patch_size
            break

    # Detect linear vs 2-layer MLP projector from projector keys.
    proj_type = vision.projector_type
    proj_hidden = vision.projector_hidden_size
    if f"{pp}linear_1.weight" in shapes and f"{pp}linear_2.weight" in shapes:
        proj_hidden = int(shapes[f"{pp}linear_1.weight"][0])
        if proj_type == "linear":
            proj_type = "mlp_gelu"
    elif f"{pp}linear_fc1.weight" in shapes and f"{pp}linear_fc2.weight" in shapes:
        proj_hidden = int(shapes[f"{pp}linear_fc1.weight"][0])
        if proj_type == "linear":
            proj_type = "mlp_gelu"
    elif f"{pp}0.weight" in shapes and f"{pp}2.weight" in shapes:
        proj_hidden = int(shapes[f"{pp}0.weight"][0])
        if proj_type == "linear":
            proj_type = "mlp_gelu"
    elif f"{pp}mlp.0.weight" in shapes and f"{pp}mlp.2.weight" in shapes:
        proj_hidden = int(shapes[f"{pp}mlp.0.weight"][0])
        if proj_type == "linear":
            proj_type = "mlp_gelu"
    elif f"{pp}linear.weight" in shapes or f"{pp}weight" in shapes:
        proj_type = "linear"
        proj_hidden = vision.text_hidden_size

    return replace(
        vision,
        num_channels=num_channels,
        temporal_patch_size=temporal_patch,
        patch_size=patch_size,
        image_size=image_size,
        vision_prefix=vp,
        projector_prefix=pp,
        has_class_token=has_cls,
        has_post_layernorm=has_post_ln,
        mlp_gated=mlp_gated,
        projector_type=proj_type,
        projector_hidden_size=proj_hidden,
    )


def _refine_audio_with_headers(
    audio: AudioTowerGeometry,
    shapes: Mapping[str, tuple[int, ...]],
) -> AudioTowerGeometry:
    ap = _detect_prefix(
        shapes,
        _AUDIO_PREFIX_CANDIDATES,
        audio.audio_prefix,
        anchor_tokens=(
            "audio_tower.",
            "audio_encoder.",
            "audio_model.",
        ),
    )
    pp = _detect_prefix(
        shapes,
        _AUDIO_PROJ_CANDIDATES,
        audio.projector_prefix,
        anchor_tokens=(
            "multi_modal_audio_projector.",
            "audio_projector.",
            "embed_audio.",
        ),
    )

    proj_type = audio.projector_type
    proj_hidden = audio.projector_hidden_size
    if f"{pp}linear_1.weight" in shapes and f"{pp}linear_2.weight" in shapes:
        proj_hidden = int(shapes[f"{pp}linear_1.weight"][0])
        if proj_type == "linear":
            proj_type = "mlp_gelu"
    elif f"{pp}0.weight" in shapes and f"{pp}2.weight" in shapes:
        proj_hidden = int(shapes[f"{pp}0.weight"][0])
        if proj_type == "linear":
            proj_type = "mlp_gelu"
    elif f"{pp}linear.weight" in shapes or f"{pp}weight" in shapes:
        proj_type = "linear"
        proj_hidden = audio.text_hidden_size

    return replace(
        audio,
        audio_prefix=ap,
        projector_prefix=pp,
        projector_type=proj_type,
        projector_hidden_size=proj_hidden,
    )


__all__ = [
    "AudioTowerGeometry",
    "MultimodalConfigError",
    "MultimodalGeometry",
    "VisionTowerGeometry",
]
