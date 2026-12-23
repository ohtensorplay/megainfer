"""Declarative runtime traits and media-processor binding for model families.

Centralizes model-family runtime capabilities so ``runtime/engine.py`` never
branches on hardcoded ``model_type`` strings.  All lookups happen once on the
cold startup path and are cached on ``Engine._traits``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from megainfer.contracts.lora import GENERIC_LORA_MODEL_TYPES


@dataclass(frozen=True, slots=True)
class ModelRuntimeTraits:
    """Cold-path runtime capability flags for one checkpoint family."""

    weight_include_prefixes: tuple[str, ...] = ()
    supports_omni_audio_output: bool = False
    mtp_feature_taps: int = 1
    eager_mtp_draft: bool = False
    uses_block_mtp_draft: bool = False
    speculative_conv_snapshot: bool = False
    # "", "non_hybrid", or "hybrid"
    speculative_graph_kind: str = ""
    supports_text_lora: bool = False


_OMNI_PREFIXES = (
    "thinker.model.",
    "thinker.lm_head.",
    "thinker.visual.",
    "thinker.audio_tower.",
)

_INKLING_TRAITS = ModelRuntimeTraits(
    mtp_feature_taps=4,
    eager_mtp_draft=True,
    uses_block_mtp_draft=True,
    speculative_conv_snapshot=True,
)

_TRAITS_BY_MODEL_TYPE: dict[str, ModelRuntimeTraits] = {
    "qwen2_5_omni": ModelRuntimeTraits(
        weight_include_prefixes=_OMNI_PREFIXES,
        supports_omni_audio_output=True,
    ),
    "inkling2": _INKLING_TRAITS,
    "inkling2_loop": _INKLING_TRAITS,
    "qwen3": ModelRuntimeTraits(speculative_graph_kind="non_hybrid"),
    "qwen3_moe": ModelRuntimeTraits(speculative_graph_kind="non_hybrid"),
    "qwen3_5": ModelRuntimeTraits(speculative_graph_kind="hybrid"),
    "qwen3_5_moe": ModelRuntimeTraits(speculative_graph_kind="hybrid"),
}


def resolve_model_traits(model_type: str) -> ModelRuntimeTraits:
    """Return runtime traits for ``model_type`` (safe default for manifests)."""

    explicit = _TRAITS_BY_MODEL_TYPE.get(model_type)
    if explicit is not None:
        return explicit
    if model_type in GENERIC_LORA_MODEL_TYPES:
        return ModelRuntimeTraits(supports_text_lora=True)
    return ModelRuntimeTraits()


def build_media_processors(
    model_type: str,
    model: Any,
) -> tuple[Any, Any, Any]:
    """Instantiate optional ``(image, video, audio)`` processors for ``model``."""

    image_processor: Any = None
    video_processor: Any = None
    audio_processor: Any = None

    if model_type in {"qwen3_5", "qwen3_5_moe", "qwen3_vl", "qwen3_vl_moe"}:
        from megainfer.models.qwen3_5 import (
            Qwen35ImageProcessor,
            Qwen35VideoProcessor,
        )

        vision_cfg = model.config.vision_config
        image_processor = Qwen35ImageProcessor(vision_cfg)
        video_processor = Qwen35VideoProcessor(vision_cfg)
    elif model_type == "oxr":
        from megainfer.models.oxr import OXRImageProcessor

        image_processor = OXRImageProcessor(model.config.vision_config)
    elif model_type == "qwen2_5_omni":
        from megainfer.models.qwen2_5_omni import (
            Qwen25OmniAudioProcessor,
            Qwen25OmniImageProcessor,
            Qwen25OmniVideoProcessor,
        )

        vision_cfg = model.config.vision_config
        image_processor = Qwen25OmniImageProcessor(vision_cfg)
        video_processor = Qwen25OmniVideoProcessor(vision_cfg)
        audio_processor = Qwen25OmniAudioProcessor(model.config.audio_config)
    elif model_type in {"gemma4", "gemma4_unified"}:
        if getattr(model, "vision_tower", None) is not None:
            from megainfer.models.gemma4.processors import Gemma4ImageProcessor

            image_processor = Gemma4ImageProcessor(model.config.vision_config)
        if getattr(model, "audio_tower", None) is not None:
            from megainfer.models.gemma4.processors import Gemma4AudioProcessor

            audio_processor = Gemma4AudioProcessor(model.config.audio_config)
    else:
        if getattr(model, "vision_tower", None) is not None:
            from megainfer.manifest.multimodal import (
                UniversalImageProcessor,
                UniversalVideoProcessor,
            )

            vision_cfg = model.config.vision_config
            image_processor = UniversalImageProcessor(vision_cfg)
            video_processor = UniversalVideoProcessor(vision_cfg)
        if getattr(model, "audio_tower", None) is not None:
            from megainfer.manifest.multimodal import UniversalAudioProcessor

            audio_processor = UniversalAudioProcessor(model.config.audio_config)

    return image_processor, video_processor, audio_processor


__all__ = [
    "ModelRuntimeTraits",
    "build_media_processors",
    "resolve_model_traits",
]
