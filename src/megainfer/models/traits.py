# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Declarative runtime traits and universal media-processor binding for model families.

Centralizes model-family runtime capabilities so ``runtime/engine.py`` never
branches on hardcoded ``model_type`` strings or legacy per-model modules.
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

_TRAITS_BY_MODEL_TYPE: dict[str, ModelRuntimeTraits] = {
    "qwen2_5_omni": ModelRuntimeTraits(
        weight_include_prefixes=_OMNI_PREFIXES,
        supports_omni_audio_output=True,
    ),
    "qwen3": ModelRuntimeTraits(speculative_graph_kind="non_hybrid", supports_text_lora=True),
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
    """Instantiate universal ``(image, video, audio)`` processors for ``model``."""

    del model_type
    image_processor: Any = None
    video_processor: Any = None
    audio_processor: Any = None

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
