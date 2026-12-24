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


def resolve_model_traits(
    model_type: str,
    *,
    model_spec: Any = None,
) -> ModelRuntimeTraits:
    """Derive runtime traits from ``model_spec`` topology (zero family hardcoding).

    When ``model_spec`` is provided, ``speculative_graph_kind`` and
    ``supports_text_lora`` are derived directly from the declared layer graph
    (hybrid GDN vs non-hybrid full attention, dense vs MoE). Falls back to
    safe defaults when called with ``model_type`` alone.
    """

    is_omni_thinker = model_type == "qwen2_5_omni"
    if model_spec is not None and getattr(model_spec, "layers", None):
        from megainfer.contracts.model import AttentionKind, FeedForwardKind

        layers = model_spec.layers
        has_gdn = any(
            getattr(layer, "attention", None) is AttentionKind.GATED_DELTA_NET
            for layer in layers
        )
        has_moe = any(
            getattr(layer, "feed_forward", None) is FeedForwardKind.MOE
            for layer in layers
        )
        return ModelRuntimeTraits(
            weight_include_prefixes=_OMNI_PREFIXES if is_omni_thinker else (),
            supports_omni_audio_output=is_omni_thinker,
            speculative_graph_kind="hybrid" if has_gdn else "non_hybrid",
            supports_text_lora=(
                (not has_moe and not has_gdn)
                or model_type in GENERIC_LORA_MODEL_TYPES
            ),
        )

    if is_omni_thinker:
        return ModelRuntimeTraits(
            weight_include_prefixes=_OMNI_PREFIXES,
            supports_omni_audio_output=True,
        )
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
