"""First-party model implementations (loaded lazily on first attribute access)."""

from __future__ import annotations

import importlib

_LAZY_EXPORTS: dict[str, str] = {
    "DiffusionGemmaConfig": ".diffusiongemma",
    "DiffusionGemmaForBlockDiffusion": ".diffusiongemma",
    "DiffusionGemmaGenerator": ".diffusiongemma",
    "DiffusionSamplingConfig": ".diffusiongemma",
    "Gemma4Config": ".gemma4",
    "Gemma4ForCausalLM": ".gemma4",
    "GenericCausalLM": ".generic_causal_lm",
    "GenericCausalLMConfig": ".generic_causal_lm",
    "Inkling2Config": ".inkling2",
    "Inkling2ForCausalLM": ".inkling2",
    "NanbeigeConfig": ".nanbeige",
    "NanbeigeForCausalLM": ".nanbeige",
    "NativeModelError": ".registry",
    "OXRConfig": ".oxr",
    "OXRForConditionalGeneration": ".oxr",
    "OXRImageProcessor": ".oxr",
    "Qwen25OmniConfig": ".qwen2_5_omni",
    "Qwen25OmniThinker": ".qwen2_5_omni",
    "Qwen3Config": ".qwen3",
    "Qwen3ForCausalLM": ".qwen3",
    "Qwen35Config": ".qwen3_5",
    "Qwen35ForConditionalGeneration": ".qwen3_5",
    "Qwen3VLConfig": ".qwen3_vl",
    "Qwen3VLForConditionalGeneration": ".qwen3_vl",
    "load_native_model": ".registry",
}


def __getattr__(name: str):
    module = _LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(module, __name__), name)


def __dir__() -> list[str]:
    return sorted(__all__)


__all__ = sorted(_LAZY_EXPORTS)
