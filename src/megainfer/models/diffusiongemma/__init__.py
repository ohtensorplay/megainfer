"""Native DiffusionGemma (block diffusion) support."""

from __future__ import annotations

import importlib

from megainfer.models.diffusiongemma.config import (
    DiffusionGemmaConfig,
    DiffusionQuantSpec,
)

_LAZY_EXPORTS = {
    "DiffusionGemmaError": ".model",
    "DiffusionGemmaForBlockDiffusion": ".model",
    "DiffusionGemmaGenerator": ".generate",
    "DiffusionGenerationResult": ".generate",
    "DiffusionKVCache": ".model",
    "DiffusionSamplingConfig": ".sampler",
}


def __getattr__(name: str):
    module = _LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(module, __name__), name)


__all__ = [
    "DiffusionGemmaConfig",
    "DiffusionGemmaError",
    "DiffusionGemmaForBlockDiffusion",
    "DiffusionGemmaGenerator",
    "DiffusionGenerationResult",
    "DiffusionKVCache",
    "DiffusionQuantSpec",
    "DiffusionSamplingConfig",
]
