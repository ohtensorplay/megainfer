from __future__ import annotations

import importlib

from megainfer.models.gemma4.config import (
    Gemma4AssistantConfig,
    Gemma4Config,
    Gemma4ConfigError,
    Gemma4TextConfig,
    Gemma4VisionConfig,
)

_LAZY_EXPORTS = {
    "Gemma4ForCausalLM": ".model",
    "Gemma4MultiTokenPredictor": ".mtp",
    "load_gemma4_mtp_weights": ".mtp",
}


def __getattr__(name: str):
    module = _LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(module, __name__), name)


__all__ = [
    "Gemma4AssistantConfig",
    "Gemma4Config",
    "Gemma4ConfigError",
    "Gemma4ForCausalLM",
    "Gemma4MultiTokenPredictor",
    "Gemma4TextConfig",
    "Gemma4VisionConfig",
    "load_gemma4_mtp_weights",
]
