# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Pure next-generation model loading entrypoints (declarative ManifestModel only)."""

from __future__ import annotations

import importlib

_LAZY_EXPORTS: dict[str, str] = {
    "NativeModelError": ".registry",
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
