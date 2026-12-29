# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Optional domain inference and edge export recipes for MegaInfer.

Strictly isolated from core ``megainfer`` (``TokenRuntime``): core serving code
never imports ``megainfer_recipes``.
"""

from __future__ import annotations

__all__ = [
    "cua",
    "diffusion",
    "embodied",
    "physics",
]
