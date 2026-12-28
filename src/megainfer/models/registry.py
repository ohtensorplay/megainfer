# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Pure next-generation model loader: every causal/MoE/hybrid/multimodal LM runs on ManifestModel."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import tensorplay

from megainfer.kernels.bindings import KernelBindings
from megainfer.kernels.ops import KernelPolicy
from megainfer.loading import WeightLoadReport
from megainfer.manifest.compiler import try_compile_day0_manifest
from megainfer.manifest.schema import ManifestError, has_manifest


class NativeModelError(ValueError):
    """Raised when a checkpoint cannot be loaded by the declarative Manifest runtime."""


def load_native_model(
    model_path: str | Path,
    *,
    device: tensorplay.device | str,
    dtype: tensorplay.dtype,
    kernel_policy: KernelPolicy,
    kernel_bindings: KernelBindings,
    enable_mtp: bool = False,
    mtp_model_path: str | Path | None = None,
    tp_size: int = 1,
    tp_rank: int = 0,
    collective: Any = None,
    language_model_only: bool = False,
    weight_quant: str = "none",
    weight_quant_group_size: int = 128,
    weight_quant_lm_head: bool = False,
) -> tuple[tensorplay.nn.Module, WeightLoadReport]:
    """Load any verified ``manifest.json`` package or standard HF checkpoint via ``ManifestModel``."""

    from megainfer.manifest.runtime import ManifestModel

    path = Path(model_path)
    if has_manifest(path):
        try:
            return ManifestModel.from_pretrained(
                path,
                device=device,
                dtype=dtype,
                kernel_policy=kernel_policy,
                kernel_bindings=kernel_bindings,
                enable_mtp=enable_mtp,
                mtp_model_path=mtp_model_path,
                tp_size=tp_size,
                tp_rank=tp_rank,
                collective=collective,
                load_multimodal=not language_model_only,
                weight_quant=weight_quant,
                weight_quant_group_size=weight_quant_group_size,
                weight_quant_lm_head=weight_quant_lm_head,
            )
        except ManifestError as exc:
            raise NativeModelError(str(exc)) from exc

    dtype_name = str(dtype).split(".")[-1]
    day0 = try_compile_day0_manifest(path, dtype=dtype_name)
    if day0 is not None:
        try:
            return ManifestModel.from_manifest(
                day0,
                path,
                device=device,
                dtype=dtype,
                kernel_policy=kernel_policy,
                kernel_bindings=kernel_bindings,
                enable_mtp=enable_mtp,
                mtp_model_path=mtp_model_path,
                tp_size=tp_size,
                tp_rank=tp_rank,
                collective=collective,
                load_multimodal=not language_model_only,
                weight_quant=weight_quant,
                weight_quant_group_size=weight_quant_group_size,
                weight_quant_lm_head=weight_quant_lm_head,
                _already_verified=True,
            )
        except ManifestError as exc:
            raise NativeModelError(str(exc)) from exc

    raise NativeModelError(
        f"checkpoint at {path} has neither manifest.json nor a Day-0 compilable HuggingFace layout"
    )


__all__ = ["NativeModelError", "load_native_model"]
