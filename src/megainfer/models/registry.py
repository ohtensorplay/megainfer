from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import tensorplay

from megainfer.contracts.families import (
    GENERIC_ADAPTER_MODEL_TYPES,
    GENERIC_TP_DENSE_MODEL_TYPES,
    infer_generic_model_type,
)
from megainfer.kernels.bindings import KernelBindings
from megainfer.kernels.ops import KernelPolicy
from megainfer.loading import WeightLoadReport
from megainfer.manifest.compiler import try_compile_day0_manifest
from megainfer.manifest.schema import ManifestError, has_manifest
from megainfer.models.diffusiongemma import DiffusionGemmaForBlockDiffusion
from megainfer.models.gemma4 import Gemma4ForCausalLM
from megainfer.models.generic_causal_lm import GenericCausalLM
from megainfer.models.inkling2 import Inkling2ForCausalLM
from megainfer.models.lfm3 import Lfm3ForCausalLM
from megainfer.models.nanbeige import NanbeigeForCausalLM
from megainfer.models.oxr import OXRForConditionalGeneration
from megainfer.models.qwen2_5_omni import Qwen25OmniThinker
from megainfer.models.qwen3 import Qwen3ForCausalLM
from megainfer.models.qwen3_5 import Qwen35ForConditionalGeneration
from megainfer.models.qwen3_vl import Qwen3VLForConditionalGeneration


class NativeModelError(ValueError):
    """Raised when no sealed first-party implementation owns a checkpoint."""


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
    prefer_manifest: bool = True,
) -> tuple[tensorplay.nn.Module, WeightLoadReport]:
    path = Path(model_path)
    if has_manifest(path):
        from megainfer.manifest.runtime import ManifestModel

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
            )
        except ManifestError as exc:
            raise NativeModelError(str(exc)) from exc
    config_path = path / "config.json" if path.is_dir() else path
    try:
        payload: Any = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise NativeModelError(
            f"cannot load native model config from {config_path}"
        ) from exc
    if not isinstance(payload, dict):
        raise NativeModelError("native model config must be an object")
    model_type = infer_generic_model_type(payload)
    if model_type == "diffusion_gemma":
        raise NativeModelError(
            "diffusion_gemma is a block-diffusion model; load it with "
            "load_diffusion_model() and drive it with DiffusionGemmaGenerator "
            "instead of the autoregressive engine"
        )

    # Specialized first-party families with bespoke multimodal/loop/quant runtimes
    _specialized_models = {
        "gemma4",
        "gemma4_unified",
        "gemma4_text",
        "gemma4_unified_text",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen3_vl",
        "qwen3_vl_moe",
        "qwen2_5_omni",
        "oxr",
        "lfm3",
        "nanbeige",
        "inkling2",
        "inkling2_loop",
    }

    # Next-gen Manifest-First path: compile standard & Day-0 checkpoints directly
    # into the declarative ManifestModel (supports TP>1, MTP, EAGLE-2/3, Multimodal).
    if prefer_manifest and model_type not in _specialized_models:
        dtype_name = str(dtype).split(".")[-1]
        day0 = try_compile_day0_manifest(path, dtype=dtype_name)
        if day0 is not None:
            from megainfer.manifest.runtime import ManifestModel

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
                    _already_verified=True,
                )
            except ManifestError as exc:
                raise NativeModelError(str(exc)) from exc

    _native_mtp_models = {
        "qwen3_5",
        "inkling2",
        "inkling2_loop",
        "gemma4",
        "gemma4_unified",
        "gemma4_text",
        "gemma4_unified_text",
    }
    if enable_mtp and model_type not in _native_mtp_models:
        dtype_name = str(dtype).split(".")[-1]
        day0 = try_compile_day0_manifest(path, dtype=dtype_name)
        if day0 is not None:
            from megainfer.manifest.runtime import ManifestModel

            try:
                return ManifestModel.from_manifest(
                    day0,
                    path,
                    device=device,
                    dtype=dtype,
                    kernel_policy=kernel_policy,
                    kernel_bindings=kernel_bindings,
                    enable_mtp=True,
                    mtp_model_path=mtp_model_path,
                    tp_size=tp_size,
                    tp_rank=tp_rank,
                    collective=collective,
                    _already_verified=True,
                )
            except ManifestError as exc:
                raise NativeModelError(str(exc)) from exc
        raise NativeModelError(
            "native MTP is not available for model_type=" + repr(model_type)
        )
    if tp_size > 1 and model_type not in GENERIC_TP_DENSE_MODEL_TYPES and model_type not in {
        "gemma4",
        "gemma4_unified",
        "gemma4_text",
        "gemma4_unified_text",
        "qwen3_5",
    }:
        raise NativeModelError(
            f"TP>1 is not implemented for model_type={model_type!r}; "
            "use a Manifest-compiled model, generic dense causal LM, or dense Qwen3.5"
        )
    if model_type in {
        "gemma4",
        "gemma4_unified",
        "gemma4_text",
        "gemma4_unified_text",
    }:
        if tp_size > 1:
            raise NativeModelError("TP>1 is not implemented for Gemma-4")
        return Gemma4ForCausalLM.from_pretrained(
            model_path,
            device=device,
            dtype=dtype,
            kernel_policy=kernel_policy,
            kernel_bindings=kernel_bindings,
            enable_mtp=enable_mtp,
            mtp_model_path=mtp_model_path,
        )
    if model_type in {"qwen3", "qwen3_moe"}:
        return Qwen3ForCausalLM.from_pretrained(
            model_path,
            device=device,
            dtype=dtype,
            kernel_policy=kernel_policy,
            kernel_bindings=kernel_bindings,
        )
    if model_type in {"qwen3_vl", "qwen3_vl_moe"}:
        return Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            device=device,
            dtype=dtype,
            kernel_policy=kernel_policy,
            kernel_bindings=kernel_bindings,
        )
    if model_type in {"qwen3_5", "qwen3_5_moe"}:
        return Qwen35ForConditionalGeneration.from_pretrained(
            model_path,
            device=device,
            dtype=dtype,
            kernel_policy=kernel_policy,
            kernel_bindings=kernel_bindings,
            enable_mtp=enable_mtp,
            tp_size=tp_size,
            tp_rank=tp_rank,
            collective=collective,
        )
    if model_type == "oxr":
        return OXRForConditionalGeneration.from_pretrained(
            model_path,
            device=device,
            dtype=dtype,
            kernel_policy=kernel_policy,
            kernel_bindings=kernel_bindings,
        )
    if model_type in GENERIC_ADAPTER_MODEL_TYPES:
        return GenericCausalLM.from_pretrained(
            model_path,
            device=device,
            dtype=dtype,
            kernel_policy=kernel_policy,
            kernel_bindings=kernel_bindings,
            tp_size=tp_size,
            tp_rank=tp_rank,
            collective=collective,
        )
    if model_type == "qwen2_5_omni":
        return Qwen25OmniThinker.from_pretrained(
            model_path,
            device=device,
            dtype=dtype,
            kernel_policy=kernel_policy,
            kernel_bindings=kernel_bindings,
        )
    if model_type == "lfm3":
        return Lfm3ForCausalLM.from_pretrained(
            model_path,
            device=device,
            dtype=dtype,
            kernel_policy=kernel_policy,
            kernel_bindings=kernel_bindings,
        )
    if model_type == "nanbeige":
        return NanbeigeForCausalLM.from_pretrained(
            model_path,
            device=device,
            dtype=dtype,
            kernel_policy=kernel_policy,
            kernel_bindings=kernel_bindings,
        )
    if model_type in {"inkling2", "inkling2_loop"}:
        return Inkling2ForCausalLM.from_pretrained(
            model_path,
            device=device,
            dtype=dtype,
            kernel_policy=kernel_policy,
            kernel_bindings=kernel_bindings,
            enable_mtp=enable_mtp,
        )
    dtype_name = str(dtype).split(".")[-1]
    day0 = try_compile_day0_manifest(path, dtype=dtype_name)
    if day0 is not None:
        from megainfer.manifest.runtime import ManifestModel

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
                _already_verified=True,
            )
        except ManifestError as exc:
            raise NativeModelError(str(exc)) from exc
    raise NativeModelError(f"unsupported native model_type={model_type!r}")


def load_diffusion_model(
    model_path: str | Path,
    *,
    device: tensorplay.device | str,
    dtype: tensorplay.dtype,
    kernel_policy: KernelPolicy,
    kernel_bindings: KernelBindings | None = None,
) -> DiffusionGemmaForBlockDiffusion:
    """Load a DiffusionGemma checkpoint for block-diffusion generation.

    DiffusionGemma has no autoregressive ``forward``; it is driven by
    :class:`~megainfer.models.diffusiongemma.DiffusionGemmaGenerator`, so it is
    deliberately not routed through :func:`load_native_model`.
    """

    model, _ = DiffusionGemmaForBlockDiffusion.from_pretrained(
        model_path,
        device=device,
        dtype=dtype,
        kernel_policy=kernel_policy,
        kernel_bindings=kernel_bindings,
    )
    return model


__all__ = ["NativeModelError", "load_diffusion_model", "load_native_model"]
