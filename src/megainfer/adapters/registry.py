from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from megainfer.adapters.diffusiongemma import (
    diffusion_gemma_model_spec_from_config,
    load_diffusion_gemma_model_spec,
)
from megainfer.adapters.gemma4 import gemma4_model_spec_from_config
from megainfer.adapters.generic_causal_lm import (
    infer_model_type,
    load_generic_causal_lm_spec,
)
from megainfer.adapters.inkling2 import load_inkling2_model_spec
from megainfer.adapters.lfm3 import load_lfm3_model_spec
from megainfer.adapters.nanbeige import load_nanbeige_model_spec
from megainfer.adapters.oxr import oxr_model_spec_from_config
from megainfer.adapters.qwen2_5_omni import (
    qwen2_5_omni_model_spec_from_config,
)
from megainfer.adapters.qwen3 import qwen3_model_spec_from_config
from megainfer.adapters.qwen3_5 import qwen3_5_model_spec_from_config
from megainfer.adapters.qwen3_vl import qwen3_vl_model_spec_from_config
from megainfer.contracts.families import GENERIC_ADAPTER_MODEL_TYPES
from megainfer.contracts.model import ModelContractError, ModelSpec
from megainfer.manifest.compiler import try_compile_day0_manifest
from megainfer.manifest.schema import ManifestError, has_manifest
from megainfer.manifest.verify import manifest_to_model_spec, verify_manifest_package


def load_model_spec(model_path: str | Path) -> ModelSpec:
    path = Path(model_path)
    if has_manifest(path):
        try:
            manifest, _ = verify_manifest_package(path, check_weights=False)
        except ManifestError as exc:
            raise ModelContractError(str(exc)) from exc
        return manifest_to_model_spec(manifest)
    config_path = path / "config.json" if path.is_dir() else path
    try:
        payload: Any = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ModelContractError(f"missing model config: {config_path}") from exc
    except json.JSONDecodeError as exc:
        raise ModelContractError(f"invalid JSON model config: {config_path}") from exc
    if not isinstance(payload, dict):
        raise ModelContractError("model config must be a JSON object")
    model_type = infer_model_type(payload)
    if model_type == "diffusion_gemma":
        return diffusion_gemma_model_spec_from_config(payload)
    if model_type in {
        "gemma4",
        "gemma4_unified",
        "gemma4_text",
        "gemma4_unified_text",
    }:
        return gemma4_model_spec_from_config(payload)
    if model_type in {"qwen3", "qwen3_moe"}:
        return qwen3_model_spec_from_config(payload)
    if model_type in {"qwen3_5", "qwen3_5_moe"}:
        return qwen3_5_model_spec_from_config(payload)
    if model_type in {"qwen3_vl", "qwen3_vl_moe"}:
        return qwen3_vl_model_spec_from_config(payload)
    if model_type == "oxr":
        return oxr_model_spec_from_config(payload)
    if model_type == "qwen2_5_omni":
        return qwen2_5_omni_model_spec_from_config(payload)
    if model_type in GENERIC_ADAPTER_MODEL_TYPES:
        return load_generic_causal_lm_spec(path)
    if model_type == "lfm3":
        return load_lfm3_model_spec(path)
    if model_type == "nanbeige":
        return load_nanbeige_model_spec(path)
    if model_type in {"inkling2_loop", "inkling2"}:
        # Re-load from the directory so checkpoint precision metadata (NVFP4/MXFP8
        # tensor counts from hf_quant_config.json) is folded into the digest.
        return load_inkling2_model_spec(path)
    day0 = try_compile_day0_manifest(path)
    if day0 is not None:
        return manifest_to_model_spec(day0)
    raise ModelContractError(f"unsupported model_type={model_type!r}")
