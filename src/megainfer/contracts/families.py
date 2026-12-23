"""Single source of truth for GenericCausalLM model family declarations.

Adding a new dense or MoE Llama-compatible HuggingFace ``model_type`` should
touch this registry rather than duplicating white-lists across adapters,
configs, model dispatch, and LoRA contracts.  Nothing here imports TensorPlay
so contract, planning, and CLI inspection paths stay GPU-free.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True, slots=True)
class GenericFamilySpec:
    """Declarative facts for one checkpoint ``model_type`` on the generic path."""

    model_type: str
    architecture: str
    is_moe: bool = False
    qkv_bias: bool = False
    default_rope_theta: float = 10_000.0
    force_tie_word_embeddings: bool = False
    supports_tp: bool = True
    supports_lora: bool = True
    uses_generic_adapter: bool = True


GENERIC_FAMILIES: dict[str, GenericFamilySpec] = {
    spec.model_type: spec
    for spec in (
        GenericFamilySpec("llama", "LlamaForCausalLM"),
        GenericFamilySpec("mistral", "MistralForCausalLM"),
        GenericFamilySpec("qwen2", "Qwen2ForCausalLM", qkv_bias=True),
        GenericFamilySpec(
            "qwen2_moe",
            "Qwen2MoeForCausalLM",
            is_moe=True,
            qkv_bias=True,
            supports_tp=False,
            supports_lora=False,
        ),
        GenericFamilySpec(
            "mixtral",
            "MixtralForCausalLM",
            is_moe=True,
            supports_tp=False,
            supports_lora=False,
        ),
        GenericFamilySpec("yi", "YiForCausalLM"),
        GenericFamilySpec("olmo2", "OLMo2ForCausalLM"),
        GenericFamilySpec("deepseek", "DeepSeekForCausalLM"),
        GenericFamilySpec("phi3", "Phi3ForCausalLM"),
        GenericFamilySpec("internlm2", "InternLM2ForCausalLM"),
        GenericFamilySpec("internlm3", "InternLM3ForCausalLM"),
        GenericFamilySpec(
            "seed_oss",
            "SeedOssForCausalLM",
            qkv_bias=True,
            default_rope_theta=1_000_000.0,
        ),
        GenericFamilySpec("granite", "GraniteForCausalLM"),
        GenericFamilySpec("ernie4_5", "Ernie4_5ForCausalLM"),
        GenericFamilySpec(
            "minicpm",
            "MiniCPMForCausalLM",
            force_tie_word_embeddings=True,
        ),
        # Nanbeige4.2 shares GenericCausalLMConfig / weights and TP dense
        # geometry, while its looped execution schedule is owned by
        # adapters/nanbeige.py and models/nanbeige.
        GenericFamilySpec(
            "nanbeige",
            "LlamaForCausalLM",
            supports_tp=True,
            supports_lora=False,
            uses_generic_adapter=False,
        ),
    )
}

# Architecture name -> model_type fallback for checkpoints whose config.json
# omits ``model_type`` (e.g., MiniCPM4).
ARCHITECTURE_TO_MODEL_TYPE: dict[str, str] = {
    "MiniCPMForCausalLM": "minicpm",
}

GENERIC_ADAPTER_MODEL_TYPES: frozenset[str] = frozenset(
    spec.model_type
    for spec in GENERIC_FAMILIES.values()
    if spec.uses_generic_adapter
)
GENERIC_CONFIG_MODEL_TYPES: frozenset[str] = frozenset(GENERIC_FAMILIES)
GENERIC_MOE_MODEL_TYPES: frozenset[str] = frozenset(
    spec.model_type for spec in GENERIC_FAMILIES.values() if spec.is_moe
)
GENERIC_QKV_BIAS_MODEL_TYPES: frozenset[str] = frozenset(
    spec.model_type for spec in GENERIC_FAMILIES.values() if spec.qkv_bias
)
GENERIC_TP_DENSE_MODEL_TYPES: frozenset[str] = frozenset(
    spec.model_type for spec in GENERIC_FAMILIES.values() if spec.supports_tp
)
GENERIC_LORA_SUPPORTED_MODEL_TYPES: frozenset[str] = frozenset(
    spec.model_type for spec in GENERIC_FAMILIES.values() if spec.supports_lora
)


def infer_generic_model_type(config: Mapping[str, Any]) -> str:
    """Resolve ``model_type`` from a HF config dict, with architecture fallback."""

    model_type = config.get("model_type")
    if isinstance(model_type, str) and model_type:
        return model_type
    architectures = config.get("architectures", ())
    if isinstance(architectures, (list, tuple)) and architectures:
        return ARCHITECTURE_TO_MODEL_TYPE.get(str(architectures[0]), "")
    return ""


def get_generic_family(model_type: str) -> GenericFamilySpec | None:
    """Return the declared family spec for ``model_type``, or ``None``."""

    return GENERIC_FAMILIES.get(model_type)


__all__ = [
    "ARCHITECTURE_TO_MODEL_TYPE",
    "GENERIC_ADAPTER_MODEL_TYPES",
    "GENERIC_CONFIG_MODEL_TYPES",
    "GENERIC_FAMILIES",
    "GENERIC_LORA_SUPPORTED_MODEL_TYPES",
    "GENERIC_MOE_MODEL_TYPES",
    "GENERIC_QKV_BIAS_MODEL_TYPES",
    "GENERIC_TP_DENSE_MODEL_TYPES",
    "GenericFamilySpec",
    "get_generic_family",
    "infer_generic_model_type",
]
