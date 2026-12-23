# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Generic causal-LM config built on the shared ``CausalLMGeometry`` SSOT."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from megainfer.contracts.families import (
    GENERIC_CONFIG_MODEL_TYPES,
    GENERIC_FAMILIES,
    GENERIC_MOE_MODEL_TYPES,
    GENERIC_QKV_BIAS_MODEL_TYPES,
    infer_generic_model_type,
)
from megainfer.contracts.geometry import (
    CausalLMGeometry,
    GeometryError,
    parse_model_scales,
    parse_rope_facts,
    positive_int,
)


class GenericCausalLMConfigError(GeometryError):
    """Raised when a Llama-family checkpoint declares unsupported geometry."""


@dataclass(frozen=True, slots=True)
class GenericCausalLMConfig(CausalLMGeometry):
    """Strict family-checked specialization of :class:`CausalLMGeometry`."""

    @classmethod
    def from_path(cls, model_path: str | Path) -> GenericCausalLMConfig:
        path = Path(model_path)
        config_path = path / "config.json" if path.is_dir() else path
        try:
            payload = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise GenericCausalLMConfigError(
                f"cannot load generic causal LM config from {config_path}"
            ) from exc
        if not isinstance(payload, dict):
            raise GenericCausalLMConfigError("model config must be an object")
        model_type = infer_generic_model_type(payload)
        if model_type not in GENERIC_CONFIG_MODEL_TYPES:
            raise GenericCausalLMConfigError(
                f"unsupported generic model_type {model_type!r}"
            )
        _reject_unsupported_rope(payload, model_type)
        if payload.get("is_causal", True) is False:
            raise GenericCausalLMConfigError(
                "generic causal LM config requires causal attention"
            )
        try:
            hidden_size = positive_int(payload, "hidden_size")
            attention_heads = positive_int(payload, "num_attention_heads")
            kv_heads = positive_int(
                payload, "num_key_value_heads", default=attention_heads
            )
            explicit_head_dim = "head_dim" in payload
            head_dim = positive_int(
                payload, "head_dim", default=hidden_size // attention_heads
            )
            if hidden_size != attention_heads * head_dim and not explicit_head_dim:
                raise GenericCausalLMConfigError(
                    "hidden_size and attention heads disagree unless head_dim is "
                    "declared explicitly"
                )
            if attention_heads % kv_heads:
                raise GenericCausalLMConfigError("GQA head counts are not divisible")
            max_positions = positive_int(payload, "max_position_embeddings")
            if payload.get("sliding_window") is not None:
                max_positions = min(
                    max_positions, positive_int(payload, "sliding_window")
                )
            scales = parse_model_scales(payload, model_type, head_dim)
            rope_facts = parse_rope_facts(payload, model_type, head_dim)
            is_moe = model_type in GENERIC_MOE_MODEL_TYPES
            sparse_step = 1
            mlp_only_layers: tuple[int, ...] = ()
            if model_type == "mixtral":
                num_experts = positive_int(payload, "num_local_experts")
                moe_intermediate = positive_int(payload, "intermediate_size")
                dense_intermediate = 1
                expert_naming = "block_sparse_moe"
            elif model_type == "qwen2_moe":
                num_experts = positive_int(payload, "num_experts")
                moe_intermediate = positive_int(payload, "moe_intermediate_size")
                dense_intermediate = positive_int(payload, "intermediate_size")
                sparse_step = positive_int(
                    payload, "decoder_sparse_step", default=1
                )
                mlp_only_layers = tuple(
                    int(index) for index in payload.get("mlp_only_layers", ())
                )
                expert_naming = "mlp"
            else:
                num_experts = 0
                moe_intermediate = 0
                dense_intermediate = positive_int(payload, "intermediate_size")
                expert_naming = "mlp"
            experts_per_token = (
                positive_int(payload, "num_experts_per_tok") if is_moe else 0
            )
            config = cls(
                model_type=model_type,
                vocab_size=positive_int(payload, "vocab_size"),
                hidden_size=hidden_size,
                intermediate_size=dense_intermediate,
                num_hidden_layers=positive_int(payload, "num_hidden_layers"),
                num_attention_heads=attention_heads,
                num_key_value_heads=kv_heads,
                head_dim=head_dim,
                max_position_embeddings=max_positions,
                rms_norm_eps=float(payload.get("rms_norm_eps", 1e-6)),
                rope_theta=float(
                    payload.get(
                        "rope_theta",
                        GENERIC_FAMILIES[model_type].default_rope_theta,
                    )
                ),
                tie_word_embeddings=(
                    True
                    if GENERIC_FAMILIES[model_type].force_tie_word_embeddings
                    else bool(payload.get("tie_word_embeddings", False))
                ),
                qkv_bias=model_type in GENERIC_QKV_BIAS_MODEL_TYPES,
                qk_norm=bool(payload.get("qk_norm", False)),
                num_experts=num_experts,
                experts_per_token=experts_per_token,
                moe_intermediate_size=moe_intermediate,
                norm_topk_prob=bool(payload.get("norm_topk_prob", False)),
                decoder_sparse_step=sparse_step,
                mlp_only_layers=mlp_only_layers,
                expert_naming=expert_naming,
                **scales,
                **rope_facts,
            )
            config.validate()
        except GeometryError as exc:
            if isinstance(exc, GenericCausalLMConfigError):
                raise
            raise GenericCausalLMConfigError(str(exc)) from exc
        return config

    def validate(self) -> None:
        try:
            CausalLMGeometry.validate(self)
        except GeometryError as exc:
            raise GenericCausalLMConfigError(str(exc)) from exc


def _reject_unsupported_rope(
    payload: dict[str, Any],
    model_type: str,
) -> None:
    allowed = {"default", "base"}
    if model_type == "minicpm":
        allowed.add("longrope")
    for key in ("rope_scaling", "rope_parameters"):
        value = payload.get(key)
        if value in (None, {}):
            continue
        if not isinstance(value, dict):
            raise GenericCausalLMConfigError(
                f"config {key!r} must be an object"
            )
        rope_type = value.get("rope_type", value.get("type", "default"))
        if rope_type not in allowed:
            raise GenericCausalLMConfigError(
                f"unsupported rope type {rope_type!r} in {key!r}"
            )


__all__ = ["GenericCausalLMConfig", "GenericCausalLMConfigError"]
