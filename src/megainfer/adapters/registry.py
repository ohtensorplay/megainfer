# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Pure next-generation ModelSpec loader (Manifest-First + SSOT CausalLMGeometry).

Zero per-model hand-written adapter files and zero GPU/TensorPlay imports.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from megainfer.contracts.geometry import CausalLMGeometry, GeometryError
from megainfer.contracts.model import (
    AttentionKind,
    FeedForwardKind,
    GatedDeltaNetSpec,
    LayerSpec,
    LoopSpec,
    ModelContractError,
    ModelSpec,
    ParallelConstraints,
    PositionKind,
    PositionSchema,
    StateComponentSpec,
    StateKind,
    WeightMappingRule,
)
from megainfer.manifest.compiler import try_compile_day0_manifest
from megainfer.manifest.schema import ManifestError, has_manifest
from megainfer.manifest.verify import manifest_to_model_spec, verify_manifest_package


def _supported_tp_degrees(geom: CausalLMGeometry) -> tuple[int, ...]:
    degrees: list[int] = [1]
    if geom.is_mla or "linear_attention" in geom.layer_types:
        return tuple(degrees)
    for tp in (2, 4, 8):
        if (
            geom.num_attention_heads % tp == 0
            and geom.num_key_value_heads % tp == 0
            and geom.intermediate_size % tp == 0
            and (
                geom.num_experts == 0
                or geom.moe_intermediate_size == 0
                or geom.moe_intermediate_size % tp == 0
            )
        ):
            degrees.append(tp)
    return tuple(degrees)


def geometry_to_model_spec(
    geom: CausalLMGeometry,
    *,
    architecture: str | None = None,
    loop_spec: LoopSpec | None = None,
) -> ModelSpec:
    """Translate SSOT :class:`CausalLMGeometry` into a cold-path :class:`ModelSpec`."""

    layer_list: list[LayerSpec] = []
    full_indices: list[int] = []
    gdn_indices: list[int] = []
    for idx in range(geom.num_hidden_layers):
        ltype = (
            geom.layer_types[idx]
            if idx < len(geom.layer_types)
            else "full_attention"
        )
        is_moe_layer = geom.is_moe_layer(idx)
        ffn_kind = FeedForwardKind.MOE if is_moe_layer else FeedForwardKind.DENSE
        if ltype == "linear_attention":
            gdn_indices.append(idx)
            layer_list.append(
                LayerSpec(
                    index=idx,
                    attention=AttentionKind.GATED_DELTA_NET,
                    feed_forward=ffn_kind,
                    hidden_size=geom.hidden_size,
                    intermediate_size=(
                        geom.moe_intermediate_size
                        if (is_moe_layer and geom.moe_intermediate_size > 0)
                        else geom.intermediate_size
                    ),
                    num_attention_heads=geom.linear_num_key_heads,
                    num_key_value_heads=geom.linear_num_value_heads,
                    head_dim=geom.linear_value_head_dim,
                    num_experts=geom.num_experts if is_moe_layer else 0,
                    experts_per_token=geom.experts_per_token if is_moe_layer else 0,
                    gated_delta_net=GatedDeltaNetSpec(
                        num_key_heads=geom.linear_num_key_heads,
                        num_value_heads=geom.linear_num_value_heads,
                        key_head_dim=geom.linear_key_head_dim,
                        value_head_dim=geom.linear_value_head_dim,
                        conv_kernel_dim=geom.linear_conv_kernel_dim,
                    ),
                )
            )
        else:
            full_indices.append(idx)
            kv_heads = 1 if geom.is_mla else geom.num_key_value_heads
            hd = (
                geom.kv_lora_rank + geom.qk_rope_head_dim
                if geom.is_mla
                else geom.head_dim
            )
            sw = (
                geom.sliding_window
                if (ltype == "sliding_attention" and geom.sliding_window > 0)
                else None
            )
            layer_list.append(
                LayerSpec(
                    index=idx,
                    attention=AttentionKind.FULL,
                    feed_forward=ffn_kind,
                    hidden_size=geom.hidden_size,
                    intermediate_size=(
                        geom.moe_intermediate_size
                        if (is_moe_layer and geom.moe_intermediate_size > 0)
                        else geom.intermediate_size
                    ),
                    num_attention_heads=geom.num_attention_heads,
                    num_key_value_heads=kv_heads,
                    head_dim=hd,
                    num_experts=geom.num_experts if is_moe_layer else 0,
                    experts_per_token=geom.experts_per_token if is_moe_layer else 0,
                    sliding_window=sw,
                )
            )

    states: list[StateComponentSpec] = []
    if full_indices:
        states.append(
            StateComponentSpec(
                kind=StateKind.PAGED_KV,
                layer_indices=tuple(full_indices),
                checkpoint_alignment=1,
            )
        )
    if gdn_indices:
        states.append(
            StateComponentSpec(
                kind=StateKind.GDN_CONV,
                layer_indices=tuple(gdn_indices),
                checkpoint_alignment=1,
            )
        )
        states.append(
            StateComponentSpec(
                kind=StateKind.GDN_RECURRENT,
                layer_indices=tuple(gdn_indices),
                checkpoint_alignment=1,
            )
        )

    resolved_loop = loop_spec or (
        LoopSpec(
            core_start=0,
            core_end=geom.num_hidden_layers,
            num_passes=geom.num_loops,
            gate_rank=1,
            is_varloop=False,
        )
        if geom.num_loops > 1
        else None
    )

    arch = architecture or f"{geom.model_type.title().replace('_', '')}ForCausalLM"
    return ModelSpec(
        architecture=arch,
        model_type=geom.model_type,
        vocab_size=geom.vocab_size,
        hidden_size=geom.hidden_size,
        layers=tuple(layer_list),
        position=PositionSchema(
            kind=PositionKind.ROPE,
            max_positions=geom.max_position_embeddings,
            rope_theta=geom.rope_theta,
            head_dim=(
                geom.qk_rope_head_dim if geom.qk_rope_head_dim > 0 else geom.head_dim
            ),
            partial_rotary_factor=geom.partial_rotary_factor,
            rotary_style=geom.rotary_style,
            rope_short_factor=geom.rope_short_factor,
            rope_long_factor=geom.rope_long_factor,
            rope_original_max_positions=(
                geom.rope_original_max_positions
                if (geom.rope_short_factor or geom.rope_long_factor)
                else 0
            ),
        ),
        state_schema=tuple(states),
        weight_mapping=(
            WeightMappingRule(
                source_pattern=r"(?P<name>.+)",
                target_template=r"\g<name>",
            ),
        ),
        parallel=ParallelConstraints(
            supported_tp_degrees=_supported_tp_degrees(geom),
            minimum_compute_capability=(8, 0),
        ),
        supported_dtypes=("bfloat16", "float16", "float32"),
        tie_word_embeddings=geom.tie_word_embeddings,
        qk_norm=geom.qk_norm,
        qkv_bias=geom.qkv_bias,
        embedding_multiplier=geom.embedding_multiplier,
        residual_multiplier=geom.residual_multiplier,
        attention_multiplier=geom.attention_multiplier,
        logit_scale=geom.logit_scale,
        loop=resolved_loop,
    )


def model_spec_from_config(payload: Mapping[str, Any]) -> ModelSpec:
    """Build a :class:`ModelSpec` purely from a HuggingFace ``config.json`` dict."""

    text_cfg = (
        payload["text_config"]
        if isinstance(payload.get("text_config"), Mapping)
        else payload
    )
    normalized = dict(text_cfg)
    if "model_type" in payload and "model_type" not in text_cfg:
        normalized["model_type"] = payload["model_type"]
    if "model_type" in payload and str(payload["model_type"]) == "inkling2_loop":
        normalized["model_type"] = "inkling2_loop"
    if "max_position_embeddings" not in normalized and "model_max_length" in normalized:
        normalized["max_position_embeddings"] = normalized["model_max_length"]
    if "sliding_window" not in normalized and "sliding_window_size" in normalized:
        normalized["sliding_window"] = normalized["sliding_window_size"]
    if "num_experts" not in normalized and "n_routed_experts" in normalized:
        normalized["num_experts"] = normalized["n_routed_experts"]
    if (
        normalized.get("num_experts")
        and "moe_intermediate_size" not in normalized
        and "intermediate_size" in normalized
    ):
        normalized["moe_intermediate_size"] = normalized["intermediate_size"]
    try:
        geom = CausalLMGeometry.from_hf_config(normalized)
    except GeometryError as exc:
        raise ModelContractError(str(exc)) from exc
    archs = payload.get("architectures")
    arch = (
        str(archs[0])
        if isinstance(archs, list) and archs and isinstance(archs[0], str)
        else None
    )
    raw_loop = normalized.get("loop_config")
    loop_spec: LoopSpec | None = None
    if isinstance(raw_loop, Mapping):
        loop_spec = LoopSpec(
            core_start=int(raw_loop.get("core_start", 0)),
            core_end=int(raw_loop.get("core_end", geom.num_hidden_layers)),
            num_passes=int(raw_loop.get("num_passes", 1)),
            gate_rank=int(raw_loop.get("gate_rank", 1)),
            is_varloop=bool(raw_loop.get("is_varloop", False)),
        )
    return geometry_to_model_spec(geom, architecture=arch, loop_spec=loop_spec)


def _is_known_config_only_family(payload: Mapping[str, Any]) -> bool:
    from megainfer.contracts.families import (
        GENERIC_CONFIG_MODEL_TYPES,
        infer_generic_model_type,
    )

    mtype = str(payload.get("model_type") or infer_generic_model_type(payload) or "").lower()
    if mtype in GENERIC_CONFIG_MODEL_TYPES or mtype in {
        "qwen3",
        "qwen3_moe",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen3_vl",
        "qwen3_vl_moe",
        "qwen2_5_omni",
        "gemma4",
        "gemma4_unified",
        "gemma4_text",
        "deepseek_v2",
        "deepseek_v3",
        "gpt_oss",
        "llama4",
        "llama4_text",
        "inkling2",
        "inkling2_loop",
    }:
        return True
    return False


def load_model_spec(model_path: str | Path) -> ModelSpec:
    """Resolve a cold-path :class:`ModelSpec` via Manifest-First or SSOT geometry."""

    path = Path(model_path)
    if has_manifest(path):
        try:
            manifest, _ = verify_manifest_package(path, check_weights=False)
        except ManifestError as exc:
            raise ModelContractError(str(exc)) from exc
        return manifest_to_model_spec(manifest)

    day0 = try_compile_day0_manifest(path)
    if day0 is not None:
        return manifest_to_model_spec(day0)

    config_path = path / "config.json" if path.is_dir() else path
    try:
        payload: Any = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ModelContractError(f"missing model config: {config_path}") from exc
    except json.JSONDecodeError as exc:
        raise ModelContractError(f"invalid JSON model config: {config_path}") from exc
    if not isinstance(payload, dict):
        raise ModelContractError("model config must be a JSON object")
    if not _is_known_config_only_family(payload):
        raise ModelContractError(
            f"unverified config-only model_type={payload.get('model_type')!r} "
            "(provide .safetensors for Day-0 manifest compilation)"
        )
    return model_spec_from_config(payload)


__all__ = [
    "geometry_to_model_spec",
    "load_model_spec",
    "model_spec_from_config",
]
