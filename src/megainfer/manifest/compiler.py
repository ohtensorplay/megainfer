# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-driven Day-0 compiler: HuggingFace checkpoint -> verified manifest.json.

Delegates all geometry & header discovery to :class:`CausalLMGeometry` (SSOT)
so ``megaInfer``, ``megaTrain``, and ``megaRL`` share one single contract.

Covers 80%+ of open-source HuggingFace / ModelScope LLMs & VLM text backbones
on Day-0 without hardcoded ``model_type`` whitelists:
* DeepSeek-V2 / V3 / R1 / Kimi-K2: Multi-Head Latent Attention (MLA),
  ``first_k_dense_replace``, Sigmoid MoE + ``e_score_correction_bias``, Shared
  Experts, YaRN RoPE, and Block-wise FP8 (``weight_scale_inv``);
* Qwen2 / 2.5 / 3 / 3.5 & Llama 2 / 3 / 4: GQA, QK-Norm, Attention Output Gate
  (``q_proj`` 2x), 3D pre-stacked experts, Shared Expert + Sigmoid Gate, nested
  VLM ``text_config``, Llama-3 / YaRN RoPE;
* Gemma 2 / 3: GeGLU, Offset-RMSNorm (``1 + w``), 4-norm sandwich, softcap;
* Phi-2/3/4, StarCoder2, Cohere Command-R, Falcon, GPT-NeoX, OPT, GLM-4,
  Mixtral, InternLM2/3, MiniCPM4/5, Nanbeige: LayerNorm + bias, non-gated MLP,
  parallel Attn+MLP, pre-packed QKV / gate_up / wqkv, partial interleaved RoPE.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from megainfer.contracts.families import get_generic_family
from megainfer.contracts.geometry import (
    CausalLMGeometry,
    GeometryError,
    normalize_quantized_shapes,
    read_safetensors_shapes,
    unwrap_text_config,
)
from megainfer.manifest.schema import (
    BufferDecl,
    KernelArtifactDecl,
    ManifestError,
    ManifestMetadata,
    ModelPackageManifest,
    ParallelismDecl,
    ProgramCall,
    ProgramDecl,
    StateDecl,
    WeightDecl,
)


def _pick_first(
    shapes: Mapping[str, tuple[int, ...]],
    candidates: tuple[str, ...],
    default: str,
) -> str:
    if not shapes:
        return default
    for key in candidates:
        if key in shapes:
            return key
    return default


def compile_hf_config_to_manifest(
    config: Mapping[str, Any],
    *,
    dtype: str = "bfloat16",
    kernels: tuple[KernelArtifactDecl, ...] = (),
    post_norm_kernel: str = "",
    tensor_shapes: Mapping[str, tuple[int, ...]] | None = None,
) -> ModelPackageManifest:
    """Compile a HuggingFace ``config.json`` (+ optional header shapes) into a manifest."""

    shapes: Mapping[str, tuple[int, ...]] = (
        normalize_quantized_shapes(tensor_shapes) if tensor_shapes else {}
    )
    unwrapped = unwrap_text_config(config)
    if not unwrapped.get("model_type") and not config.get("model_type"):
        raise ManifestError("config.json must declare 'model_type'")
    try:
        geom = CausalLMGeometry.from_hf_config(config)
        if shapes:
            geom = geom.refined_with_headers(shapes)
    except GeometryError as exc:
        raise ManifestError(str(exc)) from exc

    family = get_generic_family(geom.model_type)
    architectures = config.get("architectures") or unwrapped.get("architectures") or ()
    if isinstance(architectures, (list, tuple)) and architectures:
        architecture = str(architectures[0])
    elif family is not None:
        architecture = family.architecture
    else:
        architecture = f"{geom.model_type.title()}ForCausalLM"

    prefix = geom.weight_prefix
    container = geom.layer_container
    embed_key = _pick_first(
        shapes,
        (
            f"{prefix}embed_tokens.weight",
            f"{prefix}tok_embeddings.weight",
            f"{prefix}wte.weight",
            f"{prefix}word_embeddings.weight",
            f"{prefix}embed_in.weight",
        ),
        f"{prefix}embed_tokens.weight",
    )
    final_norm_key = _pick_first(
        shapes,
        (
            f"{prefix}norm.weight",
            f"{prefix}final_layernorm.weight",
            f"{prefix}final_layer_norm.weight",
            f"{prefix}final_norm.weight",
            f"{prefix}ln_f.weight",
        ),
        f"{prefix}norm.weight",
    )
    final_norm_bias_key = (
        final_norm_key[: -len(".weight")] + ".bias"
        if geom.norm_bias and (not shapes or (final_norm_key[: -len(".weight")] + ".bias") in shapes)
        else ""
    )

    lm_head_candidates = (
        "lm_head.weight",
        "language_model.lm_head.weight",
        f"{prefix}lm_head.weight",
        "output.weight",
        "embed_out.weight",
    )
    found_lm_head = next((k for k in lm_head_candidates if k in shapes), None)
    tie_embeddings = geom.tie_word_embeddings
    lm_head_key = found_lm_head or "lm_head.weight"

    hidden_size = geom.hidden_size
    vocab_size = geom.vocab_size
    num_layers = geom.num_hidden_layers
    num_heads = geom.num_attention_heads
    num_kv_heads = geom.num_key_value_heads
    head_dim = geom.head_dim
    intermediate_size = geom.intermediate_size
    query_width = num_heads * head_dim
    kv_width = num_kv_heads * head_dim
    qkv_width = query_width + 2 * kv_width
    num_experts = geom.num_experts
    experts_per_token = geom.experts_per_token
    moe_intermediate_size = geom.moe_intermediate_size
    num_loops = geom.num_loops
    skip_loop_final_norm = geom.skip_loop_final_norm
    offset_norm = geom.offset_rms_norm
    norm_op = "layer_norm" if geom.norm_type == "layer_norm" else "rms_norm"
    act_op = "gelu_mul" if geom.uses_gelu else "silu_mul"
    gelu_approx = (
        "tanh"
        if geom.hidden_act in {"gelu_pytorch_tanh", "gelu_new", "gelu_fast"}
        else "none"
    )
    is_mla = geom.is_mla
    mla_q_head_dim = geom.mla_q_head_dim if is_mla else head_dim
    mla_v_head_dim = geom.effective_v_head_dim if is_mla else head_dim
    o_proj_in_width = (
        num_heads * mla_v_head_dim if is_mla else query_width
    )

    metadata = ManifestMetadata(
        model_type=geom.model_type,
        architecture=architecture,
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        max_position_embeddings=geom.max_position_embeddings,
        rope_theta=geom.rope_theta,
        rms_norm_eps=geom.rms_norm_eps,
        tie_word_embeddings=tie_embeddings,
        qk_norm=geom.qk_norm,
        qk_l2_norm=geom.qk_l2_norm,
        attn_output_gate=geom.attn_output_gate,
        attention_sinks=geom.attention_sinks,
        sliding_window=geom.sliding_window,
        layer_types=geom.layer_types,
        linear_num_key_heads=geom.linear_num_key_heads,
        linear_num_value_heads=geom.linear_num_value_heads,
        linear_key_head_dim=geom.linear_key_head_dim,
        linear_value_head_dim=geom.linear_value_head_dim,
        linear_conv_kernel_dim=geom.linear_conv_kernel_dim,
        no_rope_layers=geom.no_rope_layers,
        attn_temperature_tuning=geom.attn_temperature_tuning,
        attn_scale=geom.attn_scale,
        floor_scale=geom.floor_scale,
        qkv_bias=geom.qkv_bias,
        o_proj_bias=geom.o_proj_bias,
        hidden_act=geom.hidden_act,
        swiglu_limit=geom.swiglu_limit,
        swiglu_alpha=geom.swiglu_alpha,
        norm_type=geom.norm_type,
        norm_bias=geom.norm_bias,
        offset_rms_norm=offset_norm,
        post_norm_sandwich=geom.post_norm_sandwich,
        mlp_gated=geom.mlp_gated,
        mlp_bias=geom.mlp_bias,
        parallel_attn_mlp=geom.parallel_attn_mlp,
        final_logit_softcapping=geom.final_logit_softcapping,
        q_lora_rank=geom.q_lora_rank,
        kv_lora_rank=geom.kv_lora_rank,
        qk_nope_head_dim=geom.qk_nope_head_dim,
        qk_rope_head_dim=geom.qk_rope_head_dim,
        v_head_dim=geom.v_head_dim,
        partial_rotary_factor=geom.partial_rotary_factor,
        rotary_style=geom.rotary_style,
        rope_type=geom.rope_type,
        rope_factor=geom.rope_factor,
        rope_low_freq_factor=geom.rope_low_freq_factor,
        rope_high_freq_factor=geom.rope_high_freq_factor,
        rope_beta_fast=geom.rope_beta_fast,
        rope_beta_slow=geom.rope_beta_slow,
        rope_mscale=geom.rope_mscale,
        rope_mscale_all_dim=geom.rope_mscale_all_dim,
        rope_attention_factor=geom.rope_attention_factor,
        rope_short_factor=geom.rope_short_factor,
        rope_long_factor=geom.rope_long_factor,
        rope_original_max_positions=geom.rope_original_max_positions,
        embedding_multiplier=geom.embedding_multiplier,
        residual_multiplier=geom.residual_multiplier,
        attention_multiplier=geom.attention_multiplier,
        logit_scale=geom.logit_scale,
        num_experts=num_experts,
        experts_per_token=experts_per_token,
        moe_intermediate_size=moe_intermediate_size,
        norm_topk_prob=geom.norm_topk_prob,
        moe_scoring_func=geom.moe_scoring_func,
        moe_use_score_bias=geom.moe_use_score_bias,
        moe_router_bias=geom.moe_router_bias,
        moe_expert_bias=geom.moe_expert_bias,
        routed_scaling_factor=geom.routed_scaling_factor,
        shared_expert_intermediate_size=geom.shared_expert_intermediate_size,
        shared_expert_gate=geom.shared_expert_gate,
        first_k_dense_replace=geom.first_k_dense_replace,
        decoder_sparse_step=geom.decoder_sparse_step,
        mlp_only_layers=geom.mlp_only_layers,
        num_loops=num_loops,
        skip_loop_final_norm=skip_loop_final_norm,
        weight_prefix=prefix,
        layer_container=container,
    )

    weights: list[WeightDecl] = [
        WeightDecl(
            name="embed_tokens.weight",
            shape=(vocab_size, hidden_size),
            dtype=dtype,
            sources=(embed_key,),
        ),
        WeightDecl(
            name="norm.weight",
            shape=(hidden_size,),
            dtype=dtype,
            sources=(final_norm_key,),
        ),
    ]
    if final_norm_bias_key:
        weights.append(
            WeightDecl(
                name="norm.bias",
                shape=(hidden_size,),
                dtype=dtype,
                sources=(final_norm_bias_key,),
            )
        )
    if tie_embeddings:
        weights.append(
            WeightDecl(
                name="lm_head.weight",
                shape=(vocab_size, hidden_size),
                dtype=dtype,
                sources=(),
                transform="alias",
                alias_of="embed_tokens.weight",
            )
        )
    else:
        weights.append(
            WeightDecl(
                name="lm_head.weight",
                shape=(vocab_size, hidden_size),
                dtype=dtype,
                sources=(lm_head_key,),
            )
        )

    gdn_layer_set = {
        i
        for i in range(num_layers)
        if i < len(geom.layer_types)
        and geom.layer_types[i] == "linear_attention"
        and geom.linear_num_value_heads > 0
    }
    full_layer_indices = tuple(i for i in range(num_layers) if i not in gdn_layer_set)
    gdn_layer_indices = tuple(i for i in range(num_layers) if i in gdn_layer_set)
    kv_dense_index = {layer_i: idx for idx, layer_i in enumerate(full_layer_indices)}
    gdn_dense_index = {layer_i: idx for idx, layer_i in enumerate(gdn_layer_indices)}

    layer_has_shared: dict[int, bool] = {}
    layer_has_shared_gate: dict[int, bool] = {}
    layer_has_score_bias: dict[int, bool] = {}
    layer_has_router_bias: dict[int, bool] = {}
    layer_has_expert_bias: dict[int, bool] = {}
    no_rope_set = frozenset(geom.no_rope_layers)
    max_shared_inter = geom.shared_expert_intermediate_size

    for i in range(num_layers):
        lp = f"layers.{i}"
        hp = f"{prefix}{container}.{i}"

        # LayerNorms
        in_norm_src = _pick_first(
            shapes,
            (
                f"{hp}.input_layernorm.weight",
                f"{hp}.attention_norm.weight",
                f"{hp}.ln_1.weight",
                f"{hp}.self_attn_layer_norm.weight",
                f"{hp}.norm_1.weight",
            ),
            f"{hp}.input_layernorm.weight",
        )
        weights.append(
            WeightDecl(
                name=f"{lp}.input_layernorm.weight",
                shape=(hidden_size,),
                dtype=dtype,
                sources=(in_norm_src,),
            )
        )
        if geom.norm_bias:
            in_norm_b = in_norm_src[: -len(".weight")] + ".bias"
            weights.append(
                WeightDecl(
                    name=f"{lp}.input_layernorm.bias",
                    shape=(hidden_size,),
                    dtype=dtype,
                    sources=(in_norm_b,),
                )
            )
        if not geom.parallel_attn_mlp:
            post_attn_norm_src = _pick_first(
                shapes,
                (
                    f"{hp}.post_attention_layernorm.weight",
                    f"{hp}.ffn_norm.weight",
                    f"{hp}.ln_2.weight",
                    f"{hp}.final_layer_norm.weight",
                    f"{hp}.norm_2.weight",
                ),
                f"{hp}.post_attention_layernorm.weight",
            )
            weights.append(
                WeightDecl(
                    name=f"{lp}.post_attention_layernorm.weight",
                    shape=(hidden_size,),
                    dtype=dtype,
                    sources=(post_attn_norm_src,),
                )
            )
            if geom.norm_bias:
                post_b = post_attn_norm_src[: -len(".weight")] + ".bias"
                weights.append(
                    WeightDecl(
                        name=f"{lp}.post_attention_layernorm.bias",
                        shape=(hidden_size,),
                        dtype=dtype,
                        sources=(post_b,),
                    )
                )
        if geom.post_norm_sandwich:
            weights.extend(
                (
                    WeightDecl(
                        name=f"{lp}.pre_feedforward_layernorm.weight",
                        shape=(hidden_size,),
                        dtype=dtype,
                        sources=(f"{hp}.pre_feedforward_layernorm.weight",),
                    ),
                    WeightDecl(
                        name=f"{lp}.post_feedforward_layernorm.weight",
                        shape=(hidden_size,),
                        dtype=dtype,
                        sources=(f"{hp}.post_feedforward_layernorm.weight",),
                    ),
                )
            )

        # Attention weights: Hybrid GatedDeltaNet vs MLA vs Qwen3.5 Gated-Q vs GQA/MHA
        if i in gdn_layer_set:
            gdn_k_w = geom.linear_num_key_heads * geom.linear_key_head_dim
            gdn_v_w = geom.linear_num_value_heads * geom.linear_value_head_dim
            gdn_conv_w = 2 * gdn_k_w + gdn_v_w
            gdn_qkvz_w = gdn_conv_w + gdn_v_w
            weights.extend(
                (
                    WeightDecl(
                        name=f"{lp}.linear_attn.in_proj_qkvz.weight",
                        shape=(gdn_qkvz_w, hidden_size),
                        dtype=dtype,
                        sources=(
                            f"{hp}.linear_attn.in_proj_qkv.weight",
                            f"{hp}.linear_attn.in_proj_z.weight",
                        ),
                        transform="concat_dim0",
                    ),
                    WeightDecl(
                        name=f"{lp}.linear_attn.in_proj_ba.weight",
                        shape=(2 * geom.linear_num_value_heads, hidden_size),
                        dtype=dtype,
                        sources=(
                            f"{hp}.linear_attn.in_proj_b.weight",
                            f"{hp}.linear_attn.in_proj_a.weight",
                        ),
                        transform="concat_dim0",
                    ),
                    WeightDecl(
                        name=f"{lp}.linear_attn.conv1d.weight",
                        shape=(gdn_conv_w, 1, geom.linear_conv_kernel_dim),
                        dtype=dtype,
                        sources=(f"{hp}.linear_attn.conv1d.weight",),
                    ),
                    WeightDecl(
                        name=f"{lp}.linear_attn.A_log",
                        shape=(geom.linear_num_value_heads,),
                        dtype="float32",
                        sources=(f"{hp}.linear_attn.A_log",),
                    ),
                    WeightDecl(
                        name=f"{lp}.linear_attn.dt_bias",
                        shape=(geom.linear_num_value_heads,),
                        dtype="float32",
                        sources=(f"{hp}.linear_attn.dt_bias",),
                    ),
                    WeightDecl(
                        name=f"{lp}.linear_attn.norm.weight",
                        shape=(geom.linear_value_head_dim,),
                        dtype="float32",
                        sources=(f"{hp}.linear_attn.norm.weight",),
                    ),
                    WeightDecl(
                        name=f"{lp}.linear_attn.out_proj.weight",
                        shape=(hidden_size, gdn_v_w),
                        dtype=dtype,
                        sources=(f"{hp}.linear_attn.out_proj.weight",),
                    ),
                )
            )
        elif is_mla:
            if geom.q_lora_rank > 0:
                weights.extend(
                    (
                        WeightDecl(
                            name=f"{lp}.self_attn.q_a_proj.weight",
                            shape=(geom.q_lora_rank, hidden_size),
                            dtype=dtype,
                            sources=(f"{hp}.self_attn.q_a_proj.weight",),
                        ),
                        WeightDecl(
                            name=f"{lp}.self_attn.q_a_layernorm.weight",
                            shape=(geom.q_lora_rank,),
                            dtype=dtype,
                            sources=(f"{hp}.self_attn.q_a_layernorm.weight",),
                        ),
                        WeightDecl(
                            name=f"{lp}.self_attn.q_b_proj.weight",
                            shape=(num_heads * mla_q_head_dim, geom.q_lora_rank),
                            dtype=dtype,
                            sources=(f"{hp}.self_attn.q_b_proj.weight",),
                        ),
                    )
                )
            else:
                weights.append(
                    WeightDecl(
                        name=f"{lp}.self_attn.q_proj.weight",
                        shape=(num_heads * mla_q_head_dim, hidden_size),
                        dtype=dtype,
                        sources=(f"{hp}.self_attn.q_proj.weight",),
                    )
                )
            weights.extend(
                (
                    WeightDecl(
                        name=f"{lp}.self_attn.kv_a_proj_with_mqa.weight",
                        shape=(geom.kv_lora_rank + geom.qk_rope_head_dim, hidden_size),
                        dtype=dtype,
                        sources=(f"{hp}.self_attn.kv_a_proj_with_mqa.weight",),
                    ),
                    WeightDecl(
                        name=f"{lp}.self_attn.kv_a_layernorm.weight",
                        shape=(geom.kv_lora_rank,),
                        dtype=dtype,
                        sources=(f"{hp}.self_attn.kv_a_layernorm.weight",),
                    ),
                    WeightDecl(
                        name=f"{lp}.self_attn.kv_b_proj.weight",
                        shape=(
                            num_heads * (geom.qk_nope_head_dim + mla_v_head_dim),
                            geom.kv_lora_rank,
                        ),
                        dtype=dtype,
                        sources=(f"{hp}.self_attn.kv_b_proj.weight",),
                    ),
                )
            )
        elif geom.attn_output_gate:
            weights.extend(
                (
                    WeightDecl(
                        name=f"{lp}.self_attn.q_gate_proj.weight",
                        shape=(2 * query_width, hidden_size),
                        dtype=dtype,
                        sources=(f"{hp}.self_attn.q_proj.weight",),
                    ),
                    WeightDecl(
                        name=f"{lp}.self_attn.kv.weight",
                        shape=(2 * kv_width, hidden_size),
                        dtype=dtype,
                        sources=(
                            f"{hp}.self_attn.k_proj.weight",
                            f"{hp}.self_attn.v_proj.weight",
                        ),
                        transform="concat_dim0",
                    ),
                )
            )
        else:
            if f"{hp}.self_attn.qkv_proj.weight" in shapes:
                weights.append(
                    WeightDecl(
                        name=f"{lp}.self_attn.qkv.weight",
                        shape=(qkv_width, hidden_size),
                        dtype=dtype,
                        sources=(f"{hp}.self_attn.qkv_proj.weight",),
                        transform="identity",
                    )
                )
            elif f"{hp}.attn.c_attn.weight" in shapes:
                weights.append(
                    WeightDecl(
                        name=f"{lp}.self_attn.qkv.weight",
                        shape=(qkv_width, hidden_size),
                        dtype=dtype,
                        sources=(f"{hp}.attn.c_attn.weight",),
                        transform="identity",
                    )
                )
            elif f"{hp}.attention.query_key_value.weight" in shapes:
                weights.append(
                    WeightDecl(
                        name=f"{lp}.self_attn.qkv.weight",
                        shape=(qkv_width, hidden_size),
                        dtype=dtype,
                        sources=(f"{hp}.attention.query_key_value.weight",),
                        transform="identity",
                    )
                )
            elif f"{hp}.attention.wqkv.weight" in shapes:
                weights.append(
                    WeightDecl(
                        name=f"{lp}.self_attn.qkv.weight",
                        shape=(qkv_width, hidden_size),
                        dtype=dtype,
                        sources=(f"{hp}.attention.wqkv.weight",),
                        transform="deinterleave_wqkv",
                    )
                )
            else:
                weights.append(
                    WeightDecl(
                        name=f"{lp}.self_attn.qkv.weight",
                        shape=(qkv_width, hidden_size),
                        dtype=dtype,
                        sources=(
                            f"{hp}.self_attn.q_proj.weight",
                            f"{hp}.self_attn.k_proj.weight",
                            f"{hp}.self_attn.v_proj.weight",
                        ),
                        transform="concat_dim0",
                    )
                )

        if i not in gdn_layer_set:
            o_proj_src = _pick_first(
                shapes,
                (
                    f"{hp}.self_attn.o_proj.weight",
                    f"{hp}.self_attn.dense.weight",
                    f"{hp}.self_attn.out_proj.weight",
                    f"{hp}.attention.wo.weight",
                    f"{hp}.attention.dense.weight",
                    f"{hp}.attn.c_proj.weight",
                ),
                f"{hp}.self_attn.o_proj.weight",
            )
            weights.append(
                WeightDecl(
                    name=f"{lp}.self_attn.o_proj.weight",
                    shape=(hidden_size, o_proj_in_width),
                    dtype=dtype,
                    sources=(o_proj_src,),
                )
            )
            if geom.qkv_bias and not is_mla and not geom.attn_output_gate:
                packed_bias = _pick_first(
                    shapes,
                    (
                        f"{hp}.self_attn.qkv_proj.bias",
                        f"{hp}.attn.c_attn.bias",
                        f"{hp}.attention.query_key_value.bias",
                    ),
                    "",
                )
                if packed_bias and packed_bias in shapes:
                    weights.append(
                        WeightDecl(
                            name=f"{lp}.self_attn.qkv.bias",
                            shape=(qkv_width,),
                            dtype=dtype,
                            sources=(packed_bias,),
                            transform="identity",
                        )
                    )
                else:
                    weights.append(
                        WeightDecl(
                            name=f"{lp}.self_attn.qkv.bias",
                            shape=(qkv_width,),
                            dtype=dtype,
                            sources=(
                                f"{hp}.self_attn.q_proj.bias",
                                f"{hp}.self_attn.k_proj.bias",
                                f"{hp}.self_attn.v_proj.bias",
                            ),
                            transform="concat_dim0",
                        )
                    )
            if geom.o_proj_bias:
                o_bias_src = o_proj_src[: -len(".weight")] + ".bias"
                weights.append(
                    WeightDecl(
                        name=f"{lp}.self_attn.o_proj.bias",
                        shape=(hidden_size,),
                        dtype=dtype,
                        sources=(o_bias_src,),
                    )
                )
            if geom.qk_norm and not is_mla:
                weights.extend(
                    (
                        WeightDecl(
                            name=f"{lp}.self_attn.q_norm.weight",
                            shape=(head_dim,),
                            dtype=dtype,
                            sources=(f"{hp}.self_attn.q_norm.weight",),
                        ),
                        WeightDecl(
                            name=f"{lp}.self_attn.k_norm.weight",
                            shape=(head_dim,),
                            dtype=dtype,
                            sources=(f"{hp}.self_attn.k_norm.weight",),
                        ),
                    )
                )
            if geom.attention_sinks:
                weights.append(
                    WeightDecl(
                        name=f"{lp}.self_attn.sinks",
                        shape=(num_heads,),
                        dtype=dtype,
                        sources=(f"{hp}.self_attn.sinks",),
                    )
                )

        # Feed-forward (MoE vs Gated Dense vs Non-Gated Classic MLP)
        if geom.is_moe_layer(i):
            if shapes:
                is_mixtral = f"{hp}.block_sparse_moe.gate.weight" in shapes
            else:
                is_mixtral = geom.expert_naming == "block_sparse_moe"
            moe_prefix = f"{hp}.block_sparse_moe" if is_mixtral else f"{hp}.mlp"
            gate_src = _pick_first(
                shapes,
                (f"{moe_prefix}.gate.weight", f"{moe_prefix}.router.weight"),
                f"{moe_prefix}.gate.weight",
            )
            weights.append(
                WeightDecl(
                    name=f"{lp}.mlp.gate.weight",
                    shape=(num_experts, hidden_size),
                    dtype=dtype,
                    sources=(gate_src,),
                )
            )
            router_bias_src = gate_src[: -len(".weight")] + ".bias"
            has_rb = (
                router_bias_src in shapes if shapes else geom.moe_router_bias
            )
            layer_has_router_bias[i] = has_rb
            if has_rb:
                weights.append(
                    WeightDecl(
                        name=f"{lp}.mlp.gate.bias",
                        shape=(num_experts,),
                        dtype=dtype,
                        sources=(router_bias_src,),
                    )
                )
            score_bias_src = f"{moe_prefix}.gate.e_score_correction_bias"
            has_sb = (
                score_bias_src in shapes if shapes else geom.moe_use_score_bias
            )
            layer_has_score_bias[i] = has_sb
            if has_sb:
                weights.append(
                    WeightDecl(
                        name=f"{lp}.mlp.gate.e_score_correction_bias",
                        shape=(num_experts,),
                        dtype=dtype,
                        sources=(score_bias_src,),
                    )
                )

            fused_gu_key = f"{moe_prefix}.experts.gate_up_proj"
            fused_dn_key = f"{moe_prefix}.experts.down_proj"
            if fused_gu_key in shapes and fused_dn_key in shapes:
                gu_shape = shapes[fused_gu_key]
                dn_shape = shapes[fused_dn_key]
                gu_xform = (
                    "transpose_last2"
                    if gu_shape == (num_experts, hidden_size, 2 * moe_intermediate_size)
                    else "identity"
                )
                dn_xform = (
                    "transpose_last2"
                    if dn_shape == (num_experts, moe_intermediate_size, hidden_size)
                    else "identity"
                )
                weights.extend(
                    (
                        WeightDecl(
                            name=f"{lp}.mlp.experts.gate_up.weight",
                            shape=(
                                num_experts,
                                2 * moe_intermediate_size,
                                hidden_size,
                            ),
                            dtype=dtype,
                            sources=(fused_gu_key,),
                            transform=gu_xform,
                        ),
                        WeightDecl(
                            name=f"{lp}.mlp.experts.down.weight",
                            shape=(num_experts, hidden_size, moe_intermediate_size),
                            dtype=dtype,
                            sources=(fused_dn_key,),
                            transform=dn_xform,
                        ),
                    )
                )
                has_eb = (
                    f"{moe_prefix}.experts.gate_up_proj_bias" in shapes
                    and f"{moe_prefix}.experts.down_proj_bias" in shapes
                )
                layer_has_expert_bias[i] = has_eb
                if has_eb:
                    weights.extend(
                        (
                            WeightDecl(
                                name=f"{lp}.mlp.experts.gate_up.bias",
                                shape=(num_experts, 2 * moe_intermediate_size),
                                dtype=dtype,
                                sources=(f"{moe_prefix}.experts.gate_up_proj_bias",),
                            ),
                            WeightDecl(
                                name=f"{lp}.mlp.experts.down.bias",
                                shape=(num_experts, hidden_size),
                                dtype=dtype,
                                sources=(f"{moe_prefix}.experts.down_proj_bias",),
                            ),
                        )
                    )
            else:
                if is_mixtral:
                    gate_up_sources = tuple(
                        src
                        for e in range(num_experts)
                        for src in (
                            f"{moe_prefix}.experts.{e}.w1.weight",
                            f"{moe_prefix}.experts.{e}.w3.weight",
                        )
                    )
                    down_sources = tuple(
                        f"{moe_prefix}.experts.{e}.w2.weight"
                        for e in range(num_experts)
                    )
                else:
                    gate_up_sources = tuple(
                        src
                        for e in range(num_experts)
                        for src in (
                            f"{moe_prefix}.experts.{e}.gate_proj.weight",
                            f"{moe_prefix}.experts.{e}.up_proj.weight",
                        )
                    )
                    down_sources = tuple(
                        f"{moe_prefix}.experts.{e}.down_proj.weight"
                        for e in range(num_experts)
                    )
                weights.extend(
                    (
                        WeightDecl(
                            name=f"{lp}.mlp.experts.gate_up.weight",
                            shape=(
                                num_experts,
                                2 * moe_intermediate_size,
                                hidden_size,
                            ),
                            dtype=dtype,
                            sources=gate_up_sources,
                            transform="stack_experts_gate_up",
                        ),
                        WeightDecl(
                            name=f"{lp}.mlp.experts.down.weight",
                            shape=(num_experts, hidden_size, moe_intermediate_size),
                            dtype=dtype,
                            sources=down_sources,
                            transform="stack_experts",
                        ),
                    )
                )

            se_ns = None
            if shapes:
                for candidate_ns in ("shared_expert", "shared_experts"):
                    if f"{hp}.mlp.{candidate_ns}.down_proj.weight" in shapes:
                        se_ns = candidate_ns
                        break
            elif geom.shared_expert_intermediate_size > 0:
                se_ns = "shared_expert"

            if se_ns is not None and geom.shared_expert_intermediate_size > 0:
                layer_has_shared[i] = True
                se_prefix = f"{hp}.mlp.{se_ns}"
                se_down_key = f"{se_prefix}.down_proj.weight"
                se_width = (
                    int(shapes[se_down_key][1])
                    if se_down_key in shapes and len(shapes[se_down_key]) == 2
                    else geom.shared_expert_intermediate_size
                )
                max_shared_inter = max(max_shared_inter, se_width)
                if f"{se_prefix}.gate_up_proj.weight" in shapes:
                    weights.append(
                        WeightDecl(
                            name=f"{lp}.mlp.shared_expert.gate_up.weight",
                            shape=(2 * se_width, hidden_size),
                            dtype=dtype,
                            sources=(f"{se_prefix}.gate_up_proj.weight",),
                            transform="identity",
                        )
                    )
                else:
                    weights.append(
                        WeightDecl(
                            name=f"{lp}.mlp.shared_expert.gate_up.weight",
                            shape=(2 * se_width, hidden_size),
                            dtype=dtype,
                            sources=(
                                f"{se_prefix}.gate_proj.weight",
                                f"{se_prefix}.up_proj.weight",
                            ),
                            transform="concat_dim0",
                        )
                    )
                weights.append(
                    WeightDecl(
                        name=f"{lp}.mlp.shared_expert.down_proj.weight",
                        shape=(hidden_size, se_width),
                        dtype=dtype,
                        sources=(se_down_key,),
                    )
                )
                has_sgate = (
                    f"{hp}.mlp.shared_expert_gate.weight" in shapes
                    if shapes
                    else geom.shared_expert_gate
                )
                if has_sgate:
                    layer_has_shared_gate[i] = True
                    weights.append(
                        WeightDecl(
                            name=f"{lp}.mlp.shared_expert_gate.weight",
                            shape=(1, hidden_size),
                            dtype=dtype,
                            sources=(f"{hp}.mlp.shared_expert_gate.weight",),
                        )
                    )
            else:
                layer_has_shared[i] = False
        elif not geom.mlp_gated:
            layer_has_shared[i] = False
            fc1_src = _pick_first(
                shapes,
                (
                    f"{hp}.mlp.c_fc.weight",
                    f"{hp}.mlp.fc1.weight",
                    f"{hp}.mlp.dense_h_to_4h.weight",
                    f"{hp}.mlp.up_proj.weight",
                    f"{hp}.fc1.weight",
                ),
                f"{hp}.mlp.fc1.weight",
            )
            fc2_src = _pick_first(
                shapes,
                (
                    f"{hp}.mlp.c_proj.weight",
                    f"{hp}.mlp.fc2.weight",
                    f"{hp}.mlp.dense_4h_to_h.weight",
                    f"{hp}.mlp.down_proj.weight",
                    f"{hp}.fc2.weight",
                ),
                f"{hp}.mlp.fc2.weight",
            )
            weights.extend(
                (
                    WeightDecl(
                        name=f"{lp}.mlp.fc1.weight",
                        shape=(intermediate_size, hidden_size),
                        dtype=dtype,
                        sources=(fc1_src,),
                    ),
                    WeightDecl(
                        name=f"{lp}.mlp.down_proj.weight",
                        shape=(hidden_size, intermediate_size),
                        dtype=dtype,
                        sources=(fc2_src,),
                    ),
                )
            )
            if geom.mlp_bias:
                weights.extend(
                    (
                        WeightDecl(
                            name=f"{lp}.mlp.fc1.bias",
                            shape=(intermediate_size,),
                            dtype=dtype,
                            sources=(fc1_src[: -len(".weight")] + ".bias",),
                        ),
                        WeightDecl(
                            name=f"{lp}.mlp.down_proj.bias",
                            shape=(hidden_size,),
                            dtype=dtype,
                            sources=(fc2_src[: -len(".weight")] + ".bias",),
                        ),
                    )
                )
        else:
            layer_has_shared[i] = False
            if f"{hp}.mlp.gate_up_proj.weight" in shapes:
                weights.extend(
                    (
                        WeightDecl(
                            name=f"{lp}.mlp.gate_up.weight",
                            shape=(2 * intermediate_size, hidden_size),
                            dtype=dtype,
                            sources=(f"{hp}.mlp.gate_up_proj.weight",),
                            transform="identity",
                        ),
                        WeightDecl(
                            name=f"{lp}.mlp.down_proj.weight",
                            shape=(hidden_size, intermediate_size),
                            dtype=dtype,
                            sources=(f"{hp}.mlp.down_proj.weight",),
                        ),
                    )
                )
            elif f"{hp}.feed_forward.w1.weight" in shapes:
                weights.extend(
                    (
                        WeightDecl(
                            name=f"{lp}.mlp.gate_up.weight",
                            shape=(2 * intermediate_size, hidden_size),
                            dtype=dtype,
                            sources=(
                                f"{hp}.feed_forward.w1.weight",
                                f"{hp}.feed_forward.w3.weight",
                            ),
                            transform="concat_dim0",
                        ),
                        WeightDecl(
                            name=f"{lp}.mlp.down_proj.weight",
                            shape=(hidden_size, intermediate_size),
                            dtype=dtype,
                            sources=(f"{hp}.feed_forward.w2.weight",),
                        ),
                    )
                )
            else:
                weights.extend(
                    (
                        WeightDecl(
                            name=f"{lp}.mlp.gate_up.weight",
                            shape=(2 * intermediate_size, hidden_size),
                            dtype=dtype,
                            sources=(
                                f"{hp}.mlp.gate_proj.weight",
                                f"{hp}.mlp.up_proj.weight",
                            ),
                            transform="concat_dim0",
                        ),
                        WeightDecl(
                            name=f"{lp}.mlp.down_proj.weight",
                            shape=(hidden_size, intermediate_size),
                            dtype=dtype,
                            sources=(f"{hp}.mlp.down_proj.weight",),
                        ),
                    )
                )
            if geom.mlp_bias:
                if f"{hp}.mlp.gate_up_proj.bias" in shapes:
                    weights.append(
                        WeightDecl(
                            name=f"{lp}.mlp.gate_up.bias",
                            shape=(2 * intermediate_size,),
                            dtype=dtype,
                            sources=(f"{hp}.mlp.gate_up_proj.bias",),
                        )
                    )
                else:
                    weights.append(
                        WeightDecl(
                            name=f"{lp}.mlp.gate_up.bias",
                            shape=(2 * intermediate_size,),
                            dtype=dtype,
                            sources=(
                                f"{hp}.mlp.gate_proj.bias",
                                f"{hp}.mlp.up_proj.bias",
                            ),
                            transform="concat_dim0",
                        )
                    )
                weights.append(
                    WeightDecl(
                        name=f"{lp}.mlp.down_proj.bias",
                        shape=(hidden_size,),
                        dtype=dtype,
                        sources=(f"{hp}.mlp.down_proj.bias",),
                    )
                )

    state_list: list[StateDecl] = []
    if full_layer_indices:
        kv_indices = tuple(
            i + loop_idx * num_layers
            for loop_idx in range(num_loops)
            for i in full_layer_indices
        )
        state_list.append(
            StateDecl(
                name="kv_cache",
                kind="paged_kv",
                num_layers=len(kv_indices),
                layer_indices=kv_indices,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
            )
        )
    if gdn_layer_indices:
        gdn_indices = tuple(
            i + loop_idx * num_layers
            for loop_idx in range(num_loops)
            for i in gdn_layer_indices
        )
        state_list.append(
            StateDecl(
                name="gdn_state",
                kind="recurrent",
                num_layers=len(gdn_indices),
                layer_indices=gdn_indices,
            )
        )
    states = tuple(state_list)

    buffer_list: list[BufferDecl] = [
        BufferDecl("input_ids", ("T",), "int64"),
        BufferDecl("hidden", ("T", hidden_size), dtype),
        BufferDecl("normed", ("T", hidden_size), dtype),
        BufferDecl("qkv", ("T", qkv_width), dtype),
        BufferDecl("query", ("T", num_heads, head_dim), dtype),
        BufferDecl("attn_out", ("T", query_width), dtype),
        BufferDecl("proj_out", ("T", hidden_size), dtype),
        BufferDecl("gate_up", ("T", 2 * intermediate_size), dtype),
        BufferDecl("mlp_act", ("T", intermediate_size), dtype),
        BufferDecl("mlp_out", ("T", hidden_size), dtype),
        BufferDecl("sampled_hidden", ("S", hidden_size), dtype),
        BufferDecl("logits", ("S", vocab_size), dtype),
    ]
    if is_mla:
        buffer_list.extend(
            (
                BufferDecl("q_full", ("T", num_heads * mla_q_head_dim), dtype),
                BufferDecl(
                    "kv_compressed",
                    ("T", geom.kv_lora_rank + geom.qk_rope_head_dim),
                    dtype,
                ),
            )
        )
        if geom.q_lora_rank > 0:
            buffer_list.append(BufferDecl("q_latent", ("T", geom.q_lora_rank), dtype))
        if mla_v_head_dim != head_dim:
            buffer_list.append(
                BufferDecl("attn_v", ("T", num_heads * mla_v_head_dim), dtype)
            )
    if geom.attn_output_gate:
        buffer_list.extend(
            (
                BufferDecl("q_gate", ("T", 2 * query_width), dtype),
                BufferDecl("q_only", ("T", query_width), dtype),
                BufferDecl("attn_gate", ("T", query_width), dtype),
                BufferDecl("kv_only", ("T", 2 * kv_width), dtype),
            )
        )
    if any(layer_has_shared.values()):
        buffer_list.extend(
            (
                BufferDecl("shared_gu", ("T", 2 * max_shared_inter), dtype),
                BufferDecl("shared_act", ("T", max_shared_inter), dtype),
                BufferDecl("shared_out", ("T", hidden_size), dtype),
            )
        )
        if any(layer_has_shared_gate.values()):
            buffer_list.append(BufferDecl("shared_gate", ("T", 1), dtype))
    buffers = tuple(buffer_list)

    def _norm_attrs() -> tuple[tuple[str, Any], ...]:
        if norm_op == "rms_norm" and offset_norm:
            return (("eps", geom.rms_norm_eps), ("offset", True))
        return (("eps", geom.rms_norm_eps),)

    def _norm_weights(base_name: str, has_bias: bool) -> tuple[str, ...]:
        if has_bias:
            return (f"{base_name}.weight", f"{base_name}.bias")
        return (f"{base_name}.weight",)

    def _act_attrs() -> tuple[tuple[str, Any], ...]:
        if act_op == "gelu_mul":
            return (("approximate", gelu_approx),)
        return ()

    def _build_calls(phase: str) -> tuple[ProgramCall, ...]:
        calls: list[ProgramCall] = [
            ProgramCall(
                op="embedding",
                inputs=("input_ids",),
                outputs=("hidden",),
                weights=("embed_tokens.weight",),
            )
        ]
        if geom.embedding_multiplier != 1.0:
            calls.append(
                ProgramCall(
                    op="scale",
                    inputs=("hidden",),
                    outputs=("hidden",),
                    attrs=(("factor", geom.embedding_multiplier),),
                )
            )
        for loop_idx in range(num_loops):
            layer_offset = loop_idx * num_layers
            for i in range(num_layers):
                lp = f"layers.{i}"
                logical_layer_idx = i + layer_offset
                calls.append(
                    ProgramCall(
                        op=norm_op,
                        inputs=("hidden",),
                        outputs=("normed",),
                        weights=_norm_weights(f"{lp}.input_layernorm", geom.norm_bias),
                        attrs=_norm_attrs(),
                    )
                )

                # Attention block: Hybrid GatedDeltaNet vs Full/Sliding Attention
                if i in gdn_layer_set:
                    calls.append(
                        ProgramCall(
                            op="gated_delta_net",
                            inputs=("normed",),
                            outputs=("proj_out",),
                            weights=(
                                f"{lp}.linear_attn.in_proj_qkvz.weight",
                                f"{lp}.linear_attn.in_proj_ba.weight",
                                f"{lp}.linear_attn.conv1d.weight",
                                f"{lp}.linear_attn.A_log",
                                f"{lp}.linear_attn.dt_bias",
                                f"{lp}.linear_attn.norm.weight",
                                f"{lp}.linear_attn.out_proj.weight",
                            ),
                            states=("gdn_state",),
                            attrs=(
                                ("layer_index", logical_layer_idx),
                                ("num_key_heads", geom.linear_num_key_heads),
                                ("num_value_heads", geom.linear_num_value_heads),
                                ("key_head_dim", geom.linear_key_head_dim),
                                ("value_head_dim", geom.linear_value_head_dim),
                                ("conv_kernel_dim", geom.linear_conv_kernel_dim),
                                ("eps", geom.rms_norm_eps),
                            ),
                        )
                    )
                else:
                    kv_layer_idx = logical_layer_idx
                    if is_mla:
                        if geom.q_lora_rank > 0:
                            calls.append(
                                ProgramCall(
                                    op="linear",
                                    inputs=("normed",),
                                    outputs=("q_latent",),
                                    weights=(f"{lp}.self_attn.q_a_proj.weight",),
                                )
                            )
                            calls.append(
                                ProgramCall(
                                    op="rms_norm",
                                    inputs=("q_latent",),
                                    outputs=("q_latent",),
                                    weights=(f"{lp}.self_attn.q_a_layernorm.weight",),
                                    attrs=(("eps", geom.rms_norm_eps),),
                                )
                            )
                            calls.append(
                                ProgramCall(
                                    op="linear",
                                    inputs=("q_latent",),
                                    outputs=("q_full",),
                                    weights=(f"{lp}.self_attn.q_b_proj.weight",),
                                )
                            )
                        else:
                            calls.append(
                                ProgramCall(
                                    op="linear",
                                    inputs=("normed",),
                                    outputs=("q_full",),
                                    weights=(f"{lp}.self_attn.q_proj.weight",),
                                )
                            )
                        calls.append(
                            ProgramCall(
                                op="linear",
                                inputs=("normed",),
                                outputs=("kv_compressed",),
                                weights=(f"{lp}.self_attn.kv_a_proj_with_mqa.weight",),
                            )
                        )
                        calls.append(
                            ProgramCall(
                                op="mla_rope_kv_write",
                                inputs=("q_full", "kv_compressed"),
                                outputs=("query",),
                                weights=(
                                    f"{lp}.self_attn.kv_a_layernorm.weight",
                                    f"{lp}.self_attn.kv_b_proj.weight",
                                ),
                                states=("kv_cache",),
                                attrs=(
                                    ("layer_index", kv_layer_idx),
                                    ("num_heads", num_heads),
                                    ("qk_nope_head_dim", geom.qk_nope_head_dim),
                                    ("qk_rope_head_dim", geom.qk_rope_head_dim),
                                    ("v_head_dim", mla_v_head_dim),
                                    ("cache_head_dim", head_dim),
                                    ("kv_lora_rank", geom.kv_lora_rank),
                                    ("eps", geom.rms_norm_eps),
                                ),
                            )
                        )
                    elif geom.attn_output_gate:
                        calls.append(
                            ProgramCall(
                                op="linear",
                                inputs=("normed",),
                                outputs=("q_gate",),
                                weights=(f"{lp}.self_attn.q_gate_proj.weight",),
                            )
                        )
                        calls.append(
                            ProgramCall(
                                op="split_half",
                                inputs=("q_gate",),
                                outputs=("q_only", "attn_gate"),
                            )
                        )
                        calls.append(
                            ProgramCall(
                                op="linear",
                                inputs=("normed",),
                                outputs=("kv_only",),
                                weights=(f"{lp}.self_attn.kv.weight",),
                            )
                        )
                        rope_weights = (
                            (
                                f"{lp}.self_attn.q_norm.weight",
                                f"{lp}.self_attn.k_norm.weight",
                            )
                            if geom.qk_norm
                            else ()
                        )
                        rope_attrs: list[tuple[str, Any]] = [
                            ("layer_index", kv_layer_idx),
                            ("num_heads", num_heads),
                            ("num_kv_heads", num_kv_heads),
                            ("head_dim", head_dim),
                            ("eps", geom.rms_norm_eps),
                        ]
                        if offset_norm and geom.qk_norm:
                            rope_attrs.append(("offset", True))
                        calls.append(
                            ProgramCall(
                                op="qkv_rope_kv_write",
                                inputs=("q_only", "kv_only"),
                                outputs=("query",),
                                weights=rope_weights,
                                states=("kv_cache",),
                                attrs=tuple(rope_attrs),
                            )
                        )
                    else:
                        qkv_weights = (
                            (f"{lp}.self_attn.qkv.weight", f"{lp}.self_attn.qkv.bias")
                            if geom.qkv_bias
                            else (f"{lp}.self_attn.qkv.weight",)
                        )
                        calls.append(
                            ProgramCall(
                                op="linear",
                                inputs=("normed",),
                                outputs=("qkv",),
                                weights=qkv_weights,
                            )
                        )
                        rope_weights = (
                            (
                                f"{lp}.self_attn.q_norm.weight",
                                f"{lp}.self_attn.k_norm.weight",
                            )
                            if geom.qk_norm
                            else ()
                        )
                        rope_attrs = [
                            ("layer_index", kv_layer_idx),
                            ("num_heads", num_heads),
                            ("num_kv_heads", num_kv_heads),
                            ("head_dim", head_dim),
                            ("eps", geom.rms_norm_eps),
                        ]
                        if offset_norm and geom.qk_norm:
                            rope_attrs.append(("offset", True))
                        if i in no_rope_set:
                            rope_attrs.append(("use_rope", False))
                            if geom.attn_temperature_tuning:
                                rope_attrs.append(("attn_temp_scale", geom.attn_scale))
                                rope_attrs.append(("attn_temp_floor", geom.floor_scale))
                        elif geom.qk_l2_norm:
                            rope_attrs.append(("qk_l2_norm", True))
                        calls.append(
                            ProgramCall(
                                op="qkv_rope_kv_write",
                                inputs=("qkv",),
                                outputs=("query",),
                                weights=rope_weights,
                                states=("kv_cache",),
                                attrs=tuple(rope_attrs),
                            )
                        )

                    attn_attrs: list[tuple[str, Any]] = [
                        ("layer_index", kv_layer_idx),
                        ("phase", phase),
                        ("num_heads", num_heads),
                        ("num_kv_heads", num_kv_heads),
                        ("head_dim", head_dim),
                    ]
                    layer_is_sliding = geom.sliding_window > 0 and (
                        not geom.layer_types
                        or (
                            i < len(geom.layer_types)
                            and geom.layer_types[i] == "sliding_attention"
                        )
                    )
                    if layer_is_sliding:
                        attn_attrs.append(("sliding_window", geom.sliding_window))
                    attn_weights = (
                        (f"{lp}.self_attn.sinks",) if geom.attention_sinks else ()
                    )
                    calls.append(
                        ProgramCall(
                            op="paged_attention",
                            inputs=("query",),
                            outputs=("attn_out",),
                            weights=attn_weights,
                            states=("kv_cache",),
                            attrs=tuple(attn_attrs),
                        )
                    )
                    o_input = "attn_out"
                    if is_mla and mla_v_head_dim != head_dim:
                        calls.append(
                            ProgramCall(
                                op="slice_last",
                                inputs=("attn_out",),
                                outputs=("attn_v",),
                                attrs=(
                                    ("num_heads", num_heads),
                                    ("head_dim", head_dim),
                                    ("keep_dim", mla_v_head_dim),
                                ),
                            )
                        )
                        o_input = "attn_v"
                    elif geom.attn_output_gate:
                        calls.append(
                            ProgramCall(
                                op="sigmoid_mul",
                                inputs=("attn_gate", "attn_out"),
                                outputs=("attn_out",),
                            )
                        )
                    o_weights = (
                        (f"{lp}.self_attn.o_proj.weight", f"{lp}.self_attn.o_proj.bias")
                        if geom.o_proj_bias
                        else (f"{lp}.self_attn.o_proj.weight",)
                    )
                    calls.append(
                        ProgramCall(
                            op="linear",
                            inputs=(o_input,),
                            outputs=("proj_out",),
                            weights=o_weights,
                        )
                    )

                # Residual + pre-MLP norm (parallel vs 4-norm sandwich vs standard pre-norm)
                if geom.parallel_attn_mlp:
                    # Both attention and MLP consume the same ``normed`` buffer.
                    pass
                elif geom.post_norm_sandwich:
                    calls.append(
                        ProgramCall(
                            op=norm_op,
                            inputs=("proj_out",),
                            outputs=("proj_out",),
                            weights=(f"{lp}.post_attention_layernorm.weight",),
                            attrs=_norm_attrs(),
                        )
                    )
                    calls.append(
                        ProgramCall(
                            op="residual_add",
                            inputs=("hidden", "proj_out"),
                            outputs=("hidden",),
                            attrs=(("scale", geom.residual_multiplier),),
                        )
                    )
                    calls.append(
                        ProgramCall(
                            op=norm_op,
                            inputs=("hidden",),
                            outputs=("normed",),
                            weights=(f"{lp}.pre_feedforward_layernorm.weight",),
                            attrs=_norm_attrs(),
                        )
                    )
                else:
                    calls.append(
                        ProgramCall(
                            op="residual_add",
                            inputs=("hidden", "proj_out"),
                            outputs=("hidden",),
                            attrs=(("scale", geom.residual_multiplier),),
                        )
                    )
                    calls.append(
                        ProgramCall(
                            op=norm_op,
                            inputs=("hidden",),
                            outputs=("normed",),
                            weights=_norm_weights(
                                f"{lp}.post_attention_layernorm", geom.norm_bias
                            ),
                            attrs=_norm_attrs(),
                        )
                    )

                # MLP / MoE block
                if geom.is_moe_layer(i):
                    moe_attrs: list[tuple[str, Any]] = [
                        ("top_k", experts_per_token),
                        ("norm_topk_prob", geom.norm_topk_prob),
                    ]
                    if geom.moe_scoring_func != "softmax":
                        moe_attrs.append(("scoring_func", geom.moe_scoring_func))
                    if geom.routed_scaling_factor != 1.0:
                        moe_attrs.append(
                            ("routed_scaling_factor", geom.routed_scaling_factor)
                        )
                    if geom.swiglu_limit > 0.0:
                        moe_attrs.append(("swiglu_limit", geom.swiglu_limit))
                        moe_attrs.append(("swiglu_alpha", geom.swiglu_alpha))
                    moe_weights: list[str] = [
                        f"{lp}.mlp.gate.weight",
                        f"{lp}.mlp.experts.gate_up.weight",
                        f"{lp}.mlp.experts.down.weight",
                    ]
                    if layer_has_score_bias.get(i):
                        moe_attrs.append(("has_score_bias", True))
                        moe_weights.append(
                            f"{lp}.mlp.gate.e_score_correction_bias"
                        )
                    if layer_has_router_bias.get(i):
                        moe_attrs.append(("has_router_bias", True))
                        moe_weights.append(f"{lp}.mlp.gate.bias")
                    if layer_has_expert_bias.get(i):
                        moe_attrs.append(("has_expert_bias", True))
                        moe_weights.extend(
                            (
                                f"{lp}.mlp.experts.gate_up.bias",
                                f"{lp}.mlp.experts.down.bias",
                            )
                        )
                    calls.append(
                        ProgramCall(
                            op="moe_ffn",
                            inputs=("normed",),
                            outputs=("mlp_out",),
                            weights=tuple(moe_weights),
                            attrs=tuple(moe_attrs),
                        )
                    )
                    if layer_has_shared.get(i):
                        calls.append(
                            ProgramCall(
                                op="linear",
                                inputs=("normed",),
                                outputs=("shared_gu",),
                                weights=(f"{lp}.mlp.shared_expert.gate_up.weight",),
                            )
                        )
                        calls.append(
                            ProgramCall(
                                op=act_op,
                                inputs=("shared_gu",),
                                outputs=("shared_act",),
                                attrs=_act_attrs(),
                            )
                        )
                        calls.append(
                            ProgramCall(
                                op="linear",
                                inputs=("shared_act",),
                                outputs=("shared_out",),
                                weights=(f"{lp}.mlp.shared_expert.down_proj.weight",),
                            )
                        )
                        if layer_has_shared_gate.get(i):
                            calls.append(
                                ProgramCall(
                                    op="linear",
                                    inputs=("normed",),
                                    outputs=("shared_gate",),
                                    weights=(f"{lp}.mlp.shared_expert_gate.weight",),
                                )
                            )
                            calls.append(
                                ProgramCall(
                                    op="sigmoid_mul",
                                    inputs=("shared_gate", "shared_out"),
                                    outputs=("shared_out",),
                                )
                            )
                        calls.append(
                            ProgramCall(
                                op="residual_add",
                                inputs=("mlp_out", "shared_out"),
                                outputs=("mlp_out",),
                                attrs=(("scale", 1.0),),
                            )
                        )
                elif not geom.mlp_gated:
                    fc1_w = (
                        (f"{lp}.mlp.fc1.weight", f"{lp}.mlp.fc1.bias")
                        if geom.mlp_bias
                        else (f"{lp}.mlp.fc1.weight",)
                    )
                    fc2_w = (
                        (f"{lp}.mlp.down_proj.weight", f"{lp}.mlp.down_proj.bias")
                        if geom.mlp_bias
                        else (f"{lp}.mlp.down_proj.weight",)
                    )
                    calls.append(
                        ProgramCall(
                            op="linear",
                            inputs=("normed",),
                            outputs=("mlp_act",),
                            weights=fc1_w,
                        )
                    )
                    calls.append(
                        ProgramCall(
                            op="activation",
                            inputs=("mlp_act",),
                            outputs=("mlp_act",),
                            attrs=(("kind", geom.hidden_act),),
                        )
                    )
                    calls.append(
                        ProgramCall(
                            op="linear",
                            inputs=("mlp_act",),
                            outputs=("mlp_out",),
                            weights=fc2_w,
                        )
                    )
                else:
                    gu_w = (
                        (f"{lp}.mlp.gate_up.weight", f"{lp}.mlp.gate_up.bias")
                        if geom.mlp_bias
                        else (f"{lp}.mlp.gate_up.weight",)
                    )
                    dn_w = (
                        (f"{lp}.mlp.down_proj.weight", f"{lp}.mlp.down_proj.bias")
                        if geom.mlp_bias
                        else (f"{lp}.mlp.down_proj.weight",)
                    )
                    calls.append(
                        ProgramCall(
                            op="linear",
                            inputs=("normed",),
                            outputs=("gate_up",),
                            weights=gu_w,
                        )
                    )
                    calls.append(
                        ProgramCall(
                            op=act_op,
                            inputs=("gate_up",),
                            outputs=("mlp_act",),
                            attrs=_act_attrs(),
                        )
                    )
                    calls.append(
                        ProgramCall(
                            op="linear",
                            inputs=("mlp_act",),
                            outputs=("mlp_out",),
                            weights=dn_w,
                        )
                    )

                if geom.post_norm_sandwich:
                    calls.append(
                        ProgramCall(
                            op=norm_op,
                            inputs=("mlp_out",),
                            outputs=("mlp_out",),
                            weights=(f"{lp}.post_feedforward_layernorm.weight",),
                            attrs=_norm_attrs(),
                        )
                    )
                if geom.parallel_attn_mlp:
                    calls.append(
                        ProgramCall(
                            op="residual_add",
                            inputs=("hidden", "proj_out"),
                            outputs=("hidden",),
                            attrs=(("scale", geom.residual_multiplier),),
                        )
                    )
                calls.append(
                    ProgramCall(
                        op="residual_add",
                        inputs=("hidden", "mlp_out"),
                        outputs=("hidden",),
                        attrs=(("scale", geom.residual_multiplier),),
                    )
                )
            if num_loops > 1 and not skip_loop_final_norm:
                calls.append(
                    ProgramCall(
                        op=norm_op,
                        inputs=("hidden",),
                        outputs=("hidden",),
                        weights=_norm_weights("norm", bool(final_norm_bias_key)),
                        attrs=_norm_attrs(),
                    )
                )

        if num_loops == 1 or skip_loop_final_norm:
            calls.append(
                ProgramCall(
                    op=norm_op,
                    inputs=("hidden",),
                    outputs=("normed",),
                    weights=_norm_weights("norm", bool(final_norm_bias_key)),
                    attrs=_norm_attrs(),
                )
            )
            final_hidden_buf = "normed"
        else:
            final_hidden_buf = "hidden"
        if post_norm_kernel:
            calls.append(
                ProgramCall(
                    op="custom_kernel",
                    inputs=(final_hidden_buf,),
                    outputs=(final_hidden_buf,),
                    kernel=post_norm_kernel,
                )
            )
        calls.append(
            ProgramCall(
                op="sample_gather",
                inputs=(final_hidden_buf,),
                outputs=("sampled_hidden",),
            )
        )
        calls.append(
            ProgramCall(
                op="linear",
                inputs=("sampled_hidden",),
                outputs=("logits",),
                weights=("lm_head.weight",),
            )
        )
        if geom.logit_scale != 1.0:
            calls.append(
                ProgramCall(
                    op="scale",
                    inputs=("logits",),
                    outputs=("logits",),
                    attrs=(("factor", geom.logit_scale),),
                )
            )
        if geom.final_logit_softcapping > 0.0:
            calls.append(
                ProgramCall(
                    op="softcap",
                    inputs=("logits",),
                    outputs=("logits",),
                    attrs=(("cap", geom.final_logit_softcapping),),
                )
            )
        return _fuse_residual_rms_norm(tuple(calls))

    programs = (
        ProgramDecl(
            name="prefill",
            inputs=("input_ids",),
            outputs=("logits",),
            calls=_build_calls("prefill"),
        ),
        ProgramDecl(
            name="decode",
            inputs=("input_ids",),
            outputs=("logits",),
            calls=_build_calls("decode"),
        ),
    )

    tp_facts = (
        hidden_size,
        num_heads,
        num_kv_heads,
        head_dim,
        vocab_size,
        intermediate_size,
    )
    tp_degrees = tuple(
        d for d in (1, 2, 4, 8) if all(val % d == 0 for val in tp_facts)
    ) or (1,)

    return ModelPackageManifest.create(
        metadata=metadata,
        weights=tuple(weights),
        states=states,
        buffers=buffers,
        programs=programs,
        kernels=kernels,
        parallelism=ParallelismDecl(supported_tp_degrees=tp_degrees),
    )


def compile_checkpoint_to_manifest(
    model_path: str | Path,
    *,
    output_path: str | Path | None = None,
    dtype: str = "bfloat16",
    kernels: tuple[KernelArtifactDecl, ...] = (),
    post_norm_kernel: str = "",
    write: bool = True,
) -> tuple[ModelPackageManifest, Path | None]:
    """Read ``config.json`` + safetensors headers and emit a sealed ``manifest.json``."""

    root = Path(model_path)
    config_file = root / "config.json" if root.is_dir() else root
    try:
        payload = json.loads(config_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestError(
            f"cannot read config.json from {config_file}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise ManifestError("config.json must be a JSON object")
    shapes = read_safetensors_shapes(root) if root.is_dir() else {}
    manifest = compile_hf_config_to_manifest(
        payload,
        dtype=dtype,
        kernels=kernels,
        post_norm_kernel=post_norm_kernel,
        tensor_shapes=shapes,
    )
    if not write:
        return manifest, None
    target = (
        Path(output_path)
        if output_path is not None
        else (
            root / "manifest.json"
            if root.is_dir()
            else root.with_name("manifest.json")
        )
    )
    written = manifest.save(target)
    return manifest, written


def _fuse_residual_rms_norm(
    calls: tuple[ProgramCall, ...],
) -> tuple[ProgramCall, ...]:
    """Peephole IR pass: fuse ``residual_add(scale=1.0) + rms_norm(offset=False)``."""

    fused: list[ProgramCall] = []
    i = 0
    n = len(calls)
    while i < n:
        cur = calls[i]
        if i + 1 < n and cur.op == "residual_add" and calls[i + 1].op == "rms_norm":
            nxt = calls[i + 1]
            cur_attrs = cur.attr_dict()
            nxt_attrs = nxt.attr_dict()
            if (
                float(cur_attrs.get("scale", 1.0)) == 1.0
                and not bool(nxt_attrs.get("offset", False))
                and len(cur.inputs) == 2
                and len(cur.outputs) == 1
                and len(nxt.inputs) == 1
                and len(nxt.outputs) == 1
                and cur.outputs[0] == nxt.inputs[0]
            ):
                res_buf, delta_buf = cur.inputs
                out_res = cur.outputs[0]
                out_norm = nxt.outputs[0]
                if out_norm != out_res:
                    fused.append(
                        ProgramCall(
                            op="fused_add_rms_norm",
                            inputs=(delta_buf, res_buf),
                            outputs=(out_norm, out_res),
                            weights=nxt.weights,
                            attrs=nxt.attrs,
                        )
                    )
                    i += 2
                    continue
        fused.append(cur)
        i += 1
    return tuple(fused)


def try_compile_day0_manifest(
    model_path: str | Path,
    *,
    dtype: str = "bfloat16",
) -> ModelPackageManifest | None:
    """Attempt zero-step Day-0 in-memory compilation & full header verification.

    Only succeeds when ``model_path`` is a checkpoint directory containing both
    ``config.json`` and ``.safetensors`` shards whose headers match 100% of the
    synthesized manifest weight sources. Never writes to disk.
    """

    from megainfer.manifest.verify import verify_manifest

    root = Path(model_path)
    if not root.is_dir() or not (root / "config.json").is_file():
        return None
    shapes = read_safetensors_shapes(root)
    if not shapes:
        return None
    try:
        manifest, _ = compile_checkpoint_to_manifest(
            root, dtype=dtype, write=False
        )
        verified, report = verify_manifest(manifest, root, check_weights=True)
    except ManifestError:
        return None
    return verified if report.ok else None


__all__ = [
    "compile_checkpoint_to_manifest",
    "compile_hf_config_to_manifest",
    "read_safetensors_shapes",
    "try_compile_day0_manifest",
]
