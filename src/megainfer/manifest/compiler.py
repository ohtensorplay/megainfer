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
from dataclasses import replace
from pathlib import Path
from typing import Any

from mega_spec.geometry import (
    CausalLMGeometry,
    GeometryError,
    normalize_quantized_shapes,
    prefix_ancestors,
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
    ReadoutHeadDecl,
    StateDecl,
    WeightDecl,
)


_EXCLUDED_AUX_KEY_TOKENS: tuple[str, ...] = (
    "visual.",
    "vision_tower.",
    "vision_model.",
    "vision_encoder.",
    "vision.",
    "multi_modal_projector.",
    "mm_projector.",
    "vision_projector.",
    "embed_vision.",
    "audio_tower.",
    "audio_encoder.",
    "audio_model.",
    "audio.",
    "audio_projector.",
    "embed_audio.",
    "mtp.",
    "draft_",
    "embed_tokens.",
    "tok_embeddings.",
    "wte.",
    "word_embeddings.",
    "embed_in.",
    "lm_head.",
)
_MLP_IN_NAMES: tuple[str, ...] = ("in_proj", "fc1", "dense", "linear1", "w1", "0")
_MLP_OUT_NAMES: tuple[str, ...] = ("out_proj", "fc2", "proj", "linear2", "w2", "2")
_HEAD_NORM_NAMES: tuple[str, ...] = ("norm", "layernorm", "layer_norm", "ln", "rms_norm")
_MAX_READOUT_SLOTS = 32


def _canonical_head_name(module_prefix: str, existing: set[str]) -> str:
    """Derive a clean, unique canonical head name from a safetensors module prefix."""

    cand = module_prefix
    for strip_prefix in ("model.model.", "model."):
        if cand.startswith(strip_prefix) and len(cand) > len(strip_prefix):
            cand = cand[len(strip_prefix) :]
            break
    if cand and cand not in existing:
        return cand
    if module_prefix not in existing:
        return module_prefix
    idx = 2
    while f"{cand}_{idx}" in existing:
        idx += 1
    return f"{cand}_{idx}"


def _discover_aux_readout_heads(
    shapes: Mapping[str, tuple[int, ...]],
    *,
    hidden_size: int,
    backbone_prefix: str,
    layer_container: str,
    consumed_sources: set[str],
    default_act: str = "silu",
) -> list[dict[str, Any]]:
    """Auto-discover standalone linear and 2-layer MLP readout heads from headers.

    Covers classification/decision/reward/reranker linear heads (``score``,
    ``classifier``, ``value_head``) and single/multi-slot MLP heads
    (``norm -> reshape_slots -> in_proj -> act -> out_proj``) with zero
    hardcoded ``model_type`` or head names.
    """

    if not shapes or hidden_size <= 0:
        return []
    layer_prefix = f"{backbone_prefix}{layer_container}."

    def _is_candidate_key(key: str) -> bool:
        if key in consumed_sources:
            return False
        if key.startswith(layer_prefix):
            return False
        if key.endswith(("_scale_inv", "_packed", "_scale")):
            return False
        low = key.lower()
        for tok in _EXCLUDED_AUX_KEY_TOKENS:
            if low.startswith(tok) or f".{tok}" in low:
                return False
        return True

    candidate_keys = sorted(k for k in shapes if _is_candidate_key(k))
    if not candidate_keys:
        return []
    cand_set = set(candidate_keys)
    claimed: set[str] = set()
    used_names: set[str] = set()
    discovered: list[dict[str, Any]] = []

    # 1. Discover 2-layer MLP readout heads: [norm] -> [reshape_slots] -> in_proj -> act -> out_proj
    mlp_modules: set[str] = set()
    for key in candidate_keys:
        if not key.endswith(".weight"):
            continue
        stem = key[: -len(".weight")]
        if "." not in stem:
            continue
        mod, sub = stem.rsplit(".", 1)
        if sub in _MLP_IN_NAMES:
            mlp_modules.add(mod)

    for mod in sorted(mlp_modules):
        in_name = next(
            (
                n
                for n in _MLP_IN_NAMES
                if f"{mod}.{n}.weight" in cand_set
                and f"{mod}.{n}.weight" not in claimed
                and len(shapes[f"{mod}.{n}.weight"]) == 2
            ),
            None,
        )
        if in_name is None:
            continue
        in_w_key = f"{mod}.{in_name}.weight"
        mid_dim, in_dim = shapes[in_w_key]
        if in_dim < hidden_size or (in_dim % hidden_size) != 0:
            continue
        slots = in_dim // hidden_size
        if slots <= 0 or slots > _MAX_READOUT_SLOTS:
            continue

        out_name = next(
            (
                n
                for n in _MLP_OUT_NAMES
                if n != in_name
                and f"{mod}.{n}.weight" in cand_set
                and f"{mod}.{n}.weight" not in claimed
                and len(shapes[f"{mod}.{n}.weight"]) == 2
                and shapes[f"{mod}.{n}.weight"][1] == mid_dim
            ),
            None,
        )
        if out_name is None:
            continue
        out_w_key = f"{mod}.{out_name}.weight"
        out_dim = int(shapes[out_w_key][0])
        in_b_key = f"{mod}.{in_name}.bias"
        if in_b_key not in cand_set or shapes.get(in_b_key) != (mid_dim,):
            in_b_key = ""
        out_b_key = f"{mod}.{out_name}.bias"
        if out_b_key not in cand_set or shapes.get(out_b_key) != (out_dim,):
            out_b_key = ""

        norm_w_key = ""
        norm_b_key = ""
        norm_type = ""
        norm_after_reshape = False
        for nn_name in _HEAD_NORM_NAMES:
            cand_nw = f"{mod}.{nn_name}.weight"
            if cand_nw in cand_set and cand_nw not in claimed and len(shapes[cand_nw]) == 1:
                ndim = int(shapes[cand_nw][0])
                if ndim == hidden_size or ndim == in_dim:
                    norm_w_key = cand_nw
                    norm_after_reshape = ndim == in_dim and slots > 1
                    cand_nb = f"{mod}.{nn_name}.bias"
                    if cand_nb in cand_set and shapes.get(cand_nb) == (ndim,):
                        norm_b_key = cand_nb
                        norm_type = "layer_norm"
                    else:
                        norm_type = "rms_norm"
                    break

        head_name = _canonical_head_name(mod, used_names)
        used_names.add(head_name)
        for k in (in_w_key, in_b_key, out_w_key, out_b_key, norm_w_key, norm_b_key):
            if k:
                claimed.add(k)
        discovered.append(
            {
                "name": head_name,
                "kind": "mlp",
                "slots": int(slots),
                "in_dim": int(in_dim),
                "mid_dim": int(mid_dim),
                "out_dim": int(out_dim),
                "in_w": in_w_key,
                "in_b": in_b_key,
                "out_w": out_w_key,
                "out_b": out_b_key,
                "norm_w": norm_w_key,
                "norm_b": norm_b_key,
                "norm_type": norm_type,
                "norm_after_reshape": norm_after_reshape,
                "activation": default_act,
            }
        )

    # 2. Discover standalone linear readout heads: <mod>.weight [out_dim, hidden_size]
    for key in candidate_keys:
        if key in claimed or not key.endswith(".weight"):
            continue
        shape = shapes[key]
        if len(shape) != 2 or int(shape[1]) != hidden_size:
            continue
        mod = key[: -len(".weight")]
        out_dim = int(shape[0])
        b_key = f"{mod}.bias"
        if b_key not in cand_set or shapes.get(b_key) != (out_dim,):
            b_key = ""
        head_name = _canonical_head_name(mod, used_names)
        used_names.add(head_name)
        claimed.add(key)
        if b_key:
            claimed.add(b_key)
        discovered.append(
            {
                "name": head_name,
                "kind": "linear",
                "slots": 1,
                "in_dim": hidden_size,
                "mid_dim": 0,
                "out_dim": out_dim,
                "w": key,
                "b": b_key,
            }
        )

    discovered.sort(key=lambda h: h["name"])
    return discovered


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
    is_causal: bool | None = None,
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
    effective_is_causal = geom.is_causal if is_causal is None else bool(is_causal)

    architectures = config.get("architectures") or unwrapped.get("architectures") or ()
    if isinstance(architectures, (list, tuple)) and architectures:
        architecture = str(architectures[0])
    else:
        architecture = f"{geom.model_type.title().replace('_', '')}ForCausalLM"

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

    lm_head_candidates = tuple(
        dict.fromkeys(
            [f"{anc}lm_head.weight" for anc in prefix_ancestors(prefix)]
            + [
                "lm_head.weight",
                "language_model.lm_head.weight",
                "output.weight",
                "embed_out.weight",
            ]
        )
    )
    found_lm_head = next((k for k in lm_head_candidates if k in shapes), None)
    tie_embeddings = geom.tie_word_embeddings
    lm_head_key = found_lm_head or "lm_head.weight"
    lm_head_bias_key = ""
    if found_lm_head is not None and len(shapes[found_lm_head]) == 2:
        has_lm_head = True
        lm_head_out_features = int(shapes[found_lm_head][0])
        if lm_head_out_features != geom.vocab_size:
            tie_embeddings = False
        cand_lm_b = found_lm_head[: -len(".weight")] + ".bias"
        if cand_lm_b in shapes and shapes[cand_lm_b] == (lm_head_out_features,):
            lm_head_bias_key = cand_lm_b
    elif tie_embeddings or not shapes:
        has_lm_head = True
        lm_head_out_features = geom.vocab_size
    else:
        has_lm_head = False
        lm_head_out_features = 0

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
        if geom.hidden_act in {"gelu_tanh", "gelu_new", "gelu_fast"} or (
            geom.hidden_act.startswith("gelu") and "tanh" in geom.hidden_act
        )
        else "none"
    )
    is_mla = geom.is_mla
    mla_q_head_dim = geom.mla_q_head_dim if is_mla else head_dim
    mla_v_head_dim = geom.effective_v_head_dim if is_mla else head_dim
    o_proj_in_width = (
        num_heads * mla_v_head_dim if is_mla else query_width
    )
    hc_count = geom.hc_count
    has_hc = hc_count > 1
    hc_dim = hc_count * hidden_size
    hc_lowrank = geom.hc_lowrank
    ple_layer_set = frozenset(
        lid - 1 for lid in geom.ple_layer_ids if 1 <= lid <= num_layers
    )
    has_indexer = geom.indexer_n_heads > 0 and geom.indexer_head_dim > 0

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
        gdn_output_gate_type=geom.gdn_output_gate_type,
        hc_count=hc_count,
        hc_lowrank=hc_lowrank,
        ple_layer_ids=geom.ple_layer_ids,
        ple_embed_dim=geom.ple_embed_dim,
        ple_conv_kernel_size=geom.ple_conv_kernel_size,
        ngram_size=geom.ngram_size,
        heads_per_ngram=geom.heads_per_ngram,
        split_ngram_parts=geom.split_ngram_parts,
        eos_token_id=geom.eos_token_id,
        indexer_n_heads=geom.indexer_n_heads,
        indexer_kv_heads=geom.indexer_kv_heads,
        indexer_head_dim=geom.indexer_head_dim,
        indexer_budget=geom.indexer_budget,
        indexer_compress_ratio=geom.indexer_compress_ratio,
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
        num_expert_groups=geom.num_expert_groups,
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
    ]
    if has_hc:
        hc_head_norm_src = f"{prefix}hyper_connection_mixer.hc_norm.weight"
        hc_head_norm_shape = (
            tuple(shapes[hc_head_norm_src])
            if hc_head_norm_src in shapes
            else (hc_dim,)
        )
        weights.extend(
            (
                WeightDecl(
                    name="hyper_connection_mixer.hc_norm.weight",
                    shape=hc_head_norm_shape,
                    dtype=dtype,
                    sources=(hc_head_norm_src,),
                ),
                WeightDecl(
                    name="hyper_connection_mixer.input_mix_weight_down.weight",
                    shape=(hc_lowrank, hc_dim),
                    dtype=dtype,
                    sources=(
                        f"{prefix}hyper_connection_mixer.input_mix_weight_down.weight",
                    ),
                ),
                WeightDecl(
                    name="hyper_connection_mixer.input_mix_weight_up.weight",
                    shape=(hc_dim, hc_lowrank),
                    dtype=dtype,
                    sources=(
                        f"{prefix}hyper_connection_mixer.input_mix_weight_up.weight",
                    ),
                ),
            )
        )
    else:
        weights.append(
            WeightDecl(
                name="norm.weight",
                shape=(hidden_size,),
                dtype=dtype,
                sources=(final_norm_key,),
            )
        )
        if final_norm_bias_key:
            weights.append(
                WeightDecl(
                    name="norm.bias",
                    shape=(hidden_size,),
                    dtype=dtype,
                    sources=(final_norm_bias_key,),
                )
            )
    if has_lm_head:
        if tie_embeddings and lm_head_out_features == vocab_size:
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
                    shape=(lm_head_out_features, hidden_size),
                    dtype=dtype,
                    sources=(lm_head_key,),
                )
            )
            if lm_head_bias_key:
                weights.append(
                    WeightDecl(
                        name="lm_head.bias",
                        shape=(lm_head_out_features,),
                        dtype=dtype,
                        sources=(lm_head_bias_key,),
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
    layer_has_indexer: dict[int, bool] = {}
    no_rope_set = frozenset(geom.no_rope_layers)
    max_shared_inter = geom.shared_expert_intermediate_size

    for i in range(num_layers):
        lp = f"layers.{i}"
        hp = f"{prefix}{container}.{i}"

        # LayerNorms vs Hyper-Connections
        if has_hc:
            for hc_sub in ("attn_hyper_connection", "mlp_hyper_connection"):
                hc_norm_src = f"{hp}.{hc_sub}.hc_norm.weight"
                hc_norm_shape = (
                    tuple(shapes[hc_norm_src])
                    if hc_norm_src in shapes
                    else (hc_dim,)
                )
                weights.extend(
                    (
                        WeightDecl(
                            name=f"{lp}.{hc_sub}.hc_norm.weight",
                            shape=hc_norm_shape,
                            dtype=dtype,
                            sources=(hc_norm_src,),
                        ),
                        WeightDecl(
                            name=f"{lp}.{hc_sub}.input_mix_weight_down.weight",
                            shape=(hc_lowrank, hc_dim),
                            dtype=dtype,
                            sources=(f"{hp}.{hc_sub}.input_mix_weight_down.weight",),
                        ),
                        WeightDecl(
                            name=f"{lp}.{hc_sub}.input_mix_weight_up.weight",
                            shape=(hc_dim, hc_lowrank),
                            dtype=dtype,
                            sources=(f"{hp}.{hc_sub}.input_mix_weight_up.weight",),
                        ),
                        WeightDecl(
                            name=f"{lp}.{hc_sub}.block_inject_weight.weight",
                            shape=(hc_count, hc_dim),
                            dtype=dtype,
                            sources=(f"{hp}.{hc_sub}.block_inject_weight.weight",),
                        ),
                    )
                )
        else:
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
                pre_ff_src = (
                    f"{hp}.pre_mlp_layernorm.weight"
                    if f"{hp}.pre_mlp_layernorm.weight" in shapes
                    else f"{hp}.pre_feedforward_layernorm.weight"
                )
                post_ff_src = (
                    f"{hp}.post_mlp_layernorm.weight"
                    if f"{hp}.post_mlp_layernorm.weight" in shapes
                    else f"{hp}.post_feedforward_layernorm.weight"
                )
                weights.extend(
                    (
                        WeightDecl(
                            name=f"{lp}.pre_feedforward_layernorm.weight",
                            shape=(hidden_size,),
                            dtype=dtype,
                            sources=(pre_ff_src,),
                        ),
                        WeightDecl(
                            name=f"{lp}.post_feedforward_layernorm.weight",
                            shape=(hidden_size,),
                            dtype=dtype,
                            sources=(post_ff_src,),
                        ),
                    )
                )

        # Per-Layer N-gram Embedding (PLE / Engram) GPU projection weights
        # (Large sharded N-gram table stays CPU-resident in the runtime.)
        if i in ple_layer_set:
            ple_key_src = f"{hp}.ple.key_proj.weight"
            ple_in_dim = (
                int(shapes[ple_key_src][1])
                if ple_key_src in shapes and len(shapes[ple_key_src]) == 2
                else (geom.ple_embed_dim or hidden_size)
            )
            ple_conv_src = f"{hp}.ple.conv1d.weight"
            ple_conv_shape = (
                tuple(shapes[ple_conv_src])
                if ple_conv_src in shapes
                else (hc_dim, 1, max(1, geom.ple_conv_kernel_size))
            )
            weights.extend(
                (
                    WeightDecl(
                        name=f"{lp}.ple.key_proj.weight",
                        shape=(hc_dim, ple_in_dim),
                        dtype=dtype,
                        sources=(ple_key_src,),
                    ),
                    WeightDecl(
                        name=f"{lp}.ple.value_proj.weight",
                        shape=(hidden_size, ple_in_dim),
                        dtype=dtype,
                        sources=(f"{hp}.ple.value_proj.weight",),
                    ),
                    WeightDecl(
                        name=f"{lp}.ple.norm_key.weight",
                        shape=tuple(shapes[f"{hp}.ple.norm_key.weight"])
                        if f"{hp}.ple.norm_key.weight" in shapes
                        else (hc_dim,),
                        dtype=dtype,
                        sources=(f"{hp}.ple.norm_key.weight",),
                    ),
                    WeightDecl(
                        name=f"{lp}.ple.norm_query.weight",
                        shape=tuple(shapes[f"{hp}.ple.norm_query.weight"])
                        if f"{hp}.ple.norm_query.weight" in shapes
                        else (hc_dim,),
                        dtype=dtype,
                        sources=(f"{hp}.ple.norm_query.weight",),
                    ),
                    WeightDecl(
                        name=f"{lp}.ple.norm_conv.weight",
                        shape=tuple(shapes[f"{hp}.ple.norm_conv.weight"])
                        if f"{hp}.ple.norm_conv.weight" in shapes
                        else (hc_dim,),
                        dtype=dtype,
                        sources=(f"{hp}.ple.norm_conv.weight",),
                    ),
                    WeightDecl(
                        name=f"{lp}.ple.conv1d.weight",
                        shape=ple_conv_shape,
                        dtype=dtype,
                        sources=(ple_conv_src,),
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
            q_gate_src = (
                f"{hp}.self_attn.q_gate_proj.weight"
                if f"{hp}.self_attn.q_gate_proj.weight" in shapes
                else f"{hp}.self_attn.q_proj.weight"
            )
            weights.extend(
                (
                    WeightDecl(
                        name=f"{lp}.self_attn.q_gate_proj.weight",
                        shape=(2 * query_width, hidden_size),
                        dtype=dtype,
                        sources=(q_gate_src,),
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
            idx_qk_src = f"{hp}.self_attn.indexer.index_qk_proj.weight"
            if has_indexer and (not shapes or idx_qk_src in shapes):
                layer_has_indexer[i] = True
                idx_total_heads = geom.indexer_n_heads + geom.indexer_kv_heads
                weights.extend(
                    (
                        WeightDecl(
                            name=f"{lp}.self_attn.indexer.index_qk_proj.weight",
                            shape=(
                                idx_total_heads * geom.indexer_head_dim,
                                hidden_size,
                            ),
                            dtype=dtype,
                            sources=(idx_qk_src,),
                        ),
                        WeightDecl(
                            name=f"{lp}.self_attn.indexer.q_layernorm.weight",
                            shape=(geom.indexer_head_dim,),
                            dtype=dtype,
                            sources=(f"{hp}.self_attn.indexer.q_layernorm.weight",),
                        ),
                        WeightDecl(
                            name=f"{lp}.self_attn.indexer.k_layernorm.weight",
                            shape=(geom.indexer_head_dim,),
                            dtype=dtype,
                            sources=(f"{hp}.self_attn.indexer.k_layernorm.weight",),
                        ),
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

    # Discover auxiliary linear & MLP readout heads from remaining checkpoint headers.
    consumed_sources = {
        src for w in weights if w.transform != "alias" for src in w.sources
    }
    aux_heads = _discover_aux_readout_heads(
        shapes,
        hidden_size=hidden_size,
        backbone_prefix=prefix,
        layer_container=container,
        consumed_sources=consumed_sources,
        default_act=(
            "gelu_tanh"
            if (geom.hidden_act.startswith("gelu") and "tanh" in geom.hidden_act)
            else (
                geom.hidden_act
                if geom.hidden_act in {"silu", "gelu", "gelu_tanh", "relu", "tanh"}
                else "silu"
            )
        ),
    )

    is_non_vocab_lm_head = has_lm_head and lm_head_out_features != vocab_size
    if (
        effective_is_causal
        and has_lm_head
        and not is_non_vocab_lm_head
        and not aux_heads
    ):
        execution_mode = "causal_lm"
    elif has_lm_head or aux_heads:
        execution_mode = "readout"
    else:
        execution_mode = "encode"

    metadata = replace(
        metadata,
        is_causal=effective_is_causal,
        execution_mode=execution_mode,
        lm_head_out_features=lm_head_out_features if has_lm_head else 0,
    )

    primary_aux_linear: dict[str, Any] | None = (
        None
        if has_lm_head
        else next(
            (h for h in aux_heads if h["kind"] == "linear" and h["slots"] == 1),
            None,
        )
    )
    primary_out_dim = (
        lm_head_out_features
        if has_lm_head
        else (primary_aux_linear["out_dim"] if primary_aux_linear is not None else 0)
    )

    readout_head_decls: list[ReadoutHeadDecl] = []
    head_buffers: list[BufferDecl] = []
    head_programs: list[ProgramDecl] = []
    if execution_mode != "causal_lm" and (has_lm_head or aux_heads):
        head_buffers.append(BufferDecl("head_in", ("N", hidden_size), dtype))
    if execution_mode != "causal_lm" and has_lm_head:
        lm_w_tuple: tuple[str, ...] = (
            ("lm_head.weight", "lm_head.bias")
            if lm_head_bias_key
            else ("lm_head.weight",)
        )
        head_buffers.append(
            BufferDecl("head.lm_head", ("N", lm_head_out_features), dtype)
        )
        lm_head_calls: list[ProgramCall] = [
            ProgramCall(
                op="linear",
                inputs=("head_in",),
                outputs=("head.lm_head",),
                weights=lm_w_tuple,
            )
        ]
        if geom.logit_scale != 1.0:
            lm_head_calls.append(
                ProgramCall(
                    op="scale",
                    inputs=("head.lm_head",),
                    outputs=("head.lm_head",),
                    attrs=(("factor", geom.logit_scale),),
                )
            )
        if geom.final_logit_softcapping > 0.0:
            lm_head_calls.append(
                ProgramCall(
                    op="softcap",
                    inputs=("head.lm_head",),
                    outputs=("head.lm_head",),
                    attrs=(("cap", geom.final_logit_softcapping),),
                )
            )
        head_programs.append(
            ProgramDecl(
                name="head.lm_head",
                inputs=("head_in",),
                outputs=("head.lm_head",),
                calls=tuple(lm_head_calls),
            )
        )
        readout_head_decls.append(
            ReadoutHeadDecl(
                name="lm_head",
                kind="linear",
                program="head.lm_head",
                out_features=lm_head_out_features,
                slots=1,
            )
        )

    for h in aux_heads:
        hname = str(h["name"])
        out_buf = f"head.{hname}"
        if h["kind"] == "linear":
            w_name = f"heads.{hname}.weight"
            weights.append(
                WeightDecl(
                    name=w_name,
                    shape=(h["out_dim"], hidden_size),
                    dtype=dtype,
                    sources=(h["w"],),
                )
            )
            w_tuple: tuple[str, ...] = (w_name,)
            if h["b"]:
                b_name = f"heads.{hname}.bias"
                weights.append(
                    WeightDecl(
                        name=b_name,
                        shape=(h["out_dim"],),
                        dtype=dtype,
                        sources=(h["b"],),
                    )
                )
                w_tuple = (w_name, b_name)
            head_buffers.append(BufferDecl(out_buf, ("N", h["out_dim"]), dtype))
            head_programs.append(
                ProgramDecl(
                    name=out_buf,
                    inputs=("head_in",),
                    outputs=(out_buf,),
                    calls=(
                        ProgramCall(
                            op="linear",
                            inputs=("head_in",),
                            outputs=(out_buf,),
                            weights=w_tuple,
                        ),
                    ),
                )
            )
            readout_head_decls.append(
                ReadoutHeadDecl(
                    name=hname,
                    kind="linear",
                    program=out_buf,
                    out_features=h["out_dim"],
                    slots=1,
                )
            )
        else:
            # 2-layer MLP readout head: [norm] -> [reshape_slots] -> in_proj -> act -> out_proj
            slots = int(h["slots"])
            in_dim = int(h["in_dim"])
            mid_dim = int(h["mid_dim"])
            out_dim = int(h["out_dim"])
            h_calls: list[ProgramCall] = []
            cur_buf = "head_in"
            norm_type = str(h["norm_type"])
            norm_after_reshape = bool(h["norm_after_reshape"])
            norm_w_tuple: tuple[str, ...] = ()
            if h["norm_w"]:
                norm_dim = in_dim if norm_after_reshape else hidden_size
                nw_name = f"heads.{hname}.norm.weight"
                weights.append(
                    WeightDecl(
                        name=nw_name,
                        shape=(norm_dim,),
                        dtype=dtype,
                        sources=(h["norm_w"],),
                    )
                )
                if h["norm_b"]:
                    nb_name = f"heads.{hname}.norm.bias"
                    weights.append(
                        WeightDecl(
                            name=nb_name,
                            shape=(norm_dim,),
                            dtype=dtype,
                            sources=(h["norm_b"],),
                        )
                    )
                    norm_w_tuple = (nw_name, nb_name)
                else:
                    norm_w_tuple = (nw_name,)
                head_buffers.append(
                    BufferDecl(f"{out_buf}.norm", ("N", norm_dim), dtype)
                )

            def _emit_head_norm(inp: str) -> str:
                norm_buf = f"{out_buf}.norm"
                eps_val = 1e-5 if norm_type == "layer_norm" else geom.rms_norm_eps
                h_calls.append(
                    ProgramCall(
                        op="layer_norm" if norm_type == "layer_norm" else "rms_norm",
                        inputs=(inp,),
                        outputs=(norm_buf,),
                        weights=norm_w_tuple,
                        attrs=(("eps", eps_val),),
                    )
                )
                return norm_buf

            if h["norm_w"] and not norm_after_reshape:
                cur_buf = _emit_head_norm(cur_buf)
            if slots > 1:
                slots_buf = f"{out_buf}.slots"
                head_buffers.append(BufferDecl(slots_buf, ("M", in_dim), dtype))
                h_calls.append(
                    ProgramCall(
                        op="reshape_slots",
                        inputs=(cur_buf,),
                        outputs=(slots_buf,),
                        attrs=(("slots", slots), ("hidden_size", hidden_size)),
                    )
                )
                cur_buf = slots_buf
            if h["norm_w"] and norm_after_reshape:
                cur_buf = _emit_head_norm(cur_buf)

            in_w_name = f"heads.{hname}.in_proj.weight"
            weights.append(
                WeightDecl(
                    name=in_w_name,
                    shape=(mid_dim, in_dim),
                    dtype=dtype,
                    sources=(h["in_w"],),
                )
            )
            in_w_tuple: tuple[str, ...] = (in_w_name,)
            if h["in_b"]:
                in_b_name = f"heads.{hname}.in_proj.bias"
                weights.append(
                    WeightDecl(
                        name=in_b_name,
                        shape=(mid_dim,),
                        dtype=dtype,
                        sources=(h["in_b"],),
                    )
                )
                in_w_tuple = (in_w_name, in_b_name)

            out_w_name = f"heads.{hname}.out_proj.weight"
            weights.append(
                WeightDecl(
                    name=out_w_name,
                    shape=(out_dim, mid_dim),
                    dtype=dtype,
                    sources=(h["out_w"],),
                )
            )
            out_w_tuple: tuple[str, ...] = (out_w_name,)
            if h["out_b"]:
                out_b_name = f"heads.{hname}.out_proj.bias"
                weights.append(
                    WeightDecl(
                        name=out_b_name,
                        shape=(out_dim,),
                        dtype=dtype,
                        sources=(h["out_b"],),
                    )
                )
                out_w_tuple = (out_w_name, out_b_name)

            mid_buf = f"{out_buf}.mid"
            act_buf = f"{out_buf}.act"
            head_buffers.extend(
                (
                    BufferDecl(mid_buf, ("M", mid_dim), dtype),
                    BufferDecl(act_buf, ("M", mid_dim), dtype),
                    BufferDecl(out_buf, ("M", out_dim), dtype),
                )
            )
            h_calls.extend(
                (
                    ProgramCall(
                        op="linear",
                        inputs=(cur_buf,),
                        outputs=(mid_buf,),
                        weights=in_w_tuple,
                    ),
                    ProgramCall(
                        op="activation",
                        inputs=(mid_buf,),
                        outputs=(act_buf,),
                        attrs=(("kind", h["activation"]),),
                    ),
                    ProgramCall(
                        op="linear",
                        inputs=(act_buf,),
                        outputs=(out_buf,),
                        weights=out_w_tuple,
                    ),
                )
            )
            head_programs.append(
                ProgramDecl(
                    name=out_buf,
                    inputs=("head_in",),
                    outputs=(out_buf,),
                    calls=tuple(h_calls),
                )
            )
            readout_head_decls.append(
                ReadoutHeadDecl(
                    name=hname,
                    kind="mlp",
                    program=out_buf,
                    out_features=out_dim,
                    slots=slots,
                    activation=str(h["activation"]),
                    norm_type=norm_type,
                )
            )

    uses_kv_cache = bool(full_layer_indices) and (
        effective_is_causal or is_mla or has_indexer
    )
    state_list: list[StateDecl] = []
    if uses_kv_cache:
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
        BufferDecl("logits", ("S", primary_out_dim or vocab_size), dtype),
    ]
    buffer_list.extend(head_buffers)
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
    if has_hc:
        buffer_list.extend(
            (
                BufferDecl("streams", ("T", hc_count, hidden_size), dtype),
                BufferDecl("hc_inject", ("T", hc_count), dtype),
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
        if has_hc:
            calls.append(
                ProgramCall(
                    op="hc_init",
                    inputs=("hidden",),
                    outputs=("streams",),
                    attrs=(("hc_count", hc_count),),
                )
            )
        for loop_idx in range(num_loops):
            layer_offset = loop_idx * num_layers
            for i in range(num_layers):
                lp = f"layers.{i}"
                logical_layer_idx = i + layer_offset
                if i in ple_layer_set:
                    ple_buf = "streams" if has_hc else "hidden"
                    calls.append(
                        ProgramCall(
                            op="ple_ngram",
                            inputs=("input_ids", ple_buf),
                            outputs=(ple_buf,),
                            weights=(
                                f"{lp}.ple.key_proj.weight",
                                f"{lp}.ple.value_proj.weight",
                                f"{lp}.ple.norm_key.weight",
                                f"{lp}.ple.norm_query.weight",
                                f"{lp}.ple.norm_conv.weight",
                                f"{lp}.ple.conv1d.weight",
                            ),
                            states=("gdn_state",) if gdn_layer_indices else (),
                            attrs=(
                                ("layer_index", logical_layer_idx),
                                ("hc_count", hc_count),
                                ("ngram_size", geom.ngram_size),
                                ("heads_per_ngram", geom.heads_per_ngram),
                                ("conv_kernel_size", geom.ple_conv_kernel_size),
                                ("eos_token_id", geom.eos_token_id),
                                ("eps", geom.rms_norm_eps),
                                ("offset", True),
                            ),
                        )
                    )
                if has_hc:
                    calls.append(
                        ProgramCall(
                            op="hc_mix",
                            inputs=("streams",),
                            outputs=("normed", "hc_inject"),
                            weights=(
                                f"{lp}.attn_hyper_connection.hc_norm.weight",
                                f"{lp}.attn_hyper_connection.input_mix_weight_down.weight",
                                f"{lp}.attn_hyper_connection.input_mix_weight_up.weight",
                                f"{lp}.attn_hyper_connection.block_inject_weight.weight",
                            ),
                            attrs=(
                                ("hc_count", hc_count),
                                ("eps", geom.rms_norm_eps),
                                ("offset", True),
                            ),
                        )
                    )
                else:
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
                    gdn_attrs: list[tuple[str, Any]] = [
                        ("layer_index", logical_layer_idx),
                        ("num_key_heads", geom.linear_num_key_heads),
                        ("num_value_heads", geom.linear_num_value_heads),
                        ("key_head_dim", geom.linear_key_head_dim),
                        ("value_head_dim", geom.linear_value_head_dim),
                        ("conv_kernel_dim", geom.linear_conv_kernel_dim),
                        ("eps", geom.rms_norm_eps),
                    ]
                    if geom.gdn_output_gate_type != "silu":
                        gdn_attrs.append(
                            ("output_gate_type", geom.gdn_output_gate_type)
                        )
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
                            attrs=tuple(gdn_attrs),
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
                                attrs=(
                                    ("interleaved", True),
                                    ("head_dim", head_dim),
                                ),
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

                    layer_is_sliding = geom.sliding_window > 0 and (
                        not geom.layer_types
                        or (
                            i < len(geom.layer_types)
                            and geom.layer_types[i] == "sliding_attention"
                        )
                    )
                    if (
                        not effective_is_causal
                        and not is_mla
                        and not layer_has_indexer.get(i)
                    ):
                        dense_inputs: tuple[str, ...] = (
                            ("q_only", "kv_only")
                            if geom.attn_output_gate
                            else ("qkv",)
                        )
                        dense_weights: list[str] = []
                        if geom.qk_norm:
                            dense_weights.extend(
                                (
                                    f"{lp}.self_attn.q_norm.weight",
                                    f"{lp}.self_attn.k_norm.weight",
                                )
                            )
                        if geom.attention_sinks:
                            dense_weights.append(f"{lp}.self_attn.sinks")
                        dense_attrs: list[tuple[str, Any]] = [
                            ("num_heads", num_heads),
                            ("num_kv_heads", num_kv_heads),
                            ("head_dim", head_dim),
                            ("eps", geom.rms_norm_eps),
                            ("is_causal", False),
                            ("has_qk_norm", bool(geom.qk_norm)),
                            ("has_sinks", bool(geom.attention_sinks)),
                        ]
                        if offset_norm and geom.qk_norm:
                            dense_attrs.append(("offset", True))
                        if i in no_rope_set:
                            dense_attrs.append(("use_rope", False))
                            if geom.attn_temperature_tuning:
                                dense_attrs.append(("attn_temp_scale", geom.attn_scale))
                                dense_attrs.append(("attn_temp_floor", geom.floor_scale))
                        elif geom.qk_l2_norm:
                            dense_attrs.append(("qk_l2_norm", True))
                        if layer_is_sliding:
                            dense_attrs.append(("sliding_window", geom.sliding_window))
                        calls.append(
                            ProgramCall(
                                op="dense_attention",
                                inputs=dense_inputs,
                                outputs=("attn_out",),
                                weights=tuple(dense_weights),
                                states=(),
                                attrs=tuple(dense_attrs),
                            )
                        )
                    else:
                        if not is_mla:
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
                            if (not geom.attn_output_gate) and i in no_rope_set:
                                rope_attrs.append(("use_rope", False))
                                if geom.attn_temperature_tuning:
                                    rope_attrs.append(
                                        ("attn_temp_scale", geom.attn_scale)
                                    )
                                    rope_attrs.append(
                                        ("attn_temp_floor", geom.floor_scale)
                                    )
                            elif (not geom.attn_output_gate) and geom.qk_l2_norm:
                                rope_attrs.append(("qk_l2_norm", True))
                            calls.append(
                                ProgramCall(
                                    op="qkv_rope_kv_write",
                                    inputs=(
                                        ("q_only", "kv_only")
                                        if geom.attn_output_gate
                                        else ("qkv",)
                                    ),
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
                        if not effective_is_causal:
                            attn_attrs.append(("is_causal", False))
                        if layer_is_sliding:
                            attn_attrs.append(("sliding_window", geom.sliding_window))
                        attn_weights_list: list[str] = (
                            [f"{lp}.self_attn.sinks"] if geom.attention_sinks else []
                        )
                        attn_inputs: tuple[str, ...] = ("query",)
                        if layer_has_indexer.get(i):
                            attn_inputs = ("query", "normed")
                            attn_weights_list.extend(
                                (
                                    f"{lp}.self_attn.indexer.index_qk_proj.weight",
                                    f"{lp}.self_attn.indexer.q_layernorm.weight",
                                    f"{lp}.self_attn.indexer.k_layernorm.weight",
                                )
                            )
                            attn_attrs.extend(
                                (
                                    ("has_indexer", True),
                                    ("indexer_n_heads", geom.indexer_n_heads),
                                    ("indexer_kv_heads", geom.indexer_kv_heads),
                                    ("indexer_head_dim", geom.indexer_head_dim),
                                    ("indexer_budget", geom.indexer_budget),
                                    (
                                        "indexer_compress_ratio",
                                        geom.indexer_compress_ratio,
                                    ),
                                    ("eps", geom.rms_norm_eps),
                                    ("offset", offset_norm),
                                )
                            )
                        calls.append(
                            ProgramCall(
                                op="paged_attention",
                                inputs=attn_inputs,
                                outputs=("attn_out",),
                                weights=tuple(attn_weights_list),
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

                # Residual + pre-MLP norm (HC vs parallel vs 4-norm sandwich vs pre-norm)
                if has_hc:
                    calls.append(
                        ProgramCall(
                            op="hc_combine",
                            inputs=("streams", "proj_out", "hc_inject"),
                            outputs=("streams",),
                            attrs=(("hc_count", hc_count),),
                        )
                    )
                    calls.append(
                        ProgramCall(
                            op="hc_mix",
                            inputs=("streams",),
                            outputs=("normed", "hc_inject"),
                            weights=(
                                f"{lp}.mlp_hyper_connection.hc_norm.weight",
                                f"{lp}.mlp_hyper_connection.input_mix_weight_down.weight",
                                f"{lp}.mlp_hyper_connection.input_mix_weight_up.weight",
                                f"{lp}.mlp_hyper_connection.block_inject_weight.weight",
                            ),
                            attrs=(
                                ("hc_count", hc_count),
                                ("eps", geom.rms_norm_eps),
                                ("offset", True),
                            ),
                        )
                    )
                elif geom.parallel_attn_mlp:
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
                    if geom.num_expert_groups > 1:
                        moe_attrs.append(("num_expert_groups", geom.num_expert_groups))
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
                    defer_moe_reduce = bool(
                        layer_has_shared.get(i) and not geom.mlp_bias
                    )
                    if defer_moe_reduce:
                        moe_attrs.append(("defer_tp_reduce", True))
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
                                attrs=(("defer_tp_reduce", True),)
                                if defer_moe_reduce
                                else (),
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
                        if defer_moe_reduce:
                            calls.append(
                                ProgramCall(
                                    op="all_reduce",
                                    inputs=("mlp_out",),
                                    outputs=("mlp_out",),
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

                if has_hc:
                    calls.append(
                        ProgramCall(
                            op="hc_combine",
                            inputs=("streams", "mlp_out", "hc_inject"),
                            outputs=("streams",),
                            attrs=(("hc_count", hc_count),),
                        )
                    )
                else:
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
            if num_loops > 1 and not skip_loop_final_norm and not has_hc:
                calls.append(
                    ProgramCall(
                        op=norm_op,
                        inputs=("hidden",),
                        outputs=("hidden",),
                        weights=_norm_weights("norm", bool(final_norm_bias_key)),
                        attrs=_norm_attrs(),
                    )
                )

        if has_hc:
            calls.append(
                ProgramCall(
                    op="hc_mix",
                    inputs=("streams",),
                    outputs=("normed",),
                    weights=(
                        "hyper_connection_mixer.hc_norm.weight",
                        "hyper_connection_mixer.input_mix_weight_down.weight",
                        "hyper_connection_mixer.input_mix_weight_up.weight",
                    ),
                    attrs=(
                        ("hc_count", hc_count),
                        ("eps", geom.rms_norm_eps),
                        ("offset", True),
                    ),
                )
            )
            final_hidden_buf = "normed"
        elif num_loops == 1 or skip_loop_final_norm:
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
        if phase == "encode":
            return _fuse_residual_rms_norm(tuple(calls))
        calls.append(
            ProgramCall(
                op="sample_gather",
                inputs=(final_hidden_buf,),
                outputs=("sampled_hidden",),
            )
        )
        if has_lm_head:
            lm_w = (
                ("lm_head.weight", "lm_head.bias")
                if lm_head_bias_key
                else ("lm_head.weight",)
            )
            calls.append(
                ProgramCall(
                    op="linear",
                    inputs=("sampled_hidden",),
                    outputs=("logits",),
                    weights=lm_w,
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
        elif primary_aux_linear is not None:
            p_name = str(primary_aux_linear["name"])
            p_weights: tuple[str, ...] = (
                (f"heads.{p_name}.weight", f"heads.{p_name}.bias")
                if primary_aux_linear["b"]
                else (f"heads.{p_name}.weight",)
            )
            calls.append(
                ProgramCall(
                    op="linear",
                    inputs=("sampled_hidden",),
                    outputs=("logits",),
                    weights=p_weights,
                )
            )
        return _fuse_residual_rms_norm(tuple(calls))

    if execution_mode == "causal_lm":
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
    else:
        encode_out = (
            "normed"
            if (has_hc or num_loops == 1 or skip_loop_final_norm)
            else "hidden"
        )
        prefill_out = (
            "logits"
            if (has_lm_head or primary_aux_linear is not None)
            else "sampled_hidden"
        )
        program_list: list[ProgramDecl] = [
            ProgramDecl(
                name="encode",
                inputs=("input_ids",),
                outputs=(encode_out,),
                calls=_build_calls("encode"),
            ),
            ProgramDecl(
                name="prefill",
                inputs=("input_ids",),
                outputs=(prefill_out,),
                calls=_build_calls("prefill"),
            ),
        ]
        program_list.extend(head_programs)
        programs = tuple(program_list)

    tp_facts_list = [
        hidden_size,
        num_heads,
        num_kv_heads,
        head_dim,
        intermediate_size,
    ]
    if execution_mode == "causal_lm":
        tp_facts_list.append(vocab_size)
    if gdn_layer_set:
        tp_facts_list.extend(
            (geom.linear_num_key_heads, geom.linear_num_value_heads)
        )
    if num_experts > 0:
        tp_facts_list.append(num_experts)
    tp_degrees = tuple(
        d for d in (1, 2, 4, 8) if all(val % d == 0 for val in tp_facts_list)
    ) or (1,)

    return ModelPackageManifest.create(
        metadata=metadata,
        weights=tuple(weights),
        states=states,
        buffers=buffers,
        programs=programs,
        kernels=kernels,
        parallelism=ParallelismDecl(supported_tp_degrees=tp_degrees),
        readout_heads=tuple(readout_head_decls),
    )


def compile_checkpoint_to_manifest(
    model_path: str | Path,
    *,
    output_path: str | Path | None = None,
    dtype: str = "bfloat16",
    kernels: tuple[KernelArtifactDecl, ...] = (),
    post_norm_kernel: str = "",
    write: bool = True,
    is_causal: bool | None = None,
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
        is_causal=is_causal,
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
    is_causal: bool | None = None,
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
            root, dtype=dtype, write=False, is_causal=is_causal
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
