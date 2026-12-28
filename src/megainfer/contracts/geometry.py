# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Single Source of Truth for causal-LM model geometry (GPU-free).

Shared by ``megaInfer``, ``megaTrain``, and ``megaRL`` with zero dependency on
TensorPlay, Triton, FastAPI, or any serving runtime module. Parses either a
Kern-style ``manifest.json`` (schema v1) or any HuggingFace ``config.json``
(including nested VLM ``text_config``/``llm_config``, DeepSeek MLA, classic
LayerNorm / non-gated MLP / parallel-residual families, and transformers v5
``rope_parameters``).
"""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

_GEMMA_FAMILY_TYPES = frozenset({"gemma", "gemma2", "gemma3", "gemma3_text"})
_QWEN35_FAMILY_TYPES = frozenset(
    {"qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text", "qwen3_next"}
)
_OFFSET_RMS_NORM_TYPES = _GEMMA_FAMILY_TYPES | _QWEN35_FAMILY_TYPES
_GELU_ACTS = frozenset({"gelu", "gelu_pytorch_tanh", "gelu_new", "gelu_fast"})
_ARCHITECTURE_TO_MODEL_TYPE: dict[str, str] = {
    "MiniCPMForCausalLM": "minicpm",
}
_DEFAULT_QKV_BIAS_TYPES = frozenset({"qwen2", "qwen2_moe", "seed_oss"})
_DEFAULT_1M_ROPE_TYPES = frozenset({"qwen3", "qwen3_moe", "seed_oss"})
_DEFAULT_TIED_TYPES = frozenset({"minicpm"})
_MAX_HEADER_BYTES = 128 * 1024 * 1024
_CANDIDATE_PREFIXES = (
    "model.",
    "language_model.model.",
    "model.language_model.",
    "transformer.",
    "model.decoder.",
    "gpt_neox.",
    "",
)
_CANDIDATE_LAYER_CONTAINERS = ("layers", "h", "blocks")
_NESTED_CONFIG_KEYS = (
    "text_config",
    "llm_config",
    "language_config",
    "backbone_config",
    "backbone",
    "thinker_config",
    "model_config",
)
_NON_LANGUAGE_PREFIX_TOKENS = (
    "visual.",
    "vision_tower.",
    "vision_model.",
    "vision_encoder.",
    "vision.",
    "audio_tower.",
    "audio_encoder.",
    "audio_model.",
    "audio.",
    "multi_modal_projector.",
    "mm_projector.",
    "audio_projector.",
)
_EMBED_WEIGHT_SUFFIXES = (
    "embed_tokens.weight",
    "tok_embeddings.weight",
    "wte.weight",
    "word_embeddings.weight",
    "embed_in.weight",
)
_STANDALONE_READOUT_SUFFIXES = (
    "score.weight",
    "classifier.weight",
    "value_head.weight",
    "reward_head.weight",
    "classification_head.weight",
)


def prefix_ancestors(prefix: str) -> tuple[str, ...]:
    """Return ``prefix`` and every dotted ancestor prefix down to ``""``."""

    out: list[str] = []
    cur = prefix
    while True:
        if cur not in out:
            out.append(cur)
        if not cur:
            break
        trimmed = cur[:-1] if cur.endswith(".") else cur
        if "." in trimmed:
            cur = trimmed.rsplit(".", 1)[0] + "."
        else:
            cur = ""
    return tuple(out)


class GeometryError(ValueError):
    """Raised when a manifest or config declares an invalid model geometry."""


def normalize_quantized_shapes(
    shapes: Mapping[str, tuple[int, ...]],
) -> dict[str, tuple[int, ...]]:
    """Project ``compressed-tensors`` W4A16 ``*_packed``/``*_scale`` pairs to logical ``.weight`` shapes."""

    if not shapes:
        return {}
    out = dict(shapes)
    for key, shape in shapes.items():
        if key.endswith(".weight_packed") and len(shape) == 2:
            base = key[: -len("_packed")]
            if base not in out and f"{base}_scale" in shapes:
                out[base] = (int(shape[0]), int(shape[1]) * 8)
    return out


def read_safetensors_shapes(model_path: str | Path) -> dict[str, tuple[int, ...]]:
    """Read ``{tensor_name: shape}`` directly from ``.safetensors`` or ``.mega`` headers (0 payload I/O)."""

    root = Path(model_path)
    if not root.is_dir():
        return {}
    shards: list[Path] = []
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            index_data = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            index_data = None
        if isinstance(index_data, dict) and isinstance(
            index_data.get("weight_map"), dict
        ):
            seen: set[str] = set()
            for fname in index_data["weight_map"].values():
                if isinstance(fname, str) and fname not in seen:
                    seen.add(fname)
                    candidate = root / fname
                    if candidate.is_file():
                        shards.append(candidate)
    if not shards:
        shards = sorted(
            p
            for p in root.glob("*.safetensors")
            if p.name != "mtp.safetensors" and not p.name.startswith("adapter_")
        )
    shapes: dict[str, tuple[int, ...]] = {}
    for shard in shards:
        try:
            with shard.open("rb") as fh:
                raw_len = fh.read(8)
                if len(raw_len) < 8:
                    continue
                (header_len,) = struct.unpack("<Q", raw_len)
                if header_len == 0 or header_len > _MAX_HEADER_BYTES:
                    continue
                header = json.loads(fh.read(header_len).decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(header, dict):
            continue
        for key, meta in header.items():
            if key == "__metadata__" or not isinstance(meta, dict):
                continue
            shape = meta.get("shape")
            if isinstance(shape, list):
                shapes[str(key)] = tuple(int(d) for d in shape)
    if shapes:
        return shapes

    # Native MEGA (.mega / *.mega.index.json) header fallback (zero payload I/O).
    mega_shards: list[Path] = []
    mega_indices = sorted(root.glob("*.mega.index.json"))
    if mega_indices:
        try:
            mega_index = json.loads(mega_indices[0].read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            mega_index = None
        if isinstance(mega_index, dict) and isinstance(mega_index.get("weight_map"), dict):
            seen_m: set[str] = set()
            for fname in mega_index["weight_map"].values():
                if isinstance(fname, str) and fname not in seen_m:
                    seen_m.add(fname)
                    cand = root / fname
                    if cand.is_file():
                        mega_shards.append(cand)
    if not mega_shards:
        mega_shards = sorted(
            p
            for p in root.glob("*.mega")
            if p.name != "mtp.mega" and not p.name.startswith("adapter_")
        )
    if not mega_shards:
        return {}
    try:
        from tensorplay.serialization import inspect_checkpoint
    except ImportError:
        return {}
    for shard in mega_shards:
        try:
            desc = inspect_checkpoint(shard)
        except Exception:
            continue
        tensors = desc.get("tensors") if isinstance(desc, dict) else None
        if not isinstance(tensors, dict):
            continue
        for key, meta in tensors.items():
            if isinstance(meta, dict) and isinstance(meta.get("shape"), (list, tuple)):
                shapes[str(key)] = tuple(int(d) for d in meta["shape"])
    return shapes


def _is_non_language_prefix(prefix: str) -> bool:
    low = prefix.lower()
    return any(
        low.startswith(tok) or f".{tok}" in low
        for tok in _NON_LANGUAGE_PREFIX_TOKENS
    )


def detect_weight_prefix_and_container(
    shapes: Mapping[str, tuple[int, ...]],
) -> tuple[str, str]:
    """Detect ``(weight_prefix, layer_container)`` from safetensors keys.

    Checks well-known prefixes first, then performs topology-driven anchor
    discovery across arbitrary wrapper depths (e.g. ``model.model.language_model.``).
    """

    if not shapes:
        return "model.", "layers"
    for prefix in _CANDIDATE_PREFIXES:
        for container in _CANDIDATE_LAYER_CONTAINERS:
            probe = f"{prefix}{container}.0."
            if any(k.startswith(probe) for k in shapes):
                return prefix, container

    # Generic topology anchor discovery for arbitrarily nested wrappers.
    discovered: dict[tuple[str, str], tuple[int, int, int, str]] = {}
    for key in shapes:
        for container in _CANDIDATE_LAYER_CONTAINERS:
            marker = f"{container}.0."
            idx = key.find(marker)
            while idx != -1:
                if idx == 0 or key[idx - 1] == ".":
                    cand_prefix = key[:idx]
                    pair = (cand_prefix, container)
                    if pair not in discovered:
                        is_non_lang = 1 if _is_non_language_prefix(cand_prefix) else 0
                        has_embed = (
                            0
                            if any(
                                f"{cand_prefix}{suf}" in shapes
                                for suf in _EMBED_WEIGHT_SUFFIXES
                            )
                            else 1
                        )
                        probe = f"{cand_prefix}{container}.0."
                        has_lang_ops = (
                            0
                            if any(
                                k.startswith(probe)
                                and (
                                    ".self_attn." in k
                                    or ".linear_attn." in k
                                    or ".q_proj." in k
                                    or ".in_proj_qkv." in k
                                )
                                for k in shapes
                            )
                            else 1
                        )
                        discovered[pair] = (
                            is_non_lang,
                            has_embed,
                            has_lang_ops,
                            cand_prefix,
                        )
                idx = key.find(marker, idx + 1)
    if discovered:
        best_pair = min(
            discovered,
            key=lambda pair: (
                discovered[pair][0],
                discovered[pair][1],
                discovered[pair][2],
                len(pair[0]),
                _CANDIDATE_LAYER_CONTAINERS.index(pair[1]),
                pair[0],
            ),
        )
        if discovered[best_pair][0] == 0:
            return best_pair

    for prefix in _CANDIDATE_PREFIXES:
        if any(f"{prefix}{suf}" in shapes for suf in _EMBED_WEIGHT_SUFFIXES):
            return prefix, "layers"

    # Generic embedding suffix scan across arbitrary wrapper depth.
    embed_prefixes: list[str] = []
    for key in shapes:
        for suf in _EMBED_WEIGHT_SUFFIXES:
            if key == suf or key.endswith(f".{suf}"):
                cand = key[: -len(suf)]
                if not _is_non_language_prefix(cand):
                    embed_prefixes.append(cand)
    if embed_prefixes:
        embed_prefixes.sort(key=lambda p: (len(p), p))
        return embed_prefixes[0], "layers"

    return "model.", "layers"


def detect_weight_prefix(shapes: Mapping[str, tuple[int, ...]]) -> str:
    return detect_weight_prefix_and_container(shapes)[0]


def _has_text_geometry_fields(payload: Mapping[str, Any]) -> bool:
    return (
        ("hidden_size" in payload or "n_embd" in payload)
        and ("num_hidden_layers" in payload or "n_layer" in payload)
    )


def unwrap_text_config(
    payload: Mapping[str, Any], *, _depth: int = 0
) -> dict[str, Any]:
    """Recursively unwrap nested text/backbone configs from VLMs and wrapper checkpoints."""

    merged = dict(payload)
    if _has_text_geometry_fields(merged) or _depth >= 6:
        return merged

    for nested_key in _NESTED_CONFIG_KEYS:
        sub = payload.get(nested_key)
        if not isinstance(sub, Mapping):
            continue
        unwrapped = unwrap_text_config(sub, _depth=_depth + 1)
        if _has_text_geometry_fields(unwrapped) or (
            "hidden_size" in unwrapped or "num_hidden_layers" in unwrapped
        ):
            for fallback_key in (
                "architectures",
                "tie_word_embeddings",
                "vocab_size",
                "eos_token_id",
                "bos_token_id",
                "is_causal",
                "use_bidirectional_attention",
            ):
                if fallback_key not in unwrapped and fallback_key in merged:
                    unwrapped[fallback_key] = merged[fallback_key]
            if not unwrapped.get("model_type") and merged.get("model_type"):
                unwrapped["model_type"] = merged["model_type"]
            return unwrapped
    return merged


@dataclass(frozen=True, slots=True)
class CausalLMGeometry:
    """Architecture-agnostic causal LM geometry parsed from manifest or config."""

    model_type: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    max_position_embeddings: int
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000.0
    tie_word_embeddings: bool = False
    is_causal: bool = True
    lm_head_out_features: int = 0
    qkv_bias: bool = False
    o_proj_bias: bool = False
    qk_norm: bool = False
    qk_l2_norm: bool = False
    attn_output_gate: bool = False
    attention_sinks: bool = False
    sliding_window: int = 0
    layer_types: tuple[str, ...] = ()
    linear_num_key_heads: int = 0
    linear_num_value_heads: int = 0
    linear_key_head_dim: int = 0
    linear_value_head_dim: int = 0
    linear_conv_kernel_dim: int = 4
    gdn_output_gate_type: str = "silu"  # "silu" | "sigmoid"
    # Hyper-Connections (multi-stream residual, e.g. Qwen4 / DeepSeek-V4)
    hc_count: int = 1
    hc_lowrank: int = 0
    # Per-Layer N-gram Embedding (PLE / Engram)
    ple_layer_ids: tuple[int, ...] = ()
    ple_embed_dim: int = 0
    ple_conv_kernel_size: int = 0
    ngram_size: int = 0
    heads_per_ngram: int = 0
    split_ngram_parts: int = 0
    eos_token_id: int = 0
    # Block-pooled Sparse Attention Indexer (QSA / DSA)
    indexer_n_heads: int = 0
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 0
    indexer_budget: int = 0
    indexer_compress_ratio: int = 0
    no_rope_layers: tuple[int, ...] = ()
    attn_temperature_tuning: bool = False
    attn_scale: float = 0.1
    floor_scale: float = 8192.0
    hidden_act: str = "silu"
    swiglu_limit: float = 0.0
    swiglu_alpha: float = 1.702
    norm_type: str = "rms_norm"  # "rms_norm" | "layer_norm"
    norm_bias: bool = False
    offset_rms_norm: bool = False
    post_norm_sandwich: bool = False
    mlp_gated: bool = True
    mlp_bias: bool = False
    parallel_attn_mlp: bool = False
    final_logit_softcapping: float = 0.0
    # DeepSeek-V2 / V3 / R1 / Kimi-K2 Multi-Head Latent Attention (MLA)
    q_lora_rank: int = 0
    kv_lora_rank: int = 0
    qk_nope_head_dim: int = 0
    qk_rope_head_dim: int = 0
    v_head_dim: int = 0
    # Sparse MoE & Shared Experts
    num_experts: int = 0
    experts_per_token: int = 0
    moe_intermediate_size: int = 0
    norm_topk_prob: bool = False
    moe_scoring_func: str = "softmax"  # "softmax" | "sigmoid"
    moe_use_score_bias: bool = False
    moe_router_bias: bool = False
    moe_expert_bias: bool = False
    routed_scaling_factor: float = 1.0
    shared_expert_intermediate_size: int = 0
    shared_expert_gate: bool = False
    first_k_dense_replace: int = 0
    decoder_sparse_step: int = 1
    mlp_only_layers: tuple[int, ...] = ()
    # Scales & RoPE
    embedding_multiplier: float = 1.0
    residual_multiplier: float = 1.0
    attention_multiplier: float = 0.0
    logit_scale: float = 1.0
    partial_rotary_factor: float = 1.0
    rotary_style: str = "neox"
    rope_type: str = "default"
    rope_factor: float = 1.0
    rope_low_freq_factor: float = 1.0
    rope_high_freq_factor: float = 4.0
    rope_beta_fast: float = 32.0
    rope_beta_slow: float = 1.0
    rope_mscale: float = 1.0
    rope_mscale_all_dim: float = 0.0
    rope_attention_factor: float = 0.0
    rope_short_factor: tuple[float, ...] = ()
    rope_long_factor: tuple[float, ...] = ()
    rope_original_max_positions: int = 0
    num_loops: int = 1
    skip_loop_final_norm: bool = False
    expert_naming: str = "mlp"  # "mlp" | "block_sparse_moe"
    weight_prefix: str = "model."
    layer_container: str = "layers"  # "layers" | "h" | "blocks"

    @property
    def is_mla(self) -> bool:
        return self.kv_lora_rank > 0 and self.qk_nope_head_dim > 0 and self.qk_rope_head_dim > 0

    @property
    def mla_q_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def effective_v_head_dim(self) -> int:
        return self.v_head_dim if self.v_head_dim > 0 else self.head_dim

    @classmethod
    def from_path(cls, model_path: str | Path) -> CausalLMGeometry:
        """Load geometry, preferring ``manifest.json`` and refining HF configs from headers."""

        path = Path(model_path)
        if path.is_dir():
            manifest_file = path / "manifest.json"
            if manifest_file.is_file():
                return cls.from_manifest(manifest_file)
            config_file = path / "config.json"
            if config_file.is_file():
                geom = cls.from_hf_config(config_file)
                shapes = read_safetensors_shapes(path)
                return geom.refined_with_headers(shapes) if shapes else geom
            raise GeometryError(
                f"neither manifest.json nor config.json found in {path}"
            )
        if path.name == "manifest.json":
            return cls.from_manifest(path)
        return cls.from_hf_config(path)

    def refined_with_headers(
        self, shapes: Mapping[str, tuple[int, ...]]
    ) -> CausalLMGeometry:
        """Refine architecture flags from actual ``.safetensors`` header keys."""

        if not shapes:
            return self
        shapes = normalize_quantized_shapes(shapes)
        prefix, container = detect_weight_prefix_and_container(shapes)
        hp0 = f"{prefix}{container}.0"
        ancestors = prefix_ancestors(prefix)
        lm_head_keys = tuple(
            dict.fromkeys(
                [f"{anc}lm_head.weight" for anc in ancestors]
                + [
                    "lm_head.weight",
                    "language_model.lm_head.weight",
                    "output.weight",
                    "embed_out.weight",
                ]
            )
        )
        found_lm_head = next((k for k in lm_head_keys if k in shapes), None)
        lm_head_out_features = self.lm_head_out_features
        if found_lm_head is not None and len(shapes[found_lm_head]) == 2:
            out_dim = int(shapes[found_lm_head][0])
            if out_dim != self.vocab_size:
                # Non-vocab projection head (e.g. 255-class decision/classification head)
                # cannot be tied to embed_tokens.weight.
                tie = False
                lm_head_out_features = out_dim
            else:
                tie = self.tie_word_embeddings
        else:
            has_standalone_head = any(
                f"{anc}{suf}" in shapes
                for anc in ancestors
                for suf in _STANDALONE_READOUT_SUFFIXES
            )
            if (has_standalone_head or not self.is_causal) and not self.tie_word_embeddings:
                tie = False
            else:
                tie = True

        # LayerNorm + bias auto-detection (StarCoder2, Phi-2, OPT, Falcon, GPT-NeoX)
        norm_type = self.norm_type
        norm_bias = self.norm_bias
        in_norm_bias_keys = (
            f"{hp0}.input_layernorm.bias",
            f"{hp0}.ln_1.bias",
            f"{hp0}.self_attn_layer_norm.bias",
            f"{hp0}.norm_1.bias",
        )
        if any(k in shapes for k in in_norm_bias_keys):
            norm_type = "layer_norm"
            norm_bias = True

        # Parallel Attn+MLP detection (Phi-2, Command-R, Falcon, GPT-NeoX)
        has_post_attn_norm = any(
            k in shapes
            for k in (
                f"{hp0}.post_attention_layernorm.weight",
                f"{hp0}.ffn_norm.weight",
                f"{hp0}.ln_2.weight",
                f"{hp0}.final_layer_norm.weight",
                f"{hp0}.norm_2.weight",
            )
        )
        # Detect Hyper-Connections (replaces standard input/post-attn layernorms)
        hc_count = self.hc_count
        hc_lowrank = self.hc_lowrank
        hc_inject_key = f"{hp0}.attn_hyper_connection.block_inject_weight.weight"
        hc_down_key = f"{hp0}.attn_hyper_connection.input_mix_weight_down.weight"
        has_hc = hc_count > 1 or (hc_inject_key in shapes) or (
            f"{hp0}.attn_hyper_connection.hc_norm.weight" in shapes
        )
        if has_hc:
            if hc_count <= 1 and hc_inject_key in shapes and len(shapes[hc_inject_key]) >= 1:
                hc_count = int(shapes[hc_inject_key][0])
            if hc_lowrank <= 0 and hc_down_key in shapes and len(shapes[hc_down_key]) >= 1:
                hc_lowrank = int(shapes[hc_down_key][0])
        offset_rms_norm = self.offset_rms_norm or has_hc
        parallel_attn_mlp = self.parallel_attn_mlp or (
            (not has_post_attn_norm) and (not has_hc)
        )

        # Detect per-layer Hybrid Linear Attention (Qwen3.5 / Qwen3-Next GatedDeltaNet)
        layer_types = self.layer_types
        detected_gdn_indices: list[int] = []
        detected_full_indices: list[int] = []
        for layer_idx in range(self.num_hidden_layers):
            hpi = f"{prefix}{container}.{layer_idx}"
            if f"{hpi}.linear_attn.out_proj.weight" in shapes:
                detected_gdn_indices.append(layer_idx)
            elif any(
                f"{hpi}.{sub}" in shapes
                for sub in (
                    "self_attn.o_proj.weight",
                    "self_attn.out_proj.weight",
                    "self_attn.dense.weight",
                    "attn.c_proj.weight",
                    "attention.dense.weight",
                )
            ):
                detected_full_indices.append(layer_idx)
        if detected_gdn_indices and not layer_types:
            gdn_set = set(detected_gdn_indices)
            layer_types = tuple(
                "linear_attention" if idx in gdn_set else "full_attention"
                for idx in range(self.num_hidden_layers)
            )
        attn_hp = (
            f"{prefix}{container}.{detected_full_indices[0]}"
            if detected_full_indices
            else hp0
        )
        gdn_hp = (
            f"{prefix}{container}.{detected_gdn_indices[0]}"
            if detected_gdn_indices
            else None
        )
        lin_k_heads = self.linear_num_key_heads
        lin_v_heads = self.linear_num_value_heads
        lin_k_dim = self.linear_key_head_dim
        lin_v_dim = self.linear_value_head_dim
        lin_conv_k = self.linear_conv_kernel_dim
        if gdn_hp is not None:
            if f"{gdn_hp}.linear_attn.A_log" in shapes and lin_v_heads <= 0:
                lin_v_heads = int(shapes[f"{gdn_hp}.linear_attn.A_log"][0])
            elif f"{gdn_hp}.linear_attn.in_proj_a.weight" in shapes and lin_v_heads <= 0:
                lin_v_heads = int(shapes[f"{gdn_hp}.linear_attn.in_proj_a.weight"][0])
            if f"{gdn_hp}.linear_attn.norm.weight" in shapes and lin_v_dim <= 0:
                lin_v_dim = int(shapes[f"{gdn_hp}.linear_attn.norm.weight"][0])
            elif (
                f"{gdn_hp}.linear_attn.out_proj.weight" in shapes
                and lin_v_heads > 0
                and lin_v_dim <= 0
            ):
                lin_v_dim = int(shapes[f"{gdn_hp}.linear_attn.out_proj.weight"][1]) // lin_v_heads
            if f"{gdn_hp}.linear_attn.conv1d.weight" in shapes:
                lin_conv_k = int(shapes[f"{gdn_hp}.linear_attn.conv1d.weight"][-1])
            if f"{gdn_hp}.linear_attn.in_proj_qkv.weight" in shapes and lin_v_heads > 0 and lin_v_dim > 0:
                conv_w = int(shapes[f"{gdn_hp}.linear_attn.in_proj_qkv.weight"][0])
                v_width = lin_v_heads * lin_v_dim
                k_width = max(0, (conv_w - v_width) // 2)
                if lin_k_heads <= 0:
                    lin_k_heads = (
                        k_width // lin_k_dim
                        if lin_k_dim > 0 and k_width % lin_k_dim == 0
                        else lin_v_heads
                    )
                if lin_k_dim <= 0 and lin_k_heads > 0:
                    lin_k_dim = k_width // lin_k_heads

        # Qwen3.5 / Qwen3-Next / MiniCPM5-MoE attention output gate (q_proj outputs 2 * H * D)
        attn_output_gate = self.attn_output_gate
        for q_key in (
            f"{attn_hp}.self_attn.q_proj.weight",
            f"{attn_hp}.self_attn.q_gate_proj.weight",
        ):
            if (
                q_key in shapes
                and len(shapes[q_key]) == 2
                and int(shapes[q_key][0]) == 2 * self.num_attention_heads * self.head_dim
            ):
                attn_output_gate = True
                break

        # GPT-OSS attention sinks & router/expert biases
        attention_sinks = self.attention_sinks or (
            f"{attn_hp}.self_attn.sinks" in shapes
        )

        # QK-Norm, QKV/O biases
        qk_norm = self.qk_norm
        if (
            f"{attn_hp}.self_attn.q_norm.weight" in shapes
            and f"{attn_hp}.self_attn.k_norm.weight" in shapes
        ):
            qk_norm = True
        elif qk_norm and f"{attn_hp}.self_attn.q_norm.weight" not in shapes:
            qk_norm = False

        qkv_bias = self.qkv_bias
        if any(
            k in shapes
            for k in (
                f"{attn_hp}.self_attn.qkv_proj.bias",
                f"{attn_hp}.self_attn.q_proj.bias",
                f"{attn_hp}.attn.c_attn.bias",
                f"{attn_hp}.attention.query_key_value.bias",
            )
        ):
            qkv_bias = True
        elif qkv_bias and not any(
            k in shapes
            for k in (
                f"{attn_hp}.self_attn.qkv_proj.bias",
                f"{attn_hp}.self_attn.q_proj.bias",
                f"{attn_hp}.attn.c_attn.bias",
                f"{attn_hp}.attention.query_key_value.bias",
            )
        ):
            qkv_bias = False

        o_proj_bias = self.o_proj_bias or any(
            k in shapes
            for k in (
                f"{attn_hp}.self_attn.o_proj.bias",
                f"{attn_hp}.self_attn.dense.bias",
                f"{attn_hp}.self_attn.out_proj.bias",
                f"{attn_hp}.attn.c_proj.bias",
                f"{attn_hp}.attention.dense.bias",
            )
        )

        # 4-norm sandwich (Gemma-2/3/4)
        post_norm = self.post_norm_sandwich or (
            f"{hp0}.pre_feedforward_layernorm.weight" in shapes
            and f"{hp0}.post_feedforward_layernorm.weight" in shapes
        )

        # Non-gated MLP & MLP bias detection (StarCoder2, Phi-2, Falcon, OPT, GPT-NeoX)
        mlp_gated = self.mlp_gated
        non_gated_keys = (
            f"{hp0}.mlp.c_fc.weight",
            f"{hp0}.mlp.fc1.weight",
            f"{hp0}.mlp.dense_h_to_4h.weight",
            f"{hp0}.fc1.weight",
        )
        if any(k in shapes for k in non_gated_keys):
            mlp_gated = False
        elif (
            f"{hp0}.mlp.up_proj.weight" in shapes
            and f"{hp0}.mlp.gate_proj.weight" not in shapes
            and f"{hp0}.mlp.gate_up_proj.weight" not in shapes
        ):
            mlp_gated = False

        mlp_bias = self.mlp_bias or any(
            k in shapes
            for k in (
                f"{hp0}.mlp.down_proj.bias",
                f"{hp0}.mlp.c_proj.bias",
                f"{hp0}.mlp.fc2.bias",
                f"{hp0}.mlp.dense_4h_to_h.bias",
                f"{hp0}.fc2.bias",
            )
        )

        # MLA dimensions refined from actual safetensors shapes when present
        q_lora_rank = self.q_lora_rank
        kv_lora_rank = self.kv_lora_rank
        qk_nope = self.qk_nope_head_dim
        qk_rope = self.qk_rope_head_dim
        v_hd = self.v_head_dim
        if f"{hp0}.self_attn.kv_a_proj_with_mqa.weight" in shapes:
            if f"{hp0}.self_attn.q_a_proj.weight" in shapes:
                q_lora_rank = int(shapes[f"{hp0}.self_attn.q_a_proj.weight"][0])
            if f"{hp0}.self_attn.kv_a_layernorm.weight" in shapes:
                kv_lora_rank = int(shapes[f"{hp0}.self_attn.kv_a_layernorm.weight"][0])
            kv_a_out = int(shapes[f"{hp0}.self_attn.kv_a_proj_with_mqa.weight"][0])
            if kv_lora_rank > 0 and qk_rope <= 0:
                qk_rope = kv_a_out - kv_lora_rank
            if f"{hp0}.self_attn.o_proj.weight" in shapes and v_hd <= 0:
                v_hd = int(shapes[f"{hp0}.self_attn.o_proj.weight"][1]) // self.num_attention_heads
            if f"{hp0}.self_attn.kv_b_proj.weight" in shapes and qk_nope <= 0 and v_hd > 0:
                kv_b_out = int(shapes[f"{hp0}.self_attn.kv_b_proj.weight"][0])
                qk_nope = kv_b_out // self.num_attention_heads - v_hd

        # MoE: detect first_k_dense_replace, shared expert, e_score_correction_bias
        first_k_dense = self.first_k_dense_replace
        if self.num_experts > 0 and first_k_dense == 0:
            for layer_idx in range(self.num_hidden_layers):
                hpi = f"{prefix}{container}.{layer_idx}"
                if (
                    f"{hpi}.mlp.gate.weight" in shapes
                    or f"{hpi}.block_sparse_moe.gate.weight" in shapes
                ):
                    first_k_dense = layer_idx
                    break
        moe_layer_hp = (
            f"{prefix}{container}.{first_k_dense}"
            if first_k_dense < self.num_hidden_layers
            else hp0
        )
        shared_inter = self.shared_expert_intermediate_size
        for se_ns in ("shared_expert", "shared_experts"):
            se_down = f"{moe_layer_hp}.mlp.{se_ns}.down_proj.weight"
            if se_down in shapes and len(shapes[se_down]) == 2:
                shared_inter = max(shared_inter, int(shapes[se_down][1]))
        shared_gate = self.shared_expert_gate or (
            f"{moe_layer_hp}.mlp.shared_expert_gate.weight" in shapes
        )
        moe_score_bias = self.moe_use_score_bias or (
            f"{moe_layer_hp}.mlp.gate.e_score_correction_bias" in shapes
        )
        moe_router_bias = self.moe_router_bias or (
            f"{moe_layer_hp}.mlp.router.bias" in shapes
            or f"{moe_layer_hp}.mlp.gate.bias" in shapes
        )
        moe_expert_bias = self.moe_expert_bias or (
            f"{moe_layer_hp}.mlp.experts.gate_up_proj_bias" in shapes
            or f"{moe_layer_hp}.mlp.experts.down_proj_bias" in shapes
        )
        if f"{moe_layer_hp}.block_sparse_moe.gate.weight" in shapes:
            expert_naming = "block_sparse_moe"
        elif (
            f"{moe_layer_hp}.mlp.gate.weight" in shapes
            or f"{moe_layer_hp}.mlp.router.weight" in shapes
        ):
            expert_naming = "mlp"
        else:
            expert_naming = self.expert_naming

        head_dim = self.head_dim
        num_kv_heads = self.num_key_value_heads
        if kv_lora_rank > 0 and qk_nope > 0 and qk_rope > 0:
            v_hd = v_hd if v_hd > 0 else qk_nope
            head_dim = max(qk_nope + qk_rope, v_hd)
            num_kv_heads = self.num_attention_heads

        # Block-pooled Sparse Attention Indexer (QSA / DSA) header refinement
        indexer_n_heads = self.indexer_n_heads
        indexer_kv_heads = self.indexer_kv_heads
        indexer_head_dim = self.indexer_head_dim
        idx_qk_key = f"{attn_hp}.self_attn.indexer.index_qk_proj.weight"
        idx_qn_key = f"{attn_hp}.self_attn.indexer.q_layernorm.weight"
        if idx_qk_key in shapes and len(shapes[idx_qk_key]) == 2:
            if indexer_head_dim <= 0 and idx_qn_key in shapes:
                indexer_head_dim = int(shapes[idx_qn_key][0])
            if indexer_head_dim > 0 and indexer_n_heads <= 0:
                total_idx_h = int(shapes[idx_qk_key][0]) // indexer_head_dim
                indexer_n_heads = max(0, total_idx_h - indexer_kv_heads)

        return replace(
            self,
            head_dim=head_dim,
            num_key_value_heads=num_kv_heads,
            tie_word_embeddings=tie,
            lm_head_out_features=lm_head_out_features,
            qk_norm=qk_norm,
            attn_output_gate=attn_output_gate,
            attention_sinks=attention_sinks,
            layer_types=layer_types,
            linear_num_key_heads=lin_k_heads,
            linear_num_value_heads=lin_v_heads,
            linear_key_head_dim=lin_k_dim,
            linear_value_head_dim=lin_v_dim,
            linear_conv_kernel_dim=lin_conv_k,
            hc_count=hc_count,
            hc_lowrank=hc_lowrank,
            indexer_n_heads=indexer_n_heads,
            indexer_kv_heads=indexer_kv_heads,
            indexer_head_dim=indexer_head_dim,
            qkv_bias=qkv_bias,
            o_proj_bias=o_proj_bias,
            norm_type=norm_type,
            norm_bias=norm_bias,
            offset_rms_norm=offset_rms_norm,
            post_norm_sandwich=post_norm,
            mlp_gated=mlp_gated,
            mlp_bias=mlp_bias,
            parallel_attn_mlp=parallel_attn_mlp,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            qk_nope_head_dim=qk_nope,
            qk_rope_head_dim=qk_rope,
            v_head_dim=v_hd,
            first_k_dense_replace=first_k_dense,
            shared_expert_intermediate_size=shared_inter,
            shared_expert_gate=shared_gate,
            moe_use_score_bias=moe_score_bias,
            moe_router_bias=moe_router_bias,
            moe_expert_bias=moe_expert_bias,
            expert_naming=expert_naming,
            weight_prefix=prefix,
            layer_container=container,
        )

    @classmethod
    def from_manifest(
        cls, source: str | Path | Mapping[str, Any]
    ) -> CausalLMGeometry:
        """Parse a schema-v1 Kern-style ``manifest.json``."""

        if isinstance(source, Mapping):
            payload = dict(source)
        else:
            path = Path(source)
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise GeometryError(f"cannot load manifest from {path}") from exc
        if not isinstance(payload, dict):
            raise GeometryError("manifest payload must be a JSON object")
        version = int(payload.get("schema_version", 0))
        if version != 1:
            raise GeometryError(f"unsupported manifest schema_version {version!r}")
        meta = payload.get("metadata")
        if not isinstance(meta, dict):
            raise GeometryError("manifest is missing metadata object")

        weights = payload.get("weights", ())
        dense_inter = 0
        shared_inter = int(meta.get("shared_expert_intermediate_size", 0))
        shared_gate = bool(meta.get("shared_expert_gate", False))
        expert_naming = (
            "block_sparse_moe" if meta.get("model_type") == "mixtral" else "mlp"
        )
        weight_prefix = str(meta.get("weight_prefix", "model."))
        layer_container = str(meta.get("layer_container", "layers"))
        if isinstance(weights, list):
            for entry in weights:
                if not isinstance(entry, dict):
                    continue
                name = str(entry.get("name", ""))
                shape = entry.get("shape", ())
                sources = entry.get("sources", ())
                if name.endswith(".mlp.down_proj.weight") and len(shape) == 2:
                    dense_inter = max(dense_inter, int(shape[1]))
                if (
                    name.endswith(".mlp.shared_expert.down_proj.weight")
                    and len(shape) == 2
                ):
                    shared_inter = max(shared_inter, int(shape[1]))
                if name.endswith(".mlp.shared_expert_gate.weight"):
                    shared_gate = True
                if name == "embed_tokens.weight" and isinstance(sources, list) and sources:
                    src0 = str(sources[0])
                    for suffix in (
                        "embed_tokens.weight",
                        "tok_embeddings.weight",
                        "wte.weight",
                        "word_embeddings.weight",
                        "embed_in.weight",
                    ):
                        if src0.endswith(suffix):
                            weight_prefix = src0[: -len(suffix)]
                            break
                if isinstance(sources, list):
                    for src in sources:
                        if ".block_sparse_moe." in str(src):
                            expert_naming = "block_sparse_moe"
                            break

        num_experts = int(meta.get("num_experts", 0))
        moe_inter = int(meta.get("moe_intermediate_size", 0))
        if dense_inter <= 0:
            dense_inter = moe_inter if moe_inter > 0 else int(meta["hidden_size"])

        geom = cls(
            model_type=str(meta["model_type"]),
            vocab_size=int(meta["vocab_size"]),
            hidden_size=int(meta["hidden_size"]),
            intermediate_size=dense_inter,
            num_hidden_layers=int(meta["num_layers"]),
            num_attention_heads=int(meta["num_attention_heads"]),
            num_key_value_heads=int(meta["num_key_value_heads"]),
            head_dim=int(meta["head_dim"]),
            max_position_embeddings=int(meta["max_position_embeddings"]),
            rms_norm_eps=float(meta.get("rms_norm_eps", 1e-6)),
            rope_theta=float(meta.get("rope_theta", 10_000.0)),
            tie_word_embeddings=bool(meta.get("tie_word_embeddings", False)),
            is_causal=bool(meta.get("is_causal", True)),
            lm_head_out_features=int(meta.get("lm_head_out_features", 0)),
            qkv_bias=bool(meta.get("qkv_bias", False)),
            o_proj_bias=bool(meta.get("o_proj_bias", False)),
            qk_norm=bool(meta.get("qk_norm", False)),
            qk_l2_norm=bool(meta.get("qk_l2_norm", False)),
            attn_output_gate=bool(meta.get("attn_output_gate", False)),
            attention_sinks=bool(meta.get("attention_sinks", False)),
            sliding_window=int(meta.get("sliding_window", 0)),
            layer_types=tuple(str(x) for x in meta.get("layer_types", ())),
            linear_num_key_heads=int(meta.get("linear_num_key_heads", 0)),
            linear_num_value_heads=int(meta.get("linear_num_value_heads", 0)),
            linear_key_head_dim=int(meta.get("linear_key_head_dim", 0)),
            linear_value_head_dim=int(meta.get("linear_value_head_dim", 0)),
            linear_conv_kernel_dim=int(meta.get("linear_conv_kernel_dim", 4)),
            gdn_output_gate_type=str(meta.get("gdn_output_gate_type", "silu")),
            hc_count=max(1, int(meta.get("hc_count", 1))),
            hc_lowrank=int(meta.get("hc_lowrank", 0)),
            ple_layer_ids=tuple(int(x) for x in meta.get("ple_layer_ids", ())),
            ple_embed_dim=int(meta.get("ple_embed_dim", 0)),
            ple_conv_kernel_size=int(meta.get("ple_conv_kernel_size", 0)),
            ngram_size=int(meta.get("ngram_size", 0)),
            heads_per_ngram=int(meta.get("heads_per_ngram", 0)),
            split_ngram_parts=int(meta.get("split_ngram_parts", 0)),
            eos_token_id=int(meta.get("eos_token_id", 0)),
            indexer_n_heads=int(meta.get("indexer_n_heads", 0)),
            indexer_kv_heads=int(meta.get("indexer_kv_heads", 1)),
            indexer_head_dim=int(meta.get("indexer_head_dim", 0)),
            indexer_budget=int(meta.get("indexer_budget", 0)),
            indexer_compress_ratio=int(meta.get("indexer_compress_ratio", 0)),
            no_rope_layers=tuple(int(x) for x in meta.get("no_rope_layers", ())),
            attn_temperature_tuning=bool(meta.get("attn_temperature_tuning", False)),
            attn_scale=float(meta.get("attn_scale", 0.1)),
            floor_scale=float(meta.get("floor_scale", 8192.0)),
            hidden_act=str(meta.get("hidden_act", "silu")),
            swiglu_limit=float(meta.get("swiglu_limit", 0.0)),
            swiglu_alpha=float(meta.get("swiglu_alpha", 1.702)),
            norm_type=str(meta.get("norm_type", "rms_norm")),
            norm_bias=bool(meta.get("norm_bias", False)),
            offset_rms_norm=bool(meta.get("offset_rms_norm", False)),
            post_norm_sandwich=bool(meta.get("post_norm_sandwich", False)),
            mlp_gated=bool(meta.get("mlp_gated", True)),
            mlp_bias=bool(meta.get("mlp_bias", False)),
            parallel_attn_mlp=bool(meta.get("parallel_attn_mlp", False)),
            final_logit_softcapping=float(
                meta.get("final_logit_softcapping", 0.0)
            ),
            q_lora_rank=int(meta.get("q_lora_rank", 0)),
            kv_lora_rank=int(meta.get("kv_lora_rank", 0)),
            qk_nope_head_dim=int(meta.get("qk_nope_head_dim", 0)),
            qk_rope_head_dim=int(meta.get("qk_rope_head_dim", 0)),
            v_head_dim=int(meta.get("v_head_dim", 0)),
            num_experts=num_experts,
            experts_per_token=int(meta.get("experts_per_token", 0)),
            moe_intermediate_size=moe_inter,
            norm_topk_prob=bool(meta.get("norm_topk_prob", False)),
            moe_scoring_func=str(meta.get("moe_scoring_func", "softmax")),
            moe_use_score_bias=bool(meta.get("moe_use_score_bias", False)),
            moe_router_bias=bool(meta.get("moe_router_bias", False)),
            moe_expert_bias=bool(meta.get("moe_expert_bias", False)),
            routed_scaling_factor=float(meta.get("routed_scaling_factor", 1.0)),
            shared_expert_intermediate_size=shared_inter,
            shared_expert_gate=shared_gate,
            first_k_dense_replace=int(meta.get("first_k_dense_replace", 0)),
            decoder_sparse_step=int(meta.get("decoder_sparse_step", 1)),
            mlp_only_layers=tuple(int(i) for i in meta.get("mlp_only_layers", ())),
            embedding_multiplier=float(meta.get("embedding_multiplier", 1.0)),
            residual_multiplier=float(meta.get("residual_multiplier", 1.0)),
            attention_multiplier=float(meta.get("attention_multiplier", 0.0)),
            logit_scale=float(meta.get("logit_scale", 1.0)),
            partial_rotary_factor=float(meta.get("partial_rotary_factor", 1.0)),
            rotary_style=str(meta.get("rotary_style", "neox")),
            rope_type=str(meta.get("rope_type", "default")),
            rope_factor=float(meta.get("rope_factor", 1.0)),
            rope_low_freq_factor=float(meta.get("rope_low_freq_factor", 1.0)),
            rope_high_freq_factor=float(meta.get("rope_high_freq_factor", 4.0)),
            rope_beta_fast=float(meta.get("rope_beta_fast", 32.0)),
            rope_beta_slow=float(meta.get("rope_beta_slow", 1.0)),
            rope_mscale=float(meta.get("rope_mscale", 1.0)),
            rope_mscale_all_dim=float(meta.get("rope_mscale_all_dim", 0.0)),
            rope_attention_factor=float(meta.get("rope_attention_factor", 0.0)),
            rope_short_factor=tuple(
                float(x) for x in meta.get("rope_short_factor", ())
            ),
            rope_long_factor=tuple(
                float(x) for x in meta.get("rope_long_factor", ())
            ),
            rope_original_max_positions=int(
                meta.get("rope_original_max_positions", 0)
            ),
            num_loops=max(1, int(meta.get("num_loops", 1))),
            skip_loop_final_norm=bool(meta.get("skip_loop_final_norm", False)),
            expert_naming=expert_naming,
            weight_prefix=weight_prefix,
            layer_container=layer_container,
        )
        geom.validate()
        return geom

    @classmethod
    def from_hf_config(
        cls, source: str | Path | Mapping[str, Any]
    ) -> CausalLMGeometry:
        """Parse any HuggingFace causal-LM ``config.json`` (including nested VLMs & MLA)."""

        if isinstance(source, Mapping):
            raw_payload = dict(source)
        else:
            path = Path(source)
            try:
                raw_payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise GeometryError(f"cannot load config from {path}") from exc
        if not isinstance(raw_payload, dict):
            raise GeometryError("model config must be a JSON object")
        payload = unwrap_text_config(raw_payload)
        is_causal = bool(payload.get("is_causal", True))
        if payload.get("use_bidirectional_attention") is True:
            is_causal = False

        raw_mt = payload.get("model_type")
        if isinstance(raw_mt, str) and raw_mt:
            model_type = raw_mt
        else:
            archs = payload.get("architectures", ())
            inferred = (
                _ARCHITECTURE_TO_MODEL_TYPE.get(str(archs[0]), "")
                if isinstance(archs, (list, tuple)) and archs
                else ""
            )
            model_type = inferred or "causal_lm"

        hidden_size = positive_int(
            payload, "hidden_size", default=int(payload.get("n_embd") or 0) or None
        )
        num_heads = positive_int(
            payload,
            "num_attention_heads",
            default=int(payload.get("n_head") or 0) or None,
        )
        num_kv_heads = positive_int(
            payload, "num_key_value_heads", default=num_heads
        )

        # DeepSeek-V2/V3/R1/Kimi-K2 MLA fields
        q_lora_rank = int(payload.get("q_lora_rank") or 0)
        kv_lora_rank = int(payload.get("kv_lora_rank") or 0)
        qk_nope = int(payload.get("qk_nope_head_dim") or 0)
        qk_rope = int(payload.get("qk_rope_head_dim") or 0)
        v_hd = int(payload.get("v_head_dim") or 0)
        is_mla = kv_lora_rank > 0 and qk_nope > 0 and qk_rope > 0

        if is_mla:
            if v_hd <= 0:
                v_hd = qk_nope
            head_dim = max(qk_nope + qk_rope, v_hd)
            # Decompressed MLA writes one K/V head per attention head into PagedKVCache.
            num_kv_heads = num_heads
        else:
            explicit_head_dim = "head_dim" in payload
            head_dim = positive_int(
                payload, "head_dim", default=hidden_size // num_heads
            )
            if hidden_size != num_heads * head_dim and not explicit_head_dim:
                raise GeometryError(
                    "hidden_size and attention heads disagree unless head_dim is "
                    "declared explicitly"
                )
        if num_heads % num_kv_heads:
            raise GeometryError("GQA head counts are not divisible")

        max_pos = positive_int(
            payload,
            "max_position_embeddings",
            default=int(
                payload.get("model_max_length")
                or payload.get("n_positions")
                or 0
            )
            or None,
        )
        raw_layer_types = tuple(str(x) for x in payload.get("layer_types", ()))
        sliding_window = int(payload.get("sliding_window") or 0)
        if sliding_window > 0 and not raw_layer_types:
            # Uniform sliding-window model (e.g. Mistral v0.1): keep historical cap
            max_pos = min(max_pos, sliding_window)
        raw_no_rope = payload.get("no_rope_layers", ())
        no_rope_layers: tuple[int, ...]
        if isinstance(raw_no_rope, list) and raw_no_rope and all(
            v in (0, 1, True, False) for v in raw_no_rope
        ) and len(raw_no_rope) == int(
            payload.get("num_hidden_layers", payload.get("n_layer", 0)) or 0
        ):
            # Llama-4 convention: 1 = use RoPE, 0 = NoPE!
            no_rope_layers = tuple(idx for idx, flag in enumerate(raw_no_rope) if not flag)
        else:
            no_rope_layers = tuple(int(idx) for idx in raw_no_rope)
        qk_l2_norm = bool(payload.get("use_qk_norm", False))
        attn_temp_tuning = bool(payload.get("attn_temperature_tuning", False))
        attn_scale = float(payload.get("attn_scale", 0.1))
        floor_scale = float(payload.get("floor_scale", 8192.0))
        swiglu_limit = float(payload.get("swiglu_limit", 0.0) or 0.0)
        swiglu_alpha = float(payload.get("swiglu_alpha", 1.702) or 1.702)
        if model_type == "gpt_oss" and swiglu_limit <= 0.0:
            swiglu_limit = 7.0

        scales = parse_model_scales(payload, model_type, head_dim)
        if is_mla and scales["attention_multiplier"] == 0.0:
            scales["attention_multiplier"] = (qk_nope + qk_rope) ** -0.5
        rope = parse_rope_facts(payload, model_type, head_dim)

        num_experts = int(
            payload.get("num_experts")
            or payload.get("num_local_experts")
            or payload.get("n_routed_experts")
            or 0
        )
        if num_experts > 0:
            experts_per_token = positive_int(
                payload,
                "num_experts_per_tok",
                default=int(payload.get("num_selected_experts") or 0) or None,
            )
            moe_inter = positive_int(
                payload,
                "moe_intermediate_size",
                default=int(payload.get("intermediate_size", 0)) or None,
            )
            dense_inter = (
                1
                if model_type == "mixtral"
                else int(payload.get("intermediate_size") or moe_inter)
            )
            sparse_step = positive_int(payload, "decoder_sparse_step", default=1)
            mlp_only_raw = payload.get("mlp_only_layers", ())
            if not mlp_only_raw and isinstance(payload.get("mlp_layer_types"), list):
                mlp_only_raw = [
                    idx
                    for idx, kind in enumerate(payload["mlp_layer_types"])
                    if str(kind).lower() == "dense"
                ]
            mlp_only = tuple(int(i) for i in mlp_only_raw)
            expert_naming = (
                "block_sparse_moe"
                if (model_type == "mixtral" or "num_local_experts" in payload)
                else "mlp"
            )
        else:
            experts_per_token = 0
            moe_inter = 0
            dense_inter = positive_int(
                payload,
                "intermediate_size",
                default=int(payload.get("ffn_dim") or payload.get("n_inner") or 4 * hidden_size),
            )
            sparse_step = 1
            mlp_only = ()
            expert_naming = "mlp"

        first_k_dense = int(
            payload.get(
                "first_k_dense_replace",
                1 if model_type == "minicpm5_moe" and not mlp_only else 0,
            )
            or 0
        )
        default_moe_scoring = "sigmoid" if model_type == "minicpm5_moe" else "softmax"
        moe_scoring = str(payload.get("scoring_func") or default_moe_scoring).lower()
        moe_score_bias = bool(
            payload.get("moe_use_score_bias", model_type == "minicpm5_moe")
        )
        shared_inter = int(payload.get("shared_expert_intermediate_size") or 0)
        if shared_inter <= 0:
            n_shared = int(payload.get("n_shared_experts") or 0)
            if n_shared > 0 and moe_inter > 0:
                shared_inter = n_shared * moe_inter
        shared_gate = bool(payload.get("shared_expert_gate", False))
        routed_scale = float(
            payload.get("routed_scaling_factor", payload.get("route_scale", 1.0))
            or 1.0
        )

        default_qkv_bias = model_type in _DEFAULT_QKV_BIAS_TYPES
        qkv_bias = bool(
            payload.get(
                "attention_bias",
                payload.get("qkv_bias", default_qkv_bias),
            )
        )
        o_proj_bias = bool(payload.get("o_proj_bias", payload.get("o_bias", False)))
        tie_word = (
            True
            if model_type in _DEFAULT_TIED_TYPES
            else bool(payload.get("tie_word_embeddings", False))
        )
        default_theta = (
            5_000_000.0
            if model_type == "minicpm5_moe"
            else (1_000_000.0 if model_type in _DEFAULT_1M_ROPE_TYPES else 10_000.0)
        )
        rope_param_theta = _extract_rope_theta(payload)
        rope_theta = float(
            payload.get(
                "rope_theta",
                rope_param_theta if rope_param_theta is not None else default_theta,
            )
        )
        qk_norm = bool(
            payload.get(
                "qk_norm",
                model_type in {"qwen3", "qwen3_moe", "gemma3", "gemma3_text"}
                or model_type in _QWEN35_FAMILY_TYPES,
            )
        )
        hidden_act = str(
            payload.get("hidden_activation")
            or payload.get("hidden_act")
            or payload.get("activation_function")
            or "silu"
        ).lower()
        norm_type = str(
            payload.get(
                "norm_type",
                "layer_norm"
                if model_type in {"starcoder2", "phi", "gpt_neox", "falcon", "opt"}
                else "rms_norm",
            )
        ).lower()
        norm_bias = bool(
            payload.get("norm_bias", norm_type == "layer_norm")
        )
        offset_rms_norm = bool(
            payload.get("offset_rms_norm", model_type in _OFFSET_RMS_NORM_TYPES)
        )
        post_norm_sandwich = bool(
            payload.get(
                "post_norm_sandwich",
                model_type in {"gemma2", "gemma3", "gemma3_text"},
            )
        )
        mlp_gated = bool(
            payload.get(
                "mlp_gated",
                model_type not in {"starcoder2", "phi", "gpt_neox", "falcon", "opt"},
            )
        )
        mlp_bias = bool(
            payload.get(
                "mlp_bias",
                model_type in {"starcoder2", "phi", "gpt_neox", "opt"},
            )
        )
        parallel_attn_mlp = bool(
            payload.get(
                "parallel_attn_mlp",
                payload.get(
                    "use_parallel_residual",
                    payload.get(
                        "parallel_attn",
                        model_type in {"phi", "cohere", "cohere2"},
                    ),
                ),
            )
        )
        softcap = float(payload.get("final_logit_softcapping") or 0.0)
        eps = float(
            payload.get(
                "rms_norm_eps",
                payload.get(
                    "layer_norm_eps",
                    payload.get("layer_norm_epsilon", payload.get("norm_epsilon", 1e-6)),
                ),
            )
        )

        geom = cls(
            model_type=model_type,
            vocab_size=positive_int(payload, "vocab_size"),
            hidden_size=hidden_size,
            intermediate_size=dense_inter,
            num_hidden_layers=positive_int(
                payload,
                "num_hidden_layers",
                default=int(payload.get("n_layer") or 0) or None,
            ),
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            max_position_embeddings=max_pos,
            rms_norm_eps=eps,
            rope_theta=rope_theta,
            tie_word_embeddings=tie_word,
            is_causal=is_causal,
            qkv_bias=qkv_bias,
            o_proj_bias=o_proj_bias,
            qk_norm=qk_norm,
            qk_l2_norm=qk_l2_norm,
            attn_output_gate=bool(
                payload.get(
                    "attn_output_gate",
                    payload.get(
                        "use_gated_attention",
                        model_type == "minicpm5_moe"
                        or model_type in _QWEN35_FAMILY_TYPES,
                    ),
                )
            ),
            attention_sinks=bool(
                payload.get("attention_sinks", model_type == "gpt_oss")
            ),
            sliding_window=sliding_window,
            layer_types=(
                raw_layer_types
                if raw_layer_types
                else (
                    tuple(
                        "full_attention"
                        if (i + 1) % int(payload["full_attention_interval"]) == 0
                        else "linear_attention"
                        for i in range(
                            positive_int(
                                payload,
                                "num_hidden_layers",
                                default=int(payload.get("n_layer") or 0) or None,
                            )
                        )
                    )
                    if int(payload.get("full_attention_interval") or 0) > 0
                    and int(payload.get("linear_num_value_heads") or 0) > 0
                    else ()
                )
            ),
            linear_num_key_heads=int(payload.get("linear_num_key_heads") or 0),
            linear_num_value_heads=int(payload.get("linear_num_value_heads") or 0),
            linear_key_head_dim=int(payload.get("linear_key_head_dim") or 0),
            linear_value_head_dim=int(payload.get("linear_value_head_dim") or 0),
            linear_conv_kernel_dim=int(payload.get("linear_conv_kernel_dim") or 4),
            gdn_output_gate_type=str(payload.get("output_gate_type") or "silu"),
            hc_count=max(1, int(payload.get("hc_count") or 1)),
            hc_lowrank=int(payload.get("hc_lowrank") or 0),
            ple_layer_ids=tuple(int(x) for x in (payload.get("ple_layer_ids") or ())),
            ple_embed_dim=int(payload.get("ple_embed_dim") or 0),
            ple_conv_kernel_size=int(payload.get("ple_conv_kernel_size") or 0),
            ngram_size=int(payload.get("ngram_size") or 0),
            heads_per_ngram=int(payload.get("heads_per_ngram") or 0),
            split_ngram_parts=int(payload.get("split_ngram_parts") or 0),
            eos_token_id=(
                int(payload["eos_token_id"][-1])
                if isinstance(payload.get("eos_token_id"), list) and payload["eos_token_id"]
                else int(payload.get("eos_token_id") or 0)
            ),
            indexer_n_heads=int(payload.get("indexer_n_heads") or 0),
            indexer_kv_heads=int(payload.get("indexer_kv_heads") or 1),
            indexer_head_dim=int(payload.get("indexer_head_dim") or 0),
            indexer_budget=int(payload.get("indexer_budget") or 0),
            indexer_compress_ratio=int(payload.get("indexer_compress_ratio") or 0),
            no_rope_layers=no_rope_layers,
            attn_temperature_tuning=attn_temp_tuning,
            attn_scale=attn_scale,
            floor_scale=floor_scale,
            hidden_act=(
                "swiglu_oai"
                if (swiglu_limit > 0.0 or model_type == "gpt_oss")
                else hidden_act
            ),
            swiglu_limit=swiglu_limit,
            swiglu_alpha=swiglu_alpha,
            norm_type=norm_type,
            norm_bias=norm_bias,
            offset_rms_norm=offset_rms_norm or int(payload.get("hc_count") or 1) > 1,
            post_norm_sandwich=post_norm_sandwich,
            mlp_gated=mlp_gated,
            mlp_bias=mlp_bias,
            parallel_attn_mlp=parallel_attn_mlp,
            final_logit_softcapping=softcap,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            qk_nope_head_dim=qk_nope,
            qk_rope_head_dim=qk_rope,
            v_head_dim=v_hd,
            num_experts=num_experts,
            experts_per_token=experts_per_token,
            moe_intermediate_size=moe_inter,
            norm_topk_prob=bool(
                payload.get(
                    "norm_topk_prob",
                    int(payload.get("hc_count") or 1) > 1
                    or model_type == "minicpm5_moe",
                )
            ),
            moe_scoring_func=moe_scoring,
            moe_use_score_bias=moe_score_bias,
            moe_router_bias=bool(
                payload.get("moe_router_bias", model_type == "gpt_oss")
            ),
            moe_expert_bias=bool(
                payload.get("moe_expert_bias", model_type == "gpt_oss")
            ),
            routed_scaling_factor=routed_scale,
            shared_expert_intermediate_size=shared_inter,
            shared_expert_gate=shared_gate,
            first_k_dense_replace=first_k_dense,
            decoder_sparse_step=sparse_step,
            mlp_only_layers=mlp_only,
            num_loops=max(1, int(payload.get("num_loops", 1))),
            skip_loop_final_norm=bool(payload.get("skip_loop_final_norm", False)),
            expert_naming=expert_naming,
            **scales,
            **rope,
        )
        geom.validate()
        return geom

    def validate(self) -> None:
        if self.head_dim % 2:
            raise GeometryError("RoPE head_dim must be even")
        if self.is_mla and self.qk_rope_head_dim % 2:
            raise GeometryError("MLA qk_rope_head_dim must be even")
        rotary_dim = (
            float(self.qk_rope_head_dim)
            if self.is_mla
            else self.head_dim * self.partial_rotary_factor
        )
        if (
            not 0 < self.partial_rotary_factor <= 1
            or not rotary_dim.is_integer()
            or int(rotary_dim) % 2
        ):
            raise GeometryError("partial rotary_dim must be even")
        if self.rotary_style not in {"neox", "interleaved"}:
            raise GeometryError(f"unsupported rotary_style {self.rotary_style!r}")
        if self.norm_type not in {"rms_norm", "layer_norm"}:
            raise GeometryError(f"unsupported norm_type {self.norm_type!r}")
        if self.moe_scoring_func not in {"softmax", "sigmoid"}:
            raise GeometryError(
                f"unsupported moe_scoring_func {self.moe_scoring_func!r}"
            )
        if self.rope_type not in {"default", "linear", "llama3", "yarn", "longrope"}:
            raise GeometryError(f"unsupported rope_type {self.rope_type!r}")
        if self.rope_short_factor or self.rope_long_factor:
            expected = int(rotary_dim) // 2
            if (
                len(self.rope_short_factor) != expected
                or len(self.rope_long_factor) != expected
            ):
                raise GeometryError(
                    f"LongRoPE factors must contain {expected} values"
                )
            if self.rope_original_max_positions <= 0:
                raise GeometryError(
                    "LongRoPE requires a positive original_max_position_embeddings"
                )
        if self.rms_norm_eps <= 0 or self.rope_theta <= 0:
            raise GeometryError("norm and RoPE facts must be positive")
        if any(i < 0 or i >= self.num_hidden_layers for i in self.mlp_only_layers):
            raise GeometryError("mlp_only_layers contains an invalid layer index")
        if self.num_experts > 0:
            if min(self.experts_per_token, self.moe_intermediate_size) <= 0:
                raise GeometryError("MoE expert facts are missing")
            if self.experts_per_token > self.num_experts:
                raise GeometryError("top-k exceeds the expert count")
        if self.num_loops <= 0:
            raise GeometryError("num_loops must be positive")

    @property
    def uses_gelu(self) -> bool:
        return self.hidden_act in _GELU_ACTS

    def is_moe_layer(self, layer_index: int) -> bool:
        return (
            self.num_experts > 0
            and layer_index >= self.first_k_dense_replace
            and layer_index not in self.mlp_only_layers
            and (layer_index + 1) % self.decoder_sparse_step == 0
        )

    @property
    def expert_projection_names(self) -> tuple[str, str, str]:
        if self.expert_naming == "block_sparse_moe" or self.model_type == "mixtral":
            return ("w1", "w3", "w2")
        return ("gate_proj", "up_proj", "down_proj")

    def to_hf_config_dict(self) -> dict[str, Any]:
        """Serialize geometry to a standard HuggingFace ``config.json`` dict."""

        payload: dict[str, Any] = {
            "model_type": self.model_type,
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "max_position_embeddings": self.max_position_embeddings,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_theta": self.rope_theta,
            "tie_word_embeddings": self.tie_word_embeddings,
            "attention_bias": self.qkv_bias,
            "qk_norm": self.qk_norm,
            "hidden_act": self.hidden_act,
        }
        if self.o_proj_bias:
            payload["o_proj_bias"] = True
        if self.norm_type != "rms_norm":
            payload["norm_type"] = self.norm_type
            payload["norm_bias"] = self.norm_bias
        if self.offset_rms_norm:
            payload["offset_rms_norm"] = True
        if self.attn_output_gate:
            payload["attn_output_gate"] = True
        if self.partial_rotary_factor != 1.0:
            payload["partial_rotary_factor"] = self.partial_rotary_factor
        if self.layer_types:
            payload["layer_types"] = list(self.layer_types)
        if self.linear_num_value_heads > 0:
            payload["linear_num_key_heads"] = self.linear_num_key_heads
            payload["linear_num_value_heads"] = self.linear_num_value_heads
            payload["linear_key_head_dim"] = self.linear_key_head_dim
            payload["linear_value_head_dim"] = self.linear_value_head_dim
            payload["linear_conv_kernel_dim"] = self.linear_conv_kernel_dim
            payload["output_gate_type"] = self.gdn_output_gate_type
        if self.post_norm_sandwich:
            payload["post_norm_sandwich"] = True
        if not self.mlp_gated:
            payload["mlp_gated"] = False
        if self.mlp_bias:
            payload["mlp_bias"] = True
        if self.parallel_attn_mlp:
            payload["parallel_attn_mlp"] = True
        if self.final_logit_softcapping > 0:
            payload["final_logit_softcapping"] = self.final_logit_softcapping
        if self.is_mla:
            payload["q_lora_rank"] = self.q_lora_rank
            payload["kv_lora_rank"] = self.kv_lora_rank
            payload["qk_nope_head_dim"] = self.qk_nope_head_dim
            payload["qk_rope_head_dim"] = self.qk_rope_head_dim
            payload["v_head_dim"] = self.v_head_dim
        if self.num_experts > 0:
            if self.expert_naming == "block_sparse_moe":
                payload["num_local_experts"] = self.num_experts
            else:
                payload["num_experts"] = self.num_experts
                payload["moe_intermediate_size"] = self.moe_intermediate_size
                payload["decoder_sparse_step"] = self.decoder_sparse_step
                payload["mlp_only_layers"] = list(self.mlp_only_layers)
            payload["num_experts_per_tok"] = self.experts_per_token
            payload["norm_topk_prob"] = self.norm_topk_prob
            if self.moe_scoring_func != "softmax":
                payload["scoring_func"] = self.moe_scoring_func
            if self.moe_use_score_bias:
                payload["moe_use_score_bias"] = True
            if self.first_k_dense_replace > 0:
                payload["first_k_dense_replace"] = self.first_k_dense_replace
            if self.routed_scaling_factor != 1.0:
                payload["routed_scaling_factor"] = self.routed_scaling_factor
            if self.shared_expert_intermediate_size > 0:
                payload["shared_expert_intermediate_size"] = (
                    self.shared_expert_intermediate_size
                )
            if self.shared_expert_gate:
                payload["shared_expert_gate"] = True
        if self.num_loops > 1:
            payload["num_loops"] = self.num_loops
            payload["skip_loop_final_norm"] = self.skip_loop_final_norm
        if self.rope_type != "default":
            rope_cfg: dict[str, Any] = {
                "rope_type": self.rope_type,
                "factor": self.rope_factor,
            }
            if self.rope_original_max_positions > 0:
                rope_cfg["original_max_position_embeddings"] = (
                    self.rope_original_max_positions
                )
            if self.rope_type == "llama3":
                rope_cfg["low_freq_factor"] = self.rope_low_freq_factor
                rope_cfg["high_freq_factor"] = self.rope_high_freq_factor
            elif self.rope_type == "yarn":
                rope_cfg["beta_fast"] = self.rope_beta_fast
                rope_cfg["beta_slow"] = self.rope_beta_slow
                rope_cfg["mscale"] = self.rope_mscale
                rope_cfg["mscale_all_dim"] = self.rope_mscale_all_dim
            payload["rope_scaling"] = rope_cfg
        return payload


def _extract_rope_theta(payload: Mapping[str, Any]) -> float | None:
    for key in ("rope_parameters", "rope_scaling"):
        sub = payload.get(key)
        if isinstance(sub, Mapping):
            if "rope_theta" in sub and sub["rope_theta"] is not None:
                return float(sub["rope_theta"])
            full_attn = sub.get("full_attention")
            if isinstance(full_attn, Mapping) and full_attn.get("rope_theta"):
                return float(full_attn["rope_theta"])
    return None


def parse_rope_facts(
    payload: Mapping[str, Any],
    model_type: str,
    head_dim: int,
) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "partial_rotary_factor": 1.0,
        "rotary_style": "neox",
        "rope_type": "default",
        "rope_factor": 1.0,
        "rope_low_freq_factor": 1.0,
        "rope_high_freq_factor": 4.0,
        "rope_beta_fast": 32.0,
        "rope_beta_slow": 1.0,
        "rope_mscale": 1.0,
        "rope_mscale_all_dim": 0.0,
        "rope_attention_factor": 0.0,
        "rope_short_factor": (),
        "rope_long_factor": (),
        "rope_original_max_positions": 0,
    }
    rope_raw = payload.get("rope_scaling") or payload.get("rope_parameters") or {}
    if not isinstance(rope_raw, Mapping):
        raise GeometryError("rope_scaling/rope_parameters must be an object")
    rope: Mapping[str, Any] = (
        rope_raw["full_attention"]
        if isinstance(rope_raw.get("full_attention"), Mapping)
        else rope_raw
    )

    if model_type == "ernie4_5":
        try:
            partial = float(rope.get("partial_rotary_factor", 0.5))
        except (TypeError, ValueError) as exc:
            raise GeometryError(
                "Ernie 4.5 partial_rotary_factor must be numeric"
            ) from exc
        rotary_dim = head_dim * partial
        if (
            not 0 < partial <= 1
            or not rotary_dim.is_integer()
            or int(rotary_dim) % 2
        ):
            raise GeometryError("Ernie 4.5 rotary_dim must be even and positive")
        defaults["partial_rotary_factor"] = partial
        defaults["rotary_style"] = "interleaved"
    else:
        partial_val = payload.get(
            "partial_rotary_factor",
            payload.get("rotary_pct", rope.get("partial_rotary_factor")),
        )
        if partial_val is not None:
            defaults["partial_rotary_factor"] = float(partial_val)
        if payload.get("rotary_style"):
            defaults["rotary_style"] = str(payload["rotary_style"])

    raw_type = str(rope.get("rope_type", rope.get("type", "default"))).lower()
    if raw_type in {"", "default", "base"}:
        return defaults
    if raw_type == "longrope":
        try:
            short = tuple(float(x) for x in rope["short_factor"])
            long = tuple(float(x) for x in rope["long_factor"])
            original = int(rope["original_max_position_embeddings"])
        except (KeyError, TypeError, ValueError) as exc:
            raise GeometryError(
                "LongRoPE requires numeric short_factor, long_factor "
                "and original_max_position_embeddings"
            ) from exc
        return {
            **defaults,
            "rope_type": "longrope",
            "rope_short_factor": short,
            "rope_long_factor": long,
            "rope_original_max_positions": original,
        }
    if raw_type == "linear":
        return {
            **defaults,
            "rope_type": "linear",
            "rope_factor": float(rope.get("factor", 1.0)),
        }
    if raw_type == "llama3":
        return {
            **defaults,
            "rope_type": "llama3",
            "rope_factor": float(rope.get("factor", 8.0)),
            "rope_low_freq_factor": float(rope.get("low_freq_factor", 1.0)),
            "rope_high_freq_factor": float(rope.get("high_freq_factor", 4.0)),
            "rope_original_max_positions": int(
                rope.get("original_max_position_embeddings", 8192)
            ),
        }
    if raw_type == "yarn":
        return {
            **defaults,
            "rope_type": "yarn",
            "rope_factor": float(rope.get("factor", 1.0)),
            "rope_beta_fast": float(rope.get("beta_fast", 32.0)),
            "rope_beta_slow": float(rope.get("beta_slow", 1.0)),
            "rope_mscale": float(rope.get("mscale", 1.0)),
            "rope_mscale_all_dim": float(rope.get("mscale_all_dim", 0.0)),
            "rope_attention_factor": float(rope.get("attention_factor", 0.0)),
            "rope_original_max_positions": int(
                rope.get("original_max_position_embeddings", 0)
            ),
        }
    return defaults


def parse_model_scales(
    payload: Mapping[str, Any],
    model_type: str,
    head_dim: int,
) -> dict[str, float]:
    defaults = {
        "embedding_multiplier": float(payload.get("embedding_multiplier", 1.0)),
        "residual_multiplier": float(payload.get("residual_multiplier", 1.0)),
        "attention_multiplier": float(payload.get("attention_multiplier", 0.0)),
        "logit_scale": float(payload.get("logit_scale", 1.0)),
    }
    if model_type in _GEMMA_FAMILY_TYPES:
        hidden_size = float(payload["hidden_size"])
        query_pre_attn = float(payload.get("query_pre_attn_scalar", head_dim))
        return {
            "embedding_multiplier": (
                float(payload["embedding_multiplier"])
                if "embedding_multiplier" in payload
                else math.sqrt(hidden_size)
            ),
            "residual_multiplier": 1.0,
            "attention_multiplier": query_pre_attn**-0.5,
            "logit_scale": 1.0,
        }
    if model_type == "minicpm":
        try:
            scale_emb = float(payload.get("scale_emb", 1.0))
            scale_depth = float(payload.get("scale_depth", 1.0))
            dim_model_base = float(
                payload.get("dim_model_base", payload["hidden_size"])
            )
            hidden_size = float(payload["hidden_size"])
            num_layers = float(payload["num_hidden_layers"])
        except (KeyError, TypeError, ValueError) as exc:
            raise GeometryError("MiniCPM scales must be numeric") from exc
        if (
            min(scale_emb, scale_depth, dim_model_base, hidden_size, num_layers)
            <= 0
        ):
            raise GeometryError("MiniCPM scales must be positive")
        return {
            "embedding_multiplier": scale_emb,
            "residual_multiplier": scale_depth / (num_layers**0.5),
            "attention_multiplier": 0.0,
            "logit_scale": dim_model_base / hidden_size,
        }
    if model_type != "granite":
        return defaults
    if any(
        payload.get(key, False) is True
        for key in ("bias", "attention_bias", "mlp_bias")
    ):
        raise GeometryError(
            "Granite bias variants require an explicit first-party implementation"
        )
    try:
        embedding = float(payload.get("embedding_multiplier", 1.0))
        residual = float(payload.get("residual_multiplier", 1.0))
        attention = float(payload.get("attention_multiplier", 0.0))
        logit_scale = float(payload.get("logit_scale", 1.0))
        logits_scaling = float(payload.get("logits_scaling", 1.0))
    except (TypeError, ValueError) as exc:
        raise GeometryError("Granite scaling factors must be numeric") from exc
    if min(embedding, residual, logits_scaling) <= 0:
        raise GeometryError("Granite scaling factors must be positive")
    expected_attention = head_dim**-0.5
    if attention and abs(attention - expected_attention) > 1e-6:
        raise GeometryError(
            "Granite attention_multiplier requires a dedicated attention kernel"
        )
    return {
        "embedding_multiplier": embedding,
        "residual_multiplier": residual,
        "attention_multiplier": attention or expected_attention,
        "logit_scale": logit_scale / logits_scaling,
    }


def positive_int(
    payload: Mapping[str, Any],
    key: str,
    *,
    default: int | None = None,
) -> int:
    value = payload.get(key, default)
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise GeometryError(f"config requires integer {key!r}") from exc
    if parsed <= 0:
        raise GeometryError(f"config {key!r} must be positive")
    return parsed


__all__ = [
    "CausalLMGeometry",
    "GeometryError",
    "detect_weight_prefix",
    "detect_weight_prefix_and_container",
    "parse_model_scales",
    "parse_rope_facts",
    "positive_int",
    "prefix_ancestors",
    "read_safetensors_shapes",
    "unwrap_text_config",
]
