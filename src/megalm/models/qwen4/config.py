# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint contract for the Qwen4 hybrid sparse decoder.

Qwen4 combines three attention shapes in one stack: gated delta net (linear
attention) layers, sparse-attention layers, and full-attention layers, with a
mixture-of-experts feed-forward block, gated residual streams and lexical
(per-layer n-gram) embeddings. This module only parses and validates the
published geometry; the serving and training forwards live elsewhere.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_LINEAR = "linear_attention"
_FULL = "full_attention"


class Qwen4ConfigError(ValueError):
    """Raised when a checkpoint declares an unsupported Qwen4 geometry."""


@dataclass(frozen=True, slots=True)
class Qwen4TextConfig:
    model_type: str
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    layer_types: tuple[str, ...]
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    max_position_embeddings: int
    rms_norm_eps: float
    hidden_act: str
    attention_bias: bool
    tie_word_embeddings: bool
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    router_aux_loss_coef: float
    output_gate_type: str
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    mamba_ssm_dtype: str
    full_attention_interval: int
    indexer_n_heads: int
    indexer_kv_heads: int
    indexer_head_dim: int
    indexer_budget: int
    indexer_compress_ratio: int
    rope_theta: float
    partial_rotary_factor: float
    hc_count: int
    hc_lowrank: int
    ple_layer_ids: tuple[int, ...]
    ple_embed_dim: int
    ple_conv_kernel_size: int
    ngram_size: int
    ngram_vocab_size_base: int
    bos_token_id: int
    eos_token_id: int
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def rotary_dim(self) -> int:
        """Channels of each head that carry rotary position information."""
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def block_size(self) -> int:
        """Tokens per indexer block."""
        return self.indexer_compress_ratio

    @property
    def block_topk(self) -> int:
        """Complete blocks an indexer query may keep."""
        return self.indexer_budget // self.indexer_compress_ratio

    @property
    def has_moe(self) -> bool:
        return self.num_experts > 1

    def is_linear(self, layer_index: int) -> bool:
        return self.layer_types[layer_index] == _LINEAR

    def has_indexer(self, layer_index: int) -> bool:
        return self.layer_types[layer_index] == _FULL

    def has_lexical_embedding(self, layer_index: int) -> bool:
        return layer_index + 1 in self.ple_layer_ids

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Qwen4TextConfig:
        text = payload.get("text_config", payload)
        if not isinstance(text, dict):
            raise Qwen4ConfigError("text_config must be a mapping")
        model_type = str(text.get("model_type", payload.get("model_type", "")))
        if model_type not in {"qwen4_moe_text", "qwen4_text"}:
            raise Qwen4ConfigError(
                f"unsupported model_type {model_type!r}; expected a Qwen4 text decoder"
            )

        layers = tuple(str(x) for x in text["layer_types"])
        num_layers = int(text["num_hidden_layers"])
        if len(layers) != num_layers:
            raise Qwen4ConfigError(
                f"layer_types has {len(layers)} entries but num_hidden_layers is {num_layers}"
            )
        unknown = set(layers) - {_LINEAR, _FULL}
        if unknown:
            raise Qwen4ConfigError(f"unsupported layer types {sorted(unknown)}")

        rope = text.get("rope_parameters", {})
        if not isinstance(rope, dict):
            raise Qwen4ConfigError("rope_parameters must be a mapping")

        def number(mapping: dict[str, Any], key: str, default: Any = None) -> Any:
            value = mapping.get(key, default)
            if value is None:
                raise Qwen4ConfigError(f"checkpoint is missing {key!r}")
            return value

        config = cls(
            model_type=model_type,
            vocab_size=int(number(text, "vocab_size")),
            hidden_size=int(number(text, "hidden_size")),
            num_hidden_layers=num_layers,
            layer_types=layers,
            num_attention_heads=int(number(text, "num_attention_heads")),
            num_key_value_heads=int(number(text, "num_key_value_heads")),
            head_dim=int(number(text, "head_dim")),
            max_position_embeddings=int(number(text, "max_position_embeddings")),
            rms_norm_eps=float(number(text, "rms_norm_eps")),
            hidden_act=str(number(text, "hidden_act")),
            attention_bias=bool(text.get("attention_bias", False)),
            tie_word_embeddings=bool(text.get("tie_word_embeddings", False)),
            num_experts=int(text.get("num_experts", 0)),
            num_experts_per_tok=int(text.get("num_experts_per_tok", 0)),
            moe_intermediate_size=int(text.get("moe_intermediate_size", 0)),
            shared_expert_intermediate_size=int(
                text.get("shared_expert_intermediate_size", 0)
            ),
            router_aux_loss_coef=float(text.get("router_aux_loss_coef", 0.0)),
            output_gate_type=str(text.get("output_gate_type", "sigmoid")),
            linear_num_key_heads=int(number(text, "linear_num_key_heads")),
            linear_num_value_heads=int(number(text, "linear_num_value_heads")),
            linear_key_head_dim=int(number(text, "linear_key_head_dim")),
            linear_value_head_dim=int(number(text, "linear_value_head_dim")),
            linear_conv_kernel_dim=int(number(text, "linear_conv_kernel_dim")),
            mamba_ssm_dtype=str(text.get("mamba_ssm_dtype", "float32")),
            full_attention_interval=int(text.get("full_attention_interval", 4)),
            indexer_n_heads=int(number(text, "indexer_n_heads")),
            indexer_kv_heads=int(number(text, "indexer_kv_heads")),
            indexer_head_dim=int(number(text, "indexer_head_dim")),
            indexer_budget=int(number(text, "indexer_budget")),
            indexer_compress_ratio=int(number(text, "indexer_compress_ratio")),
            rope_theta=float(number(rope, "rope_theta", text.get("rope_theta"))),
            partial_rotary_factor=float(
                number(rope, "partial_rotary_factor", text.get("partial_rotary_factor", 1.0))
            ),
            hc_count=int(text.get("hc_count", 1)),
            hc_lowrank=int(text.get("hc_lowrank", text.get("hidden_size", 0))),
            ple_layer_ids=tuple(int(x) for x in text.get("ple_layer_ids", ())),
            ple_embed_dim=int(text.get("ple_embed_dim", 0)),
            ple_conv_kernel_size=int(text.get("ple_conv_kernel_size", 0)),
            ngram_size=int(text.get("ngram_size", 0)),
            ngram_vocab_size_base=int(text.get("ngram_vocab_size_base", 0)),
            bos_token_id=int(text.get("bos_token_id", 0)),
            eos_token_id=int(text.get("eos_token_id", 0)),
            extra={
                "mtp_num_hidden_layers": text.get("mtp_num_hidden_layers", 0),
                "split_ngram_parts": text.get("split_ngram_parts", 0),
                "heads_per_ngram": text.get("heads_per_ngram", 0),
                "make_ngram_vocab_size_divisible_by": text.get(
                    "make_ngram_vocab_size_divisible_by", 0
                ),
            },
        )
        config._validate()
        return config

    @classmethod
    def from_path(cls, path: str | Path) -> Qwen4TextConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def _validate(self) -> None:
        if self.hidden_size <= 0:
            raise Qwen4ConfigError("hidden_size must be positive")
        if self.head_dim <= 0 or self.num_attention_heads <= 0:
            raise Qwen4ConfigError("attention geometry must be positive")
        if self.num_key_value_heads <= 0 or self.num_attention_heads % self.num_key_value_heads:
            raise Qwen4ConfigError(
                "num_attention_heads must be a multiple of num_key_value_heads"
            )
        if self.linear_num_value_heads % self.linear_num_key_heads:
            raise Qwen4ConfigError(
                "linear_num_value_heads must be a multiple of linear_num_key_heads"
            )
        if self.indexer_compress_ratio <= 0 or self.indexer_budget <= 0:
            raise Qwen4ConfigError("indexer geometry must be positive")
        if self.rotary_dim <= 0 or self.rotary_dim % 2:
            raise Qwen4ConfigError("rotary_dim must be a positive even number")
        if self.hc_count <= 0:
            raise Qwen4ConfigError("hc_count must be positive")
        if self.has_moe:
            if self.num_experts_per_tok <= 0 or self.num_experts_per_tok > self.num_experts:
                raise Qwen4ConfigError(
                    "num_experts_per_tok must be in [1, num_experts]"
                )
            if self.moe_intermediate_size <= 0:
                raise Qwen4ConfigError("a mixture of experts needs a positive expert width")
        if self.output_gate_type not in ("sigmoid", "silu", "none"):
            raise Qwen4ConfigError(
                f"unsupported output_gate_type {self.output_gate_type!r}"
            )


__all__ = ["Qwen4ConfigError", "Qwen4TextConfig"]