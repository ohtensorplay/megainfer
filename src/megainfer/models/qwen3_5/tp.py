"""Tensor-parallel sharding for dense Qwen3.5 checkpoints.

Qwen3.5 mixes gated full attention with Gated DeltaNet layers.  The image
tower and token embedding table are replicated; all text projections, GDN
head groups, and the untied LM head are sharded.  Each rank therefore keeps
the same collector-facing module graph while holding only its local slice of
the weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import tensorplay


class Qwen35ShardError(ValueError):
    """Raised when a Qwen3.5 checkpoint tensor cannot be sharded."""


def noop_all_reduce(tensor: Any) -> None:
    return None


@dataclass(frozen=True, slots=True)
class Qwen35ShardGeometry:
    """Full unsharded geometry needed to slice checkpoint tensors."""

    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    linear_num_key_heads: int
    linear_key_head_dim: int
    linear_num_value_heads: int
    linear_value_head_dim: int
    vocab_size: int


class Qwen35TPSharder:
    """Slice a Qwen3.5 checkpoint tensor to one rank's local geometry."""

    def __init__(
        self,
        geometry: Qwen35ShardGeometry,
        tp_size: int,
        tp_rank: int,
        *,
        shard_lm_head: bool = True,
    ) -> None:
        if tp_size <= 0:
            raise Qwen35ShardError("TP size must be positive")
        if not 0 <= tp_rank < tp_size:
            raise Qwen35ShardError("TP rank is outside the world")
        for width, name in (
            (geometry.num_attention_heads, "attention heads"),
            (geometry.num_key_value_heads, "KV heads"),
            (geometry.intermediate_size, "intermediate size"),
            (geometry.linear_num_key_heads, "GDN key heads"),
            (geometry.linear_num_value_heads, "GDN value heads"),
        ):
            if width % tp_size:
                raise Qwen35ShardError(f"{name} do not divide by TP={tp_size}")
        if shard_lm_head and geometry.vocab_size % tp_size:
            raise Qwen35ShardError(f"vocabulary does not divide by TP={tp_size}")
        self.geometry = geometry
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.shard_lm_head = shard_lm_head

    @property
    def enabled(self) -> bool:
        return self.tp_size > 1

    def _local_rows(self, tensor: tensorplay.Tensor, full: int) -> tensorplay.Tensor:
        local = full // self.tp_size
        if tensor.shape[0] != full:
            raise Qwen35ShardError(
                f"expected {full} rows, got {tensor.shape[0]}"
            )
        if not self.enabled:
            return tensor
        start = self.tp_rank * local
        return tensor[start : start + local]

    def _local_cols(self, tensor: tensorplay.Tensor, full: int) -> tensorplay.Tensor:
        local = full // self.tp_size
        if tensor.shape[1] != full:
            raise Qwen35ShardError(
                f"expected {full} columns, got {tensor.shape[1]}"
            )
        if not self.enabled:
            return tensor
        start = self.tp_rank * local
        return tensor[:, start : start + local]

    def _local_gdn_triplet(
        self,
        tensor: tensorplay.Tensor,
        *,
        key_width: int,
        value_width: int,
    ) -> tensorplay.Tensor:
        """Slice the packed Q/K/V channel layout of a GDN projection/conv."""

        total = 2 * key_width + value_width
        if tensor.shape[0] != total:
            raise Qwen35ShardError(
                f"expected GDN packed width {total}, got {tensor.shape[0]}"
            )
        if not self.enabled:
            return tensor
        local_key = key_width // self.tp_size
        local_value = value_width // self.tp_size
        query_start = self.tp_rank * local_key
        key_start = key_width + self.tp_rank * local_key
        value_start = 2 * key_width + self.tp_rank * local_value
        return tensorplay.cat(
            (
                tensor[query_start : query_start + local_key],
                tensor[key_start : key_start + local_key],
                tensor[value_start : value_start + local_value],
            ),
            dim=0,
        )

    def shard(self, source_name: str, tensor: tensorplay.Tensor) -> tensorplay.Tensor:
        if not self.enabled:
            return tensor
        geo = self.geometry
        query_width = geo.num_attention_heads * geo.head_dim
        kv_width = geo.num_key_value_heads * geo.head_dim
        gdn_key_width = geo.linear_num_key_heads * geo.linear_key_head_dim
        gdn_value_width = geo.linear_num_value_heads * geo.linear_value_head_dim

        if source_name.endswith(".self_attn.q_proj.weight"):
            # q_proj is stored head-major as [query, gate] per head, so a
            # contiguous row split keeps whole local heads together.
            return self._local_rows(tensor, 2 * query_width)
        if source_name.endswith(".self_attn.k_proj.weight"):
            return self._local_rows(tensor, kv_width)
        if source_name.endswith(".self_attn.v_proj.weight"):
            return self._local_rows(tensor, kv_width)
        if source_name.endswith(".self_attn.o_proj.weight"):
            return self._local_cols(tensor, query_width)

        if source_name.endswith(".linear_attn.in_proj_qkv.weight"):
            return self._local_gdn_triplet(
                tensor,
                key_width=gdn_key_width,
                value_width=gdn_value_width,
            )
        if source_name.endswith(".linear_attn.conv1d.weight"):
            return self._local_gdn_triplet(
                tensor,
                key_width=gdn_key_width,
                value_width=gdn_value_width,
            )
        if source_name.endswith(".linear_attn.in_proj_z.weight"):
            return self._local_rows(tensor, gdn_value_width)
        if source_name.endswith(".linear_attn.in_proj_b.weight"):
            return self._local_rows(tensor, geo.linear_num_value_heads)
        if source_name.endswith(".linear_attn.in_proj_a.weight"):
            return self._local_rows(tensor, geo.linear_num_value_heads)
        if source_name.endswith(".linear_attn.A_log"):
            return self._local_rows(tensor, geo.linear_num_value_heads)
        if source_name.endswith(".linear_attn.dt_bias"):
            return self._local_rows(tensor, geo.linear_num_value_heads)
        if source_name.endswith(".linear_attn.out_proj.weight"):
            return self._local_cols(tensor, gdn_value_width)

        if source_name.endswith(".mlp.gate_proj.weight"):
            return self._local_rows(tensor, geo.intermediate_size)
        if source_name.endswith(".mlp.up_proj.weight"):
            return self._local_rows(tensor, geo.intermediate_size)
        if source_name.endswith(".mlp.down_proj.weight"):
            return self._local_cols(tensor, geo.intermediate_size)

        if source_name == "lm_head.weight":
            if not self.shard_lm_head:
                return tensor
            return self._local_rows(tensor, geo.vocab_size)
        return tensor


__all__ = [
    "Qwen35ShardError",
    "Qwen35ShardGeometry",
    "Qwen35TPSharder",
    "noop_all_reduce",
]
