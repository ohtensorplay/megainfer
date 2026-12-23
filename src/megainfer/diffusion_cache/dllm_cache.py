# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Fast-dLLM style Prefix KV-Cache & DualCache for any Block Diffusion LLM (dLLM).

Decoupled from ``DiffusionGemma`` so any discrete masked/block diffusion model
(LLaDA, Dream, Fast-dLLM, UniversalBlockDiffusionLM) shares one clean cache:

* **Prefix KV-Cache**: caches ``(K, V)`` for all committed prompt + completed
  blocks ``[0 : block_start]`` across every denoising iteration of the active
  block (mathematically exact for block-causal dLLMs).
* **DualCache**: additionally caches frozen suffix ``[block_end : total_len]``
  ``(K, V)`` so each unmasking step only projects Q/K/V for the small active
  block ``[block_start : block_end]``.
"""

from __future__ import annotations

from collections.abc import Sequence

import tensorplay as tp

from megainfer.diffusion_cache.base import CacheTelemetry
from megainfer.diffusion_cache.config import DLLMCacheConfig, DiffusionCacheError


class ContiguousPrefixKVCache:
    """Pre-allocated contiguous per-layer encoder prefix KV-Cache for dLLMs.

    Used by encoder-decoder / block-causal discrete diffusion LLMs (such as
    ``DiffusionGemma``) where finalized prompt and completed canvas blocks are
    causally encoded once and read across every denoising iteration without
    dynamic tensor concatenation.
    """

    __slots__ = ("keys", "values", "length", "capacity")

    def __init__(
        self,
        keys: list[tp.Tensor],
        values: list[tp.Tensor],
        capacity: int,
    ) -> None:
        self.keys = keys
        self.values = values
        self.length = 0
        self.capacity = capacity

    @classmethod
    def allocate_specs(
        cls,
        *,
        layer_num_kv_heads: Sequence[int],
        layer_head_dims: Sequence[int],
        capacity: int,
        device: object,
        dtype: object,
    ) -> "ContiguousPrefixKVCache":
        if capacity <= 0:
            raise DiffusionCacheError("KV cache capacity must be positive")
        if len(layer_num_kv_heads) != len(layer_head_dims):
            raise DiffusionCacheError(
                "layer_num_kv_heads and layer_head_dims must have equal length"
            )
        keys: list[tp.Tensor] = []
        values: list[tp.Tensor] = []
        for heads, head_dim in zip(layer_num_kv_heads, layer_head_dims, strict=True):
            keys.append(
                tp.empty((capacity, int(heads), int(head_dim)), dtype=dtype, device=device)
            )
            values.append(
                tp.empty((capacity, int(heads), int(head_dim)), dtype=dtype, device=device)
            )
        return cls(keys, values, capacity)

    def nbytes(self) -> int:
        return sum(
            int(tensor.numel()) * tensor.element_size()
            for tensor in (*self.keys, *self.values)
        )

    def reset(self) -> None:
        self.length = 0


class DLLMKVCache:
    """Per-layer Prefix + Optional Suffix (DualCache) KV store for Block dLLMs."""

    def __init__(
        self,
        num_layers: int,
        config: DLLMCacheConfig | None = None,
        *,
        telemetry: CacheTelemetry | None = None,
    ) -> None:
        self.config = config or DLLMCacheConfig()
        self.config.validate()
        self.num_layers = int(num_layers)
        self.telemetry = telemetry if telemetry is not None else CacheTelemetry()
        self._prefix_k: list[tp.Tensor | None] = [None] * self.num_layers
        self._prefix_v: list[tp.Tensor | None] = [None] * self.num_layers
        self._suffix_k: list[tp.Tensor | None] = [None] * self.num_layers
        self._suffix_v: list[tp.Tensor | None] = [None] * self.num_layers
        self._prefix_len: int = 0
        self._suffix_len: int = 0

    @property
    def prefix_len(self) -> int:
        return self._prefix_len

    @property
    def suffix_len(self) -> int:
        return self._suffix_len

    def reset(self) -> None:
        self._prefix_k = [None] * self.num_layers
        self._prefix_v = [None] * self.num_layers
        self._suffix_k = [None] * self.num_layers
        self._suffix_v = [None] * self.num_layers
        self._prefix_len = 0
        self._suffix_len = 0

    def append_prefix(self, layer_index: int, k: tp.Tensor, v: tp.Tensor) -> None:
        """Commit finalized prefix/block ``(K, V)`` of shape ``[B, H, L_add, D]``."""

        k_det = k.detach()
        v_det = v.detach()
        prev_k = self._prefix_k[layer_index]
        prev_v = self._prefix_v[layer_index]
        if prev_k is None or prev_v is None:
            self._prefix_k[layer_index] = k_det
            self._prefix_v[layer_index] = v_det
        else:
            self._prefix_k[layer_index] = tp.cat((prev_k, k_det), dim=2)
            self._prefix_v[layer_index] = tp.cat((prev_v, v_det), dim=2)
        if layer_index == self.num_layers - 1:
            self._prefix_len = int(self._prefix_k[layer_index].shape[2])

    def set_suffix(self, layer_index: int, k: tp.Tensor, v: tp.Tensor) -> None:
        """Store DualCache suffix ``(K, V)`` of shape ``[B, H, L_suffix, D]``."""

        self._suffix_k[layer_index] = k.detach()
        self._suffix_v[layer_index] = v.detach()
        if layer_index == self.num_layers - 1:
            self._suffix_len = int(k.shape[2])

    def attend_kv(
        self,
        layer_index: int,
        k_active: tp.Tensor,
        v_active: tp.Tensor,
    ) -> tuple[tp.Tensor, tp.Tensor]:
        """Assemble ``(K, V)`` from cached prefix + active block + optional cached suffix."""

        ks: list[tp.Tensor] = []
        vs: list[tp.Tensor] = []
        pk = self._prefix_k[layer_index]
        pv = self._prefix_v[layer_index]
        if self.config.enable_prefix_cache and pk is not None and pv is not None:
            ks.append(pk)
            vs.append(pv)
            if layer_index == 0:
                self.telemetry.prefix_kv_hits += 1
        ks.append(k_active)
        vs.append(v_active)
        sk = self._suffix_k[layer_index]
        sv = self._suffix_v[layer_index]
        if self.config.enable_dual_cache and sk is not None and sv is not None:
            ks.append(sk)
            vs.append(sv)
        if len(ks) == 1:
            return k_active, v_active
        return tp.cat(ks, dim=2), tp.cat(vs, dim=2)


__all__ = ["ContiguousPrefixKVCache", "DLLMKVCache"]
