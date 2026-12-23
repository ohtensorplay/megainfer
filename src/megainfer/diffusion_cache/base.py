# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Base telemetry and abstract interfaces for ``megainfer.diffusion_cache``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class CacheTelemetry:
    """Per-generation cache efficiency metrics across all diffusion cache backends."""

    total_steps: int = 0
    computed_steps: int = 0
    cached_steps: int = 0
    total_block_evals: int = 0
    skipped_block_evals: int = 0
    cross_attn_kv_hits: int = 0
    cross_attn_kv_misses: int = 0
    cfg_uncond_skips: int = 0
    prefix_kv_hits: int = 0
    temporal_kv_tokens_reused: int = 0

    @property
    def step_hit_rate(self) -> float:
        return 0.0 if self.total_steps == 0 else self.cached_steps / self.total_steps

    @property
    def block_skip_ratio(self) -> float:
        denom = self.total_block_evals + self.skipped_block_evals
        return 0.0 if denom == 0 else self.skipped_block_evals / denom

    def reset(self) -> None:
        self.total_steps = 0
        self.computed_steps = 0
        self.cached_steps = 0
        self.total_block_evals = 0
        self.skipped_block_evals = 0
        self.cross_attn_kv_hits = 0
        self.cross_attn_kv_misses = 0
        self.cfg_uncond_skips = 0
        self.prefix_kv_hits = 0
        self.temporal_kv_tokens_reused = 0

    def snapshot(self) -> dict[str, float | int]:
        return {
            "total_steps": self.total_steps,
            "computed_steps": self.computed_steps,
            "cached_steps": self.cached_steps,
            "step_hit_rate": self.step_hit_rate,
            "total_block_evals": self.total_block_evals,
            "skipped_block_evals": self.skipped_block_evals,
            "block_skip_ratio": self.block_skip_ratio,
            "cross_attn_kv_hits": self.cross_attn_kv_hits,
            "cross_attn_kv_misses": self.cross_attn_kv_misses,
            "cfg_uncond_skips": self.cfg_uncond_skips,
            "prefix_kv_hits": self.prefix_kv_hits,
            "temporal_kv_tokens_reused": self.temporal_kv_tokens_reused,
        }


class CalibratorBase:
    """Interface for step-axis residual calibrators (TaylorSeer / HiCache)."""

    def reset_cache(self) -> None:
        raise NotImplementedError

    def mark_step_begin(self, stream: str = "default") -> None:
        raise NotImplementedError

    def update(self, tensor: Any, stream: str = "default") -> None:
        raise NotImplementedError

    def approximate(self, stream: str = "default") -> Any:
        raise NotImplementedError


__all__ = ["CacheTelemetry", "CalibratorBase"]
