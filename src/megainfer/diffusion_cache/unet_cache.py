# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Stage/skip-branch caching for 2D Latent Diffusion UNets (DeepCache + TaylorSeer/HiCache)."""

from __future__ import annotations

from dataclasses import dataclass

import tensorplay as tp

from megainfer.diffusion_cache.base import CacheTelemetry
from megainfer.diffusion_cache.calibrators import build_calibrator
from megainfer.diffusion_cache.config import UNetStageCacheConfig


def _rel_l1(cur: tp.Tensor, prev: tp.Tensor) -> float:
    denom = float(prev.float().abs().mean().item())
    if denom < 1e-8:
        cur_m = float(cur.float().abs().mean().item())
        return 0.0 if cur_m < 1e-8 else float("inf")
    return float((cur.float() - prev.float()).abs().mean().item()) / denom


@dataclass(slots=True)
class _UNetStreamState:
    step: int = -1
    continuous_cached: int = 0
    prev_probe: tp.Tensor | None = None
    cached_deep: tp.Tensor | None = None


class UNetStageCacheContext:
    """Deep-branch feature reuse context plugged into ``UniversalUNet2D.forward``.

    Preserves shallow high-resolution encoder/decoder stages and skip connections
    on every step while reusing (or calibrator-extrapolating) the deep bottleneck
    output on eligible steps.
    """

    def __init__(self, config: UNetStageCacheConfig) -> None:
        config.validate()
        self.config = config
        self.telemetry = CacheTelemetry()
        self._streams: dict[str, _UNetStreamState] = {}
        self._calibrator = build_calibrator(config.calibrator)

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    @property
    def branch_depth(self) -> int:
        return self.config.branch_depth

    def reset(self) -> None:
        self._streams.clear()
        self.telemetry.reset()
        if self._calibrator is not None:
            self._calibrator.reset_cache()

    def _state(self, stream: str) -> _UNetStreamState:
        st = self._streams.get(stream)
        if st is None:
            st = _UNetStreamState()
            self._streams[stream] = st
        return st

    def try_reuse(self, probe: tp.Tensor, *, stream: str = "default") -> tp.Tensor | None:
        """Return cached/calibrated deep-branch feature if this step can skip, else ``None``."""

        st = self._state(stream)
        st.step += 1
        self.telemetry.total_steps += 1
        if self._calibrator is not None:
            self._calibrator.mark_step_begin(stream=stream)

        cfg = self.config
        if not cfg.enabled or st.cached_deep is None or st.step < cfg.warmup_steps:
            st.continuous_cached = 0
            self.telemetry.computed_steps += 1
            self.telemetry.total_block_evals += 1
            return None

        can_skip = False
        if st.continuous_cached < cfg.max_continuous_cached_steps:
            if cfg.residual_diff_threshold is not None and st.prev_probe is not None:
                can_skip = _rel_l1(probe, st.prev_probe) <= cfg.residual_diff_threshold
            else:
                steps_since_warmup = st.step - cfg.warmup_steps
                can_skip = (steps_since_warmup % cfg.cache_interval) != 0

        if can_skip:
            st.continuous_cached += 1
            self.telemetry.cached_steps += 1
            self.telemetry.skipped_block_evals += 1
            if self._calibrator is not None:
                approx = self._calibrator.approximate(stream=stream)
                if approx is not None:
                    return approx
            return st.cached_deep

        st.continuous_cached = 0
        self.telemetry.computed_steps += 1
        self.telemetry.total_block_evals += 1
        return None

    def store(
        self,
        deep_feature: tp.Tensor,
        *,
        probe: tp.Tensor | None = None,
        stream: str = "default",
    ) -> None:
        """Record freshly computed deep-branch feature and update calibrator state."""

        st = self._state(stream)
        detached = deep_feature.detach()
        st.cached_deep = detached
        if probe is not None:
            st.prev_probe = probe.detach()
        if self._calibrator is not None:
            self._calibrator.update(detached, stream=stream)


__all__ = ["UNetStageCacheContext"]
