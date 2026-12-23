# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Step-axis block skipping caches: DBCache (Fn/Bn) & TeaCache.

* :class:`DBCacheContext` (adapted from ``cache-dit`` & ``ParaAttention``):
  Always evaluates the first ``fn_compute_blocks`` ($F$) and last
  ``bn_compute_blocks`` ($B$) transformer blocks; gates skipping of the middle
  $N - F - B$ blocks via relative L1 residual difference of the first $F$
  blocks, with optional :class:`TaylorSeerCalibrator` / :class:`HiCacheCalibrator`
  forecasting of the skipped middle-block residual.
* :class:`TeaCacheContext` (CVPR 2025 TeaCache):
  Accumulates relative L1 change of the first block's timestep-modulated input
  and skips the full transformer stack when the cumulative drift stays below
  ``rel_l1_threshold``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import tensorplay as tp

from megainfer.diffusion_cache.base import CacheTelemetry
from megainfer.diffusion_cache.calibrators import (
    TaylorSeerCalibrator,
    build_calibrator,
)
from megainfer.diffusion_cache.config import (
    CalibratorConfig,
    DBCacheConfig,
    TeaCacheConfig,
)


def _relative_l1_diff(cur: tp.Tensor, prev: tp.Tensor) -> float:
    denom = float(prev.float().abs().mean().item())
    if denom < 1e-8:
        cur_mean = float(cur.float().abs().mean().item())
        return 0.0 if cur_mean < 1e-8 else float("inf")
    return float((cur.float() - prev.float()).abs().mean().item()) / denom


@dataclass(slots=True)
class _DBStreamState:
    step: int = -1
    cached_steps: int = 0
    continuous_cached: int = 0
    accumulated_diff: float = 0.0
    prev_fn_residual: tp.Tensor | None = None
    prev_mid_residual: tp.Tensor | None = None

    def reset(self) -> None:
        self.step = -1
        self.cached_steps = 0
        self.continuous_cached = 0
        self.accumulated_diff = 0.0
        self.prev_fn_residual = None
        self.prev_mid_residual = None


class DBCacheContext:
    """Dual-Block Cache (Fn/Bn) with optional TaylorSeer / HiCache residual forecasting."""

    def __init__(
        self,
        config: DBCacheConfig,
        *,
        calibrator_config: CalibratorConfig | None = None,
        telemetry: CacheTelemetry | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self.calibrator: TaylorSeerCalibrator | None = (
            build_calibrator(calibrator_config)
            if calibrator_config is not None
            else None
        )
        self.telemetry = telemetry if telemetry is not None else CacheTelemetry()
        self._streams: dict[str, _DBStreamState] = {}

    def reset(self) -> None:
        for st in self._streams.values():
            st.reset()
        if self.calibrator is not None:
            self.calibrator.reset_cache()

    def _stream(self, name: str) -> _DBStreamState:
        key = name if self.config.enable_separate_cfg else "default"
        st = self._streams.get(key)
        if st is None:
            st = _DBStreamState()
            self._streams[key] = st
        return st

    def _stream_key(self, name: str) -> str:
        return name if self.config.enable_separate_cfg else "default"

    def run_blocks(
        self,
        x: tp.Tensor,
        blocks: Sequence[Callable[[tp.Tensor], tp.Tensor]],
        *,
        stream: str = "cond",
    ) -> tp.Tensor:
        """Execute ``blocks`` on ``x`` with Fn/Bn Dual-Block caching."""

        num_blocks = len(blocks)
        if num_blocks == 0:
            return x
        cfg = self.config
        fn = min(cfg.fn_compute_blocks, num_blocks)
        bn = min(cfg.bn_compute_blocks, max(0, num_blocks - fn))
        mid_start = fn
        mid_end = num_blocks - bn
        mid_count = max(0, mid_end - mid_start)

        st_key = self._stream_key(stream)
        st = self._stream(stream)
        st.step += 1
        self.telemetry.total_steps += 1
        if self.calibrator is not None:
            self.calibrator.mark_step_begin(st_key)

        # 1. Always compute the first Fn blocks (probe + feature extraction)
        h = x
        for idx in range(fn):
            h = blocks[idx](h)
        self.telemetry.total_block_evals += fn
        fn_residual = h - x

        # 2. Decide whether the middle blocks [fn : num_blocks - bn] can be skipped
        can_reuse = (
            mid_count > 0
            and st.prev_fn_residual is not None
            and st.prev_mid_residual is not None
            and tuple(fn_residual.shape) == tuple(st.prev_fn_residual.shape)
            and st.step >= cfg.max_warmup_steps
        )
        if can_reuse and cfg.steps_computation_mask:
            mask_idx = min(st.step, len(cfg.steps_computation_mask) - 1)
            if cfg.steps_computation_mask[mask_idx] == 1:
                can_reuse = False
        if can_reuse and cfg.max_cached_steps >= 0 and st.cached_steps >= cfg.max_cached_steps:
            can_reuse = False
        if (
            can_reuse
            and cfg.max_continuous_cached_steps >= 0
            and st.continuous_cached >= cfg.max_continuous_cached_steps
        ):
            can_reuse = False

        skip_mid = False
        if can_reuse:
            assert st.prev_fn_residual is not None
            rel_diff = _relative_l1_diff(fn_residual, st.prev_fn_residual)
            st.accumulated_diff += rel_diff
            within_step = rel_diff <= cfg.residual_diff_threshold
            within_accum = (
                cfg.max_accumulated_diff is None
                or st.accumulated_diff <= cfg.max_accumulated_diff
            )
            if within_step and within_accum:
                skip_mid = True

        st.prev_fn_residual = fn_residual.detach()

        # 3. Either forecast/reuse middle residual or execute middle blocks
        if skip_mid:
            if self.calibrator is not None and self.calibrator.can_approximate(st_key):
                mid_res = self.calibrator.approximate(st_key)
            else:
                assert st.prev_mid_residual is not None
                mid_res = st.prev_mid_residual
            h = h + mid_res
            st.cached_steps += 1
            st.continuous_cached += 1
            self.telemetry.cached_steps += 1
            self.telemetry.skipped_block_evals += mid_count
        else:
            h_before_mid = h
            for idx in range(mid_start, mid_end):
                h = blocks[idx](h)
            self.telemetry.total_block_evals += mid_count
            if mid_count > 0:
                mid_res = (h - h_before_mid).detach()
                st.prev_mid_residual = mid_res
                if self.calibrator is not None:
                    self.calibrator.update(mid_res, st_key)
            st.continuous_cached = 0
            st.accumulated_diff = 0.0
            self.telemetry.computed_steps += 1

        # 4. Always compute the last Bn blocks (auto-scaler / refinement)
        for idx in range(mid_end, num_blocks):
            h = blocks[idx](h)
        self.telemetry.total_block_evals += bn
        return h


@dataclass(slots=True)
class _TeaStreamState:
    step: int = -1
    accumulated_diff: float = 0.0
    prev_mod: tp.Tensor | None = None
    prev_residual: tp.Tensor | None = None

    def reset(self) -> None:
        self.step = -1
        self.accumulated_diff = 0.0
        self.prev_mod = None
        self.prev_residual = None


class TeaCacheContext:
    """Timestep-Embedding-Aware Cache (CVPR 2025 TeaCache) with optional calibrator."""

    def __init__(
        self,
        config: TeaCacheConfig,
        *,
        calibrator_config: CalibratorConfig | None = None,
        telemetry: CacheTelemetry | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self.calibrator: TaylorSeerCalibrator | None = (
            build_calibrator(calibrator_config)
            if calibrator_config is not None
            else None
        )
        self.telemetry = telemetry if telemetry is not None else CacheTelemetry()
        self._streams: dict[str, _TeaStreamState] = {}

    def reset(self) -> None:
        for st in self._streams.values():
            st.reset()
        if self.calibrator is not None:
            self.calibrator.reset_cache()

    def _stream_key(self, name: str) -> str:
        return name if self.config.enable_separate_cfg else "default"

    def _stream(self, name: str) -> _TeaStreamState:
        key = self._stream_key(name)
        st = self._streams.get(key)
        if st is None:
            st = _TeaStreamState()
            self._streams[key] = st
        return st

    def run_blocks(
        self,
        x: tp.Tensor,
        blocks: Sequence[Callable[[tp.Tensor], tp.Tensor]],
        *,
        mod_probe: tp.Tensor,
        stream: str = "cond",
    ) -> tp.Tensor:
        """Execute or skip all ``blocks`` gated by cumulative ``mod_probe`` drift."""

        num_blocks = len(blocks)
        st_key = self._stream_key(stream)
        st = self._stream(stream)
        st.step += 1
        self.telemetry.total_steps += 1
        if self.calibrator is not None:
            self.calibrator.mark_step_begin(st_key)

        skip = False
        if (
            st.step >= self.config.max_warmup_steps
            and st.prev_mod is not None
            and st.prev_residual is not None
            and tuple(mod_probe.shape) == tuple(st.prev_mod.shape)
        ):
            rel = _relative_l1_diff(mod_probe, st.prev_mod)
            st.accumulated_diff += rel
            if st.accumulated_diff < self.config.rel_l1_threshold:
                skip = True
            else:
                st.accumulated_diff = 0.0
        st.prev_mod = mod_probe.detach()

        if skip:
            if self.calibrator is not None and self.calibrator.can_approximate(st_key):
                res = self.calibrator.approximate(st_key)
            else:
                assert st.prev_residual is not None
                res = st.prev_residual
            self.telemetry.cached_steps += 1
            self.telemetry.skipped_block_evals += num_blocks
            return x + res

        h = x
        for block in blocks:
            h = block(h)
        res = (h - x).detach()
        st.prev_residual = res
        if self.calibrator is not None:
            self.calibrator.update(res, st_key)
        self.telemetry.computed_steps += 1
        self.telemetry.total_block_evals += num_blocks
        return h


__all__ = ["DBCacheContext", "TeaCacheContext"]
