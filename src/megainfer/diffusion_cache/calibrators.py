# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Higher-order step-axis calibrators: TaylorSeer (ICCV'25) & HiCache (arXiv 2508.16984).

Both share the exact same finite-difference derivative ladder:
    d^{k+1} Y = (d^k Y_cur - d^k Y_prev) / window

* :class:`TaylorSeerState`: polynomial basis ``elapsed ** k``
* :class:`HiCacheState`: damped physicist-Hermite basis ``H~_k(elapsed) = sigma^k H_k(sigma * elapsed)``
  which suppresses high-order extrapolation blow-up across irregular cache hit gaps.
"""

from __future__ import annotations

import math

import tensorplay as tp

from megainfer.diffusion_cache.base import CalibratorBase
from megainfer.diffusion_cache.config import CalibratorConfig


class TaylorSeerState:
    """Per-stream finite-difference Taylor forecasting state."""

    def __init__(
        self,
        *,
        order: int = 2,
        max_warmup_steps: int = 2,
        skip_interval_steps: int = 1,
    ) -> None:
        self.n_derivatives = max(0, int(order))
        self.order = self.n_derivatives + 1
        self.max_warmup_steps = max(0, int(max_warmup_steps))
        self.skip_interval_steps = max(1, int(skip_interval_steps))
        self.current_step: int = -1
        self.last_anchor_step: int = -1
        self._dy_prev: list[tp.Tensor | None] = [None] * self.order
        self._dy_cur: list[tp.Tensor | None] = [None] * self.order

    def reset(self) -> None:
        self.current_step = -1
        self.last_anchor_step = -1
        self._dy_prev = [None] * self.order
        self._dy_cur = [None] * self.order

    def mark_step_begin(self) -> None:
        self.current_step += 1

    def can_approximate(self) -> bool:
        return self._dy_cur[0] is not None and self.last_anchor_step >= 0

    def _basis_term(self, k: int, elapsed: int) -> float:
        return float(elapsed**k)

    def update(self, tensor: tp.Tensor) -> None:
        """Record a freshly computed anchor tensor and advance the derivative ladder."""

        y = tensor.detach()
        if self._dy_cur[0] is not None and tuple(y.shape) != tuple(self._dy_cur[0].shape):
            self.reset()
            self.current_step = 0
        self._dy_prev = self._dy_cur
        window = max(1, self.current_step - self.last_anchor_step)
        next_ladder: list[tp.Tensor | None] = [None] * self.order
        next_ladder[0] = y
        for k in range(self.n_derivatives):
            prev_k = self._dy_prev[k]
            cur_k = next_ladder[k]
            if prev_k is not None and cur_k is not None and self.last_anchor_step >= 0:
                next_ladder[k + 1] = ((cur_k.float() - prev_k.float()) / float(window)).to(y.dtype)
            else:
                break
        self._dy_cur = next_ladder
        self.last_anchor_step = self.current_step

    def approximate(self) -> tp.Tensor:
        """Evaluate the series expansion at ``elapsed = current_step - last_anchor_step``."""

        base = self._dy_cur[0]
        if base is None:
            raise RuntimeError("cannot approximate before recording an anchor tensor")
        elapsed = max(0, self.current_step - self.last_anchor_step)
        acc = base.float()
        for k in range(1, self.order):
            deriv = self._dy_cur[k]
            if deriv is None:
                break
            weight = self._basis_term(k, elapsed) / float(math.factorial(k))
            acc = acc + deriv.float() * weight
        return acc.to(base.dtype)


class HiCacheState(TaylorSeerState):
    """Per-stream HiCache state: TaylorSeer ladder with damped physicist-Hermite basis."""

    def __init__(
        self,
        *,
        order: int = 2,
        max_warmup_steps: int = 2,
        skip_interval_steps: int = 1,
        sigma: float = 0.5,
    ) -> None:
        super().__init__(
            order=order,
            max_warmup_steps=max_warmup_steps,
            skip_interval_steps=skip_interval_steps,
        )
        self.sigma = float(sigma)

    def _basis_term(self, k: int, elapsed: int) -> float:
        if k <= 0:
            return 1.0
        s2 = self.sigma * self.sigma
        prev, cur = 1.0, 2.0 * s2 * float(elapsed)
        for j in range(1, k):
            prev, cur = cur, 2.0 * s2 * float(elapsed) * cur - 2.0 * j * s2 * prev
        return cur


class TaylorSeerCalibrator(CalibratorBase):
    """Multi-stream TaylorSeer calibrator (separate state for cond / uncond CFG)."""

    def __init__(self, config: CalibratorConfig) -> None:
        config.validate()
        self.config = config
        self._states: dict[str, TaylorSeerState] = {}

    def _new_state(self) -> TaylorSeerState:
        return TaylorSeerState(
            order=self.config.order,
            max_warmup_steps=self.config.max_warmup_steps,
            skip_interval_steps=self.config.skip_interval_steps,
        )

    def _state(self, stream: str) -> TaylorSeerState:
        st = self._states.get(stream)
        if st is None:
            st = self._new_state()
            self._states[stream] = st
        return st

    def reset_cache(self) -> None:
        for st in self._states.values():
            st.reset()

    def mark_step_begin(self, stream: str = "default") -> None:
        self._state(stream).mark_step_begin()

    def can_approximate(self, stream: str = "default") -> bool:
        return self._state(stream).can_approximate()

    def update(self, tensor: tp.Tensor, stream: str = "default") -> None:
        self._state(stream).update(tensor)

    def approximate(self, stream: str = "default") -> tp.Tensor:
        return self._state(stream).approximate()


class HiCacheCalibrator(TaylorSeerCalibrator):
    """Multi-stream HiCache calibrator using damped physicist-Hermite extrapolation."""

    def _new_state(self) -> TaylorSeerState:
        return HiCacheState(
            order=self.config.order,
            max_warmup_steps=self.config.max_warmup_steps,
            skip_interval_steps=self.config.skip_interval_steps,
            sigma=self.config.hicache_sigma,
        )


def build_calibrator(config: CalibratorConfig) -> TaylorSeerCalibrator | None:
    config.validate()
    if config.kind == "none":
        return None
    if config.kind == "taylorseer":
        return TaylorSeerCalibrator(config)
    if config.kind == "hicache":
        return HiCacheCalibrator(config)
    raise ValueError(f"unsupported calibrator kind {config.kind!r}")


__all__ = [
    "HiCacheCalibrator",
    "HiCacheState",
    "TaylorSeerCalibrator",
    "TaylorSeerState",
    "build_calibrator",
]
