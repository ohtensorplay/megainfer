from __future__ import annotations

import tensorplay
import tensorplay.nn as nn

from megainfer.runtime.weight_arena import allocated_parameter, allocated_tensor


def frozen_parameter(
    shape: tuple[int, ...],
    *,
    device: tensorplay.device,
    dtype: tensorplay.dtype,
) -> nn.Parameter:
    return allocated_parameter(
        shape,
        device=device,
        dtype=dtype,
        requires_grad=False,
    )


__all__ = ["allocated_parameter", "allocated_tensor", "frozen_parameter"]
