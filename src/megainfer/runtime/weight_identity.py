# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Content identity for resident model parameters.

Delegates canonical framing and TP digest combination to
:mod:`megainfer.contracts.digest` so ``megaInfer`` and ``megaRL`` share one single
implementation.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import tensorplay

from megainfer.contracts.digest import (
    PARAMETER_DIGEST_DOMAIN as _PARAM_DIGEST_VERSION,
)
from megainfer.contracts.digest import (
    TP_DIGEST_DOMAIN as _TP_DIGEST_VERSION,
)
from megainfer.contracts.digest import (
    combine_tp_digests,
    update_tensor_record,
)

_CHUNK_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class ParameterDigest:
    digest: str
    tensor_count: int
    total_bytes: int


def _tensor_bytes(tensor: tensorplay.Tensor) -> tuple[tensorplay.Tensor, int]:
    flat = tensor.detach().to("cpu").contiguous().reshape(-1)
    nbytes = int(flat.numel()) * int(flat.element_size())
    return flat, nbytes


def parameter_digest(model: Any) -> ParameterDigest:
    """Hash all named parameters of ``model`` in canonical order."""

    named = sorted(model.named_parameters(), key=lambda item: str(item[0]))
    hasher = hashlib.sha256()
    hasher.update(_PARAM_DIGEST_VERSION)
    total_bytes = 0
    count = 0
    for name, parameter in named:
        if not isinstance(parameter, tensorplay.Tensor):
            continue
        count += 1
        flat, nbytes = _tensor_bytes(parameter)
        if nbytes:
            # ``view(uint8)`` handles every dtype, including bfloat16 and
            # packed integer formats that numpy itself cannot represent.
            raw = flat.view(tensorplay.uint8).numpy()
            view = memoryview(raw).cast("B")
            chunks = (
                view[offset : offset + _CHUNK_BYTES]
                for offset in range(0, nbytes, _CHUNK_BYTES)
            )
        else:
            chunks = ()
        update_tensor_record(
            hasher,
            name=str(name),
            shape=tuple(int(dim) for dim in parameter.shape),
            dtype=str(parameter.dtype).split(".")[-1],
            nbytes=nbytes,
            chunks=chunks,
        )
        total_bytes += nbytes
    return ParameterDigest(
        digest=hasher.hexdigest(),
        tensor_count=count,
        total_bytes=total_bytes,
    )


__all__ = [
    "ParameterDigest",
    "_PARAM_DIGEST_VERSION",
    "_TP_DIGEST_VERSION",
    "combine_tp_digests",
    "parameter_digest",
]
