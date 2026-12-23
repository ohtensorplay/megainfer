# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Single Source of Truth for canonical live-parameter digest framing (GPU-free).

Shared by ``megaInfer`` (live weight identity after hot swap) and ``megaRL``
(weight snapshots and delta verification). Pure standard library so cold paths
never pull in TensorPlay or runtime modules.
"""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Iterable, Sequence
from typing import Any

PARAMETER_DIGEST_DOMAIN = b"megainfer-parameter-digest-v1"
TP_DIGEST_DOMAIN = b"megainfer-tp-parameter-digest-v1"


def update_digest_str(hasher: Any, value: str) -> None:
    encoded = value.encode("utf-8")
    hasher.update(struct.pack("<Q", len(encoded)))
    hasher.update(encoded)


def update_tensor_record(
    hasher: Any,
    *,
    name: str,
    shape: Sequence[int],
    dtype: str,
    nbytes: int,
    chunks: Iterable[bytes | memoryview],
) -> None:
    """Hash one canonical ``(name, shape, dtype, nbytes, raw_bytes)`` entry."""

    update_digest_str(hasher, str(name))
    dims = tuple(int(dim) for dim in shape)
    hasher.update(struct.pack("<Q", len(dims)))
    for dim in dims:
        hasher.update(struct.pack("<q", dim))
    update_digest_str(hasher, str(dtype))
    hasher.update(struct.pack("<Q", int(nbytes)))
    for chunk in chunks:
        if chunk:
            hasher.update(chunk)


def hash_named_tensor_bytes(
    entries: Iterable[tuple[str, Sequence[int], str, bytes | memoryview]],
) -> str:
    """Compute the canonical SHA-256 parameter digest for named tensor bytes."""

    ordered = sorted(entries, key=lambda item: str(item[0]))
    hasher = hashlib.sha256()
    hasher.update(PARAMETER_DIGEST_DOMAIN)
    for name, shape, dtype, data in ordered:
        update_tensor_record(
            hasher,
            name=name,
            shape=shape,
            dtype=dtype,
            nbytes=len(data),
            chunks=(data,),
        )
    return hasher.hexdigest()


def combine_tp_digests(rank_digests: Sequence[str]) -> str:
    """Combine rank-local shard digests into one logical model digest."""

    if not rank_digests:
        raise ValueError("combine_tp_digests requires at least one rank digest")
    hasher = hashlib.sha256()
    hasher.update(TP_DIGEST_DOMAIN)
    hasher.update(struct.pack("<Q", len(rank_digests)))
    for rank, digest in enumerate(rank_digests):
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f"rank {rank} returned an invalid weight digest")
        hasher.update(struct.pack("<Q", rank))
        update_digest_str(hasher, digest)
    return hasher.hexdigest()


__all__ = [
    "PARAMETER_DIGEST_DOMAIN",
    "TP_DIGEST_DOMAIN",
    "combine_tp_digests",
    "hash_named_tensor_bytes",
    "update_digest_str",
    "update_tensor_record",
]
