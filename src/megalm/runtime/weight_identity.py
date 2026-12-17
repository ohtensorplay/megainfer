"""Content identity for resident model parameters.

A checkpoint's file manifest digest identifies *which files were loaded*, not
what is currently resident after a hot weight swap.  This module computes a
streaming SHA-256 over the live parameter tensors (name, shape, dtype, bytes)
so weight updates can report a verifiable post-swap identity.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from typing import Any, Sequence

import tensorplay

_PARAM_DIGEST_VERSION = b"megalm-parameter-digest-v1"
_TP_DIGEST_VERSION = b"megalm-tp-parameter-digest-v1"
_CHUNK_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class ParameterDigest:
    digest: str
    tensor_count: int
    total_bytes: int


def _update_str(hasher: Any, value: str) -> None:
    encoded = value.encode("utf-8")
    hasher.update(struct.pack("<Q", len(encoded)))
    hasher.update(encoded)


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
        _update_str(hasher, str(name))
        shape = tuple(int(dim) for dim in parameter.shape)
        hasher.update(struct.pack("<Q", len(shape)))
        for dim in shape:
            hasher.update(struct.pack("<q", dim))
        _update_str(hasher, str(parameter.dtype).split(".")[-1])
        flat, nbytes = _tensor_bytes(parameter)
        hasher.update(struct.pack("<Q", nbytes))
        if nbytes:
            # ``view(uint8)`` handles every dtype, including bfloat16 and
            # packed integer formats that numpy itself cannot represent.
            raw = flat.view(tensorplay.uint8).numpy()
            view = memoryview(raw).cast("B")
            for offset in range(0, nbytes, _CHUNK_BYTES):
                hasher.update(view[offset : offset + _CHUNK_BYTES])
        total_bytes += nbytes
    return ParameterDigest(
        digest=hasher.hexdigest(),
        tensor_count=count,
        total_bytes=total_bytes,
    )


def combine_tp_digests(rank_digests: Sequence[str]) -> str:
    """Combine rank-local shard digests into one logical model digest.

    Each TP rank owns a different slice of the parameters, so per-rank digests
    differ by construction.  The combined digest is ordered by rank and is
    identical on every rank; it changes whenever any rank's shard changes.
    """

    if not rank_digests:
        raise ValueError("combine_tp_digests requires at least one rank digest")
    hasher = hashlib.sha256()
    hasher.update(_TP_DIGEST_VERSION)
    hasher.update(struct.pack("<Q", len(rank_digests)))
    for rank, digest in enumerate(rank_digests):
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f"rank {rank} returned an invalid weight digest")
        hasher.update(struct.pack("<Q", rank))
        _update_str(hasher, digest)
    return hasher.hexdigest()
