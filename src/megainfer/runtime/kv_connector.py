"""KV and multimodal embedding transfer connectors for PD and EPD disaggregation.

This module owns the transfer channels and staged-promotion semantics for
Prefill/Decode (PD) and Encoder/Prefill/Decode (EPD) disaggregation. A prefill
instance publishes full KV pages behind a small wire-serializable handle; a
decode instance applies them into its own paged arena. Unpublished tail pages
are excluded so a partial page never affects request correctness.

Supported transports:
- :class:`SharedMemoryKVConnector`: cross-process POSIX shared memory transport
  (with optional CUDA IPC fast path) supporting CPU and CUDA caches.
- :class:`CudaIpcKVConnector`: same-node CUDA IPC handle sharing.
- :class:`TcpKVConnector`: cross-process / cross-node framed TCP transport with
  SHA-256 integrity verification.
- :class:`NcclKVConnector`: coalesced GPU-to-GPU NCCL point-to-point transport.
- :class:`HeteroKVConnector`: Layer 0 ``tensorplay.distributed``
  (``backend="hetero"``) cross-vendor / cross-OS batched KV transport using
  ``kv_register_buffer`` + ``kv_put_batch`` / ``kv_recv_batch`` with adaptive
  INT8/FP8/off wire compression, RDMA/UCX one-sided PUT when available, and
  strict zero-copy UMA on Apple Silicon.
- :class:`MooncakeNixlConnector`: pluggable RDMA adapter for Mooncake / NIXL
  transfer engines (requires an RDMA-capable cluster library or injected
  backend).
- :class:`SharedMemoryEmbeddingConnector` and :class:`TcpEmbeddingConnector`:
  Encoder-to-Prefill (EPD) multimodal embedding transport carrying encoded
  visual/audio embeddings alongside ``grid_thw`` and ``feature_counts``.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib
import json
from multiprocessing import shared_memory
import socket
import struct
import threading
from typing import Any, Protocol
import uuid
import zlib

import numpy as np
import tensorplay as tp
from megainfer.runtime.cache import PagedKVCache


class KVConnectorError(RuntimeError):
    """A KV transfer handle is incompatible or corrupted."""


@dataclass(frozen=True, slots=True)
class KVTransferParams:
    """Typed prefill/decode handshake carried in ``kv_transfer_params``.

    This is the engine-side contract for the handle that ``PDRouter`` relays.
    The wire representation stays an opaque JSON object (see ``pd_router``), so
    adding this typed view does not change the HTTP protocol. The decode side
    consumes ``remote_engine_id`` / ``remote_request_id`` to locate the source
    instance when applying a :class:`KVTransferHandle`.
    """

    do_remote_prefill: bool = False
    do_remote_decode: bool = False
    remote_engine_id: str | None = None
    remote_request_id: str | None = None
    connector: str = "shm"
    handle: tuple[tuple[str, str], ...] = ()

    @classmethod
    def from_wire(cls, params: object) -> KVTransferParams:
        if not isinstance(params, dict) or not params:
            raise KVConnectorError("kv_transfer_params must be a non-empty object")
        known = {
            "do_remote_prefill",
            "do_remote_decode",
            "remote_engine_id",
            "remote_request_id",
            "connector",
        }
        if not any(key in params for key in known):
            raise KVConnectorError("kv_transfer_params has no recognized field")
        return cls(
            do_remote_prefill=bool(params.get("do_remote_prefill", False)),
            do_remote_decode=bool(params.get("do_remote_decode", False)),
            remote_engine_id=(
                None
                if params.get("remote_engine_id") is None
                else str(params["remote_engine_id"])
            ),
            remote_request_id=(
                None
                if params.get("remote_request_id") is None
                else str(params["remote_request_id"])
            ),
            connector=str(params.get("connector", "shm")),
            handle=tuple(
                (str(key), str(value))
                for key, value in params.items()
                if key not in known
            ),
        )

    def decode_params(self) -> dict[str, object]:
        """Wire dict forwarded to the decode upstream."""

        body: dict[str, object] = {"do_remote_decode": True}
        if self.remote_engine_id is not None:
            body["remote_engine_id"] = self.remote_engine_id
        if self.remote_request_id is not None:
            body["remote_request_id"] = self.remote_request_id
        if self.connector != "shm":
            body["connector"] = self.connector
        body.update(self.handle)
        return body

    def source_instance(self) -> str | None:
        return self.remote_engine_id


@dataclass(frozen=True, slots=True)
class KVCacheGeometry:
    num_layers: int
    page_size: int
    num_kv_heads: int
    head_dim: int
    dtype: str
    layer_indices: tuple[int, ...]

    @classmethod
    def from_cache(cls, cache: PagedKVCache) -> KVCacheGeometry:
        return cls(
            num_layers=cache.geometry.num_layers,
            page_size=cache.geometry.page_size,
            num_kv_heads=cache.geometry.num_kv_heads,
            head_dim=cache.geometry.head_dim,
            dtype=str(cache.key.dtype),
            layer_indices=tuple(cache.layer_indices),
        )


@dataclass(frozen=True, slots=True)
class KVTransferHandle:
    request_id: str
    src_instance: str
    dst_instance: str
    geometry: KVCacheGeometry
    page_ids: tuple[int, ...]
    published_tokens: int
    tail_start: int
    digest: str
    schema_version: int = 1
    connector: str = "local"
    transport_meta: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not self.request_id or not self.src_instance:
            raise KVConnectorError("transfer handle identity is incomplete")
        if self.page_size <= 0 or self.published_tokens < 0:
            raise KVConnectorError("transfer handle sizes are invalid")

    @property
    def page_size(self) -> int:
        return self.geometry.page_size

    def compatible_with(self, dst: KVCacheGeometry) -> bool:
        return self.geometry == dst

    def meta_dict(self) -> dict[str, str]:
        return dict(self.transport_meta)

    def to_wire(self) -> dict[str, object]:
        """Serialize handle into a JSON-safe dict for PDRouter relay."""
        return {
            "schema_version": self.schema_version,
            "connector": self.connector,
            "request_id": self.request_id,
            "src_instance": self.src_instance,
            "dst_instance": self.dst_instance,
            "geometry": {
                "num_layers": self.geometry.num_layers,
                "page_size": self.geometry.page_size,
                "num_kv_heads": self.geometry.num_kv_heads,
                "head_dim": self.geometry.head_dim,
                "dtype": self.geometry.dtype,
                "layer_indices": list(self.geometry.layer_indices),
            },
            "page_ids": list(self.page_ids),
            "published_tokens": self.published_tokens,
            "tail_start": self.tail_start,
            "digest": self.digest,
            "transport_meta": dict(self.transport_meta),
        }

    @classmethod
    def from_wire(cls, payload: dict[str, object]) -> KVTransferHandle:
        if not isinstance(payload, dict):
            raise KVConnectorError("wire handle must be a JSON object")
        geom_raw = payload.get("geometry")
        if not isinstance(geom_raw, dict):
            raise KVConnectorError("wire handle is missing geometry")
        geom = KVCacheGeometry(
            num_layers=int(geom_raw["num_layers"]),
            page_size=int(geom_raw["page_size"]),
            num_kv_heads=int(geom_raw["num_kv_heads"]),
            head_dim=int(geom_raw["head_dim"]),
            dtype=str(geom_raw["dtype"]),
            layer_indices=tuple(int(x) for x in geom_raw["layer_indices"]),
        )
        meta_raw = payload.get("transport_meta") or {}
        if not isinstance(meta_raw, dict):
            raise KVConnectorError("transport_meta must be a mapping")
        return cls(
            request_id=str(payload["request_id"]),
            src_instance=str(payload["src_instance"]),
            dst_instance=str(payload["dst_instance"]),
            geometry=geom,
            page_ids=tuple(int(p) for p in payload.get("page_ids", ())),
            published_tokens=int(payload["published_tokens"]),
            tail_start=int(payload["tail_start"]),
            digest=str(payload.get("digest", "")),
            schema_version=int(payload.get("schema_version", 1)),
            connector=str(payload.get("connector", "local")),
            transport_meta=tuple((str(k), str(v)) for k, v in meta_raw.items()),
        )


class KVConnector(Protocol):
    def publish(
        self,
        cache: PagedKVCache,
        *,
        request_id: str,
        src_instance: str,
        dst_instance: str,
        published_tokens: int,
        page_ids: tuple[int, ...],
    ) -> KVTransferHandle: ...

    def verify(self, handle: KVTransferHandle, src_cache: PagedKVCache) -> bool: ...

    def apply(
        self,
        handle: KVTransferHandle,
        src_cache: PagedKVCache,
        dst_cache: PagedKVCache,
        dst_page_ids: tuple[int, ...],
    ) -> int: ...

    def release(self, handle: KVTransferHandle) -> None: ...


def _resolve_tp_dtype(dtype_str: str) -> Any:
    name = dtype_str.rsplit(".", 1)[-1]
    dt = getattr(tp, name, None)
    if dt is None:
        raise KVConnectorError(f"unsupported KV dtype: {dtype_str}")
    return dt


class CudaIpcKVConnector:
    """Intra-node cross-process GPU-direct KV connector via CUDA IPC.

    The prefill engine exports its paged KV arena once via
    ``UntypedStorage._share_cuda_()`` and caches the IPC tokens.  Each
    ``publish()`` synchronizes the prefill stream and returns a lightweight
    JSON-serializable :class:`KVTransferHandle` carrying the arena tokens and
    published page indices.  The decode engine opens the remote GPU arena once
    per source instance and copies published pages directly GPU->GPU with zero
    CPU staging.
    """

    def __init__(self) -> None:
        self._exported_arenas: dict[tuple[int, int], tuple[str, str, dict[str, Any]]] = {}
        self._opened_arenas: dict[tuple[str, str, str], tuple[tp.Tensor, tp.Tensor]] = {}

    def _export_arena(self, cache: PagedKVCache) -> tuple[str, str, dict[str, Any]]:
        if not tp.cuda.is_available():
            raise KVConnectorError("CudaIpcKVConnector requires CUDA")
        key_t = cache.key
        val_t = cache.value
        if key_t.device.type != "cuda" or val_t.device.type != "cuda":
            raise KVConnectorError("CudaIpcKVConnector requires CUDA KV caches")
        arena_id = (int(key_t.data_ptr()), int(val_t.data_ptr()))
        cached = self._exported_arenas.get(arena_id)
        if cached is not None:
            return cached
        k_tok = str(key_t.untyped_storage()._share_cuda_())
        v_tok = str(val_t.untyped_storage()._share_cuda_())
        meta = {
            "device_index": int(key_t.device.index),
            "key_shape": list(key_t.shape),
            "key_stride": list(key_t.stride()),
            "key_offset": int(key_t.storage_offset()),
            "val_shape": list(val_t.shape),
            "val_stride": list(val_t.stride()),
            "val_offset": int(val_t.storage_offset()),
            "dtype": str(key_t.dtype),
        }
        entry = (k_tok, v_tok, meta)
        self._exported_arenas[arena_id] = entry
        return entry

    def _open_arena(
        self, src_instance: str, meta: dict[str, str]
    ) -> tuple[tp.Tensor, tp.Tensor]:
        k_tok = meta.get("key_ipc_token", "")
        v_tok = meta.get("val_ipc_token", "")
        if not k_tok or not v_tok:
            raise KVConnectorError("CUDA-IPC KV handle missing IPC tokens")
        cache_key = (src_instance, k_tok, v_tok)
        cached = self._opened_arenas.get(cache_key)
        if cached is not None:
            return cached
        layout = json.loads(meta["arena_layout"])
        dev_idx = int(layout["device_index"])
        dtype = _resolve_tp_dtype(str(layout["dtype"]))

        k_storage = tp.UntypedStorage._new_shared_cuda(dev_idx, k_tok)
        k_view = tp.empty((0,), dtype=dtype, device=f"cuda:{dev_idx}")
        k_view.set_(k_storage, int(layout["key_offset"]), layout["key_shape"], layout["key_stride"])

        v_storage = tp.UntypedStorage._new_shared_cuda(dev_idx, v_tok)
        v_view = tp.empty((0,), dtype=dtype, device=f"cuda:{dev_idx}")
        v_view.set_(v_storage, int(layout["val_offset"]), layout["val_shape"], layout["val_stride"])

        self._opened_arenas[cache_key] = (k_view, v_view)
        return k_view, v_view

    def publish(
        self,
        cache: PagedKVCache,
        *,
        request_id: str,
        src_instance: str,
        dst_instance: str,
        published_tokens: int,
        page_ids: tuple[int, ...],
    ) -> KVTransferHandle:
        geometry = KVCacheGeometry.from_cache(cache)
        full_pages = published_tokens // geometry.page_size
        if full_pages < 0 or full_pages > len(page_ids):
            raise KVConnectorError("published tokens exceed the page table")
        selected = tuple(page_ids[:full_pages])
        k_tok, v_tok, layout = self._export_arena(cache)
        # Ensure prefill KV writes are globally visible before the decode rank reads.
        tp.cuda.current_stream(cache.key.device).synchronize()
        return KVTransferHandle(
            request_id=request_id,
            src_instance=src_instance,
            dst_instance=dst_instance,
            geometry=geometry,
            page_ids=selected,
            published_tokens=full_pages * geometry.page_size,
            tail_start=published_tokens,
            digest="",
            connector="cuda_ipc",
            transport_meta=(
                ("key_ipc_token", k_tok),
                ("val_ipc_token", v_tok),
                ("arena_layout", json.dumps(layout, separators=(",", ":"))),
            ),
        )

    def verify(self, handle: KVTransferHandle, src_cache: PagedKVCache | None) -> bool:
        meta = handle.meta_dict()
        return bool(meta.get("key_ipc_token") and meta.get("val_ipc_token"))

    def apply(
        self,
        handle: KVTransferHandle,
        src_cache: PagedKVCache | None,
        dst_cache: PagedKVCache,
        dst_page_ids: tuple[int, ...],
    ) -> int:
        if not handle.compatible_with(KVCacheGeometry.from_cache(dst_cache)):
            raise KVConnectorError("KV cache geometry mismatch")
        if len(dst_page_ids) < len(handle.page_ids):
            raise KVConnectorError("destination page table is too short")
        src_pages = handle.page_ids
        if not src_pages:
            return 0
        remote_k, remote_v = self._open_arena(handle.src_instance, handle.meta_dict())
        dst_pages = dst_page_ids[: len(src_pages)]
        src_dev = remote_k.device
        dst_dev = dst_cache.key.device
        if src_dev == dst_dev:
            for src_p, dst_p in zip(src_pages, dst_pages):
                dst_cache.key[:, dst_p].copy_(remote_k[:, src_p])
                dst_cache.value[:, dst_p].copy_(remote_v[:, src_p])
        else:
            # Pack selected pages contiguously on the source GPU, transfer via
            # one contiguous cross-GPU copy (cudaMemcpyPeerAsync — safe on both
            # P2P and non-P2P hosts), then scatter into the destination arena.
            with tp.cuda.device(src_dev):
                src_idx = tp.tensor(list(src_pages), dtype=tp.int64, device=src_dev)
                k_src = remote_k.index_select(1, src_idx).contiguous()
                v_src = remote_v.index_select(1, src_idx).contiguous()
                tp.cuda.current_stream(src_dev).synchronize()
            k_dst = tp.empty_like(k_src, device=dst_dev)
            v_dst = tp.empty_like(v_src, device=dst_dev)
            k_dst.copy_(k_src)
            v_dst.copy_(v_src)
            for i, dst_p in enumerate(dst_pages):
                dst_cache.key[:, dst_p].copy_(k_dst[:, i])
                dst_cache.value[:, dst_p].copy_(v_dst[:, i])
        tp.cuda.current_stream(dst_dev).synchronize()
        return handle.published_tokens

    def release(self, handle: KVTransferHandle) -> None:
        return None
class NcclKVConnector:
    """GPU-direct KV connector over ``tensorplay.distributed`` NCCL P2P.

    Works across both intra-node (with or without PCIe P2P) and multi-node
    RDMA/NCCL topologies.  Selected KV pages are coalesced into a single
    contiguous GPU payload and transferred with one ``dist.send`` / ``dist.recv``.
    """

    def __init__(self, *, group: Any = None, src_rank: int = 0, dst_rank: int = 1) -> None:
        self._group = group
        self._src_rank = int(src_rank)
        self._dst_rank = int(dst_rank)

    def publish(
        self,
        cache: PagedKVCache,
        *,
        request_id: str,
        src_instance: str,
        dst_instance: str,
        published_tokens: int,
        page_ids: tuple[int, ...],
    ) -> KVTransferHandle:
        geometry = KVCacheGeometry.from_cache(cache)
        full_pages = published_tokens // geometry.page_size
        if full_pages < 0 or full_pages > len(page_ids):
            raise KVConnectorError("published tokens exceed the page table")
        selected = tuple(page_ids[:full_pages])
        return KVTransferHandle(
            request_id=request_id,
            src_instance=src_instance,
            dst_instance=dst_instance,
            geometry=geometry,
            page_ids=selected,
            published_tokens=full_pages * geometry.page_size,
            tail_start=published_tokens,
            digest="",
            connector="nccl",
            transport_meta=(
                ("src_rank", str(self._src_rank)),
                ("dst_rank", str(self._dst_rank)),
            ),
        )

    def send_pages(
        self,
        handle: KVTransferHandle,
        src_cache: PagedKVCache,
        *,
        dst_rank: int | None = None,
    ) -> int:
        """Pack published pages into one contiguous GPU buffer and NCCL-send."""
        import tensorplay.distributed as dist

        src_pages = handle.page_ids
        if not src_pages:
            return 0
        target = self._dst_rank if dst_rank is None else int(dst_rank)
        idx = tp.tensor(list(src_pages), dtype=tp.int64, device=src_cache.key.device)
        k_sel = src_cache.key.index_select(1, idx)
        v_sel = src_cache.value.index_select(1, idx)
        payload = tp.stack((k_sel, v_sel), dim=0).contiguous()
        dist.send(payload, dst=target, group=self._group)
        return int(payload.numel() * payload.element_size())

    def verify(self, handle: KVTransferHandle, src_cache: PagedKVCache | None) -> bool:
        return handle.connector == "nccl"

    def apply(
        self,
        handle: KVTransferHandle,
        src_cache: PagedKVCache | None,
        dst_cache: PagedKVCache,
        dst_page_ids: tuple[int, ...],
    ) -> int:
        import tensorplay.distributed as dist

        if not handle.compatible_with(KVCacheGeometry.from_cache(dst_cache)):
            raise KVConnectorError("KV cache geometry mismatch")
        num_pages = len(handle.page_ids)
        if num_pages == 0:
            return 0
        if len(dst_page_ids) < num_pages:
            raise KVConnectorError("destination page table is too short")
        meta = handle.meta_dict()
        src_rank = int(meta.get("src_rank", self._src_rank))
        geom = handle.geometry
        payload_shape = (
            2,
            geom.num_layers,
            num_pages,
            geom.page_size,
            geom.num_kv_heads,
            geom.head_dim,
        )
        payload = tp.empty(
            payload_shape,
            dtype=dst_cache.key.dtype,
            device=dst_cache.key.device,
        )
        dist.recv(payload, src=src_rank, group=self._group)
        dst_pages = dst_page_ids[:num_pages]
        for i, dst_p in enumerate(dst_pages):
            dst_cache.key[:, dst_p].copy_(payload[0, :, i])
            dst_cache.value[:, dst_p].copy_(payload[1, :, i])
        return handle.published_tokens

    def release(self, handle: KVTransferHandle) -> None:
        return None


class HeteroKVConnector:
    """Cross-vendor / cross-OS KV connector over Layer 0 ``backend="hetero"``.

    Wires MegaInfer's paged KV promotion protocol directly onto Layer 0
    ``tensorplay.distributed.kv_register_buffer`` and ``kv_put_batch`` /
    ``kv_recv_batch`` without CPU `.numpy()` staging:

    - Supports arbitrary mixed accelerator pairs (NVIDIA CUDA, Apple Silicon
      MPS UMA zero-copy, MetaX C550, Ascend NPU, Hygon DCU, ROCm, CPU).
    - Automatically applies adaptive wire compression (``"auto"``, ``"off"``,
      ``"fp8"``, ``"int8"``) and GPUDirect RDMA / UCX one-sided PUT whenever
      Layer 0 negotiates an RDMA/UCX data plane.
    - Assigns a deterministic request-scoped tag so concurrent PD transfers
      do not collide on the underlying heterogeneous transport.
    """

    def __init__(
        self,
        *,
        group: Any = None,
        src_rank: int = 0,
        dst_rank: int = 1,
        codec: str = "auto",
        base_tag: int = 10000,
        register_buffers: bool = True,
    ) -> None:
        norm_codec = str(codec).strip().lower()
        if norm_codec not in {"auto", "off", "fp8", "int8"}:
            raise KVConnectorError(
                f"HeteroKVConnector codec must be auto, off, fp8, or int8; got {codec!r}"
            )
        self._group = group
        self._src_rank = int(src_rank)
        self._dst_rank = int(dst_rank)
        self._codec = norm_codec
        self._base_tag = int(base_tag)
        self._register_buffers = bool(register_buffers)
        self._registered: dict[tuple[int, int], tuple[int, int]] = {}
        self._lock = threading.Lock()

    def _tag_for_request(self, request_id: str) -> int:
        return self._base_tag + (zlib.crc32(request_id.encode("utf-8")) & 0xFFFF)

    def register_cache(self, cache: PagedKVCache) -> tuple[dict[str, Any], dict[str, Any]] | None:
        """Register paged KV arena buffers once with Layer 0 RDMA/UCX MR table."""
        if not self._register_buffers:
            return None
        import tensorplay.distributed as dist

        if not dist.is_initialized():
            return None
        arena_key = (int(cache.key.data_ptr()), int(cache.value.data_ptr()))
        with self._lock:
            if arena_key in self._registered:
                return None
        try:
            k_info = dist.kv_register_buffer(cache.key, group=self._group)
            v_info = dist.kv_register_buffer(cache.value, group=self._group)
        except RuntimeError:
            return None
        k_handle = int(k_info.get("handle", 0))
        v_handle = int(v_info.get("handle", 0))
        with self._lock:
            self._registered[arena_key] = (k_handle, v_handle)
        return (k_info, v_info)

    def publish(
        self,
        cache: PagedKVCache,
        *,
        request_id: str,
        src_instance: str,
        dst_instance: str,
        published_tokens: int,
        page_ids: tuple[int, ...],
        dst_rank: int | None = None,
        codec: str | None = None,
    ) -> KVTransferHandle:
        geometry = KVCacheGeometry.from_cache(cache)
        full_pages = published_tokens // geometry.page_size
        if full_pages < 0 or full_pages > len(page_ids):
            raise KVConnectorError("published tokens exceed the page table")
        selected = tuple(page_ids[:full_pages])
        self.register_cache(cache)
        eff_dst = self._dst_rank if dst_rank is None else int(dst_rank)
        eff_codec = self._codec if codec is None else str(codec).strip().lower()
        if eff_codec not in {"auto", "off", "fp8", "int8"}:
            raise KVConnectorError(f"unsupported hetero KV codec {eff_codec!r}")
        tag = self._tag_for_request(request_id)
        return KVTransferHandle(
            request_id=request_id,
            src_instance=src_instance,
            dst_instance=dst_instance,
            geometry=geometry,
            page_ids=selected,
            published_tokens=full_pages * geometry.page_size,
            tail_start=published_tokens,
            digest="",
            connector="hetero",
            transport_meta=(
                ("src_rank", str(self._src_rank)),
                ("dst_rank", str(eff_dst)),
                ("tag", str(tag)),
                ("codec", eff_codec),
                ("src_device", str(cache.key.device.type)),
            ),
        )

    def send_pages(
        self,
        handle: KVTransferHandle,
        src_cache: PagedKVCache,
        *,
        dst_rank: int | None = None,
        codec: str | None = None,
        async_op: bool = False,
    ) -> int:
        """Pack published KV pages on-device and push via Layer 0 ``kv_put_batch``."""
        import tensorplay.distributed as dist

        src_pages = handle.page_ids
        if not src_pages:
            return 0
        meta = handle.meta_dict()
        target = (
            int(meta.get("dst_rank", self._dst_rank))
            if dst_rank is None
            else int(dst_rank)
        )
        eff_codec = (
            str(meta.get("codec", self._codec))
            if codec is None
            else str(codec).strip().lower()
        )
        tag = int(meta.get("tag", self._tag_for_request(handle.request_id)))
        idx = tp.tensor(list(src_pages), dtype=tp.int64, device=src_cache.key.device)
        k_sel = src_cache.key.index_select(1, idx).contiguous()
        v_sel = src_cache.value.index_select(1, idx).contiguous()
        dist.kv_put_batch(
            [k_sel, v_sel],
            dst=target,
            tag=tag,
            codec=eff_codec,
            group=self._group,
            async_op=async_op,
        )
        return int(
            k_sel.numel() * k_sel.element_size()
            + v_sel.numel() * v_sel.element_size()
        )

    def verify(self, handle: KVTransferHandle, src_cache: PagedKVCache | None = None) -> bool:
        if handle.connector != "hetero":
            return False
        meta = handle.meta_dict()
        return "src_rank" in meta and "tag" in meta

    def apply(
        self,
        handle: KVTransferHandle,
        src_cache: PagedKVCache | None,
        dst_cache: PagedKVCache,
        dst_page_ids: tuple[int, ...],
    ) -> int:
        """Receive published KV pages via Layer 0 ``kv_recv_batch`` into ``dst_cache``."""
        import tensorplay.distributed as dist

        if not handle.compatible_with(KVCacheGeometry.from_cache(dst_cache)):
            raise KVConnectorError("KV cache geometry mismatch")
        num_pages = len(handle.page_ids)
        if num_pages == 0:
            return 0
        if len(dst_page_ids) < num_pages:
            raise KVConnectorError("destination page table is too short")
        self.register_cache(dst_cache)
        meta = handle.meta_dict()
        src_rank = int(meta.get("src_rank", self._src_rank))
        tag = int(meta.get("tag", self._tag_for_request(handle.request_id)))
        geom = handle.geometry
        kv_shape = (
            geom.num_layers,
            num_pages,
            geom.page_size,
            geom.num_kv_heads,
            geom.head_dim,
        )
        k_buf = tp.empty(kv_shape, dtype=dst_cache.key.dtype, device=dst_cache.key.device)
        v_buf = tp.empty(kv_shape, dtype=dst_cache.value.dtype, device=dst_cache.value.device)
        dist.kv_recv_batch([k_buf, v_buf], src=src_rank, tag=tag, group=self._group)
        dst_pages = dst_page_ids[:num_pages]
        for i, dst_p in enumerate(dst_pages):
            dst_cache.key[:, dst_p].copy_(k_buf[:, i])
            dst_cache.value[:, dst_p].copy_(v_buf[:, i])
        return handle.published_tokens

    def release(self, handle: KVTransferHandle) -> None:
        return None

    def close(self) -> None:
        with self._lock:
            entries = list(self._registered.values())
            self._registered.clear()
        if not entries:
            return
        import tensorplay.distributed as dist

        if not dist.is_initialized():
            return
        for k_h, v_h in entries:
            for h in (k_h, v_h):
                if h > 0:
                    try:
                        dist.kv_deregister_buffer(h, group=self._group)
                    except RuntimeError:
                        pass

    def __enter__(self) -> HeteroKVConnector:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


_DTYPE_BY_NAME: dict[str, tp.dtype] = {
    "tensorplay.float16": tp.float16,
    "float16": tp.float16,
    "tensorplay.bfloat16": tp.bfloat16,
    "bfloat16": tp.bfloat16,
    "tensorplay.float32": tp.float32,
    "float32": tp.float32,
    "tensorplay.float64": tp.float64,
    "float64": tp.float64,
    "tensorplay.int8": tp.int8,
    "int8": tp.int8,
    "tensorplay.uint8": tp.uint8,
    "uint8": tp.uint8,
    "tensorplay.int32": tp.int32,
    "int32": tp.int32,
    "tensorplay.int64": tp.int64,
    "int64": tp.int64,
}


def _dtype_from_name(name: str) -> tp.dtype:
    dtype = _DTYPE_BY_NAME.get(name)
    if dtype is None:
        raise KVConnectorError(f"unsupported tensor dtype in transfer handle: {name}")
    return dtype


def _tensor_to_raw_bytes(tensor: tp.Tensor) -> bytes:
    cpu_contig = tensor.detach().contiguous().to("cpu")
    if cpu_contig.numel() == 0:
        return b""
    return bytes(cpu_contig.reshape(-1).view(tp.uint8).numpy().tobytes())


def _raw_bytes_to_tensor(
    raw: bytes | memoryview,
    shape: tuple[int, ...],
    dtype: tp.dtype,
    device: str | tp.device = "cpu",
) -> tp.Tensor:
    numel = 1
    for dim in shape:
        numel *= int(dim)
    if numel == 0:
        return tp.empty(shape, dtype=dtype, device=device)
    arr = np.frombuffer(raw, dtype=np.uint8)
    # Make a writable copy when backed by immutable bytes so from_numpy stays safe.
    if not arr.flags.writeable:
        arr = np.array(arr, dtype=np.uint8, copy=True)
    cpu_tensor = tp.from_numpy(arr).view(dtype).reshape(shape)
    dev = tp.device(device)
    if dev.type == "cpu":
        return cpu_tensor.clone()
    return cpu_tensor.to(dev)


def _pack_kv_pages(cache: PagedKVCache, page_ids: tuple[int, ...]) -> tuple[bytes, str]:
    if not page_ids:
        empty_digest = hashlib.sha256(b"").hexdigest()
        return b"", empty_digest
    idx = tp.tensor(list(page_ids), dtype=tp.int64, device=cache.key.device)
    k_sel = cache.key.index_select(1, idx)
    v_sel = cache.value.index_select(1, idx)
    stacked = tp.stack((k_sel, v_sel), dim=0).contiguous()
    raw = _tensor_to_raw_bytes(stacked)
    return raw, hashlib.sha256(raw).hexdigest()


def _unpack_kv_pages(
    raw: bytes | memoryview,
    geom: KVCacheGeometry,
    dst_cache: PagedKVCache,
    dst_page_ids: tuple[int, ...],
    num_pages: int,
) -> None:
    if num_pages == 0:
        return
    payload_shape = (
        2,
        geom.num_layers,
        num_pages,
        geom.page_size,
        geom.num_kv_heads,
        geom.head_dim,
    )
    payload = _raw_bytes_to_tensor(
        raw,
        payload_shape,
        dst_cache.key.dtype,
        device=dst_cache.key.device,
    )
    for i, dst_p in enumerate(dst_page_ids[:num_pages]):
        dst_cache.key[:, dst_p].copy_(payload[0, :, i])
        dst_cache.value[:, dst_p].copy_(payload[1, :, i])


def _open_existing_shm(name: str) -> shared_memory.SharedMemory:
    try:
        return shared_memory.SharedMemory(name=name, create=False, track=False)
    except TypeError:
        return shared_memory.SharedMemory(name=name, create=False)


def _read_shm_bytes(shm: shared_memory.SharedMemory, nbytes: int) -> bytes:
    view = shm.buf[:nbytes]
    try:
        return bytes(view)
    finally:
        view.release()


def _recv_exact(sock: socket.socket, size: int) -> bytearray:
    buf = bytearray(size)
    view = memoryview(buf)
    received = 0
    while received < size:
        chunk = sock.recv_into(view[received:], size - received)
        if chunk == 0:
            raise KVConnectorError(
                f"TCP transfer closed prematurely ({received}/{size} bytes)"
            )
        received += chunk
    return buf


class SharedMemoryKVConnector:
    """Cross-process KV connector backed by POSIX shared memory.

    Works seamlessly between independent OS processes (including ``spawn``
    workers) for both CPU and CUDA :class:`PagedKVCache` arenas. When
    ``prefer_cuda_ipc=True`` and the source cache resides on CUDA with working
    storage IPC export, ``publish()`` transparently upgrades to
    :class:`CudaIpcKVConnector` and records ``mode=cuda_ipc`` in
    ``transport_meta``; otherwise it writes a coalesced payload into a named
    POSIX shared memory segment with a SHA-256 digest.
    """

    def __init__(
        self,
        *,
        prefer_cuda_ipc: bool = False,
        verify_digest: bool = True,
        name_prefix: str = "mi_kv_",
    ) -> None:
        self._prefer_cuda_ipc = bool(prefer_cuda_ipc)
        self._verify_digest = bool(verify_digest)
        self._name_prefix = str(name_prefix)
        self._cuda_ipc = CudaIpcKVConnector() if self._prefer_cuda_ipc else None
        self._owned_shm: dict[str, shared_memory.SharedMemory] = {}
        self._lock = threading.Lock()

    def publish(
        self,
        cache: PagedKVCache,
        *,
        request_id: str,
        src_instance: str,
        dst_instance: str,
        published_tokens: int,
        page_ids: tuple[int, ...],
    ) -> KVTransferHandle:
        geometry = KVCacheGeometry.from_cache(cache)
        full_pages = published_tokens // geometry.page_size
        if full_pages < 0 or full_pages > len(page_ids):
            raise KVConnectorError("published tokens exceed the page table")
        selected = tuple(page_ids[:full_pages])

        if (
            self._cuda_ipc is not None
            and cache.key.device.type == "cuda"
            and full_pages > 0
        ):
            try:
                ipc_handle = self._cuda_ipc.publish(
                    cache,
                    request_id=request_id,
                    src_instance=src_instance,
                    dst_instance=dst_instance,
                    published_tokens=published_tokens,
                    page_ids=page_ids,
                )
                return KVTransferHandle(
                    request_id=ipc_handle.request_id,
                    src_instance=ipc_handle.src_instance,
                    dst_instance=ipc_handle.dst_instance,
                    geometry=ipc_handle.geometry,
                    page_ids=ipc_handle.page_ids,
                    published_tokens=ipc_handle.published_tokens,
                    tail_start=ipc_handle.tail_start,
                    digest=ipc_handle.digest,
                    connector="shm",
                    transport_meta=(
                        ("mode", "cuda_ipc"),
                        *ipc_handle.transport_meta,
                    ),
                )
            except KVConnectorError:
                pass

        raw, full_digest = _pack_kv_pages(cache, selected)
        digest = full_digest if self._verify_digest else ""
        nbytes = len(raw)
        shm_name = ""
        if nbytes > 0:
            shm_name = f"{self._name_prefix}{uuid.uuid4().hex[:16]}"
            shm = shared_memory.SharedMemory(name=shm_name, create=True, size=nbytes)
            shm.buf[:nbytes] = raw
            with self._lock:
                self._owned_shm[shm_name] = shm
        return KVTransferHandle(
            request_id=request_id,
            src_instance=src_instance,
            dst_instance=dst_instance,
            geometry=geometry,
            page_ids=selected,
            published_tokens=full_pages * geometry.page_size,
            tail_start=published_tokens,
            digest=digest,
            connector="shm",
            transport_meta=(
                ("mode", "posix_shm"),
                ("shm_name", shm_name),
                ("nbytes", str(nbytes)),
            ),
        )

    def verify(
        self,
        handle: KVTransferHandle,
        src_cache: PagedKVCache | None = None,
    ) -> bool:
        if handle.connector != "shm":
            return False
        meta = handle.meta_dict()
        if meta.get("mode") == "cuda_ipc":
            return "key_ipc" in meta and "value_ipc" in meta
        nbytes = int(meta.get("nbytes", "0"))
        if nbytes == 0:
            return handle.digest == hashlib.sha256(b"").hexdigest()
        shm_name = meta.get("shm_name", "")
        if not shm_name:
            return False
        try:
            shm = _open_existing_shm(shm_name)
        except FileNotFoundError:
            return False
        try:
            raw = _read_shm_bytes(shm, nbytes)
            if not self._verify_digest and not handle.digest:
                return True
            return hashlib.sha256(raw).hexdigest() == handle.digest
        finally:
            shm.close()

    def apply(
        self,
        handle: KVTransferHandle,
        src_cache: PagedKVCache | None,
        dst_cache: PagedKVCache,
        dst_page_ids: tuple[int, ...],
    ) -> int:
        if not handle.compatible_with(KVCacheGeometry.from_cache(dst_cache)):
            raise KVConnectorError("KV cache geometry mismatch")
        num_pages = len(handle.page_ids)
        if num_pages == 0:
            return 0
        if len(dst_page_ids) < num_pages:
            raise KVConnectorError("destination page table is too short")
        meta = handle.meta_dict()
        if meta.get("mode") == "cuda_ipc":
            ipc_proxy = CudaIpcKVConnector()
            return ipc_proxy.apply(handle, src_cache, dst_cache, dst_page_ids)
        shm_name = meta.get("shm_name", "")
        nbytes = int(meta.get("nbytes", "0"))
        if not shm_name or nbytes <= 0:
            raise KVConnectorError("shared memory handle is missing segment metadata")
        try:
            shm = _open_existing_shm(shm_name)
        except FileNotFoundError as exc:
            raise KVConnectorError(
                f"shared memory segment {shm_name!r} no longer exists"
            ) from exc
        try:
            raw = _read_shm_bytes(shm, nbytes)
        finally:
            shm.close()
        if self._verify_digest and handle.digest:
            actual = hashlib.sha256(raw).hexdigest()
            if actual != handle.digest:
                raise KVConnectorError(
                    "shared memory KV payload digest mismatch"
                )
        _unpack_kv_pages(raw, handle.geometry, dst_cache, dst_page_ids, num_pages)
        return handle.published_tokens

    def release(self, handle: KVTransferHandle) -> None:
        meta = handle.meta_dict()
        if meta.get("mode") == "cuda_ipc":
            return
        shm_name = meta.get("shm_name", "")
        if not shm_name:
            return
        with self._lock:
            owned = self._owned_shm.pop(shm_name, None)
        if owned is not None:
            try:
                owned.close()
            finally:
                try:
                    owned.unlink()
                except FileNotFoundError:
                    pass
            return
        try:
            shm = shared_memory.SharedMemory(name=shm_name, create=False)
        except FileNotFoundError:
            return
        try:
            shm.close()
        finally:
            try:
                shm.unlink()
            except FileNotFoundError:
                pass

    def close(self) -> None:
        with self._lock:
            items = list(self._owned_shm.items())
            self._owned_shm.clear()
        for _, shm in items:
            try:
                shm.close()
            finally:
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass

    def __enter__(self) -> SharedMemoryKVConnector:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class _FramedTcpPayloadServer:
    """Lightweight length-prefixed binary payload server for TCP connectors."""

    def __init__(self, *, host: str = "127.0.0.1", port: int = 0) -> None:
        self._lock = threading.Lock()
        self._store: dict[str, bytes] = {}
        self._closed = threading.Event()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.listen(64)
        self._sock.settimeout(0.2)
        bound_host, bound_port = self._sock.getsockname()
        self.host = str(bound_host)
        self.port = int(bound_port)
        self._thread = threading.Thread(
            target=self._serve_loop,
            name=f"megainfer-tcp-kv-{self.port}",
            daemon=True,
        )
        self._thread.start()

    def put(self, token: str, payload: bytes) -> None:
        with self._lock:
            self._store[token] = payload

    def get(self, token: str) -> bytes | None:
        with self._lock:
            return self._store.get(token)

    def delete(self, token: str) -> bool:
        with self._lock:
            return self._store.pop(token, None) is not None

    def _serve_loop(self) -> None:
        while not self._closed.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            worker = threading.Thread(
                target=self._handle_client,
                args=(conn,),
                daemon=True,
            )
            worker.start()

    def _handle_client(self, conn: socket.socket) -> None:
        with conn:
            conn.settimeout(30.0)
            try:
                header = _recv_exact(conn, 4)
                (req_len,) = struct.unpack("!I", header)
                req_raw = _recv_exact(conn, req_len)
                req = json.loads(req_raw.decode("utf-8"))
                op = req.get("op")
                token = str(req.get("token", ""))
                if op == "fetch":
                    payload = self.get(token)
                    if payload is None:
                        err = b"unknown transfer token"
                        conn.sendall(struct.pack("!BQ", 1, len(err)) + err)
                    else:
                        conn.sendall(struct.pack("!BQ", 0, len(payload)))
                        if payload:
                            conn.sendall(payload)
                elif op == "release":
                    self.delete(token)
                    conn.sendall(struct.pack("!BQ", 0, 0))
                else:
                    err = f"unsupported op {op!r}".encode("utf-8")
                    conn.sendall(struct.pack("!BQ", 1, len(err)) + err)
            except Exception:  # noqa: BLE001
                return

    @staticmethod
    def client_request(
        host: str,
        port: int,
        payload: dict[str, Any],
        *,
        timeout: float = 30.0,
    ) -> bytes:
        req_bytes = json.dumps(payload).encode("utf-8")
        with socket.create_connection((host, port), timeout=timeout) as sock:
            sock.settimeout(timeout)
            sock.sendall(struct.pack("!I", len(req_bytes)) + req_bytes)
            resp_hdr = _recv_exact(sock, 9)
            status, body_len = struct.unpack("!BQ", resp_hdr)
            body = bytes(_recv_exact(sock, body_len)) if body_len > 0 else b""
            if status != 0:
                msg = body.decode("utf-8", errors="replace")
                raise KVConnectorError(f"TCP transfer server error: {msg}")
            return body

    def close(self) -> None:
        self._closed.set()
        try:
            self._sock.close()
        except OSError:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        with self._lock:
            self._store.clear()


class TcpKVConnector:
    """Cross-process / cross-node KV connector over framed TCP sockets.

    A publisher starts a lightweight daemon listener (``serve=True``) and hands
    out wire-serializable handles pointing at ``(host, port, token)``. Remote
    decode processes can instantiate ``TcpKVConnector(serve=False)`` and call
    ``apply()`` / ``verify()`` / ``release()`` directly against the publisher's
    endpoint without shared filesystem or shared memory.
    """

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        serve: bool = True,
        timeout: float = 30.0,
        verify_digest: bool = True,
    ) -> None:
        self._timeout = float(timeout)
        self._verify_digest = bool(verify_digest)
        self._server: _FramedTcpPayloadServer | None = (
            _FramedTcpPayloadServer(host=host, port=port) if serve else None
        )

    @property
    def endpoint(self) -> tuple[str, int]:
        if self._server is None:
            raise KVConnectorError("TcpKVConnector was initialized with serve=False")
        return (self._server.host, self._server.port)

    def publish(
        self,
        cache: PagedKVCache,
        *,
        request_id: str,
        src_instance: str,
        dst_instance: str,
        published_tokens: int,
        page_ids: tuple[int, ...],
    ) -> KVTransferHandle:
        if self._server is None:
            raise KVConnectorError("cannot publish on a client-only TcpKVConnector")
        geometry = KVCacheGeometry.from_cache(cache)
        full_pages = published_tokens // geometry.page_size
        if full_pages < 0 or full_pages > len(page_ids):
            raise KVConnectorError("published tokens exceed the page table")
        selected = tuple(page_ids[:full_pages])
        raw, digest = _pack_kv_pages(cache, selected)
        token = uuid.uuid4().hex
        self._server.put(token, raw)
        return KVTransferHandle(
            request_id=request_id,
            src_instance=src_instance,
            dst_instance=dst_instance,
            geometry=geometry,
            page_ids=selected,
            published_tokens=full_pages * geometry.page_size,
            tail_start=published_tokens,
            digest=digest,
            connector="tcp",
            transport_meta=(
                ("host", self._server.host),
                ("port", str(self._server.port)),
                ("token", token),
                ("nbytes", str(len(raw))),
            ),
        )

    def _fetch(self, handle: KVTransferHandle) -> bytes:
        meta = handle.meta_dict()
        host = meta.get("host", "")
        port = int(meta.get("port", "0"))
        token = meta.get("token", "")
        if not host or port <= 0 or not token:
            raise KVConnectorError("TCP handle is missing host/port/token")
        return _FramedTcpPayloadServer.client_request(
            host,
            port,
            {"op": "fetch", "token": token},
            timeout=self._timeout,
        )

    def verify(
        self,
        handle: KVTransferHandle,
        src_cache: PagedKVCache | None = None,
    ) -> bool:
        if handle.connector != "tcp":
            return False
        try:
            raw = self._fetch(handle)
        except (KVConnectorError, OSError):
            return False
        return hashlib.sha256(raw).hexdigest() == handle.digest

    def apply(
        self,
        handle: KVTransferHandle,
        src_cache: PagedKVCache | None,
        dst_cache: PagedKVCache,
        dst_page_ids: tuple[int, ...],
    ) -> int:
        if not handle.compatible_with(KVCacheGeometry.from_cache(dst_cache)):
            raise KVConnectorError("KV cache geometry mismatch")
        num_pages = len(handle.page_ids)
        if num_pages == 0:
            return 0
        if len(dst_page_ids) < num_pages:
            raise KVConnectorError("destination page table is too short")
        raw = self._fetch(handle)
        if self._verify_digest and handle.digest:
            actual = hashlib.sha256(raw).hexdigest()
            if actual != handle.digest:
                raise KVConnectorError("TCP KV payload digest mismatch")
        _unpack_kv_pages(raw, handle.geometry, dst_cache, dst_page_ids, num_pages)
        return handle.published_tokens

    def release(self, handle: KVTransferHandle) -> None:
        meta = handle.meta_dict()
        token = meta.get("token", "")
        if not token:
            return
        if self._server is not None and self._server.delete(token):
            return
        host = meta.get("host", "")
        port = int(meta.get("port", "0"))
        if host and port > 0:
            try:
                _FramedTcpPayloadServer.client_request(
                    host,
                    port,
                    {"op": "release", "token": token},
                    timeout=self._timeout,
                )
            except (KVConnectorError, OSError):
                pass

    def close(self) -> None:
        if self._server is not None:
            self._server.close()
            self._server = None

    def __enter__(self) -> TcpKVConnector:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class RDMAKVTransferBackend(Protocol):
    """Pluggable transfer-engine contract for Mooncake / NIXL RDMA backends."""

    @property
    def backend_name(self) -> str: ...

    def put_pages(
        self,
        request_id: str,
        payload: bytes,
        *,
        src_instance: str,
        dst_instance: str,
    ) -> dict[str, str]: ...

    def get_pages(self, remote_meta: dict[str, str]) -> bytes: ...

    def release_pages(self, remote_meta: dict[str, str]) -> None: ...


class MooncakeNixlConnector:
    """Pluggable RDMA KV connector adapter for Mooncake and NIXL engines.

    On clusters equipped with InfiniBand/RoCE NICs and native ``nixl`` or
    ``mooncake.engine`` bindings (or when a custom :class:`RDMAKVTransferBackend`
    is injected), this connector delegates zero-copy page transfers to the
    configured RDMA transfer engine while preserving the standard
    :class:`KVTransferHandle` wire contract.

    On single-node hosts without RDMA libraries, attempting a transfer fails
    explicitly with :class:`KVConnectorError` instead of faking RDMA.
    """

    def __init__(
        self,
        *,
        engine: str = "auto",
        backend: RDMAKVTransferBackend | None = None,
        verify_digest: bool = True,
    ) -> None:
        if engine not in {"auto", "mooncake", "nixl"}:
            raise KVConnectorError(
                f"MooncakeNixlConnector engine must be auto, mooncake, or nixl; got {engine!r}"
            )
        self._engine = engine
        self._backend = backend
        self._verify_digest = bool(verify_digest)

    @staticmethod
    def probe_native_engine(engine: str = "auto") -> str | None:
        candidates = (
            ("nixl", "mooncake.engine")
            if engine == "auto"
            else ("nixl",) if engine == "nixl" else ("mooncake.engine",)
        )
        for mod_name in candidates:
            try:
                importlib.import_module(mod_name)
                return mod_name
            except ImportError:
                continue
        return None

    def _require_backend(self) -> RDMAKVTransferBackend:
        if self._backend is not None:
            return self._backend
        found = self.probe_native_engine(self._engine)
        if found is None:
            raise KVConnectorError(
                "Mooncake/NIXL RDMA transport is unavailable on this host "
                "(no native 'nixl' or 'mooncake.engine' module installed and "
                "no transfer backend injected; use SharedMemoryKVConnector or "
                "TcpKVConnector for local multi-process disaggregation)"
            )
        raise KVConnectorError(
            f"native module {found!r} detected but requires an initialized "
            "RDMAKVTransferBackend adapter bound to the cluster NIC/metadata server"
        )

    def publish(
        self,
        cache: PagedKVCache,
        *,
        request_id: str,
        src_instance: str,
        dst_instance: str,
        published_tokens: int,
        page_ids: tuple[int, ...],
    ) -> KVTransferHandle:
        backend = self._require_backend()
        geometry = KVCacheGeometry.from_cache(cache)
        full_pages = published_tokens // geometry.page_size
        if full_pages < 0 or full_pages > len(page_ids):
            raise KVConnectorError("published tokens exceed the page table")
        selected = tuple(page_ids[:full_pages])
        raw, digest = _pack_kv_pages(cache, selected)
        remote_meta = backend.put_pages(
            request_id,
            raw,
            src_instance=src_instance,
            dst_instance=dst_instance,
        )
        transport_meta = (
            ("rdma_engine", str(backend.backend_name)),
            ("nbytes", str(len(raw))),
            *tuple((str(k), str(v)) for k, v in remote_meta.items()),
        )
        return KVTransferHandle(
            request_id=request_id,
            src_instance=src_instance,
            dst_instance=dst_instance,
            geometry=geometry,
            page_ids=selected,
            published_tokens=full_pages * geometry.page_size,
            tail_start=published_tokens,
            digest=digest,
            connector="mooncake_nixl",
            transport_meta=transport_meta,
        )

    def verify(
        self,
        handle: KVTransferHandle,
        src_cache: PagedKVCache | None = None,
    ) -> bool:
        if handle.connector != "mooncake_nixl":
            return False
        try:
            backend = self._require_backend()
            raw = backend.get_pages(handle.meta_dict())
        except KVConnectorError:
            return False
        return hashlib.sha256(raw).hexdigest() == handle.digest

    def apply(
        self,
        handle: KVTransferHandle,
        src_cache: PagedKVCache | None,
        dst_cache: PagedKVCache,
        dst_page_ids: tuple[int, ...],
    ) -> int:
        if not handle.compatible_with(KVCacheGeometry.from_cache(dst_cache)):
            raise KVConnectorError("KV cache geometry mismatch")
        num_pages = len(handle.page_ids)
        if num_pages == 0:
            return 0
        if len(dst_page_ids) < num_pages:
            raise KVConnectorError("destination page table is too short")
        backend = self._require_backend()
        raw = backend.get_pages(handle.meta_dict())
        if self._verify_digest and handle.digest:
            actual = hashlib.sha256(raw).hexdigest()
            if actual != handle.digest:
                raise KVConnectorError("RDMA KV payload digest mismatch")
        _unpack_kv_pages(raw, handle.geometry, dst_cache, dst_page_ids, num_pages)
        return handle.published_tokens

    def release(self, handle: KVTransferHandle) -> None:
        if self._backend is not None:
            self._backend.release_pages(handle.meta_dict())


@dataclass(frozen=True, slots=True)
class EmbeddingTransferHandle:
    """Wire-serializable handle for Encoder -> Prefill (EPD) multimodal embeddings."""

    request_id: str
    src_instance: str
    dst_instance: str
    shape: tuple[int, ...]
    dtype: str
    grid_thw: tuple[tuple[int, int, int], ...]
    feature_counts: tuple[int, ...]
    digest: str
    connector: str = "shm_epd"
    transport_meta: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not self.request_id or not self.src_instance or not self.dst_instance:
            raise KVConnectorError("embedding transfer handle identity is incomplete")
        if not self.shape or any(int(dim) < 0 for dim in self.shape):
            raise KVConnectorError("embedding transfer handle shape is invalid")

    def meta_dict(self) -> dict[str, str]:
        return dict(self.transport_meta)

    def to_wire(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "src_instance": self.src_instance,
            "dst_instance": self.dst_instance,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "grid_thw": [list(g) for g in self.grid_thw],
            "feature_counts": list(self.feature_counts),
            "digest": self.digest,
            "connector": self.connector,
            "transport_meta": dict(self.transport_meta),
        }

    @classmethod
    def from_wire(cls, data: dict[str, Any]) -> EmbeddingTransferHandle:
        return cls(
            request_id=str(data["request_id"]),
            src_instance=str(data["src_instance"]),
            dst_instance=str(data["dst_instance"]),
            shape=tuple(int(d) for d in data["shape"]),
            dtype=str(data["dtype"]),
            grid_thw=tuple(
                (int(g[0]), int(g[1]), int(g[2])) for g in data.get("grid_thw", ())
            ),
            feature_counts=tuple(int(c) for c in data.get("feature_counts", ())),
            digest=str(data["digest"]),
            connector=str(data.get("connector", "shm_epd")),
            transport_meta=tuple(
                (str(k), str(v))
                for k, v in (data.get("transport_meta") or {}).items()
            ),
        )


class EmbeddingConnector(Protocol):
    """Encoder -> Prefill (EPD) multimodal embedding transport contract."""

    def publish_embeddings(
        self,
        embeddings: tp.Tensor,
        *,
        request_id: str,
        src_instance: str,
        dst_instance: str,
        grid_thw: tuple[tuple[int, int, int], ...] = (),
        feature_counts: tuple[int, ...] = (),
    ) -> EmbeddingTransferHandle: ...

    def fetch_embeddings(
        self,
        handle: EmbeddingTransferHandle,
        *,
        device: str | tp.device = "cpu",
    ) -> tp.Tensor: ...

    def release(self, handle: EmbeddingTransferHandle) -> None: ...


class SharedMemoryEmbeddingConnector:
    """POSIX shared-memory connector for Encoder -> Prefill (EPD) embeddings."""

    def __init__(
        self,
        *,
        verify_digest: bool = True,
        name_prefix: str = "mi_epd_",
    ) -> None:
        self._verify_digest = bool(verify_digest)
        self._name_prefix = str(name_prefix)
        self._owned_shm: dict[str, shared_memory.SharedMemory] = {}
        self._lock = threading.Lock()

    def publish_embeddings(
        self,
        embeddings: tp.Tensor,
        *,
        request_id: str,
        src_instance: str,
        dst_instance: str,
        grid_thw: tuple[tuple[int, int, int], ...] = (),
        feature_counts: tuple[int, ...] = (),
    ) -> EmbeddingTransferHandle:
        raw = _tensor_to_raw_bytes(embeddings)
        digest = hashlib.sha256(raw).hexdigest()
        nbytes = len(raw)
        shm_name = ""
        if nbytes > 0:
            shm_name = f"{self._name_prefix}{uuid.uuid4().hex[:16]}"
            shm = shared_memory.SharedMemory(name=shm_name, create=True, size=nbytes)
            shm.buf[:nbytes] = raw
            with self._lock:
                self._owned_shm[shm_name] = shm
        return EmbeddingTransferHandle(
            request_id=request_id,
            src_instance=src_instance,
            dst_instance=dst_instance,
            shape=tuple(int(d) for d in embeddings.shape),
            dtype=str(embeddings.dtype),
            grid_thw=tuple((int(g[0]), int(g[1]), int(g[2])) for g in grid_thw),
            feature_counts=tuple(int(c) for c in feature_counts),
            digest=digest,
            connector="shm_epd",
            transport_meta=(
                ("shm_name", shm_name),
                ("nbytes", str(nbytes)),
            ),
        )

    def fetch_embeddings(
        self,
        handle: EmbeddingTransferHandle,
        *,
        device: str | tp.device = "cpu",
    ) -> tp.Tensor:
        dtype = _dtype_from_name(handle.dtype)
        meta = handle.meta_dict()
        nbytes = int(meta.get("nbytes", "0"))
        if nbytes == 0:
            return tp.empty(handle.shape, dtype=dtype, device=device)
        shm_name = meta.get("shm_name", "")
        if not shm_name:
            raise KVConnectorError("EPD shared memory handle is missing shm_name")
        try:
            shm = _open_existing_shm(shm_name)
        except FileNotFoundError as exc:
            raise KVConnectorError(
                f"EPD shared memory segment {shm_name!r} no longer exists"
            ) from exc
        try:
            raw = _read_shm_bytes(shm, nbytes)
        finally:
            shm.close()
        if self._verify_digest and handle.digest:
            actual = hashlib.sha256(raw).hexdigest()
            if actual != handle.digest:
                raise KVConnectorError(
                    "EPD shared memory embedding digest mismatch"
                )
        return _raw_bytes_to_tensor(raw, handle.shape, dtype, device=device)

    def release(self, handle: EmbeddingTransferHandle) -> None:
        shm_name = handle.meta_dict().get("shm_name", "")
        if not shm_name:
            return
        with self._lock:
            owned = self._owned_shm.pop(shm_name, None)
        if owned is not None:
            try:
                owned.close()
            finally:
                try:
                    owned.unlink()
                except FileNotFoundError:
                    pass
            return
        try:
            shm = shared_memory.SharedMemory(name=shm_name, create=False)
        except FileNotFoundError:
            return
        try:
            shm.close()
        finally:
            try:
                shm.unlink()
            except FileNotFoundError:
                pass

    def close(self) -> None:
        with self._lock:
            items = list(self._owned_shm.items())
            self._owned_shm.clear()
        for _, shm in items:
            try:
                shm.close()
            finally:
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass

    def __enter__(self) -> SharedMemoryEmbeddingConnector:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class TcpEmbeddingConnector:
    """Framed TCP connector for cross-process / cross-node EPD embeddings."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        serve: bool = True,
        timeout: float = 30.0,
        verify_digest: bool = True,
    ) -> None:
        self._timeout = float(timeout)
        self._verify_digest = bool(verify_digest)
        self._server: _FramedTcpPayloadServer | None = (
            _FramedTcpPayloadServer(host=host, port=port) if serve else None
        )

    @property
    def endpoint(self) -> tuple[str, int]:
        if self._server is None:
            raise KVConnectorError(
                "TcpEmbeddingConnector was initialized with serve=False"
            )
        return (self._server.host, self._server.port)

    def publish_embeddings(
        self,
        embeddings: tp.Tensor,
        *,
        request_id: str,
        src_instance: str,
        dst_instance: str,
        grid_thw: tuple[tuple[int, int, int], ...] = (),
        feature_counts: tuple[int, ...] = (),
    ) -> EmbeddingTransferHandle:
        if self._server is None:
            raise KVConnectorError(
                "cannot publish on a client-only TcpEmbeddingConnector"
            )
        raw = _tensor_to_raw_bytes(embeddings)
        digest = hashlib.sha256(raw).hexdigest()
        token = uuid.uuid4().hex
        self._server.put(token, raw)
        return EmbeddingTransferHandle(
            request_id=request_id,
            src_instance=src_instance,
            dst_instance=dst_instance,
            shape=tuple(int(d) for d in embeddings.shape),
            dtype=str(embeddings.dtype),
            grid_thw=tuple((int(g[0]), int(g[1]), int(g[2])) for g in grid_thw),
            feature_counts=tuple(int(c) for c in feature_counts),
            digest=digest,
            connector="tcp_epd",
            transport_meta=(
                ("host", self._server.host),
                ("port", str(self._server.port)),
                ("token", token),
                ("nbytes", str(len(raw))),
            ),
        )

    def fetch_embeddings(
        self,
        handle: EmbeddingTransferHandle,
        *,
        device: str | tp.device = "cpu",
    ) -> tp.Tensor:
        dtype = _dtype_from_name(handle.dtype)
        meta = handle.meta_dict()
        host = meta.get("host", "")
        port = int(meta.get("port", "0"))
        token = meta.get("token", "")
        if not host or port <= 0 or not token:
            raise KVConnectorError("EPD TCP handle is missing host/port/token")
        raw = _FramedTcpPayloadServer.client_request(
            host,
            port,
            {"op": "fetch", "token": token},
            timeout=self._timeout,
        )
        if self._verify_digest and handle.digest:
            actual = hashlib.sha256(raw).hexdigest()
            if actual != handle.digest:
                raise KVConnectorError("EPD TCP embedding digest mismatch")
        return _raw_bytes_to_tensor(raw, handle.shape, dtype, device=device)

    def release(self, handle: EmbeddingTransferHandle) -> None:
        meta = handle.meta_dict()
        token = meta.get("token", "")
        if not token:
            return
        if self._server is not None and self._server.delete(token):
            return
        host = meta.get("host", "")
        port = int(meta.get("port", "0"))
        if host and port > 0:
            try:
                _FramedTcpPayloadServer.client_request(
                    host,
                    port,
                    {"op": "release", "token": token},
                    timeout=self._timeout,
                )
            except (KVConnectorError, OSError):
                pass

    def close(self) -> None:
        if self._server is not None:
            self._server.close()
            self._server = None

    def __enter__(self) -> TcpEmbeddingConnector:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


__all__ = [
    "CudaIpcKVConnector",
    "EmbeddingConnector",
    "EmbeddingTransferHandle",
    "HeteroKVConnector",
    "KVConnector",
    "KVConnectorError",
    "KVCacheGeometry",
    "KVTransferHandle",
    "KVTransferParams",
    "MooncakeNixlConnector",
    "NcclKVConnector",
    "RDMAKVTransferBackend",
    "SharedMemoryEmbeddingConnector",
    "SharedMemoryKVConnector",
    "TcpEmbeddingConnector",
    "TcpKVConnector",
]
