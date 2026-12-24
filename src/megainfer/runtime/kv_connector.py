"""KV transfer connector plugin for prefill/decode disaggregation (G3).

This module owns only the *transfer channel and staged-promotion semantics*;
it does not change the Engine or Scheduler. A prefill instance publishes full
KV pages behind a small handle; a decode instance applies them into its own
paged arena. Unpublished tail pages are deliberately excluded — the decode
side recomputes them, so a partial page can never decide request correctness.

The default :class:`LocalKVConnector` copies pages between two caches in one
process (CPU or CUDA). Multi-instance transport (CUDA IPC / RDMA) plugs in via
the :class:`KVConnector` protocol without touching this module's callers.

Full acceptance (bit-identical outputs across two live engines) requires two
engine instances and a transport channel and is not locally verifiable here.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Protocol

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
    connector: str = "local"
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
            connector=str(params.get("connector", "local")),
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
        if self.connector != "local":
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


class LocalKVConnector:
    """In-process connector: copies published pages into a decoder arena."""

    def __init__(self, *, verify_digest: bool = True) -> None:
        self._verify_digest = bool(verify_digest)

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
        digest = _pages_digest(cache, selected) if self._verify_digest else ""
        return KVTransferHandle(
            request_id=request_id,
            src_instance=src_instance,
            dst_instance=dst_instance,
            geometry=geometry,
            page_ids=selected,
            published_tokens=full_pages * geometry.page_size,
            tail_start=published_tokens,
            digest=digest,
            connector="local",
        )

    def verify(
        self,
        handle: KVTransferHandle,
        src_cache: PagedKVCache,
    ) -> bool:
        """Check the source pages still match the published handle digest."""

        if not self._verify_digest and not handle.digest:
            return True
        return _pages_digest(src_cache, handle.page_ids) == handle.digest

    def apply(
        self,
        handle: KVTransferHandle,
        src_cache: PagedKVCache,
        dst_cache: PagedKVCache,
        dst_page_ids: tuple[int, ...],
    ) -> int:
        if not handle.compatible_with(KVCacheGeometry.from_cache(dst_cache)):
            raise KVConnectorError("KV cache geometry mismatch")
        if not handle.compatible_with(KVCacheGeometry.from_cache(src_cache)):
            raise KVConnectorError("KV cache geometry mismatch")
        if len(dst_page_ids) < len(handle.page_ids):
            raise KVConnectorError("destination page table is too short")
        if not self.verify(handle, src_cache):
            raise KVConnectorError("source pages drifted since publish")
        src_pages = handle.page_ids
        dst_pages = dst_page_ids[: len(src_pages)]
        for src_page, dst_page in zip(src_pages, dst_pages):
            dst_cache.key[:, dst_page].copy_(src_cache.key[:, src_page])
            dst_cache.value[:, dst_page].copy_(src_cache.value[:, src_page])
        return handle.published_tokens

    def release(self, handle: KVTransferHandle) -> None:
        # In-process pages are owned by their cache; nothing to free.
        return None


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


def _pages_digest(cache: PagedKVCache, page_ids: tuple[int, ...]) -> str:
    digest = hashlib.sha256()
    for page in page_ids:
        for tensor in (cache.key, cache.value):
            payload = tensor[:, page]
            digest.update(str(payload.dtype).encode())
            digest.update(str(tuple(payload.shape)).encode())
            # ``tolist`` works on both CPU and CUDA tensors without a dedicated
            # byte-export API in the tensor runtime. Transport-level checksums
            # remain the responsibility of remote connectors.
            digest.update(repr(payload.tolist()).encode())
    return digest.hexdigest()


__all__ = [
    "CudaIpcKVConnector",
    "KVConnector",
    "KVConnectorError",
    "KVCacheGeometry",
    "KVTransferHandle",
    "KVTransferParams",
    "LocalKVConnector",
    "NcclKVConnector",
]
