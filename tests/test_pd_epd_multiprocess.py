"""Real two-process PD (Prefill->Decode) and EPD (Encoder->Prefill) tests."""

from __future__ import annotations

import hashlib
import multiprocessing as mp
import traceback
from typing import Any

import pytest
import tensorplay as tp

from megainfer.runtime.cache import PagedKVCache
from megainfer.runtime.kv_connector import (
    EmbeddingTransferHandle,
    KVConnectorError,
    KVTransferHandle,
    MooncakeNixlConnector,
    SharedMemoryEmbeddingConnector,
    SharedMemoryKVConnector,
    TcpEmbeddingConnector,
    TcpKVConnector,
)


def _make_cache(*, device: str = "cpu", dtype: tp.dtype = tp.bfloat16) -> PagedKVCache:
    return PagedKVCache(
        num_layers=2,
        num_pages=6,
        page_size=4,
        num_kv_heads=2,
        head_dim=16,
        dtype=dtype,
        device=device,
    )


def _populate_prefill_pages(cache: PagedKVCache, page_ids: tuple[int, ...]) -> None:
    tp.manual_seed(2026)
    for idx, page in enumerate(page_ids):
        shape = tuple(cache.key[:, page].shape)
        k_val = (tp.randn(shape, dtype=tp.float32) + float(idx + 1)).to(
            dtype=cache.key.dtype, device=cache.key.device
        )
        v_val = (tp.randn(shape, dtype=tp.float32) - float(idx + 2)).to(
            dtype=cache.value.dtype, device=cache.value.device
        )
        cache.key[:, page].copy_(k_val)
        cache.value[:, page].copy_(v_val)


def _tensor_sha256(t: tp.Tensor) -> str:
    raw = bytes(t.detach().contiguous().to("cpu").reshape(-1).view(tp.uint8).numpy().tobytes())
    return hashlib.sha256(raw).hexdigest()


def _decode_kv_worker(
    transport: str,
    wire_handle: dict[str, Any],
    dst_device: str,
    dst_pages: tuple[int, ...],
    out_q: Any,
) -> None:
    try:
        handle = KVTransferHandle.from_wire(wire_handle)
        dst_cache = _make_cache(device=dst_device, dtype=tp.bfloat16)
        if transport == "shm":
            connector: Any = SharedMemoryKVConnector()
        elif transport == "tcp":
            connector = TcpKVConnector(serve=False)
        else:
            raise ValueError(f"unknown transport: {transport}")

        verified = connector.verify(handle, None)
        applied = connector.apply(handle, None, dst_cache, dst_pages)
        page_hashes = [
            (
                _tensor_sha256(dst_cache.key[:, p]),
                _tensor_sha256(dst_cache.value[:, p]),
            )
            for p in dst_pages
        ]
        untouched_zero = bool((dst_cache.key[:, 5] == 0).all().item())
        out_q.put(
            {
                "verified": verified,
                "applied": applied,
                "page_hashes": page_hashes,
                "untouched_zero": untouched_zero,
            }
        )
    except Exception:
        out_q.put({"error": traceback.format_exc()})


def _prefill_epd_worker(
    transport: str,
    wire_handle: dict[str, Any],
    dst_device: str,
    out_q: Any,
) -> None:
    try:
        handle = EmbeddingTransferHandle.from_wire(wire_handle)
        if transport == "shm_epd":
            connector: Any = SharedMemoryEmbeddingConnector()
        elif transport == "tcp_epd":
            connector = TcpEmbeddingConnector(serve=False)
        else:
            raise ValueError(f"unknown EPD transport: {transport}")

        emb = connector.fetch_embeddings(handle, device=dst_device)
        fused_norm = float(emb.to(tp.float32).norm().item())
        out_q.put(
            {
                "shape": tuple(int(d) for d in emb.shape),
                "dtype": str(emb.dtype),
                "device_type": emb.device.type,
                "grid_thw": handle.grid_thw,
                "feature_counts": handle.feature_counts,
                "sha256": _tensor_sha256(emb),
                "fused_norm": fused_norm,
            }
        )
    except Exception:
        out_q.put({"error": traceback.format_exc()})


@pytest.mark.parametrize("transport", ["shm", "tcp"])
def test_two_process_pd_kv_transfer_cpu_bit_exact(transport: str) -> None:
    ctx = mp.get_context("spawn")
    src_cache = _make_cache(device="cpu", dtype=tp.bfloat16)
    src_pages = (0, 2, 4)
    dst_pages = (3, 1, 0)
    _populate_prefill_pages(src_cache, src_pages)
    expected_hashes = [
        (
            _tensor_sha256(src_cache.key[:, p]),
            _tensor_sha256(src_cache.value[:, p]),
        )
        for p in src_pages
    ]

    connector: Any = (
        SharedMemoryKVConnector()
        if transport == "shm"
        else TcpKVConnector(serve=True)
    )
    try:
        handle = connector.publish(
            src_cache,
            request_id=f"pd-{transport}-cpu",
            src_instance="prefill-0",
            dst_instance="decode-0",
            published_tokens=14,  # 3 full pages (12 tokens) + 2 tail tokens
            page_ids=(0, 2, 4, 5),
        )
        assert handle.published_tokens == 12
        assert handle.tail_start == 14
        assert handle.page_ids == src_pages

        out_q = ctx.Queue()
        proc = ctx.Process(
            target=_decode_kv_worker,
            args=(transport, handle.to_wire(), "cpu", dst_pages, out_q),
        )
        proc.start()
        result = out_q.get(timeout=30)
        proc.join(timeout=30)
        assert proc.exitcode == 0
        assert result["verified"] is True
        assert result["applied"] == 12
        assert result["page_hashes"] == expected_hashes
        assert result["untouched_zero"] is True

        connector.release(handle)
        assert connector.verify(handle, None) is False
    finally:
        connector.close()


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("transport", ["shm", "tcp"])
def test_two_process_pd_kv_transfer_cuda_bit_exact(transport: str) -> None:
    ctx = mp.get_context("spawn")
    src_cache = _make_cache(device="cuda", dtype=tp.bfloat16)
    src_pages = (1, 3)
    dst_pages = (4, 0)
    _populate_prefill_pages(src_cache, src_pages)
    tp.cuda.synchronize()
    expected_hashes = [
        (
            _tensor_sha256(src_cache.key[:, p]),
            _tensor_sha256(src_cache.value[:, p]),
        )
        for p in src_pages
    ]

    connector: Any = (
        SharedMemoryKVConnector(prefer_cuda_ipc=False)
        if transport == "shm"
        else TcpKVConnector(serve=True)
    )
    try:
        handle = connector.publish(
            src_cache,
            request_id=f"pd-{transport}-cuda",
            src_instance="prefill-gpu0",
            dst_instance="decode-gpu0",
            published_tokens=8,
            page_ids=src_pages,
        )
        out_q = ctx.Queue()
        proc = ctx.Process(
            target=_decode_kv_worker,
            args=(transport, handle.to_wire(), "cuda", dst_pages, out_q),
        )
        proc.start()
        result = out_q.get(timeout=60)
        proc.join(timeout=30)
        assert proc.exitcode == 0
        assert result["verified"] is True
        assert result["applied"] == 8
        assert result["page_hashes"] == expected_hashes
        connector.release(handle)
    finally:
        connector.close()
        del src_cache
        tp.cuda.empty_cache()


@pytest.mark.parametrize("transport", ["shm_epd", "tcp_epd"])
def test_two_process_epd_embedding_transfer_bit_exact(transport: str) -> None:
    ctx = mp.get_context("spawn")
    tp.manual_seed(77)
    dst_device = "cuda" if tp.cuda.is_available() else "cpu"
    encoded = tp.randn((18, 64), dtype=tp.float32).to(tp.bfloat16)
    expected_hash = _tensor_sha256(encoded)
    expected_norm = float(encoded.to(tp.float32).norm().item())
    grid_thw = ((1, 3, 6),)
    feature_counts = (18,)

    connector: Any = (
        SharedMemoryEmbeddingConnector()
        if transport == "shm_epd"
        else TcpEmbeddingConnector(serve=True)
    )
    try:
        handle = connector.publish_embeddings(
            encoded,
            request_id=f"epd-{transport}-1",
            src_instance="encoder-0",
            dst_instance="prefill-0",
            grid_thw=grid_thw,
            feature_counts=feature_counts,
        )
        out_q = ctx.Queue()
        proc = ctx.Process(
            target=_prefill_epd_worker,
            args=(transport, handle.to_wire(), dst_device, out_q),
        )
        proc.start()
        result = out_q.get(timeout=60)
        proc.join(timeout=30)
        assert proc.exitcode == 0
        assert result["shape"] == (18, 64)
        assert result["device_type"] == dst_device
        assert result["grid_thw"] == grid_thw
        assert result["feature_counts"] == feature_counts
        assert result["sha256"] == expected_hash
        assert abs(result["fused_norm"] - expected_norm) < 1e-4

        connector.release(handle)
    finally:
        connector.close()
        if tp.cuda.is_available():
            tp.cuda.empty_cache()


class _InMemoryMockRdmaBackend:
    backend_name = "mock-nixl-rdma"

    def __init__(self) -> None:
        self._store: dict[str, bytes] = {}

    def put_pages(
        self,
        request_id: str,
        payload: bytes,
        *,
        src_instance: str,
        dst_instance: str,
    ) -> dict[str, str]:
        key = f"{src_instance}->{dst_instance}:{request_id}"
        self._store[key] = payload
        return {"rdma_key": key, "rkey": "0x1234"}

    def get_pages(self, remote_meta: dict[str, str]) -> bytes:
        key = remote_meta["rdma_key"]
        if key not in self._store:
            raise KVConnectorError(f"missing RDMA registration {key}")
        return self._store[key]

    def release_pages(self, remote_meta: dict[str, str]) -> None:
        self._store.pop(remote_meta.get("rdma_key", ""), None)


def test_mooncake_nixl_connector_contract_and_host_gate() -> None:
    src = _make_cache(device="cpu", dtype=tp.float16)
    dst = _make_cache(device="cpu", dtype=tp.float16)
    _populate_prefill_pages(src, (0, 1))

    # Without RDMA libraries on a local host, fail explicitly rather than faking RDMA.
    if MooncakeNixlConnector.probe_native_engine() is None:
        unconfigured = MooncakeNixlConnector()
        with pytest.raises(KVConnectorError, match="RDMA transport is unavailable"):
            unconfigured.publish(
                src,
                request_id="req-rdma-fail",
                src_instance="prefill-0",
                dst_instance="decode-0",
                published_tokens=8,
                page_ids=(0, 1),
            )

    # With an injected RDMA backend adapter, full wire handle + bit-exact copy works.
    backend = _InMemoryMockRdmaBackend()
    connector = MooncakeNixlConnector(backend=backend)
    handle = connector.publish(
        src,
        request_id="req-rdma-ok",
        src_instance="prefill-0",
        dst_instance="decode-0",
        published_tokens=8,
        page_ids=(0, 1),
    )
    roundtrip = KVTransferHandle.from_wire(handle.to_wire())
    assert roundtrip.connector == "mooncake_nixl"
    assert roundtrip.meta_dict()["rdma_engine"] == "mock-nixl-rdma"
    assert connector.verify(roundtrip) is True
    applied = connector.apply(roundtrip, None, dst, (2, 3))
    assert applied == 8
    assert _tensor_sha256(dst.key[:, 2]) == _tensor_sha256(src.key[:, 0])
    assert _tensor_sha256(dst.value[:, 3]) == _tensor_sha256(src.value[:, 1])
    connector.release(roundtrip)
    assert connector.verify(roundtrip) is False
