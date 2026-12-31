"""G3 gold tests: KV transfer handle and staged page promotion."""

from __future__ import annotations

import tensorplay
import pytest

from megainfer.runtime.cache import PagedKVCache
from megainfer.runtime.hetero_cluster import (
    HeteroNodeProfile,
    LinkMetrics,
    build_radix_heartbeat,
    build_radix_replica_spec,
    estimate_accelerator_profile,
)
from megainfer.runtime.kv_connector import (
    HeteroKVConnector,
    KVCacheGeometry,
    KVConnectorError,
    KVTransferHandle,
    KVTransferParams,
    SharedMemoryKVConnector,
)


def _cache(*, num_pages: int = 4, page_size: int = 4, num_layers: int = 2):
    return PagedKVCache(
        num_layers=num_layers,
        num_pages=num_pages,
        page_size=page_size,
        num_kv_heads=2,
        head_dim=8,
        dtype=tensorplay.float16,
        device="cpu",
    )


def _fill(cache: PagedKVCache, page: int, value: float) -> None:
    shape = cache.key[:, page].shape
    cache.key[:, page].copy_(tensorplay.full(shape, value, dtype=cache.key.dtype))
    cache.value[:, page].copy_(tensorplay.full(shape, value + 1, dtype=cache.value.dtype))


def test_publish_promotes_only_full_pages() -> None:
    src = _cache()
    _fill(src, 0, 1.0)
    _fill(src, 1, 2.0)
    with SharedMemoryKVConnector() as connector:
        handle = connector.publish(
            src,
            request_id="req-1",
            src_instance="prefill",
            dst_instance="decode",
            published_tokens=9,  # 2 full pages + 1 tail token
            page_ids=(0, 1, 2),
        )
        assert handle.page_ids == (0, 1)
        assert handle.published_tokens == 8
        assert handle.tail_start == 9
        assert handle.page_size == 4
        assert len(handle.digest) == 64
        assert connector.verify(handle, src) is True


def test_apply_copies_exact_pages_and_preserves_untouched_pages() -> None:
    src = _cache()
    dst = _cache()
    _fill(src, 0, 3.0)
    _fill(src, 1, 4.0)
    _fill(dst, 2, 99.0)
    with SharedMemoryKVConnector() as connector:
        handle = connector.publish(
            src,
            request_id="req-2",
            src_instance="prefill",
            dst_instance="decode",
            published_tokens=8,
            page_ids=(0, 1),
        )

        applied = connector.apply(handle, src, dst, (2, 0))
        assert applied == 8
        assert dst.key[0, 2].tolist() == src.key[0, 0].tolist()
        assert dst.value[0, 2].tolist() == src.value[0, 0].tolist()
        assert dst.key[0, 0].tolist() == src.key[0, 1].tolist()
        # The tail page was never imported.
        assert dst.key[0, 3].tolist() == src.key[0, 3].tolist()


def test_apply_rejects_geometry_mismatch_and_short_page_table() -> None:
    src = _cache(num_layers=2)
    other = _cache(num_layers=3)
    with SharedMemoryKVConnector() as connector:
        handle = connector.publish(
            src,
            request_id="req-3",
            src_instance="prefill",
            dst_instance="decode",
            published_tokens=4,
            page_ids=(0,),
        )
        with pytest.raises(KVConnectorError, match="geometry mismatch"):
            connector.apply(handle, src, other, (0,))
        with pytest.raises(KVConnectorError, match="page table is too short"):
            connector.apply(handle, src, src, ())


def test_digest_detects_corrupted_handle() -> None:
    src = _cache()
    _fill(src, 0, 5.0)
    with SharedMemoryKVConnector() as connector:
        handle = connector.publish(
            src,
            request_id="req-4",
            src_instance="prefill",
            dst_instance="decode",
            published_tokens=4,
            page_ids=(0,),
        )
        assert connector.verify(handle, src)
        corrupted = KVTransferHandle(
            request_id=handle.request_id,
            src_instance=handle.src_instance,
            dst_instance=handle.dst_instance,
            geometry=handle.geometry,
            page_ids=handle.page_ids,
            published_tokens=handle.published_tokens,
            tail_start=handle.tail_start,
            digest="0" * 64,
            connector=handle.connector,
            transport_meta=handle.transport_meta,
        )
        assert not connector.verify(corrupted, src)


def test_handle_validation_and_compatibility() -> None:
    geometry = KVCacheGeometry.from_cache(_cache())
    handle = KVTransferHandle(
        request_id="req-5",
        src_instance="prefill",
        dst_instance="decode",
        geometry=geometry,
        page_ids=(0,),
        published_tokens=4,
        tail_start=6,
        digest="a" * 64,
    )
    assert handle.compatible_with(geometry)
    with pytest.raises(KVConnectorError, match="identity is incomplete"):
        KVTransferHandle(
            request_id="",
            src_instance="prefill",
            dst_instance="decode",
            geometry=geometry,
            page_ids=(0,),
            published_tokens=4,
            tail_start=6,
            digest="a" * 64,
        )
    with pytest.raises(KVConnectorError, match="sizes are invalid"):
        KVTransferHandle(
            request_id="req-6",
            src_instance="prefill",
            dst_instance="decode",
            geometry=geometry,
            page_ids=(0,),
            published_tokens=-1,
            tail_start=6,
            digest="a" * 64,
        )


def test_transfer_params_round_trip_and_decode_forwarding() -> None:
    params = KVTransferParams.from_wire(
        {
            "do_remote_prefill": True,
            "remote_engine_id": "engine-1",
            "remote_request_id": "req-1",
        }
    )
    assert params.do_remote_prefill is True
    assert params.source_instance() == "engine-1"
    assert params.decode_params() == {
        "do_remote_decode": True,
        "remote_engine_id": "engine-1",
        "remote_request_id": "req-1",
    }


def test_transfer_params_keeps_unknown_handle_fields() -> None:
    params = KVTransferParams.from_wire(
        {"remote_engine_id": "e", "connector": "rdma", "opaque": "xyz"}
    )
    forwarded = params.decode_params()
    assert forwarded["connector"] == "rdma"
    assert forwarded["opaque"] == "xyz"


def test_transfer_params_rejects_malformed_wire_objects() -> None:
    with pytest.raises(KVConnectorError, match="non-empty object"):
        KVTransferParams.from_wire({})
    with pytest.raises(KVConnectorError, match="non-empty object"):
        KVTransferParams.from_wire("not-an-object")
    with pytest.raises(KVConnectorError, match="no recognized field"):
        KVTransferParams.from_wire({"arbitrary": 1})


def test_publish_rejects_tokens_beyond_page_table() -> None:
    src = _cache()
    with SharedMemoryKVConnector() as connector:
        with pytest.raises(KVConnectorError, match="exceed the page table"):
            connector.publish(
                src,
                request_id="req-7",
                src_instance="prefill",
                dst_instance="decode",
                published_tokens=16,
                page_ids=(0, 1),
            )


def _hetero_kv_worker(rank: int, port: int, codec: str, result_q) -> None:
    import datetime
    import os
    import tensorplay as tp
    import tensorplay.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(
        backend="hetero",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=20),
    )
    try:
        cache = PagedKVCache(
            num_layers=2,
            num_pages=4,
            page_size=4,
            num_kv_heads=2,
            head_dim=8,
            dtype=tp.float16,
            device="cpu",
        )
        conn = HeteroKVConnector(src_rank=0, dst_rank=1, codec=codec)
        if rank == 0:
            tp.manual_seed(1234)
            cache.key[:, 0].copy_(tp.randn(cache.key[:, 0].shape, dtype=tp.float16))
            cache.key[:, 2].copy_(tp.randn(cache.key[:, 2].shape, dtype=tp.float16))
            cache.value[:, 0].copy_(tp.randn(cache.value[:, 0].shape, dtype=tp.float16))
            cache.value[:, 2].copy_(tp.randn(cache.value[:, 2].shape, dtype=tp.float16))
            handle = conn.publish(
                cache,
                request_id=f"hetero-req-{codec}",
                src_instance="prefill-r0",
                dst_instance="decode-r1",
                published_tokens=10,  # 2 full pages (0, 2) + 2 tail tokens
                page_ids=(0, 2, 3),
            )
            assert handle.connector == "hetero"
            assert handle.page_ids == (0, 2)
            assert conn.verify(handle)
            # Round-trip JSON wire contract as relayed by mega-cp-router
            wire = handle.to_wire()
            result_q.put(("handle", wire))
            sent_bytes = conn.send_pages(handle, cache)
            result_q.put(("sent_bytes", sent_bytes))
        else:
            kind, wire = result_q.get(timeout=15)
            assert kind == "handle"
            handle = KVTransferHandle.from_wire(wire)
            applied = conn.apply(handle, None, cache, dst_page_ids=(3, 1))
            assert applied == 8
            # Verify received pages against deterministic seed
            tp.manual_seed(1234)
            ref_k0 = tp.randn(cache.key[:, 0].shape, dtype=tp.float16).float().flatten()
            ref_k2 = tp.randn(cache.key[:, 2].shape, dtype=tp.float16).float().flatten()
            ref_v0 = tp.randn(cache.value[:, 0].shape, dtype=tp.float16).float().flatten()
            ref_v2 = tp.randn(cache.value[:, 2].shape, dtype=tp.float16).float().flatten()

            def _cos(a, b):
                af = a.float().flatten()
                return float((af * b).sum().item() / (af.norm().item() * b.norm().item() + 1e-8))

            min_cos = min(
                _cos(cache.key[:, 3], ref_k0),
                _cos(cache.key[:, 1], ref_k2),
                _cos(cache.value[:, 3], ref_v0),
                _cos(cache.value[:, 1], ref_v2),
            )
            result_q.put(("min_cos", min_cos))
        conn.close()
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("codec", ["off", "int8", "fp8"])
def test_hetero_kv_connector_round_trip(codec: str) -> None:
    import multiprocessing as mp
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p0 = ctx.Process(target=_hetero_kv_worker, args=(0, port, codec, q))
    p1 = ctx.Process(target=_hetero_kv_worker, args=(1, port, codec, q))
    p0.start()
    p1.start()
    p0.join(timeout=30)
    p1.join(timeout=30)
    assert p0.exitcode == 0, f"rank 0 failed with exitcode={p0.exitcode}"
    assert p1.exitcode == 0, f"rank 1 failed with exitcode={p1.exitcode}"

    results = {}
    while not q.empty():
        k, v = q.get_nowait()
        results[k] = v
    assert results["sent_bytes"] > 0
    expected_cos = 0.99999 if codec == "off" else 0.995
    assert results["min_cos"] >= expected_cos


def test_radix_router_registration_bridge_and_metax_c550_catalog() -> None:
    spec_c550 = estimate_accelerator_profile("metax", "Mars X203")
    assert spec_c550.memory_bandwidth_gbps == pytest.approx(1600.0)
    assert spec_c550.fp16_tflops == pytest.approx(240.0)

    c550 = HeteroNodeProfile(
        node_id="xili-c550-0",
        accelerator="metax",
        device_name="Mars X203",
        total_vram_bytes=64 << 30,
        usable_vram_bytes=58 << 30,
        fp16_tflops=240.0,
        memory_bandwidth_gbps=1600.0,
        host="xili-metax-node03",
        rank=2,
        peer_links={"hb05": LinkMetrics(rtt_ms=85.0, bw_mbps=120.0, interconnect_type="wan_relay")},
    )
    m6 = HeteroNodeProfile(
        node_id="hb05-m6",
        accelerator="mps",
        device_name="Apple M6",
        total_vram_bytes=32 << 30,
        usable_vram_bytes=24 << 30,
        fp16_tflops=18.0,
        memory_bandwidth_gbps=160.0,
        host="hb05.lan",
        rank=1,
        unified_memory=True,
        peer_links={"xili-c550-0": LinkMetrics(rtt_ms=85.0, bw_mbps=120.0, interconnect_type="wan_relay")},
    )

    pf_reg = build_radix_replica_spec(c550, url="http://c550:8000", role="auto")
    dc_reg = build_radix_replica_spec(m6, url="http://hb05:8000", role="auto")
    assert pf_reg["role"] == "prefill"
    assert pf_reg["device_family"] == "metax"
    assert pf_reg["hetero_rank"] == 2
    assert pf_reg["kv_connector"] == "hetero"
    assert pf_reg["link_rtt_ms"] == pytest.approx(85.0)
    assert dc_reg["role"] == "decode"
    assert dc_reg["unified_memory"] is True
    assert dc_reg["hetero_rank"] == 1

    hb = build_radix_heartbeat("hb05-m6", inflight=2, queue_depth=1, kv_used_blocks=64, prefixes=["p0"])
    assert hb["replica_id"] == "hb05-m6"
    assert hb["kv_used_blocks"] == 64
    assert hb["prefixes"] == ["p0"]
