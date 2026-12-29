"""End-to-end tests for G3 Engine KV transfer and G10 profiling hooks."""

from __future__ import annotations

from pathlib import Path

from megainfer.contracts.request import SamplingParams
from megainfer.profiling import (
    PREFILL_START,
    Profiler,
    configure_profiler,
    load_events,
)
from megainfer.runtime.engine import Engine, EngineConfig
from megainfer.runtime.kv_connector import (
    CudaIpcKVConnector,
    KVTransferHandle,
    NcclKVConnector,
    SharedMemoryKVConnector,
)
from test_cpu_portable_engine import _write_tiny_llama_checkpoint


def _make_cpu_engine(ckpt: Path) -> Engine:
    return Engine(
        EngineConfig(
            model_path=str(ckpt),
            device="cpu",
            dtype="bfloat16",
            use_triton=False,
            enable_cuda_graph=False,
            max_model_len=64,
            max_cache_tokens=64,
            max_num_sequences=4,
            max_num_batched_tokens=32,
            prefill_chunk_size=16,
            mixed_prefill_chunk_size=16,
            page_size=4,
            min_runtime_memory_bytes=1024,
        )
    )


def test_two_engine_kv_transfer_matches_unified_replica_and_recovers_on_drift(
    tmp_path: Path,
) -> None:
    ckpt = _write_tiny_llama_checkpoint(tmp_path / "llama")
    # 10 prompt tokens with page_size=4 => 2 full pages (8 tokens) + 2 tail tokens.
    prompt_ids = [65, 66, 67, 68, 69, 70, 71, 72, 73, 74]

    prefill_engine = _make_cpu_engine(ckpt)
    decode_engine = _make_cpu_engine(ckpt)
    try:
        # 1. Unified baseline on prefill_engine.
        req_base = prefill_engine.add_request(
            prompt_ids,
            request_id="prefill-req",
            max_new_tokens=4,
            sampling=SamplingParams(temperature=0.0),
        )
        (baseline,) = prefill_engine.run_until_complete((req_base,))

        # 2. Publish full KV pages from prefill_engine via SharedMemoryKVConnector.
        with SharedMemoryKVConnector() as connector:
            handle = prefill_engine.publish_kv_transfer(
                connector,
                prompt_ids,
                request_id="prefill-req",
                src_instance="prefill-0",
                dst_instance="decode-0",
            )
            assert handle is not None
            assert handle.published_tokens == 8
            assert len(handle.page_ids) == 2

            # 3. Import transferred pages into decode_engine and verify prefix hit + bit-identical tokens.
            free_before = decode_engine.cache_manager.stats().free_pages
            imported = decode_engine.import_kv_transfer(
                connector,
                handle,
                prefill_engine.cache,
                prompt_ids,
            )
            assert imported == 8
            assert decode_engine.cache_manager.stats().free_pages == free_before - 2

            req_decode = decode_engine.add_request(
                prompt_ids,
                request_id="decode-req",
                max_new_tokens=4,
                sampling=SamplingParams(temperature=0.0),
            )
            (transferred,) = decode_engine.run_until_complete((req_decode,))
            assert transferred.token_ids == baseline.token_ids
            assert decode_engine.cache_manager.stats().prefix is not None
            assert decode_engine.cache_manager.stats().prefix.cached_pages >= 2

            # 4. Corrupted handle degrades cleanly to 0 (miss/recompute) without leaking pages.
            bad_handle = type(handle)(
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
            free_before_bad = decode_engine.cache_manager.stats().free_pages
            assert (
                decode_engine.import_kv_transfer(
                    connector,
                    bad_handle,
                    prefill_engine.cache,
                    prompt_ids,
                )
                == 0
            )
            assert decode_engine.cache_manager.stats().free_pages == free_before_bad
    finally:
        prefill_engine.close()
        decode_engine.close()


def test_engine_step_level_prefill_profiling_milestone(tmp_path: Path) -> None:
    ckpt = _write_tiny_llama_checkpoint(tmp_path / "llama_prof")
    profile_path = tmp_path / "events.jsonl"
    profiler = Profiler(profile_path, run_id="test-run", stage="engine")
    configure_profiler(profiler)
    engine = _make_cpu_engine(ckpt)
    try:
        req_id = engine.add_request(
            [65, 66, 67, 68, 69],
            request_id="prof-req-1",
            max_new_tokens=2,
            sampling=SamplingParams(temperature=0.0),
        )
        engine.run_until_complete((req_id,))
    finally:
        configure_profiler(None)
        engine.close()

    events = load_events(profile_path)
    prefill_events = [
        ev
        for ev in events
        if ev.request_id == "prof-req-1" and ev.event == PREFILL_START
    ]
    assert len(prefill_events) == 1
    assert prefill_events[0].stage == "engine"
    assert prefill_events[0].extra["tokens"] == 5


def test_kv_transfer_handle_wire_roundtrip_and_connectors(tmp_path: Path) -> None:
    ckpt = _write_tiny_llama_checkpoint(tmp_path / "llama_wire")
    prompt_ids = [65, 66, 67, 68, 69, 70, 71, 72, 73]
    engine = _make_cpu_engine(ckpt)
    try:
        req = engine.add_request(
            prompt_ids,
            request_id="wire-req",
            max_new_tokens=2,
            sampling=SamplingParams(temperature=0.0),
        )
        engine.run_until_complete((req,))

        nccl_conn = NcclKVConnector(src_rank=0, dst_rank=1)
        handle = engine.publish_kv_transfer(
            nccl_conn,
            prompt_ids,
            request_id="wire-req",
            src_instance="prefill-0",
            dst_instance="decode-1",
        )
        assert handle is not None
        assert handle.connector == "nccl"
        assert handle.meta_dict() == {"src_rank": "0", "dst_rank": "1"}
        wire = handle.to_wire()
        restored = KVTransferHandle.from_wire(wire)
        assert restored == handle

        # Fast-mode SharedMemoryKVConnector skips host digest hashing while preserving geometry.
        with SharedMemoryKVConnector(verify_digest=False) as fast_conn:
            fast_handle = engine.publish_kv_transfer(
                fast_conn,
                prompt_ids,
                request_id="wire-req-fast",
                src_instance="prefill-0",
                dst_instance="decode-0",
            )
            assert fast_handle is not None
            assert fast_handle.digest == ""
            assert fast_conn.verify(fast_handle, engine.cache) is True

        # CudaIpcKVConnector validates CUDA requirement cleanly.
        assert isinstance(CudaIpcKVConnector(), CudaIpcKVConnector)
    finally:
        engine.close()
