"""Unit tests for Wave 6 multi-Mac Thunderbolt cluster support & Qwen2.5 graph fix."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket

import pytest
import tensorplay as tp
from tensorplay.serialization import save as save_safetensors

from megainfer.contracts.request import SamplingParams
from megainfer.kernels import fallback, ops, tensorplay_backend
from megainfer.runtime.collectives import CollectiveGroup
from megainfer.runtime.engine import Engine, EngineConfig
from megainfer.runtime.mac_cluster import (
    APPLE_PAGE_SIZE,
    MacClusterCollectiveGroup,
    MacClusterError,
    MacNodeSpec,
    RDMA_STRIPE_THRESHOLD_BYTES,
    SegmentedGraphExecutor,
    allocate_layers_proportionally,
    parse_thunderbolt_profiler_json,
    plan_mac_cluster_sharding,
    probe_local_mac_node,
)
import tensorplay.distributed as dist


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _tb_available() -> bool:
    check = getattr(dist, "is_tb_available", None)
    if callable(check):
        return bool(check())
    return hasattr(getattr(tp, "_C", None), "ProcessGroupTB")


# ---------------------------------------------------------------------------
# 1. Regression tests for Qwen2.5 (qk_norm=False) Metal 4 Graph capture fix
# ---------------------------------------------------------------------------


def test_rope_and_cache_write_t1_and_batched_zero_dynamic_index_select() -> None:
    """Verify T=1 and T>1 masked KV writes never pass uninitialized argmax to index_select."""
    tp.manual_seed(11)
    num_pages, page_size, kv_heads, head_dim = 4, 4, 2, 8
    q_heads = 4
    cos = tp.ones((16, head_dim // 2), dtype=tp.float32)
    sin = tp.zeros((16, head_dim // 2), dtype=tp.float32)

    # T=1 single-sequence decode: active=False (graph warmup) must be a no-op,
    # active=True must write slot accurately.
    k_cache = tp.full((num_pages, page_size, kv_heads, head_dim), -3.0, dtype=tp.float32)
    v_cache = tp.full((num_pages, page_size, kv_heads, head_dim), -5.0, dtype=tp.float32)
    q1 = tp.randn((1, q_heads, head_dim), dtype=tp.float32)
    k1 = tp.randn((1, kv_heads, head_dim), dtype=tp.float32)
    v1 = tp.randn((1, kv_heads, head_dim), dtype=tp.float32)
    pos1 = tp.tensor([0], dtype=tp.int64)
    slot1 = tp.tensor([0], dtype=tp.int64)

    # Warmup (all inactive)
    q_off = ops.rope_and_cache_write(
        q1,
        k1,
        v1,
        pos1,
        slot1,
        cos,
        sin,
        k_cache,
        v_cache,
        tp.tensor([False], dtype=tp.bool),
        policy=ops.KernelPolicy(use_triton=False),
    )
    assert tp.allclose(q_off, tp.zeros_like(q1))
    assert tp.allclose(k_cache[0, 0], tp.full((kv_heads, head_dim), -3.0))
    assert tp.allclose(v_cache[0, 0], tp.full((kv_heads, head_dim), -5.0))

    # Replay (active=True)
    slot1_live = tp.tensor([5], dtype=tp.int64)
    q_on = ops.rope_and_cache_write(
        q1,
        k1,
        v1,
        pos1,
        slot1_live,
        cos,
        sin,
        k_cache,
        v_cache,
        tp.tensor([True], dtype=tp.bool),
        policy=ops.KernelPolicy(use_triton=False),
    )
    assert tp.allclose(q_on, q1)
    assert tp.allclose(k_cache[1, 1], k1[0])
    assert tp.allclose(v_cache[1, 1], v1[0])

    # T=4 batched decode: mixed active with colliding slot 0 AND all-inactive warmup
    k_cache4 = tp.full((num_pages, page_size, kv_heads, head_dim), -7.0, dtype=tp.float32)
    v_cache4 = tp.full((num_pages, page_size, kv_heads, head_dim), -9.0, dtype=tp.float32)
    q4 = tp.randn((4, q_heads, head_dim), dtype=tp.float32)
    k4 = tp.randn((4, kv_heads, head_dim), dtype=tp.float32)
    v4 = tp.randn((4, kv_heads, head_dim), dtype=tp.float32)
    pos4 = tp.tensor([1, 2, 0, 0], dtype=tp.int64)
    slots4 = tp.tensor([0, 6, 0, 0], dtype=tp.int64)
    act4 = tp.tensor([True, True, False, False], dtype=tp.bool)

    q4_out = fallback.rope_and_cache_write(
        q4, k4, v4, pos4, slots4, cos, sin, k_cache4, v_cache4, act4
    )
    assert tp.allclose(q4_out[:2], q4[:2])
    assert tp.allclose(q4_out[2:], tp.zeros_like(q4[2:]))
    assert tp.allclose(k_cache4[0, 0], k4[0])
    assert tp.allclose(k_cache4[1, 2], k4[1])
    assert tp.allclose(v_cache4[0, 0], v4[0])
    assert tp.allclose(v_cache4[1, 2], v4[1])

    # Also test reverse active order [False, True, False, False]
    k_before = k_cache4.clone()
    act4_rev = tp.tensor([False, True, False, False], dtype=tp.bool)
    slots4_rev = tp.tensor([0, 7, 0, 0], dtype=tp.int64)
    fallback.rope_and_cache_write(
        q4, k4, v4, pos4, slots4_rev, cos, sin, k_cache4, v_cache4, act4_rev
    )
    assert tp.allclose(k_cache4[0, 0], k_before[0, 0])  # slot 0 untouched!
    assert tp.allclose(k_cache4[1, 3], k4[1])  # slot 7 written!

    # All-inactive batched warmup leaves cache completely untouched
    k_snap = k_cache4.clone()
    v_snap = v_cache4.clone()
    fallback.rope_and_cache_write(
        q4,
        k4,
        v4,
        pos4,
        slots4_rev,
        cos,
        sin,
        k_cache4,
        v_cache4,
        tp.zeros((4,), dtype=tp.bool),
    )
    assert tp.allclose(k_cache4, k_snap)
    assert tp.allclose(v_cache4, v_snap)

    # Also exercise qk_norm=True fused path with T=1 inactive & active
    qkv = tp.randn((1, (q_heads + 2 * kv_heads) * head_dim), dtype=tp.float32)
    qn = tp.ones((head_dim,), dtype=tp.float32)
    kn = tp.ones((head_dim,), dtype=tp.float32)
    q_fused = tensorplay_backend.fused_qkv_norm_rope_cache_write(
        qkv,
        qn,
        kn,
        1e-6,
        pos1,
        slot1,
        cos,
        sin,
        k_cache,
        v_cache,
        tp.tensor([False], dtype=tp.bool),
        num_query_heads=q_heads,
        num_kv_heads=kv_heads,
    )
    assert tuple(q_fused.shape) == (1, q_heads, head_dim)
    assert tp.allclose(q_fused, tp.zeros_like(q_fused))


def test_qwen2_no_qk_norm_engine_e2e_cpu(tmp_path: Path) -> None:
    """Exercise Qwen2.5-style (qk_norm=False, attention_bias=True) full Engine path."""
    import importlib.util
    import sys

    script = Path(__file__).resolve().parents[1] / "scripts" / "bench_mac_inference.py"
    spec = importlib.util.spec_from_file_location("bench_mac_qwen2_test", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)

    preset = mod.SyntheticPreset(
        name="tiny-qwen2",
        model_type="qwen2",
        architecture="Qwen2ForCausalLM",
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        qk_norm=False,
        attention_bias=True,
        tie_word_embeddings=True,
    )
    ckpt = mod.build_synthetic_checkpoint(preset, tmp_path / "tiny_qwen2", dtype_str="float16")
    engine = Engine(
        EngineConfig(
            model_path=ckpt,
            device="cpu",
            dtype="float16",
            use_triton=False,
            enable_cuda_graph=False,
            enable_prefix_cache=False,
            max_model_len=64,
            max_cache_tokens=64,
            max_num_sequences=2,
            max_num_batched_tokens=64,
            prefill_chunk_size=64,
            mixed_prefill_chunk_size=64,
            page_size=4,
            min_runtime_memory_bytes=1024,
        )
    )
    try:
        req = engine.add_request(
            [65, 66, 67, 68],
            request_id="q2-req",
            max_new_tokens=4,
            sampling=SamplingParams(temperature=0.0, ignore_eos=True),
        )
        (res,) = engine.run_until_complete((req,))
        assert len(res.token_ids) == 4
    finally:
        engine.close()


# ---------------------------------------------------------------------------
# 2. Live 2-Mac & 3-Mac Loopback Collectives (TP AllReduce + PP P2P)
# ---------------------------------------------------------------------------


def _make_loopback_groups(world_size: int) -> list[MacClusterCollectiveGroup]:
    if not _tb_available():
        pytest.skip("Layer 0 ProcessGroupTB not compiled in this build")
    store = dist.HashStore()
    group_name = f"mac_test_{_free_port()}"
    with ThreadPoolExecutor(max_workers=world_size) as pool:
        futs = [
            pool.submit(
                MacClusterCollectiveGroup,
                rank=r,
                world_size=world_size,
                store=store,
                group_name=group_name,
                transport="tcp",
                connect_timeout=10.0,
                standalone=True,
            )
            for r in range(world_size)
        ]
        return [f.result() for f in futs]


@pytest.mark.parametrize(
    ("dtype", "shape", "atol"),
    [
        (tp.float32, (1, 2048), 1e-5),  # 8 KiB decode activation
        (tp.float16, (1, 4096), 1e-2),  # 8 KiB FP16 decode activation
        (tp.bfloat16, (1, 4096), 2e-2),  # 8 KiB BF16 decode activation
        (tp.float16, (64, 4096), 2e-2),  # 512 KiB prefill activation
    ],
)
def test_two_mac_loopback_tp_all_reduce_exactness(
    dtype: tp.dtype, shape: tuple[int, ...], atol: float
) -> None:
    groups = _make_loopback_groups(2)
    try:
        assert isinstance(groups[0], CollectiveGroup)
        assert isinstance(groups[1], CollectiveGroup)

        tp.manual_seed(123)
        t0 = (tp.randn(shape, dtype=tp.float32) * 0.5).to(dtype)
        t1 = (tp.randn(shape, dtype=tp.float32) * 0.5).to(dtype)
        expected = (t0.float() + t1.float()).to(dtype)

        with ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(groups[0].all_reduce, t0)
            f1 = pool.submit(groups[1].all_reduce, t1)
            f0.result()
            f1.result()

        assert tp.allclose(t0.float(), expected.float(), atol=atol, rtol=1e-2)
        assert tp.allclose(t1.float(), expected.float(), atol=atol, rtol=1e-2)
        assert groups[0].stats.all_reduces == 1
        assert groups[0].stats.bytes_sent >= t0.numel() * t0.element_size()

        # Verify fused all_reduce_add_rms_norm
        p0 = tp.randn((1, 64), dtype=tp.float32)
        p1 = tp.randn((1, 64), dtype=tp.float32)
        res = tp.randn((1, 64), dtype=tp.float32)
        w = tp.ones((64,), dtype=tp.float32)
        ref_updated = res + (p0 + p1)
        ref_normed = tp.rms_norm(ref_updated, (64,), weight=w, eps=1e-6)

        with ThreadPoolExecutor(max_workers=2) as pool:
            fn0 = pool.submit(groups[0].all_reduce_add_rms_norm, p0, res, w, 1e-6)
            fn1 = pool.submit(groups[1].all_reduce_add_rms_norm, p1, res, w, 1e-6)
            n0, u0 = fn0.result()
            n1, u1 = fn1.result()

        assert tp.allclose(u0, ref_updated, atol=1e-5)
        assert tp.allclose(n0, ref_normed, atol=1e-5)
        assert tp.allclose(n0, n1, atol=1e-6)

        # Verify host control-plane broadcast, all_gather, barrier
        with ThreadPoolExecutor(max_workers=2) as pool:
            b0 = pool.submit(groups[0].broadcast_object, {"step": 7}, src=0)
            b1 = pool.submit(groups[1].broadcast_object, None, src=0)
            assert b0.result() == {"step": 7}
            assert b1.result() == {"step": 7}

            g0 = pool.submit(groups[0].all_gather_object, "mac-a")
            g1 = pool.submit(groups[1].all_gather_object, "mac-b")
            assert g0.result() == ["mac-a", "mac-b"]
            assert g1.result() == ["mac-a", "mac-b"]

            bar0 = pool.submit(groups[0].check_health)
            bar1 = pool.submit(groups[1].check_health)
            bar0.result()
            bar1.result()
    finally:
        for g in groups:
            g.close()


def test_three_mac_loopback_mesh_all_reduce_and_pp_handoff() -> None:
    groups = _make_loopback_groups(3)
    try:
        tp.manual_seed(7)
        tensors = [tp.randn((2, 128), dtype=tp.float32) for _ in range(3)]
        expected = tensors[0] + tensors[1] + tensors[2]

        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = [pool.submit(groups[r].all_reduce, tensors[r]) for r in range(3)]
            for f in futs:
                f.result()

        for r in range(3):
            assert tp.allclose(tensors[r], expected, atol=1e-5)

        # Pipeline Parallelism P2P activation relay: stage 0 -> stage 1 -> stage 2
        act0 = tp.randn((1, 16, 64), dtype=tp.float16)

        def _stage0() -> None:
            groups[0].send_tensor(act0 * 2.0, dst=1)

        def _stage1() -> None:
            h = groups[1].recv_tensor(src=0, device="cpu")
            groups[1].send_tensor(h + 1.0, dst=2)

        def _stage2() -> tp.Tensor:
            return groups[2].recv_tensor(src=1, device="cpu")

        with ThreadPoolExecutor(max_workers=3) as pool:
            s0 = pool.submit(_stage0)
            s1 = pool.submit(_stage1)
            s2 = pool.submit(_stage2)
            s0.result()
            s1.result()
            final_act = s2.result()

        assert tp.allclose(final_act.float(), (act0 * 2.0 + 1.0).float(), atol=1e-2)
        assert groups[0].stats.p2p_sends >= 1
        assert groups[2].stats.p2p_recvs >= 1
    finally:
        for g in groups:
            g.close()


# ---------------------------------------------------------------------------
# 3. Thunderbolt 5 RDMA Probing, Topology Parsing & Memory-Weighted Planning
# ---------------------------------------------------------------------------


def test_tb_rdma_helpers_and_profiler_parsing() -> None:
    if _tb_available():
        pg_tb = tp._C._distributed.ProcessGroupTB
        assert pg_tb.page_aligned_size(1) == APPLE_PAGE_SIZE
        assert pg_tb.page_aligned_size(APPLE_PAGE_SIZE) == APPLE_PAGE_SIZE
        assert pg_tb.page_aligned_size(APPLE_PAGE_SIZE + 1) == 2 * APPLE_PAGE_SIZE
        assert pg_tb.select_stripe_count(8192, 4) == 1
        assert pg_tb.select_stripe_count(RDMA_STRIPE_THRESHOLD_BYTES, 4) == 4
        assert pg_tb.select_stripe_count(RDMA_STRIPE_THRESHOLD_BYTES, 8) == 4

    sample_profiler = {
        "SPThunderboltDataType": [
            {
                "domain_uuid_key": "UUID-LOCAL-1",
                "receptacle_1_tag": {"receptacle_id_key": "1"},
                "_items": [
                    {
                        "domain_uuid_key": "UUID-PEER-2",
                        "current_speed_key": "80 Gb/s",
                    }
                ],
            }
        ]
    }
    links = parse_thunderbolt_profiler_json(sample_profiler)
    assert len(links) == 1
    assert links[0].local_domain_uuid == "UUID-LOCAL-1"
    assert links[0].peer_domain_uuid == "UUID-PEER-2"
    assert links[0].speed_gbps == 80.0
    assert links[0].is_tb5 is True

    local = probe_local_mac_node(node_id="local-test")
    assert local.node_id == "local-test"
    assert 0 < local.usable_memory_bytes <= local.total_memory_bytes


def test_plan_mac_cluster_sharding_tp_pp_and_hybrid() -> None:
    # Scenario A: 2x M5 Max 36 GB (homogeneous, TB5 RDMA) running 70B W4A16 (~38 GB)
    m5_a = MacNodeSpec(
        node_id="m5-max-0",
        hostname="m5-0",
        host="10.0.0.1",
        port=29500,
        chip_name="Apple M5 Max",
        gpu_cores=32,
        total_memory_bytes=36 << 30,
        usable_memory_bytes=28 << 30,
        rdma_interfaces=("rdma_en2", "rdma_en3"),
        rdma_available=True,
    )
    m5_b = MacNodeSpec(
        node_id="m5-max-1",
        hostname="m5-1",
        host="10.0.0.2",
        port=29500,
        chip_name="Apple M5 Max",
        gpu_cores=32,
        total_memory_bytes=36 << 30,
        usable_memory_bytes=28 << 30,
        rdma_interfaces=("rdma_en2", "rdma_en3"),
        rdma_available=True,
    )
    tp_plan = plan_mac_cluster_sharding(
        nodes=(m5_a, m5_b),
        num_layers=80,
        model_weight_bytes=38 << 30,
        num_kv_heads=8,
    )
    assert tp_plan.strategy == "tp"
    assert tp_plan.transport == "tb_rdma"
    assert tp_plan.stripe_count == 2
    assert tp_plan.tp_size == 2
    assert tp_plan.pp_size == 1
    assert all(p.num_layers == 80 and p.graph_segments_per_layer == 2 for p in tp_plan.placements)

    # Scenario B: Heterogeneous 512 GB Mac Studio + 36 GB M5 Max MBP -> Memory-Weighted PP
    studio = MacNodeSpec(
        node_id="studio-512",
        hostname="studio",
        host="10.0.0.10",
        port=29500,
        chip_name="Apple M3 Ultra",
        gpu_cores=80,
        total_memory_bytes=512 << 30,
        usable_memory_bytes=400 << 30,
        rdma_interfaces=("rdma_en2",),
        rdma_available=True,
    )
    pp_plan = plan_mac_cluster_sharding(
        nodes=(studio, m5_a),
        num_layers=80,
        model_weight_bytes=210 << 30,
        num_kv_heads=8,
    )
    assert pp_plan.strategy == "pp"
    assert pp_plan.pp_size == 2
    assert pp_plan.tp_size == 1
    assert pp_plan.placements[0].layer_start == 0
    assert pp_plan.placements[0].layer_end == pp_plan.placements[1].layer_start
    assert pp_plan.placements[1].layer_end == 80
    # 400 GB M3 Ultra takes the vast majority of layers while the 28 GB M5 Max
    # is safely capped under its usable memory minus KV reserve (bandwidth-weighted).
    assert pp_plan.placements[0].num_layers > pp_plan.placements[1].num_layers * 5
    assert pp_plan.placements[1].num_layers >= 1
    assert pp_plan.placements[1].estimated_weight_bytes <= m5_a.usable_memory_bytes
    assert pp_plan.placements[1].estimated_kv_budget_bytes >= (2 << 30)

    # Scenario C: 4 Macs across 2 TB5 RDMA islands -> 2-tier Hybrid (TP=2 x PP=2)
    island1_a = MacNodeSpec(
        node_id="m5-i1-0",
        hostname="i1-0",
        host="10.0.1.1",
        port=29500,
        chip_name="Apple M5 Max",
        gpu_cores=32,
        total_memory_bytes=128 << 30,
        usable_memory_bytes=96 << 30,
        rdma_interfaces=("rdma_en2",),
        rdma_available=True,
        island_id="island-1",
    )
    island1_b = MacNodeSpec(
        node_id="m5-i1-1",
        hostname="i1-1",
        host="10.0.1.2",
        port=29500,
        chip_name="Apple M5 Max",
        gpu_cores=32,
        total_memory_bytes=128 << 30,
        usable_memory_bytes=96 << 30,
        rdma_interfaces=("rdma_en2",),
        rdma_available=True,
        island_id="island-1",
    )
    hybrid = plan_mac_cluster_sharding(
        nodes=(m5_a, m5_b, island1_a, island1_b),
        num_layers=126,
        model_weight_bytes=210 << 30,
        num_kv_heads=8,
    )
    assert hybrid.strategy == "hybrid"
    assert hybrid.tp_size == 2
    assert hybrid.pp_size == 2
    assert hybrid.placements[0].layer_start == 0
    assert hybrid.placements[0].layer_end == hybrid.placements[1].layer_end
    assert hybrid.placements[2].layer_start == hybrid.placements[0].layer_end
    assert hybrid.placements[3].layer_end == 126
    # Larger island (192 GB usable) holds more layers than smaller island (56 GB usable)
    assert hybrid.placements[2].num_layers > hybrid.placements[0].num_layers

    # Exact largest-remainder checks
    assert sum(allocate_layers_proportionally(80, [400, 28, 64])) == 80
    with pytest.raises(MacClusterError):
        allocate_layers_proportionally(2, [10, 10, 10])


# ---------------------------------------------------------------------------
# 4. Segmented Accelerator Graph Executor over Live 2-Rank Collectives
# ---------------------------------------------------------------------------


def test_segmented_graph_executor_matches_eager_over_two_ranks() -> None:
    groups = _make_loopback_groups(2)
    try:
        tp.manual_seed(99)
        w1 = tp.randn((16, 16), dtype=tp.float32) * 0.2
        w2 = tp.randn((16, 16), dtype=tp.float32) * 0.2
        x = tp.randn((2, 16), dtype=tp.float32)

        def _make_exec(rank: int) -> SegmentedGraphExecutor:
            # Rank 0 and rank 1 hold distinct additive shards for segment 0 & 1
            bias0 = float(rank + 1) * 0.1
            bias1 = float(rank + 1) * 0.05
            return SegmentedGraphExecutor(
                segment_fns=(
                    lambda h, _b=bias0: h @ w1 + _b,
                    lambda h, _b=bias1: h @ w2 + _b,
                ),
                collective_hooks=(
                    groups[rank].all_reduce,
                    groups[rank].all_reduce,
                ),
                sample_input=x,
                capture=False,
            )

        exec0 = _make_exec(0)
        exec1 = _make_exec(1)

        with ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(exec0.run, x)
            f1 = pool.submit(exec1.run, x)
            out0 = f0.result()
            out1 = f1.result()

        # Expected: seg0 = (x@w1 + 0.1) + (x@w1 + 0.2) = 2*(x@w1) + 0.3
        #           seg1 = (seg0@w2 + 0.05) + (seg0@w2 + 0.10) = 2*(seg0@w2) + 0.15
        seg0_ref = 2.0 * (x @ w1) + 0.3
        seg1_ref = 2.0 * (seg0_ref @ w2) + 0.15
        assert tp.allclose(out0, seg1_ref, atol=1e-5)
        assert tp.allclose(out1, seg1_ref, atol=1e-5)
        assert exec0.stats.executions == 1
        assert exec0.stats.collective_calls == 2
    finally:
        for g in groups:
            g.close()


def test_engine_config_accepts_mac_cluster_tp_backends() -> None:
    for backend in ("tb", "mps", "metal"):
        cfg = EngineConfig(
            model_path=Path("unused"),
            device="mps",
            dtype="float16",
            use_triton=False,
            enable_cuda_graph=True,
            tensor_parallel=2,
            tp_rank=0,
            tp_backend=backend,
        )
        assert cfg.tp_backend == backend


# ---------------------------------------------------------------------------
# 5. Bonjour/mDNS Parsers, Bandwidth-Weighted PP, Asymmetric Hybrid & Disagg
# ---------------------------------------------------------------------------


def test_bonjour_mdns_and_hardware_port_parsers() -> None:
    from megainfer.runtime.mac_cluster import (
        BonjourPeer,
        discover_bonjour_peers,
        estimate_apple_chip_profile,
        parse_dns_sd_browse_output,
        parse_dns_sd_lookup_output,
        parse_hardware_ports_output,
    )

    browse_out = (
        "Browsing for _tensorplay._tcp.local.\n"
        "Timestamp     A/R    Flags  if Domain               Service Type         Instance Name\n"
        "12:00:00.000  Add        3   4 local.               _tensorplay._tcp.    mac-studio-0\n"
        "12:00:00.010  Add        2   4 local.               _tensorplay._tcp.    mac-m6-1\n"
    )
    assert parse_dns_sd_browse_output(browse_out) == ("mac-studio-0", "mac-m6-1")

    lookup_out = (
        "Lookup mac-studio-0._tensorplay._tcp.local.\n"
        "12:00:00.020  mac-studio-0._tensorplay._tcp.local. can be reached at studio0.local.:29500 (interface 4)\n"
        " node_id=mac-studio-0 chip=Apple_M3_Ultra usable_gb=144 bw_gbps=819 rdma=1 island_id=island-0\n"
    )
    peer = parse_dns_sd_lookup_output("mac-studio-0", lookup_out)
    assert peer is not None
    assert peer.host == "studio0.local"
    assert peer.port == 29500
    assert peer.node_id == "mac-studio-0"
    assert peer.txt["rdma"] == "1"

    hw_ports = (
        "Hardware Port: Thunderbolt 1\nDevice: en2\nEthernet Address: aa:bb:cc:dd:ee:01\n\n"
        "Hardware Port: Thunderbolt 2\nDevice: en3\nEthernet Address: aa:bb:cc:dd:ee:02\n"
    )
    assert parse_hardware_ports_output(hw_ports) == {
        "Thunderbolt 1": "en2",
        "Thunderbolt 2": "en3",
    }

    static = (BonjourPeer("static-0", "10.0.0.1", 29500, {"node_id": "static-0"}),)
    peers = discover_bonjour_peers(timeout_seconds=0.1, static_peers=static)
    assert any(p.node_id == "static-0" for p in peers)

    assert estimate_apple_chip_profile("Apple M6").memory_bandwidth_gbps >= 150.0
    assert estimate_apple_chip_profile("Apple M4 Max").memory_bandwidth_gbps > 500.0
    assert estimate_apple_chip_profile("Apple M3 Ultra").memory_bandwidth_gbps > 800.0


def test_heterogeneous_bandwidth_weighted_pp_asymmetric_hybrid_and_disagg() -> None:
    from megainfer.runtime.mac_cluster import allocate_layers_bandwidth_weighted

    m6 = MacNodeSpec(
        node_id="m6-16g",
        hostname="m6",
        host="10.0.0.1",
        port=29500,
        chip_name="Apple M6",
        gpu_cores=10,
        total_memory_bytes=16 << 30,
        usable_memory_bytes=12 << 30,
        island_id="island-a",
    )
    m4_max = MacNodeSpec(
        node_id="m4max-64g",
        hostname="m4max",
        host="10.0.0.2",
        port=29500,
        chip_name="Apple M4 Max",
        gpu_cores=40,
        total_memory_bytes=64 << 30,
        usable_memory_bytes=48 << 30,
        rdma_interfaces=("rdma_en2", "rdma_en3"),
        rdma_available=True,
        island_id="island-b",
    )
    m3_ultra = MacNodeSpec(
        node_id="m3ultra-192g",
        hostname="m3ultra",
        host="10.0.0.3",
        port=29500,
        chip_name="Apple M3 Ultra",
        gpu_cores=80,
        total_memory_bytes=192 << 30,
        usable_memory_bytes=144 << 30,
        rdma_interfaces=("rdma_en2", "rdma_en3"),
        rdma_available=True,
        island_id="island-c",
    )

    # Bandwidth-weighted PP strictly reduces bottleneck stage time vs RAM-only PP!
    bw_plan = plan_mac_cluster_sharding(
        nodes=(m6, m4_max, m3_ultra),
        num_layers=80,
        model_weight_bytes=38 << 30,
        num_kv_heads=8,
        kv_reserve_bytes_per_node=2 << 30,
        bandwidth_weighted=True,
    )
    ram_plan = plan_mac_cluster_sharding(
        nodes=(m6, m4_max, m3_ultra),
        num_layers=80,
        model_weight_bytes=38 << 30,
        num_kv_heads=8,
        kv_reserve_bytes_per_node=2 << 30,
        bandwidth_weighted=False,
    )
    assert bw_plan.strategy == "pp"
    assert sum(p.num_layers for p in bw_plan.placements) == 80
    # M4 Max has 546 GB/s vs 48 GB usable (high BW/RAM ratio), so bandwidth-weighted
    # shifts layers from RAM-heavy nodes onto M4 Max to balance stage times!
    bws = [n.resolved_bandwidth_gbps for n in (m6, m4_max, m3_ultra)]
    bw_bottleneck = max(p.num_layers / bw for p, bw in zip(bw_plan.placements, bws))
    ram_bottleneck = max(p.num_layers / bw for p, bw in zip(ram_plan.placements, bws))
    assert bw_bottleneck < ram_bottleneck

    # Asymmetric Hybrid TPxPP: 2x M4 Max TB5 island (TP=2) + 1x M3 Ultra over 10GbE (TP=1)
    m4_max_2 = MacNodeSpec(
        node_id="m4max-64g-b",
        hostname="m4max-b",
        host="10.0.0.4",
        port=29500,
        chip_name="Apple M4 Max",
        gpu_cores=40,
        total_memory_bytes=64 << 30,
        usable_memory_bytes=48 << 30,
        rdma_interfaces=("rdma_en2", "rdma_en3"),
        rdma_available=True,
        island_id="island-b",
    )
    asym = plan_mac_cluster_sharding(
        nodes=(m4_max, m4_max_2, m3_ultra),
        num_layers=80,
        model_weight_bytes=64 << 30,
        num_kv_heads=8,
    )
    assert asym.strategy == "hybrid"
    assert asym.pp_size == 2
    assert asym.placements[0].tp_size == 2 and asym.placements[1].tp_size == 2
    assert asym.placements[2].tp_size == 1
    assert asym.placements[0].num_layers + asym.placements[2].num_layers == 80

    # Disaggregated Prefill/Decode planner
    disagg = plan_mac_cluster_sharding(
        nodes=(m4_max, m3_ultra),
        num_layers=80,
        model_weight_bytes=38 << 30,
        num_kv_heads=8,
        strategy="disaggregated",
    )
    assert disagg.strategy == "disaggregated"
    assert set(disagg.disaggregated_roles.values()) == {"prefill", "decode"}
    assert disagg.planning_time_us < 50_000.0
    assert sum(allocate_layers_bandwidth_weighted(80, [10 << 30, 46 << 30, 142 << 30], bws, (38 << 30) / 80)) == 80


def test_pp_sharding_and_stage_runner_over_two_ranks() -> None:
    from megainfer.runtime.pp_sharding import (
        PPStageConfig,
        PPWeightSharder,
        PipelineStageGraphRunner,
    )

    weights = {
        "model.embed_tokens.weight": tp.randn((32, 16)),
        "model.layers.0.self_attn.q_proj.weight": tp.randn((16, 16)),
        "model.layers.1.self_attn.q_proj.weight": tp.randn((16, 16)),
        "model.layers.2.self_attn.q_proj.weight": tp.randn((16, 16)),
        "model.layers.3.self_attn.q_proj.weight": tp.randn((16, 16)),
        "model.norm.weight": tp.ones((16,)),
        "lm_head.weight": tp.randn((32, 16)),
    }
    st0 = PPStageConfig(stage_rank=0, pp_size=2, layer_start=0, layer_end=2, total_layers=4)
    st1 = PPStageConfig(stage_rank=1, pp_size=2, layer_start=2, layer_end=4, total_layers=4)
    sd0 = PPWeightSharder(st0).filter_state_dict(weights)
    sd1 = PPWeightSharder(st1).filter_state_dict(weights)
    assert "model.embed_tokens.weight" in sd0 and "lm_head.weight" not in sd0
    assert "model.layers.0.self_attn.q_proj.weight" in sd0
    assert "model.layers.1.self_attn.q_proj.weight" in sd0
    assert "model.embed_tokens.weight" not in sd1 and "lm_head.weight" in sd1
    assert "model.layers.0.self_attn.q_proj.weight" in sd1  # remapped from layer 2!
    assert "model.layers.1.self_attn.q_proj.weight" in sd1  # remapped from layer 3!

    # Live 2-rank loopback PipelineStageGraphRunner decode (8B token broadcast)
    groups = _make_loopback_groups(2)
    try:
        tp.manual_seed(77)
        embed = tp.randn((32, 16), dtype=tp.float32) * 0.5
        w0 = tp.randn((16, 16), dtype=tp.float32) * 0.2
        w1 = tp.randn((16, 16), dtype=tp.float32) * 0.2
        head = tp.randn((16, 32), dtype=tp.float32) * 0.3

        r0 = PipelineStageGraphRunner(
            stage=st0,
            collective=groups[0],
            stage_forward_fn=lambda tok: embed[tok[0]] @ w0,
            sample_input=tp.zeros((1,), dtype=tp.int64),
            capture=False,
        )
        r1 = PipelineStageGraphRunner(
            stage=st1,
            collective=groups[1],
            stage_forward_fn=lambda h: tp.argmax((h @ w1) @ head, dim=-1, keepdim=True),
            sample_input=tp.zeros((16,), dtype=tp.float32),
            capture=False,
        )

        ref_tok = int(tp.argmax(((embed[5] @ w0) @ w1) @ head, dim=-1).item())
        with ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(r0.step_decode, 5)
            f1 = pool.submit(r1.step_decode, None)
            tok0 = f0.result()
            tok1 = f1.result()
        assert tok0 == ref_tok and tok1 == ref_tok
    finally:
        for g in groups:
            g.close()


def test_tp_sharding_row_parallel_bias_and_segmented_runner() -> None:
    from megainfer.runtime.graphs import SegmentedTPDecodeGraphRunner
    from megainfer.runtime.tp_sharding import ShardGeometry, TPWeightSharder

    geo = ShardGeometry(hidden_size=16, query_width=16, kv_width=8, intermediate_size=32, vocab_size=64)
    bias = tp.full((16,), 4.0)
    b0 = TPWeightSharder(geo, 2, 0).shard("model.layers.0.self_attn.o_proj.bias", bias)
    b1 = TPWeightSharder(geo, 2, 1).shard("model.layers.0.self_attn.o_proj.bias", bias)
    assert tp.allclose(b0 + b1, bias)

    groups = _make_loopback_groups(2)
    try:
        x = tp.randn((1, 16), dtype=tp.float32)
        runners = [
            SegmentedTPDecodeGraphRunner(
                segment_fns=(lambda h, r=rank: h * (r + 1.0),),
                collective_hooks=(groups[rank].all_reduce,),
                sample_input=x,
                capture=False,
            )
            for rank in range(2)
        ]
        with ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(runners[0].run, x)
            f1 = pool.submit(runners[1].run, x)
            o0, o1 = f0.result(), f1.result()
        assert tp.allclose(o0, x * 3.0, atol=1e-5)
        assert tp.allclose(o1, x * 3.0, atol=1e-5)
    finally:
        for g in groups:
            g.close()
