# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Unit, solver-dominance, elasticity & collective smoke tests for hetero_cluster."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import multiprocessing as mp
from pathlib import Path
import queue
import threading
import time

import pytest
import tensorplay as tp
import tensorplay.distributed as dist

from megainfer.runtime.collectives import (
    CollectiveError,
    DistributedCollectiveGroup,
    NOOP_COLLECTIVE,
    RecordingCollectiveGroup,
    TPGroupConfig,
    _resolve_tp_backend,
)
from megainfer.runtime.hetero_cluster import (
    ACCELERATOR_FAMILIES,
    INTERCONNECT_TYPES,
    ElasticHeteroCoordinator,
    HeteroClusterError,
    HeteroModelSpec,
    HeteroNodeProfile,
    LinkMetrics,
    PipelinedPPExecutor,
    allocate_layers_joint_hetero,
    build_1f1b_schedule,
    cluster_high_speed_islands,
    estimate_accelerator_profile,
    plan_hetero_cluster,
    profile_local_node,
    recommend_wire_codec,
    stage_layer_latency_ms,
)


# ---------------------------------------------------------------------------
# Helpers & Synthetic Fleet Builders
# ---------------------------------------------------------------------------


def _make_rtx3090(node_id: str = "rtx3090-0") -> HeteroNodeProfile:
    return HeteroNodeProfile(
        node_id=node_id,
        accelerator="cuda",
        device_name="NVIDIA GeForce RTX 3090",
        total_vram_bytes=24 << 30,
        usable_vram_bytes=21 << 30,
        fp16_tflops=142.0,
        memory_bandwidth_gbps=936.0,
        host="100.122.135.8",
        unified_memory=False,
    )


def _make_apple_m6(node_id: str = "apple-m6-0") -> HeteroNodeProfile:
    return HeteroNodeProfile(
        node_id=node_id,
        accelerator="mps",
        device_name="Apple M6",
        total_vram_bytes=16 << 30,
        usable_vram_bytes=12 << 30,  # 75% unified RAM
        fp16_tflops=18.0,
        memory_bandwidth_gbps=160.0,
        host="100.120.151.127",
        unified_memory=True,
    )


def _ram_only_exo_baseline(num_layers: int, budgets: list[int]) -> tuple[int, ...]:
    """RAM-only proportional layer split (exo-style memory-proportional baseline)."""
    stages = len(budgets)
    base = [1] * stages
    remaining = num_layers - stages
    total = float(sum(budgets))
    exact = [(remaining * float(b)) / total for b in budgets]
    floors = [int(math.floor(x)) for x in exact]
    counts = [base[i] + floors[i] for i in range(stages)]
    leftover = num_layers - sum(counts)
    order = sorted(range(stages), key=lambda i: (exact[i] - floors[i], budgets[i]), reverse=True)
    for i in order[:leftover]:
        counts[i] += 1
    return tuple(counts)


def _uniform_baseline(num_layers: int, stages: int) -> tuple[int, ...]:
    base = num_layers // stages
    rem = num_layers % stages
    return tuple(base + (1 if i < rem else 0) for i in range(stages))


def _joint_bottleneck_ms(
    counts: tuple[int, ...],
    bws: list[float],
    tfs: list[float],
    bytes_per_layer: float,
    flops_per_layer: float,
) -> float:
    return max(
        stage_layer_latency_ms(
            num_layers=c,
            bytes_per_layer=bytes_per_layer,
            flops_per_layer=flops_per_layer,
            bw_gbps=bw,
            tflops=tf,
        )
        for c, bw, tf in zip(counts, bws, tfs, strict=True)
    )


# ---------------------------------------------------------------------------
# 1. Local Hardware Profiler (<200ms) & Wire Codec Thresholds
# ---------------------------------------------------------------------------


def test_profile_local_node_dry_run_and_live_microbench() -> None:
    # Dry-run catalog fallback across all 7 primary families
    for family, sample_name in (
        ("cuda", "NVIDIA RTX 3090"),
        ("mps", "Apple M6"),
        ("npu", "Ascend 910B"),
        ("dcu", "Hygon DCU K100-AI"),
        ("musa", "MTT S5000"),
        ("rocm", "AMD MI300X"),
        ("cpu", "x86_64"),
    ):
        spec = estimate_accelerator_profile(family, sample_name)
        assert spec.memory_bandwidth_gbps > 0.0
        assert spec.fp16_tflops > 0.0

    # Dry-run CPU profile
    dry = profile_local_node(node_id="local-cpu-dry", device="cpu", measure=False)
    assert dry.node_id == "local-cpu-dry"
    assert dry.accelerator == "cpu"
    assert dry.measured is False
    assert 0 < dry.usable_vram_bytes <= dry.total_vram_bytes
    assert dry.fp16_tflops > 0.0 and dry.memory_bandwidth_gbps > 0.0

    # Live <200ms micro-benchmark on CPU (warm call avoids one-time allocator init)
    _ = profile_local_node(node_id="warmup-cpu", device="cpu", measure=True, max_probe_ms=150.0)
    live_cpu = profile_local_node(node_id="live-cpu", device="cpu", measure=True, max_probe_ms=150.0)
    assert live_cpu.measured is True
    assert live_cpu.fp16_tflops > 0.0
    assert live_cpu.memory_bandwidth_gbps > 0.0
    assert live_cpu.profile_time_ms < 200.0

    # If a real accelerator (CUDA or MPS) is present, verify real <200ms micro-probe
    if tp.cuda.is_available():
        _ = profile_local_node(node_id="warmup-cuda", device="cuda:0", measure=True, max_probe_ms=150.0)
        live_gpu = profile_local_node(node_id="live-cuda", device="cuda:0", measure=True, max_probe_ms=150.0)
        assert live_gpu.accelerator == "cuda"
        assert live_gpu.unified_memory is False
        assert live_gpu.measured is True
        assert live_gpu.usable_vram_bytes < live_gpu.total_vram_bytes
        assert live_gpu.fp16_tflops > 1.0
        assert live_gpu.memory_bandwidth_gbps > 50.0
        assert live_gpu.profile_time_ms < 200.0
    elif getattr(tp, "mps", None) is not None and tp.mps.is_available():
        _ = profile_local_node(node_id="warmup-mps", device="mps", measure=True, max_probe_ms=150.0)
        live_mps = profile_local_node(node_id="live-mps", device="mps", measure=True, max_probe_ms=150.0)
        assert live_mps.accelerator == "mps"
        assert live_mps.unified_memory is True
        assert live_mps.usable_vram_bytes <= int(live_mps.total_vram_bytes * 0.75) + 1
        assert live_mps.measured is True
        assert live_mps.profile_time_ms < 200.0


def test_recommend_wire_codec_and_link_metrics() -> None:
    assert set(INTERCONNECT_TYPES) == {
        "nvlink",
        "hccs",
        "tb5_rdma",
        "roce_ib",
        "ethernet_10g",
        "ethernet_1g",
        "wan_relay",
    }
    assert {"cuda", "mps", "npu", "dcu", "musa", "rocm", "cpu"}.issubset(set(ACCELERATOR_FAMILIES))

    # >= 500 MB/s (>= 4000 Mbps) -> "off"
    assert recommend_wire_codec(bw_mbytes_per_s=500.0) == "off"
    assert recommend_wire_codec(bw_mbps=10_000.0) == "off"
    assert recommend_wire_codec(bw_mbps=80_000.0) == "off"

    # 50..500 MB/s (400..4000 Mbps) -> "fp8"
    assert recommend_wire_codec(bw_mbytes_per_s=499.9) == "fp8"
    assert recommend_wire_codec(bw_mbytes_per_s=50.0) == "fp8"
    assert recommend_wire_codec(bw_mbps=1_000.0) == "fp8"

    # < 50 MB/s (< 400 Mbps) -> "int8"
    assert recommend_wire_codec(bw_mbytes_per_s=49.9) == "int8"
    assert recommend_wire_codec(bw_mbps=100.0) == "int8"
    assert recommend_wire_codec(bw_mbps=300.0) == "int8"

    with pytest.raises(HeteroClusterError):
        recommend_wire_codec(bw_mbps=0.0)


# ---------------------------------------------------------------------------
# 2. RTX 3090 (CUDA) + Apple M6 (MPS): LAN vs 440ms WAN
# ---------------------------------------------------------------------------


def test_rtx3090_plus_apple_m6_lan_and_440ms_wan() -> None:
    rtx = _make_rtx3090()
    m6 = _make_apple_m6()
    # 7B W4A16-like model (4.5 GB weights, 28 layers, fits on each node for Disagg too)
    model = HeteroModelSpec(
        num_layers=28,
        hidden_size=3584,
        intermediate_size=18944,
        num_attention_heads=28,
        num_kv_heads=4,
        model_weight_bytes=int(4.5 * (1 << 30)),
        prompt_len=2048,
        gen_len=128,
        batch_size=1,
        kv_reserve_bytes_per_node=2 << 30,
    )

    # Case A: 10GbE LAN
    lan_links = {
        (rtx.node_id, m6.node_id): LinkMetrics(
            rtt_ms=0.25, bw_mbps=10_000.0, interconnect_type="ethernet_10g"
        )
    }
    lan_plan = plan_hetero_cluster(nodes=(rtx, m6), model=model, link_matrix=lan_links)
    assert lan_plan.strategy == "pp"
    assert lan_plan.pp_size == 2
    assert lan_plan.tp_size == 1
    assert lan_plan.recommended_wire_codec == "off"
    assert lan_plan.stage_wire_codecs == ("off",)
    assert sum(p.num_layers for p in lan_plan.placements) == 28
    # RTX 3090 (936 GB/s, 142 TF) must receive significantly more layers than Apple M6 (160 GB/s, 18 TF)
    assert lan_plan.placements[0].num_layers >= lan_plan.placements[1].num_layers * 4
    assert lan_plan.placements[0].estimated_weight_bytes + model.kv_reserve_bytes_per_node <= rtx.usable_vram_bytes
    assert lan_plan.placements[1].estimated_weight_bytes + model.kv_reserve_bytes_per_node <= m6.usable_vram_bytes
    assert lan_plan.disaggregated_plan is not None
    assert lan_plan.disaggregated_plan.recommended is True
    assert lan_plan.disaggregated_plan.prefill_node_ids == (rtx.node_id,)
    assert lan_plan.disaggregated_plan.decode_node_ids == (m6.node_id,)
    assert lan_plan.disaggregated_plan.kv_transfer_codec == "off"
    assert lan_plan.disaggregated_plan.ttft_speedup > 1.0

    # Case B: 440ms Tailscale WAN (100 Mbps = 12.5 MB/s)
    wan_links = {
        (rtx.node_id, m6.node_id): LinkMetrics(
            rtt_ms=440.0, bw_mbps=100.0, interconnect_type="wan_relay"
        )
    }
    wan_plan = plan_hetero_cluster(nodes=(rtx, m6), model=model, link_matrix=wan_links)
    assert wan_plan.strategy == "pp"
    assert wan_plan.pp_size == 2
    assert wan_plan.recommended_wire_codec == "int8"
    assert wan_plan.stage_wire_codecs == ("int8",)
    assert wan_plan.placements[0].outgoing_codec == "int8"
    # Verify 1F1B micro-batch count hides 440ms RTT: M >= ceil(2 * stage_rtt_ms / max_stage_compute_ms)
    expected_min_m = math.ceil((2.0 * 440.0) / wan_plan.schedule_1f1b.max_stage_compute_ms)
    assert wan_plan.schedule_1f1b.min_micro_batches_for_rtt == expected_min_m
    assert wan_plan.schedule_1f1b.num_micro_batches >= min(
        expected_min_m, wan_plan.schedule_1f1b.max_micro_batches_for_vram
    )
    assert wan_plan.schedule_1f1b.num_micro_batches > 2
    assert wan_plan.schedule_1f1b.estimated_throughput_gain > 5.0
    # Verify Disaggregated Prefill (RTX 3090) -> Decode (Apple M6) recommendation on 440ms WAN!
    assert wan_plan.disaggregated_plan is not None
    assert wan_plan.disaggregated_plan.recommended is True
    assert wan_plan.disaggregated_plan.prefill_node_ids == (rtx.node_id,)
    assert wan_plan.disaggregated_plan.decode_node_ids == (m6.node_id,)
    assert wan_plan.disaggregated_plan.kv_transfer_codec == "int8"
    assert wan_plan.disaggregated_plan.kv_transfer_bytes_wire < wan_plan.disaggregated_plan.kv_transfer_bytes_raw
    assert wan_plan.disaggregated_plan.tpot_speedup > 10.0

    # Explicit disaggregated activation
    disagg_plan = plan_hetero_cluster(
        nodes=(rtx, m6),
        model=model,
        link_matrix=wan_links,
        strategy="disaggregated",
    )
    assert disagg_plan.strategy == "disaggregated"
    assert {p.role for p in disagg_plan.placements} == {"prefill", "decode"}
    assert disagg_plan.recommended_wire_codec == "int8"


# ---------------------------------------------------------------------------
# 3. Multi-Vendor Datacenter + Edge Mixes & High-Speed Island Clustering
# ---------------------------------------------------------------------------


def test_four_vendor_datacenter_and_edge_mix_roce_10gbe_wan() -> None:
    cuda_node = HeteroNodeProfile(
        node_id="cuda-4090",
        accelerator="cuda",
        device_name="NVIDIA RTX 4090",
        total_vram_bytes=24 << 30,
        usable_vram_bytes=21 << 30,
        fp16_tflops=330.0,
        memory_bandwidth_gbps=1008.0,
    )
    npu_node = HeteroNodeProfile(
        node_id="ascend-910b",
        accelerator="npu",
        device_name="Ascend 910B",
        total_vram_bytes=64 << 30,
        usable_vram_bytes=58 << 30,
        fp16_tflops=320.0,
        memory_bandwidth_gbps=1600.0,
    )
    dcu_node = HeteroNodeProfile(
        node_id="hygon-dcu",
        accelerator="dcu",
        device_name="Hygon DCU K100-AI",
        total_vram_bytes=64 << 30,
        usable_vram_bytes=58 << 30,
        fp16_tflops=240.0,
        memory_bandwidth_gbps=1600.0,
    )
    mps_node = HeteroNodeProfile(
        node_id="apple-m4-max",
        accelerator="mps",
        device_name="Apple M4 Max",
        total_vram_bytes=128 << 30,
        usable_vram_bytes=96 << 30,
        fp16_tflops=44.0,
        memory_bandwidth_gbps=546.0,
        unified_memory=True,
    )

    # RoCEv2 (200 Gbps, 0.015 ms) between CUDA + NPU -> High-speed TP=2 island!
    # 10GbE between NPU <-> DCU -> PP hop ("off")
    # WAN relay (120 Mbps = 15 MB/s, 85 ms) between DCU <-> Apple MPS -> PP hop ("int8")
    links = {
        ("cuda-4090", "ascend-910b"): LinkMetrics(0.015, 200_000.0, "roce_ib"),
        ("ascend-910b", "hygon-dcu"): LinkMetrics(0.25, 10_000.0, "ethernet_10g"),
        ("cuda-4090", "hygon-dcu"): LinkMetrics(0.30, 10_000.0, "ethernet_10g"),
        ("hygon-dcu", "apple-m4-max"): LinkMetrics(85.0, 120.0, "wan_relay"),
        ("ascend-910b", "apple-m4-max"): LinkMetrics(90.0, 100.0, "wan_relay"),
        ("cuda-4090", "apple-m4-max"): LinkMetrics(95.0, 100.0, "wan_relay"),
    }

    islands = cluster_high_speed_islands((cuda_node, npu_node, dcu_node, mps_node), links)
    assert len(islands) == 3
    assert islands[0].node_ids == ("cuda-4090", "ascend-910b")
    assert islands[0].tp_degree == 2
    assert islands[0].interconnect_type == "roce_ib"
    assert islands[1].node_ids == ("hygon-dcu",)
    assert islands[2].node_ids == ("apple-m4-max",)

    model = HeteroModelSpec(
        num_layers=80,
        hidden_size=8192,
        intermediate_size=28672,
        num_attention_heads=64,
        num_kv_heads=8,
        model_weight_bytes=70 << 30,  # 70B W8 / ~70GB
        prompt_len=1024,
        gen_len=256,
        kv_reserve_bytes_per_node=4 << 30,
    )
    plan = plan_hetero_cluster(
        nodes=(cuda_node, npu_node, dcu_node, mps_node),
        model=model,
        link_matrix=links,
    )
    assert plan.strategy == "hybrid"
    assert plan.pp_size == 3
    assert plan.tp_size == 2
    assert plan.stage_wire_codecs == ("off", "int8")
    assert plan.recommended_wire_codec == "int8"

    # Verify exact layer coverage 0..79 and strict per-node VRAM feasibility
    by_pp = {}
    for p in plan.placements:
        by_pp.setdefault(p.pp_rank, []).append(p)
    assert len(by_pp) == 3
    assert len(by_pp[0]) == 2 and all(p.tp_size == 2 for p in by_pp[0])
    assert by_pp[0][0].layer_start == 0
    assert by_pp[0][0].layer_end == by_pp[1][0].layer_start
    assert by_pp[1][0].layer_end == by_pp[2][0].layer_start
    assert by_pp[2][0].layer_end == 80
    node_map = {n.node_id: n for n in (cuda_node, npu_node, dcu_node, mps_node)}
    for p in plan.placements:
        assert p.estimated_weight_bytes + model.kv_reserve_bytes_per_node <= node_map[p.node_id].usable_vram_bytes


def test_2x_h100_plus_2x_m4_max_hybrid_and_disaggregated() -> None:
    h100_0 = HeteroNodeProfile("h100-0", "cuda", "NVIDIA H100", 80 << 30, 72 << 30, 989.0, 3350.0)
    h100_1 = HeteroNodeProfile("h100-1", "cuda", "NVIDIA H100", 80 << 30, 72 << 30, 989.0, 3350.0)
    m4_0 = HeteroNodeProfile("m4max-0", "mps", "Apple M4 Max", 128 << 30, 96 << 30, 44.0, 546.0, unified_memory=True)
    m4_1 = HeteroNodeProfile("m4max-1", "mps", "Apple M4 Max", 128 << 30, 96 << 30, 44.0, 546.0, unified_memory=True)

    links = {
        ("h100-0", "h100-1"): LinkMetrics(0.005, 3_600_000.0, "nvlink"),
        ("m4max-0", "m4max-1"): LinkMetrics(0.025, 80_000.0, "tb5_rdma"),
        ("h100-0", "m4max-0"): LinkMetrics(0.25, 10_000.0, "ethernet_10g"),
        ("h100-1", "m4max-1"): LinkMetrics(0.25, 10_000.0, "ethernet_10g"),
    }
    model = HeteroModelSpec(
        num_layers=80,
        hidden_size=8192,
        intermediate_size=28672,
        num_attention_heads=64,
        num_kv_heads=8,
        model_weight_bytes=70 << 30,
        prompt_len=2048,
        gen_len=128,
        kv_reserve_bytes_per_node=8 << 30,
    )
    plan = plan_hetero_cluster(nodes=(h100_0, h100_1, m4_0, m4_1), model=model, link_matrix=links)
    assert plan.strategy == "hybrid"
    assert len(plan.islands) == 2
    assert plan.pp_size == 2 and plan.tp_size == 2
    assert plan.disaggregated_plan is not None
    assert plan.disaggregated_plan.recommended is True
    assert set(plan.disaggregated_plan.prefill_node_ids) == {"h100-0", "h100-1"}
    assert set(plan.disaggregated_plan.decode_node_ids) == {"m4max-0", "m4max-1"}
    assert plan.disaggregated_plan.ttft_speedup > 1.0


def test_four_vendor_datacenter_rtx4090_910b_dcu_musa_s5000() -> None:
    nodes = (
        HeteroNodeProfile("rtx4090", "cuda", "NVIDIA RTX 4090", 24 << 30, 21 << 30, 330.0, 1008.0),
        HeteroNodeProfile("ascend910b", "npu", "Ascend 910B", 64 << 30, 58 << 30, 320.0, 1600.0),
        HeteroNodeProfile("dcu-k100", "dcu", "Hygon DCU K100-AI", 64 << 30, 58 << 30, 240.0, 1600.0),
        HeteroNodeProfile("musa-s5000", "musa", "MTT S5000", 80 << 30, 72 << 30, 256.0, 1600.0),
    )
    links = {
        ("rtx4090", "ascend910b"): LinkMetrics(0.25, 10_000.0, "ethernet_10g"),
        ("ascend910b", "dcu-k100"): LinkMetrics(0.015, 200_000.0, "roce_ib"),
        ("dcu-k100", "musa-s5000"): LinkMetrics(0.60, 1_000.0, "ethernet_1g"),
    }
    model = HeteroModelSpec(
        num_layers=64,
        hidden_size=5120,
        num_attention_heads=40,
        num_kv_heads=8,
        model_weight_bytes=64 << 30,
        kv_reserve_bytes_per_node=4 << 30,
    )
    plan = plan_hetero_cluster(nodes=nodes, model=model, link_matrix=links)
    assert plan.strategy == "hybrid"
    assert plan.stage_wire_codecs == ("off", "fp8")
    assert plan.recommended_wire_codec == "fp8"
    assert plan.planning_time_us < 2_000.0


# ---------------------------------------------------------------------------
# 4. Solver Dominance Checks vs RAM-Only (exo-style), Uniform & Single-Metric
# ---------------------------------------------------------------------------


def test_joint_solver_dominates_ram_only_uniform_and_single_metric_baselines() -> None:
    # Fleet where RAM, BW, and TFLOPS are decoupled:
    # - Node 0 (RTX 4090): 24 GB VRAM, 1008 GB/s, 330 TFLOPS (high compute, small VRAM)
    # - Node 1 (M3 Ultra): 192 GB RAM, 819 GB/s, 54 TFLOPS (huge RAM + high BW, low TFLOPS)
    # - Node 2 (M4 Pro):   64 GB RAM, 273 GB/s, 22 TFLOPS (medium RAM, low BW & TFLOPS)
    num_layers = 64
    bytes_per_layer = float(512 << 20)  # 512 MiB/layer -> 32 GiB total
    # Compute-significant batched/prefill workload so BOTH BW and TFLOPS matter strongly!
    flops_per_layer = 9.0e10  # 90 GFLOPs/layer

    budgets = [19 << 30, 140 << 30, 44 << 30]
    bws = [1008.0, 819.0, 273.0]
    tfs = [330.0, 54.0, 22.0]

    joint = allocate_layers_joint_hetero(
        num_layers, budgets, bws, tfs, bytes_per_layer, flops_per_layer
    )
    ram_only = _ram_only_exo_baseline(num_layers, budgets)
    uniform = _uniform_baseline(num_layers, 3)
    bw_only = allocate_layers_joint_hetero(
        num_layers, budgets, bws, [1e9, 1e9, 1e9], bytes_per_layer, 0.0
    )
    tflops_only = allocate_layers_joint_hetero(
        num_layers, budgets, [1e9, 1e9, 1e9], tfs, bytes_per_layer, flops_per_layer
    )

    assert sum(joint) == num_layers
    # Strict VRAM feasibility check on every stage
    for cnt, budget in zip(joint, budgets, strict=True):
        assert cnt >= 1
        assert cnt * bytes_per_layer <= budget

    joint_lat = _joint_bottleneck_ms(joint, bws, tfs, bytes_per_layer, flops_per_layer)
    ram_lat = _joint_bottleneck_ms(ram_only, bws, tfs, bytes_per_layer, flops_per_layer)
    uniform_lat = _joint_bottleneck_ms(uniform, bws, tfs, bytes_per_layer, flops_per_layer)
    bw_only_lat = _joint_bottleneck_ms(bw_only, bws, tfs, bytes_per_layer, flops_per_layer)
    tflops_only_lat = _joint_bottleneck_ms(tflops_only, bws, tfs, bytes_per_layer, flops_per_layer)

    # Joint Compute+BW strictly beats RAM-only (exo), Uniform, BW-only, AND TFLOPS-only!
    assert joint_lat < ram_lat
    assert joint_lat < uniform_lat
    assert joint_lat < bw_only_lat
    assert joint_lat <= tflops_only_lat

    # Also verify a memory-bandwidth-dominated workload where joint strictly beats TFLOPS-only!
    # Node 0: High TFLOPS (362 TF), moderate BW (400 GB/s), 48 GB
    # Node 1: Moderate TFLOPS (54 TF), very high BW (1100 GB/s), 192 GB
    dec_budgets = [40 << 30, 140 << 30]
    dec_bws = [400.0, 1100.0]
    dec_tfs = [362.0, 54.0]
    dec_flops = 2.0e9  # decode-dominated (2 GFLOPs/layer)
    joint_dec = allocate_layers_joint_hetero(
        48, dec_budgets, dec_bws, dec_tfs, bytes_per_layer, dec_flops
    )
    tf_only_dec = allocate_layers_joint_hetero(
        48, dec_budgets, [1e9, 1e9], dec_tfs, bytes_per_layer, dec_flops
    )
    assert _joint_bottleneck_ms(
        joint_dec, dec_bws, dec_tfs, bytes_per_layer, dec_flops
    ) < _joint_bottleneck_ms(
        tf_only_dec, dec_bws, dec_tfs, bytes_per_layer, dec_flops
    )


# ---------------------------------------------------------------------------
# 5. 1F1B Micro-Batch Schedule & PipelinedPPExecutor Execution
# ---------------------------------------------------------------------------


class _InMemoryP2PCollective:
    """Thread-safe in-process P2P collective matching DistributedCollectiveGroup."""

    def __init__(self, mailboxes: dict[tuple[int, int, int], queue.Queue[tp.Tensor]], rank: int) -> None:
        self._mailboxes = mailboxes
        self._lock = threading.Lock()
        self.rank = rank

    def _chan(self, src: int, dst: int, tag: int) -> queue.Queue[tp.Tensor]:
        key = (src, dst, tag)
        with self._lock:
            q = self._mailboxes.get(key)
            if q is None:
                q = queue.Queue()
                self._mailboxes[key] = q
            return q

    def send_activation(self, tensor: tp.Tensor, dst: int, tag: int = 0) -> None:
        self._chan(self.rank, int(dst), int(tag)).put(tensor.clone())

    def recv_activation_into(self, out: tp.Tensor, src: int, tag: int = 0) -> tp.Tensor:
        val = self._chan(int(src), self.rank, int(tag)).get(timeout=5.0)
        out.copy_(val)
        return out


def test_1f1b_schedule_and_pipelined_pp_executor() -> None:
    sched = build_1f1b_schedule(
        num_stages=3,
        stage_rtt_ms=100.0,
        max_stage_compute_ms=10.0,
        activation_bytes_per_micro_batch=1 << 20,
        min_stage_activation_budget_bytes=64 << 20,
    )
    assert sched.min_micro_batches_for_rtt == 20  # ceil(2 * 100 / 10)
    assert sched.num_micro_batches == 20
    assert len(sched.stage_schedules) == 3
    assert all(len(s) == 20 for s in sched.stage_schedules)
    assert sched.estimated_throughput_gain > 2.0

    # VRAM cap constrains M cleanly when activation budget is tight
    capped = build_1f1b_schedule(
        num_stages=2,
        stage_rtt_ms=200.0,
        max_stage_compute_ms=5.0,
        activation_bytes_per_micro_batch=4 << 20,
        min_stage_activation_budget_bytes=16 << 20,
    )
    assert capped.min_micro_batches_for_rtt == 80
    assert capped.max_micro_batches_for_vram == 4
    assert capped.num_micro_batches == 4

    # Live 3-stage concurrent micro-batch execution via PipelinedPPExecutor
    tp.manual_seed(42)
    mailboxes: dict[tuple[int, int, int], queue.Queue[tp.Tensor]] = {}
    num_mb = 6
    inputs = [tp.randn((2, 16), dtype=tp.float32) for _ in range(num_mb)]
    recv_s1 = [tp.empty((2, 16), dtype=tp.float32) for _ in range(num_mb)]
    recv_s2 = [tp.empty((2, 16), dtype=tp.float32) for _ in range(num_mb)]

    exec0 = PipelinedPPExecutor(
        stage_rank=0,
        pp_size=3,
        collective=_InMemoryP2PCollective(mailboxes, 0),
        stage_fn=lambda x: x * 2.0 + 1.0,
        overlap_send=True,
    )
    exec1 = PipelinedPPExecutor(
        stage_rank=1,
        pp_size=3,
        collective=_InMemoryP2PCollective(mailboxes, 1),
        stage_fn=lambda x: x - 0.5,
        overlap_send=True,
    )
    exec2 = PipelinedPPExecutor(
        stage_rank=2,
        pp_size=3,
        collective=_InMemoryP2PCollective(mailboxes, 2),
        stage_fn=lambda x, mb_idx: x * 3.0 + float(mb_idx),
        overlap_send=True,
    )

    with ThreadPoolExecutor(max_workers=3) as pool:
        f0 = pool.submit(exec0.run_micro_batches, inputs)
        f1 = pool.submit(exec1.run_micro_batches, recv_s1)
        f2 = pool.submit(exec2.run_micro_batches, recv_s2)
        f0.result()
        f1.result()
        outs = f2.result()

    assert len(outs) == num_mb
    for mb_idx, (inp, out) in enumerate(zip(inputs, outs, strict=True)):
        expected = ((inp * 2.0 + 1.0) - 0.5) * 3.0 + float(mb_idx)
        assert tp.allclose(out, expected, atol=1e-5)
    assert exec0.stats.micro_batches_executed == num_mb
    assert exec2.stats.micro_batches_executed == num_mb


# ---------------------------------------------------------------------------
# 6. Elastic Dropout & Sub-Millisecond Live Rebalancing (4 -> 3 -> 2 -> OOM)
# ---------------------------------------------------------------------------


def test_elastic_coordinator_dropout_rebalance_and_oom_rejection() -> None:
    nodes = (
        HeteroNodeProfile("n0-cuda", "cuda", "NVIDIA RTX 3090", 24 << 30, 22 << 30, 142.0, 936.0),
        HeteroNodeProfile("n1-npu", "npu", "Ascend 910B", 32 << 30, 28 << 30, 320.0, 1600.0),
        HeteroNodeProfile("n2-dcu", "dcu", "Hygon DCU", 32 << 30, 28 << 30, 240.0, 1600.0),
        HeteroNodeProfile("n3-mps", "mps", "Apple M4 Max", 32 << 30, 24 << 30, 44.0, 546.0, unified_memory=True),
    )
    # 40 GB model with 4 GB KV reserve/node:
    # - 4 nodes: feasible = 18 + 24 + 24 + 20 = 86 GB (fits)
    # - 3 nodes (drop n3): feasible = 66 GB (fits)
    # - 2 nodes (drop n2): feasible = 42 GB (fits)
    # - 1 node (drop n1):  feasible = 18 GB < 40 GB -> MUST raise HeteroClusterError!
    model = HeteroModelSpec(
        num_layers=40,
        hidden_size=4096,
        num_attention_heads=32,
        num_kv_heads=8,
        model_weight_bytes=40 << 30,
        kv_reserve_bytes_per_node=4 << 30,
    )

    health_state: dict[int, dict[str, object]] = {
        0: {"alive": True, "device": "cuda", "rtt_ms": 0.2},
        1: {"alive": True, "device": "npu", "rtt_ms": 0.2},
        2: {"alive": True, "device": "dcu", "rtt_ms": 0.3},
        3: {"alive": True, "device": "mps", "rtt_ms": 0.4},
    }
    coord = ElasticHeteroCoordinator(
        nodes=nodes,
        model=model,
        health_probe=lambda: dict(health_state),
        max_rtt_ms=1000.0,
    )
    assert coord.epoch == 0
    assert coord.current_plan.world_size == 4
    assert coord.check_and_rebalance() is None

    # Warm JIT/caches, then drop rank 3 (dead node): 4 -> 3
    health_state[3] = {"alive": False, "device": "mps", "rtt_ms": 0.0}
    ev1 = coord.check_and_rebalance()
    assert ev1 is not None
    assert ev1.epoch == 1
    assert ev1.removed_node_ids == ("n3-mps",)
    assert ev1.active_node_ids == ("n0-cuda", "n1-npu", "n2-dcu")
    assert ev1.new_plan.world_size == 3
    assert sum(p.num_layers for p in ev1.new_plan.placements) == 40
    assert ev1.rebalance_time_us < 1000.0  # < 1ms sub-millisecond rebalance!

    # Stall rank 2 (rtt_ms > max_rtt_ms): 3 -> 2
    health_state = {
        0: {"alive": True, "device": "cuda", "rtt_ms": 0.2},
        1: {"alive": True, "device": "npu", "rtt_ms": 0.2},
        2: {"alive": True, "device": "dcu", "rtt_ms": 5000.0},
    }
    ev2 = coord.check_and_rebalance()
    assert ev2 is not None
    assert ev2.epoch == 2
    assert ev2.removed_node_ids == ("n2-dcu",)
    assert ev2.active_node_ids == ("n0-cuda", "n1-npu")
    assert ev2.new_plan.world_size == 2
    assert sum(p.num_layers for p in ev2.new_plan.placements) == 40
    assert ev2.rebalance_time_us < 1000.0

    # Drop rank 1 -> only 18 GB feasible VRAM left for 40 GB model -> OOM rejection!
    health_state = {
        0: {"alive": True, "device": "cuda", "rtt_ms": 0.2},
        1: {"alive": False, "device": "npu", "rtt_ms": 0.0},
    }
    with pytest.raises(HeteroClusterError, match="VRAM|capacity|fit"):
        coord.check_and_rebalance()
    # Atomic state preservation: coordinator retains previous valid 2-node epoch!
    assert coord.epoch == 2
    assert len(coord.active_nodes) == 2


# ---------------------------------------------------------------------------
# 7. DistributedCollectiveGroup backend="hetero" + kv_send / kv_recv Smoke
# ---------------------------------------------------------------------------


def test_collectives_hetero_backend_resolution_and_delegation(monkeypatch: pytest.MonkeyPatch) -> None:
    import megainfer.runtime.collectives as collectives

    assert _resolve_tp_backend("hetero") == "hetero"
    assert _resolve_tp_backend("heterogeneous") == "hetero"

    # Noop & Recording collective surfaces
    k_dummy = tp.zeros((2, 4), dtype=tp.float16)
    v_dummy = tp.zeros((2, 4), dtype=tp.float16)
    NOOP_COLLECTIVE.kv_send(k_dummy, v_dummy, dst=1, tag=3, codec="int8")
    rk, rv = NOOP_COLLECTIVE.kv_recv(k_dummy, v_dummy, src=0, tag=3)
    assert rk is k_dummy and rv is v_dummy
    assert NOOP_COLLECTIVE.hetero_stats() is None
    assert NOOP_COLLECTIVE.peer_liveness()[0]["alive"] is True

    rec = RecordingCollectiveGroup(rank=0, world_size=2)
    rec.kv_send(k_dummy, v_dummy, dst=1, tag=5, codec="fp8")
    rec.kv_recv(k_dummy, v_dummy, src=1, tag=5)
    assert rec.kv_sends == [(1, 5, "fp8")]
    assert rec.kv_recvs == [(1, 5)]
    assert rec.hetero_stats()["kv_transfers"] == 2
    assert rec.peer_liveness()[1]["alive"] is True

    # Verify DistributedCollectiveGroup delegates directly to dist.kv_send / kv_recv
    # and dist.check_hetero_health / dist.get_hetero_stats when backend == "hetero".
    calls: list[tuple] = []

    class _FakeWork:
        def __init__(self) -> None:
            self.waited = False

        def wait(self) -> None:
            self.waited = True
            calls.append(("wait",))

    class _FakeHeteroDist:
        @staticmethod
        def kv_send(k, v, dst, tag=0, codec="auto"):
            calls.append(("kv_send", dst, tag, codec, tuple(k.shape), tuple(v.shape)))
            return _FakeWork()

        @staticmethod
        def kv_recv(k, v, src, tag=0):
            calls.append(("kv_recv", src, tag, tuple(k.shape), tuple(v.shape)))
            k.fill_(3.0)
            v.fill_(5.0)
            return _FakeWork()

        @staticmethod
        def get_hetero_stats():
            return {"transport": "native", "active_transport": "native", "kv_transfers": 2}

        @staticmethod
        def check_hetero_health(timeout_ms=2000):
            return {
                0: {"alive": True, "device": "cuda", "rtt_ms": 0.1},
                1: {"alive": True, "device": "mps", "rtt_ms": 12.5},
            }

    monkeypatch.setattr(collectives, "dist", _FakeHeteroDist)
    grp = object.__new__(DistributedCollectiveGroup)
    grp.enabled = True
    grp.backend = "hetero"
    grp.rank = 0
    grp.world_size = 2

    k = tp.zeros((2, 4), dtype=tp.float32)
    v = tp.zeros((2, 4), dtype=tp.float32)
    grp.kv_send(k, v, dst=1, tag=7, codec="int8")
    grp.kv_recv(k, v, src=1, tag=7)
    assert ("kv_send", 1, 7, "int8", (2, 4), (2, 4)) in calls
    assert ("kv_recv", 1, 7, (2, 4), (2, 4)) in calls
    assert calls.count(("wait",)) == 2
    assert tp.allclose(k, tp.full((2, 4), 3.0))
    assert tp.allclose(v, tp.full((2, 4), 5.0))
    assert grp.hetero_stats()["transport"] == "native"
    liveness = grp.peer_liveness()
    assert liveness[0]["alive"] is True and liveness[1]["device"] == "mps"
    grp.check_health()

    # Non-hetero backend P2P tensor fallback check
    p2p_calls: list[tuple] = []

    class _FakeP2PDist:
        @staticmethod
        def send(t, dst=0, tag=0):
            p2p_calls.append(("send", dst, tag, float(t.sum().item())))

        @staticmethod
        def recv(t, src=0, tag=0):
            p2p_calls.append(("recv", src, tag))
            t.fill_(9.0)

        @staticmethod
        def barrier():
            p2p_calls.append(("barrier",))

    monkeypatch.setattr(collectives, "dist", _FakeP2PDist)
    grp_gloo = object.__new__(DistributedCollectiveGroup)
    grp_gloo.enabled = True
    grp_gloo.backend = "gloo"
    grp_gloo.rank = 0
    grp_gloo.world_size = 2
    grp_gloo.kv_send(tp.ones((2, 2)), tp.full((2, 2), 2.0), dst=1, tag=4, codec="int8")
    k_in, v_in = grp_gloo.kv_recv(tp.zeros((2, 2)), tp.zeros((2, 2)), src=1, tag=4)
    assert p2p_calls[0][:3] == ("send", 1, 60008)
    assert p2p_calls[1][:3] == ("send", 1, 60009)
    assert p2p_calls[2] == ("recv", 1, 60008)
    assert p2p_calls[3] == ("recv", 1, 60009)
    assert tp.allclose(k_in, tp.full((2, 2), 9.0))
    assert tp.allclose(v_in, tp.full((2, 2), 9.0))
    assert grp_gloo.peer_liveness()[1]["alive"] is True


def _hetero_live_worker(rank: int, world_size: int, init_method: str, out_q: mp.Queue) -> None:
    try:
        grp = DistributedCollectiveGroup(
            TPGroupConfig(
                rank=rank,
                world_size=world_size,
                init_method=init_method,
                backend="hetero",
                timeout_seconds=15.0,
            )
        )
        try:
            # 1. AllReduce
            t = tp.full((4, 8), float(rank + 1), dtype=tp.float32)
            grp.all_reduce(t)
            assert tp.allclose(t, tp.full((4, 8), 3.0))

            # 2. KV Send / Recv (delegates to dist.kv_send/kv_recv or P2P fallback)
            if rank == 0:
                k_src = tp.arange(32, dtype=tp.float16).reshape(4, 8)
                v_src = (tp.arange(32, dtype=tp.float16) * 0.5).reshape(4, 8)
                grp.kv_send(k_src, v_src, dst=1, tag=2, codec="off")
            else:
                k_dst = tp.zeros((4, 8), dtype=tp.float16)
                v_dst = tp.zeros((4, 8), dtype=tp.float16)
                grp.kv_recv(k_dst, v_dst, src=0, tag=2)
                assert tp.allclose(k_dst.float(), tp.arange(32, dtype=tp.float32).reshape(4, 8), atol=1e-2)
                assert tp.allclose(v_dst.float(), (tp.arange(32, dtype=tp.float32) * 0.5).reshape(4, 8), atol=1e-2)

            stats = grp.hetero_stats()
            assert stats is not None and "transport" in stats
            liveness = grp.peer_liveness()
            assert liveness[rank]["alive"] is True
            grp.check_health()
            out_q.put((rank, "ok", stats["transport"]))
        finally:
            grp.close()
    except BaseException as exc:  # pragma: no cover - surfaced via queue
        out_q.put((rank, "err", f"{type(exc).__name__}: {exc}"))


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_backend_available("hetero"),
    reason="TensorPlay hetero distributed backend is required",
)
def test_distributed_collective_group_hetero_live_two_rank_smoke(tmp_path: Path) -> None:
    store_file = tmp_path / "hetero_smoke_store"
    init_method = f"file://{store_file}"
    ctx = mp.get_context("spawn")
    out_q: mp.Queue = ctx.Queue()
    procs = [
        ctx.Process(target=_hetero_live_worker, args=(r, 2, init_method, out_q))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30.0)
        assert p.exitcode == 0, f"worker exited with {p.exitcode}"

    results = [out_q.get(timeout=5.0) for _ in range(2)]
    for rank, status, detail in results:
        assert status == "ok", f"rank {rank} failed: {detail}"
