# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Universal cross-vendor heterogeneous cluster profiling, planning & elasticity.

Orchestrates arbitrary mixed-accelerator fleets spanning NVIDIA CUDA, Apple
Silicon MPS, Ascend NPU, Hygon DCU, Moore Threads MUSA, AMD ROCm, and CPU while
delegating all wire collectives, KV-cache transfers, adaptive wire compression,
and health probes directly to Layer 0 ``tensorplay.distributed``
(``backend="hetero"``):

1. **Hardware Profiling & Link Matrix** (:class:`HeteroNodeProfile`,
   :class:`LinkMetrics`, :func:`profile_local_node`):
   detects the local accelerator family, usable VRAM (75% unified RAM on MPS;
   free VRAM minus safety headroom on discrete accelerators), executes a fast
   ``<200ms`` real TensorPlay GEMM TFLOPS and memory-bandwidth micro-benchmark
   (with deterministic hardware catalog fallback for dry-runs), and captures
   pairwise ``(rtt_ms, bw_mbps, interconnect_type)`` link matrices.
2. **Multi-Objective Heterogeneous Auto-Parallel Solver**
   (:func:`plan_hetero_cluster`):
   - **High-speed island clustering** (``>= 20 Gbps`` & ``< 1ms`` RTT across
     NVLink / HCCS / TB5 RDMA / RoCEv2) into intra-island TP groups.
   - **Joint compute + memory-bandwidth non-uniform PP allocation**
     (:func:`allocate_layers_joint_hetero`): exact min-max water-filling of
     ``max_i (layers_i * bytes_per_layer / bw_i + layers_i * flops_per_layer / tflops_i)``
     under strict ``usable_vram_i - kv_reserve_i`` capacity bounds.
   - **Automatic disaggregated prefill -> decode planning**
     (:class:`DisaggregatedPlan`, :func:`plan_disaggregated_prefill_decode`):
     detects compute-to-bandwidth asymmetry and scores dedicated prefill and
     decode pools with one-shot compressed KV handoff.
   - **1F1B micro-batch pipeline scheduling & executor**
     (:func:`build_1f1b_schedule`, :class:`PipelinedPPExecutor`): computes
     micro-batch count ``M >= ceil(2 * stage_rtt_ms / max_stage_compute_ms)``
     within stage VRAM activation budgets.
   - **Adaptive wire codec recommendation** (:func:`recommend_wire_codec`):
     ``"off"`` (``>= 500 MB/s``), ``"fp8"`` (``50..500 MB/s``), or ``"int8"``
     (``< 50 MB/s``).
3. **Elastic Fault Tolerance & Sub-Millisecond Live Rebalancing**
   (:class:`ElasticHeteroCoordinator`):
   tracks rank liveness via Layer 0 ``check_hetero_health`` (or an injectable
   probe), evicts failed/stalled ranks, and deterministically recomputes a
   feasible replacement plan in ``<1ms``.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
import inspect
import math
import os
import platform
import re
import socket
import time
from typing import Any, Callable, Mapping, Sequence

import tensorplay as tp
import tensorplay.distributed as dist

from megainfer.runtime.collectives import CollectiveError


class HeteroClusterError(CollectiveError):
    """Raised when heterogeneous cluster profiling, planning, or rebalancing fails."""


ACCELERATOR_FAMILIES: tuple[str, ...] = (
    "cuda",
    "mps",
    "npu",
    "dcu",
    "musa",
    "rocm",
    "metax",
    "corex",
    "mlu",
    "gcu",
    "vulkan",
    "cpu",
)

_ACCELERATOR_ALIASES: dict[str, str] = {
    "hip": "rocm",
    "ascend": "npu",
    "moore": "musa",
    "metal": "mps",
    "maca": "metax",
    "iluvatar": "corex",
    "ix": "corex",
    "cambricon": "mlu",
    "enflame": "gcu",
}

INTERCONNECT_TYPES: tuple[str, ...] = (
    "nvlink",
    "hccs",
    "tb5_rdma",
    "roce_ib",
    "ethernet_10g",
    "ethernet_1g",
    "wan_relay",
)

HIGH_SPEED_ISLAND_MIN_BW_GBPS = 20.0
HIGH_SPEED_ISLAND_MAX_RTT_MS = 1.0

WIRE_CODEC_OFF_MIN_MBYTES_S = 500.0
WIRE_CODEC_FP8_MIN_MBYTES_S = 50.0

_CODEC_WIRE_RATIO: dict[str, float] = {
    "off": 1.0,
    "fp8": 0.50,
    "int8": 130.0 / 256.0,  # 128 INT8 values + 2B FP16 scale per 128 FP16/BF16 elems
}

_DEFAULT_LINK_SPECS: dict[str, tuple[float, float]] = {
    # interconnect_type -> (default_rtt_ms, default_bw_mbps)
    "nvlink": (0.005, 3_600_000.0),
    "hccs": (0.008, 1_920_000.0),
    "tb5_rdma": (0.025, 80_000.0),
    "roce_ib": (0.015, 200_000.0),
    "ethernet_10g": (0.25, 10_000.0),
    "ethernet_1g": (0.60, 1_000.0),
    "wan_relay": (100.0, 100.0),
}


def normalize_accelerator(name: str) -> str:
    """Normalize accelerator family strings and vendor aliases."""
    raw = str(name or "cpu").split(":", 1)[0].strip().lower()
    norm = _ACCELERATOR_ALIASES.get(raw, raw)
    if norm not in ACCELERATOR_FAMILIES:
        raise HeteroClusterError(f"unsupported accelerator family {name!r}")
    return norm


# ---------------------------------------------------------------------------
# Hardware Performance Catalog (Deterministic Fallback for Dry-Runs)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AcceleratorSpec:
    """Baseline sustained memory bandwidth (GB/s) and FP16/BF16 TFLOPS."""

    family: str
    memory_bandwidth_gbps: float
    fp16_tflops: float


_CATALOG_ENTRIES: tuple[tuple[str, str, AcceleratorSpec], ...] = (
    # NVIDIA CUDA
    ("cuda", "b200", AcceleratorSpec("NVIDIA B200", 8000.0, 2250.0)),
    ("cuda", "h200", AcceleratorSpec("NVIDIA H200", 4800.0, 989.0)),
    ("cuda", "h100", AcceleratorSpec("NVIDIA H100", 3350.0, 989.0)),
    ("cuda", "h800", AcceleratorSpec("NVIDIA H800", 3350.0, 989.0)),
    ("cuda", "a100", AcceleratorSpec("NVIDIA A100", 2039.0, 312.0)),
    ("cuda", "a800", AcceleratorSpec("NVIDIA A800", 2039.0, 312.0)),
    ("cuda", "l40s", AcceleratorSpec("NVIDIA L40S", 864.0, 362.0)),
    ("cuda", "5090", AcceleratorSpec("NVIDIA RTX 5090", 1792.0, 419.0)),
    ("cuda", "4090", AcceleratorSpec("NVIDIA RTX 4090", 1008.0, 330.0)),
    ("cuda", "3090", AcceleratorSpec("NVIDIA RTX 3090", 936.0, 142.0)),
    ("cuda", "3080", AcceleratorSpec("NVIDIA RTX 3080", 760.0, 119.0)),
    ("cuda", "v100", AcceleratorSpec("NVIDIA V100", 900.0, 125.0)),
    ("cuda", "t4", AcceleratorSpec("NVIDIA T4", 300.0, 65.0)),
    # Apple Silicon MPS
    ("mps", "m6 ultra", AcceleratorSpec("Apple M6 Ultra", 1200.0, 140.0)),
    ("mps", "m6 max", AcceleratorSpec("Apple M6 Max", 680.0, 72.0)),
    ("mps", "m6 pro", AcceleratorSpec("Apple M6 Pro", 340.0, 36.0)),
    ("mps", "m6", AcceleratorSpec("Apple M6", 160.0, 18.0)),
    ("mps", "m5 ultra", AcceleratorSpec("Apple M5 Ultra", 1100.0, 120.0)),
    ("mps", "m5 max", AcceleratorSpec("Apple M5 Max", 614.0, 60.0)),
    ("mps", "m5 pro", AcceleratorSpec("Apple M5 Pro", 307.0, 30.0)),
    ("mps", "m5", AcceleratorSpec("Apple M5", 153.6, 15.0)),
    ("mps", "m4 ultra", AcceleratorSpec("Apple M4 Ultra", 1092.0, 88.0)),
    ("mps", "m4 max", AcceleratorSpec("Apple M4 Max", 546.0, 44.0)),
    ("mps", "m4 pro", AcceleratorSpec("Apple M4 Pro", 273.0, 22.0)),
    ("mps", "m4", AcceleratorSpec("Apple M4", 120.0, 11.0)),
    ("mps", "m3 ultra", AcceleratorSpec("Apple M3 Ultra", 819.0, 54.0)),
    ("mps", "m3 max", AcceleratorSpec("Apple M3 Max", 400.0, 27.0)),
    ("mps", "m3 pro", AcceleratorSpec("Apple M3 Pro", 150.0, 14.0)),
    ("mps", "m3", AcceleratorSpec("Apple M3", 100.0, 8.0)),
    ("mps", "m2 ultra", AcceleratorSpec("Apple M2 Ultra", 800.0, 46.0)),
    ("mps", "m2 max", AcceleratorSpec("Apple M2 Max", 400.0, 23.0)),
    ("mps", "m2 pro", AcceleratorSpec("Apple M2 Pro", 200.0, 11.5)),
    ("mps", "m2", AcceleratorSpec("Apple M2", 100.0, 6.8)),
    ("mps", "m1 ultra", AcceleratorSpec("Apple M1 Ultra", 800.0, 42.0)),
    ("mps", "m1 max", AcceleratorSpec("Apple M1 Max", 400.0, 20.8)),
    ("mps", "m1 pro", AcceleratorSpec("Apple M1 Pro", 200.0, 10.4)),
    ("mps", "m1", AcceleratorSpec("Apple M1", 68.25, 5.2)),
    # Ascend NPU
    ("npu", "910c", AcceleratorSpec("Ascend 910C", 3200.0, 800.0)),
    ("npu", "910b", AcceleratorSpec("Ascend 910B", 1600.0, 320.0)),
    ("npu", "910a", AcceleratorSpec("Ascend 910A", 1200.0, 256.0)),
    ("npu", "310p", AcceleratorSpec("Ascend 310P", 204.0, 70.0)),
    # Hygon DCU
    ("dcu", "k100", AcceleratorSpec("Hygon DCU K100-AI", 1600.0, 240.0)),
    ("dcu", "bw1000", AcceleratorSpec("Hygon DCU BW1000", 1600.0, 240.0)),
    ("dcu", "z100", AcceleratorSpec("Hygon DCU Z100", 1024.0, 98.0)),
    # Moore Threads MUSA
    ("musa", "s5000", AcceleratorSpec("MTT S5000", 1600.0, 256.0)),
    ("musa", "s4000", AcceleratorSpec("MTT S4000", 768.0, 100.0)),
    ("musa", "s3000", AcceleratorSpec("MTT S3000", 448.0, 60.0)),
    # AMD ROCm
    ("rocm", "mi325x", AcceleratorSpec("AMD MI325X", 6000.0, 1307.0)),
    ("rocm", "mi300x", AcceleratorSpec("AMD MI300X", 5300.0, 1307.0)),
    ("rocm", "mi250x", AcceleratorSpec("AMD MI250X", 3276.0, 383.0)),
    ("rocm", "7900", AcceleratorSpec("AMD RX 7900 XTX", 960.0, 123.0)),
    # MetaX (C550 / Mars X203)
    ("metax", "mars x203", AcceleratorSpec("MetaX C550 (Mars X203)", 1600.0, 240.0)),
    ("metax", "c550", AcceleratorSpec("MetaX C550", 1600.0, 240.0)),
    ("metax", "c500", AcceleratorSpec("MetaX C500", 1600.0, 200.0)),
    ("cuda", "mars x203", AcceleratorSpec("MetaX C550 (Mars X203)", 1600.0, 240.0)),
)

_FAMILY_FALLBACKS: dict[str, AcceleratorSpec] = {
    "cuda": AcceleratorSpec("CUDA GPU", 600.0, 100.0),
    "mps": AcceleratorSpec("Apple Silicon", 160.0, 16.0),
    "npu": AcceleratorSpec("Ascend NPU", 1200.0, 256.0),
    "dcu": AcceleratorSpec("Hygon DCU", 1024.0, 120.0),
    "musa": AcceleratorSpec("Moore Threads MUSA", 768.0, 100.0),
    "rocm": AcceleratorSpec("AMD ROCm GPU", 1600.0, 250.0),
    "metax": AcceleratorSpec("MetaX GPU", 1200.0, 160.0),
    "corex": AcceleratorSpec("CoreX GPU", 1024.0, 128.0),
    "mlu": AcceleratorSpec("Cambricon MLU", 1024.0, 128.0),
    "gcu": AcceleratorSpec("Enflame GCU", 1024.0, 128.0),
    "vulkan": AcceleratorSpec("Vulkan GPU", 256.0, 24.0),
    "cpu": AcceleratorSpec("Host CPU", 60.0, 1.5),
}


def estimate_accelerator_profile(
    accelerator: str,
    device_name: str = "",
) -> AcceleratorSpec:
    """Deterministic catalog lookup for memory bandwidth (GB/s) and FP16 TFLOPS."""
    accel = normalize_accelerator(accelerator)
    norm_name = re.sub(r"\s+", " ", str(device_name or "").strip().lower())
    if norm_name:
        for cat_accel, token, spec in _CATALOG_ENTRIES:
            if cat_accel == accel and token in norm_name:
                return spec
    return _FAMILY_FALLBACKS[accel]


# ---------------------------------------------------------------------------
# Link Matrix, Node Profiles & Live <200ms Micro-Profiler
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LinkMetrics:
    """Measured or configured point-to-point link metrics between two nodes."""

    rtt_ms: float
    bw_mbps: float
    interconnect_type: str = "ethernet_1g"

    def __post_init__(self) -> None:
        if self.rtt_ms < 0.0 or not math.isfinite(self.rtt_ms):
            raise HeteroClusterError(f"link rtt_ms must be non-negative finite, got {self.rtt_ms}")
        if self.bw_mbps <= 0.0 or not math.isfinite(self.bw_mbps):
            raise HeteroClusterError(f"link bw_mbps must be positive finite, got {self.bw_mbps}")
        if self.interconnect_type not in INTERCONNECT_TYPES:
            raise HeteroClusterError(
                f"unsupported interconnect_type {self.interconnect_type!r}; "
                f"expected one of {INTERCONNECT_TYPES}"
            )

    @property
    def bw_gbps(self) -> float:
        return float(self.bw_mbps) / 1000.0

    @property
    def bw_mbytes_per_s(self) -> float:
        return float(self.bw_mbps) / 8.0

    @property
    def is_high_speed_island_link(self) -> bool:
        return (
            self.bw_gbps >= HIGH_SPEED_ISLAND_MIN_BW_GBPS
            and self.rtt_ms < HIGH_SPEED_ISLAND_MAX_RTT_MS
        )

    @classmethod
    def from_interconnect(
        cls,
        interconnect_type: str,
        *,
        rtt_ms: float | None = None,
        bw_mbps: float | None = None,
    ) -> LinkMetrics:
        if interconnect_type not in _DEFAULT_LINK_SPECS:
            raise HeteroClusterError(f"unsupported interconnect_type {interconnect_type!r}")
        def_rtt, def_bw = _DEFAULT_LINK_SPECS[interconnect_type]
        return cls(
            rtt_ms=def_rtt if rtt_ms is None else float(rtt_ms),
            bw_mbps=def_bw if bw_mbps is None else float(bw_mbps),
            interconnect_type=interconnect_type,
        )


@dataclass(frozen=True, slots=True)
class HeteroNodeProfile:
    """Hardware capabilities and pairwise link observations for one cluster node."""

    node_id: str
    accelerator: str
    device_name: str
    total_vram_bytes: int
    usable_vram_bytes: int
    fp16_tflops: float
    memory_bandwidth_gbps: float
    host: str = "127.0.0.1"
    port: int = 29500
    device_index: int = 0
    rank: int = -1
    unified_memory: bool = False
    measured: bool = False
    profile_time_ms: float = 0.0
    peer_links: Mapping[str, LinkMetrics] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.node_id).strip():
            raise HeteroClusterError("node_id must be non-empty")
        object.__setattr__(self, "accelerator", normalize_accelerator(self.accelerator))
        if self.total_vram_bytes <= 0 or self.usable_vram_bytes <= 0:
            raise HeteroClusterError("node VRAM budgets must be positive")
        if self.usable_vram_bytes > self.total_vram_bytes:
            raise HeteroClusterError("usable_vram_bytes cannot exceed total_vram_bytes")
        if self.fp16_tflops <= 0.0 or not math.isfinite(self.fp16_tflops):
            raise HeteroClusterError("fp16_tflops must be positive finite")
        if self.memory_bandwidth_gbps <= 0.0 or not math.isfinite(self.memory_bandwidth_gbps):
            raise HeteroClusterError("memory_bandwidth_gbps must be positive finite")

    @property
    def compute_to_bw_ratio(self) -> float:
        """Arithmetic intensity ridge point in FLOPs / Byte."""
        return (float(self.fp16_tflops) * 1000.0) / float(self.memory_bandwidth_gbps)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _host_memory_bytes(default_bytes: int = 16 << 30) -> int:
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
        if page_size > 0 and phys_pages > 0:
            return page_size * phys_pages
    except (AttributeError, OSError, ValueError):
        pass
    return default_bytes


def _detect_local_accelerator(requested_device: str | None) -> tuple[str, int, str]:
    """Return ``(accelerator_family, device_index, runtime_device_str)``."""
    if requested_device:
        parts = str(requested_device).strip().lower().split(":", 1)
        accel = normalize_accelerator(parts[0])
        idx = int(parts[1]) if len(parts) == 2 and parts[1].isdigit() else 0
        dev_str = "cpu" if accel == "cpu" else (f"{accel}:{idx}" if accel != "mps" else "mps")
        return accel, idx, dev_str

    dcu_mod = getattr(tp, "dcu", None)
    if dcu_mod is not None and callable(getattr(dcu_mod, "is_available", None)) and dcu_mod.is_available():
        return "dcu", 0, "dcu:0"

    cuda_mod = getattr(tp, "cuda", None)
    if cuda_mod is not None and callable(getattr(cuda_mod, "is_available", None)) and cuda_mod.is_available():
        ver = getattr(tp, "version", None)
        if ver is not None and getattr(ver, "hip", None):
            return "rocm", 0, "cuda:0"
        return "cuda", 0, "cuda:0"

    mps_mod = getattr(tp, "mps", None)
    if mps_mod is not None and callable(getattr(mps_mod, "is_available", None)) and mps_mod.is_available():
        return "mps", 0, "mps"

    for family in ("npu", "musa", "rocm", "metax", "corex", "mlu", "gcu"):
        mod = getattr(tp, family, None)
        is_avail = getattr(mod, "is_available", None)
        if callable(is_avail) and is_avail():
            return family, 0, f"{family}:0"

    return "cpu", 0, "cpu"


def _sync_device(accelerator: str, dev_str: str) -> None:
    if accelerator == "cpu":
        return
    accel_mod = getattr(tp, "accelerator", None)
    sync_all = getattr(accel_mod, "synchronize", None)
    if callable(sync_all):
        try:
            sync_all(dev_str)
            return
        except TypeError:
            sync_all()
            return
    mod_name = "cuda" if accelerator in ("cuda", "rocm", "metax") else accelerator
    mod = getattr(tp, mod_name, None)
    sync = getattr(mod, "synchronize", None)
    if callable(sync):
        try:
            sync(dev_str)
        except TypeError:
            sync()


def _query_device_memory_and_name(
    accelerator: str,
    device_index: int,
    dev_str: str,
    *,
    mps_usable_fraction: float,
    discrete_headroom_fraction: float,
    min_discrete_headroom_bytes: int,
) -> tuple[str, int, int, bool]:
    """Return ``(device_name, total_vram_bytes, usable_vram_bytes, unified_memory)``."""
    host_mem = _host_memory_bytes()
    if accelerator == "cpu":
        name = platform.processor() or platform.machine() or "host-cpu"
        usable = max(1, int(host_mem * 0.70))
        return name, host_mem, usable, True

    if accelerator == "mps":
        name = platform.processor() or "Apple Silicon"
        usable = max(1, int(host_mem * mps_usable_fraction))
        mps_mod = getattr(tp, "mps", None)
        get_props = getattr(mps_mod, "get_device_properties", None)
        if callable(get_props):
            props = get_props()
            if isinstance(props, Mapping):
                if props.get("name"):
                    name = str(props["name"])
                rec = props.get("recommended_max_memory")
                if isinstance(rec, (int, float)) and rec > 0:
                    usable = min(usable, int(rec))
        return name, host_mem, max(1, min(host_mem, usable)), True

    # Discrete accelerators: cuda, npu, dcu, musa, rocm, ...
    mod_name = "cuda" if accelerator in ("cuda", "rocm", "metax") else accelerator
    mod = getattr(tp, mod_name, None)
    device_name = f"{accelerator}:{device_index}"
    get_name = getattr(mod, "get_device_name", None)
    if callable(get_name):
        try:
            device_name = str(get_name(dev_str))
        except TypeError:
            device_name = str(get_name(device_index))
    elif callable(getattr(mod, "get_device_properties", None)):
        props = mod.get_device_properties(device_index)
        if hasattr(props, "name"):
            device_name = str(props.name)

    free_bytes = host_mem
    total_bytes = host_mem
    mem_info = getattr(mod, "mem_get_info", None)
    if callable(mem_info):
        try:
            free_val, total_val = mem_info(dev_str)
        except TypeError:
            free_val, total_val = mem_info()
        free_bytes, total_bytes = int(free_val), int(total_val)

    headroom = max(
        int(min_discrete_headroom_bytes),
        int(total_bytes * discrete_headroom_fraction),
    )
    if free_bytes > headroom:
        usable = free_bytes - headroom
    else:
        usable = max(1, int(free_bytes * 0.85))
    return device_name, max(1, total_bytes), max(1, min(total_bytes, usable)), False


def _run_micro_benchmark(
    accelerator: str,
    dev_str: str,
    usable_vram_bytes: int,
    *,
    dtype_name: str,
    max_probe_ms: float,
) -> tuple[float, float]:
    """Run a fast (<200ms) real TensorPlay GEMM TFLOPS and bandwidth probe."""
    t_start = time.perf_counter()
    budget_s = max(0.02, float(max_probe_ms) / 1000.0)

    if accelerator == "cpu":
        dt = tp.float32
        mat_n = 256
        vec_elems = 1 * 1024 * 1024  # 4 MiB FP32 -> 8 MiB R+W
    else:
        dt = tp.bfloat16 if dtype_name == "bfloat16" else tp.float16
        mat_n = 2048 if usable_vram_bytes >= (2 << 30) else 1024
        vec_elems = 8 * 1024 * 1024 if usable_vram_bytes >= (2 << 30) else 2 * 1024 * 1024

    with tp.inference_mode():
        # 1. FP16/BF16 (or FP32 on CPU) GEMM TFLOPS micro-benchmark
        a = tp.randn((mat_n, mat_n), dtype=dt, device=dev_str)
        b = tp.randn((mat_n, mat_n), dtype=dt, device=dev_str)
        _ = tp.matmul(a, b)
        _sync_device(accelerator, dev_str)

        gemm_iters = 0
        gemm_t0 = time.perf_counter()
        gemm_deadline = t_start + budget_s * 0.55
        target_gemm_iters = 4 if accelerator != "cpu" else 3
        for _ in range(target_gemm_iters):
            _ = tp.matmul(a, b)
            gemm_iters += 1
            if time.perf_counter() >= gemm_deadline:
                break
        _sync_device(accelerator, dev_str)
        gemm_elapsed = max(1e-6, time.perf_counter() - gemm_t0)
        measured_tflops = (2.0 * (mat_n ** 3) * gemm_iters) / (gemm_elapsed * 1e12)

        # Free GEMM tensors before bandwidth probe to keep peak memory tiny.
        del a, b

        # 2. Device memory copy bandwidth micro-benchmark (read + write = 2x bytes)
        src = tp.randn((vec_elems,), dtype=dt, device=dev_str)
        dst = tp.empty_like(src)
        dst.copy_(src)
        _sync_device(accelerator, dev_str)

        bw_iters = 0
        bw_t0 = time.perf_counter()
        bw_deadline = t_start + budget_s * 0.92
        target_bw_iters = 5
        for _ in range(target_bw_iters):
            dst.copy_(src)
            bw_iters += 1
            if time.perf_counter() >= bw_deadline:
                break
        _sync_device(accelerator, dev_str)
        bw_elapsed = max(1e-6, time.perf_counter() - bw_t0)
        elem_bytes = int(src.element_size())
        measured_bw_gbps = (2.0 * vec_elems * elem_bytes * bw_iters) / (bw_elapsed * 1e9)
        del src, dst

    return float(measured_tflops), float(measured_bw_gbps)


def profile_local_node(
    *,
    node_id: str | None = None,
    device: str | None = None,
    host: str = "127.0.0.1",
    port: int = 29500,
    rank: int = -1,
    peer_links: Mapping[str, LinkMetrics] | None = None,
    measure: bool = True,
    max_probe_ms: float = 180.0,
    mps_usable_fraction: float = 0.75,
    discrete_headroom_fraction: float = 0.10,
    min_discrete_headroom_bytes: int = 512 << 20,
    dtype: str = "float16",
) -> HeteroNodeProfile:
    """Profile the local node's accelerator, VRAM, TFLOPS, and memory bandwidth.

    When ``measure=True``, executes a real ``<200ms`` TensorPlay GEMM and
    memory-bandwidth micro-benchmark on the active device; when ``measure=False``
    (dry-run / offline simulation), uses the deterministic hardware catalog.
    """
    t0 = time.perf_counter()
    resolved_id = node_id or socket.gethostname()
    accelerator, device_index, dev_str = _detect_local_accelerator(device)
    device_name, total_vram, usable_vram, unified = _query_device_memory_and_name(
        accelerator,
        device_index,
        dev_str,
        mps_usable_fraction=mps_usable_fraction,
        discrete_headroom_fraction=discrete_headroom_fraction,
        min_discrete_headroom_bytes=min_discrete_headroom_bytes,
    )
    catalog = estimate_accelerator_profile(accelerator, device_name)
    tflops = catalog.fp16_tflops
    bw_gbps = catalog.memory_bandwidth_gbps
    measured = False

    if measure:
        meas_tf, meas_bw = _run_micro_benchmark(
            accelerator,
            dev_str,
            usable_vram,
            dtype_name=dtype,
            max_probe_ms=max_probe_ms,
        )
        if math.isfinite(meas_tf) and meas_tf > 0.0 and math.isfinite(meas_bw) and meas_bw > 0.0:
            tflops = meas_tf
            bw_gbps = meas_bw
            measured = True

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return HeteroNodeProfile(
        node_id=resolved_id,
        accelerator=accelerator,
        device_name=device_name,
        total_vram_bytes=total_vram,
        usable_vram_bytes=usable_vram,
        fp16_tflops=tflops,
        memory_bandwidth_gbps=bw_gbps,
        host=host,
        port=int(port),
        device_index=device_index,
        rank=int(rank),
        unified_memory=unified,
        measured=measured,
        profile_time_ms=elapsed_ms,
        peer_links=dict(peer_links or {}),
    )


# ---------------------------------------------------------------------------
# Adaptive Wire Codec Recommendation
# ---------------------------------------------------------------------------


def recommend_wire_codec(
    *,
    bw_mbps: float | None = None,
    bw_mbytes_per_s: float | None = None,
) -> str:
    """Recommend Layer 0 wire compression codec from sustained link bandwidth.

    - ``"off"``  for ``>= 500 MB/s`` (``>= 4000 Mbps``, e.g. 10GbE / TB5 / RoCE / NVLink)
    - ``"fp8"``  for ``50..500 MB/s`` (``400..4000 Mbps``, e.g. clean 1GbE / 2.5GbE)
    - ``"int8"`` for ``< 50 MB/s`` (``< 400 Mbps``, e.g. WAN relay or congested 1GbE)
    """
    if bw_mbytes_per_s is None:
        if bw_mbps is None or bw_mbps <= 0.0 or not math.isfinite(bw_mbps):
            raise HeteroClusterError("positive finite bw_mbps or bw_mbytes_per_s is required")
        bw_mbytes_per_s = float(bw_mbps) / 8.0
    elif bw_mbytes_per_s <= 0.0 or not math.isfinite(bw_mbytes_per_s):
        raise HeteroClusterError("bw_mbytes_per_s must be positive finite")

    if bw_mbytes_per_s >= WIRE_CODEC_OFF_MIN_MBYTES_S:
        return "off"
    if bw_mbytes_per_s >= WIRE_CODEC_FP8_MIN_MBYTES_S:
        return "fp8"
    return "int8"


def apply_wire_codec_to_layer0(codec: str, group: Any = None) -> bool:
    """Push a recommended wire codec directly into Layer 0 ``tensorplay.distributed``."""
    if codec not in ("off", "fp8", "int8", "auto"):
        raise HeteroClusterError(f"unsupported wire codec {codec!r}")
    setter = getattr(dist, "set_hetero_wire_compress", None)
    if not callable(setter):
        return False
    if group is None:
        setter(codec)
    else:
        setter(codec, group=group)
    return True


# ---------------------------------------------------------------------------
# Model Spec & Plan Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class HeteroModelSpec:
    """Model architecture and workload profile for heterogeneous planning."""

    num_layers: int
    hidden_size: int
    num_attention_heads: int
    num_kv_heads: int
    model_weight_bytes: int
    intermediate_size: int = 0
    vocab_size: int = 32000
    dtype_bytes: int = 2
    embed_lm_head_bytes: int = 0
    prompt_len: int = 1024
    gen_len: int = 256
    batch_size: int = 1
    kv_reserve_bytes_per_node: int = 2 << 30

    def __post_init__(self) -> None:
        if self.num_layers <= 0:
            raise HeteroClusterError("num_layers must be positive")
        if self.hidden_size <= 0 or self.num_attention_heads <= 0 or self.num_kv_heads <= 0:
            raise HeteroClusterError("model attention dimensions must be positive")
        if self.model_weight_bytes <= 0:
            raise HeteroClusterError("model_weight_bytes must be positive")
        if self.dtype_bytes <= 0 or self.batch_size <= 0:
            raise HeteroClusterError("dtype_bytes and batch_size must be positive")
        if self.intermediate_size <= 0:
            object.__setattr__(self, "intermediate_size", self.hidden_size * 4)

    @property
    def head_dim(self) -> int:
        return max(1, self.hidden_size // self.num_attention_heads)

    @property
    def non_embed_weight_bytes(self) -> int:
        return max(1, self.model_weight_bytes - self.embed_lm_head_bytes)

    @property
    def bytes_per_layer(self) -> float:
        return float(self.non_embed_weight_bytes) / float(self.num_layers)

    @property
    def flops_per_token_per_layer(self) -> float:
        """Dense transformer FLOPs per token per layer (GQA + SwiGLU)."""
        h = float(self.hidden_size)
        kv_dim = float(self.num_kv_heads * self.head_dim)
        inter = float(self.intermediate_size)
        # Q (H->H) + K,V (H->kv_dim each) + O (H->H) + MLP gate/up/down (3*H*I), 2 FLOPs/MAC
        return 2.0 * (2.0 * h * h + 2.0 * h * kv_dim + 3.0 * h * inter)

    @property
    def amortized_flops_per_layer(self) -> float:
        """Effective per-layer compute FLOPs per decode step (including amortized prefill)."""
        tokens_per_step = (
            float(self.prompt_len + max(1, self.gen_len)) / float(max(1, self.gen_len))
        ) * float(self.batch_size)
        return tokens_per_step * self.flops_per_token_per_layer

    @property
    def kv_bytes_per_token_per_layer(self) -> int:
        return 2 * self.num_kv_heads * self.head_dim * self.dtype_bytes

    def kv_cache_bytes_for_seq(self, seq_len: int, batch_size: int = 1) -> int:
        return self.num_layers * self.kv_bytes_per_token_per_layer * max(1, seq_len) * max(1, batch_size)

    @property
    def activation_bytes_per_token(self) -> int:
        return self.hidden_size * self.dtype_bytes


@dataclass(frozen=True, slots=True)
class IslandCluster:
    """High-speed interconnect island (``>= 20 Gbps`` & ``< 1ms`` RTT)."""

    island_id: str
    node_ids: tuple[str, ...]
    min_internal_bw_gbps: float
    max_internal_rtt_ms: float
    interconnect_type: str
    tp_degree: int


@dataclass(frozen=True, slots=True)
class HeteroStagePlacement:
    """Frozen placement assignment for one rank in a heterogeneous cluster."""

    rank: int
    node_id: str
    accelerator: str
    island_id: str
    role: str  # "unified" | "prefill" | "decode"
    tp_rank: int
    tp_size: int
    pp_rank: int
    pp_size: int
    layer_start: int
    layer_end: int
    estimated_weight_bytes: int
    estimated_kv_budget_bytes: int
    estimated_stage_latency_ms: float
    outgoing_codec: str = "off"

    @property
    def num_layers(self) -> int:
        return self.layer_end - self.layer_start


@dataclass(frozen=True, slots=True)
class DisaggregatedPlan:
    """Disaggregated Prefill -> Decode cluster plan with speedup analysis."""

    recommended: bool
    reason: str
    prefill_node_ids: tuple[str, ...]
    decode_node_ids: tuple[str, ...]
    prefill_placements: tuple[HeteroStagePlacement, ...]
    decode_placements: tuple[HeteroStagePlacement, ...]
    kv_transfer_codec: str
    kv_transfer_bytes_raw: int
    kv_transfer_bytes_wire: int
    kv_transfer_ms: float
    estimated_ttft_ms: float
    estimated_tpot_ms: float
    baseline_ttft_ms: float
    baseline_tpot_ms: float
    ttft_speedup: float
    tpot_speedup: float


@dataclass(frozen=True, slots=True)
class MicroBatchStep:
    """One micro-batch execution step on a single pipeline stage."""

    step_idx: int
    stage_rank: int
    micro_batch_id: int
    phase: str  # "warmup" | "steady_1f1b" | "cooldown"
    recv_from: int | None
    send_to: int | None


@dataclass(frozen=True, slots=True)
class Pipeline1F1BSchedule:
    """1F1B micro-batch schedule sized to hide inter-stage RTT within VRAM."""

    num_stages: int
    num_micro_batches: int
    min_micro_batches_for_rtt: int
    max_micro_batches_for_vram: int
    stage_rtt_ms: float
    max_stage_compute_ms: float
    estimated_bubble_fraction: float
    estimated_throughput_gain: float
    stage_schedules: tuple[tuple[MicroBatchStep, ...], ...]


@dataclass(frozen=True, slots=True)
class HeteroClusterPlan:
    """Complete multi-objective heterogeneous cluster orchestration plan."""

    strategy: str  # "tp" | "pp" | "hybrid" | "disaggregated"
    world_size: int
    tp_size: int
    pp_size: int
    total_layers: int
    model_weight_bytes: int
    islands: tuple[IslandCluster, ...]
    placements: tuple[HeteroStagePlacement, ...]
    stage_wire_codecs: tuple[str, ...]
    recommended_wire_codec: str
    schedule_1f1b: Pipeline1F1BSchedule
    disaggregated_plan: DisaggregatedPlan | None
    estimated_prefill_ttft_ms: float
    estimated_decode_tpot_ms: float
    estimated_stage_latency_ms: float
    estimated_comm_ms_per_token: float
    bottleneck_node_id: str
    planning_time_us: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Link Lookup & High-Speed Island Clustering
# ---------------------------------------------------------------------------


def _lookup_link(
    node_a: HeteroNodeProfile,
    node_b: HeteroNodeProfile,
    link_matrix: Mapping[tuple[str, str], LinkMetrics] | None = None,
) -> LinkMetrics:
    """Resolve pairwise LinkMetrics between two nodes (symmetric lookup)."""
    if node_a.node_id == node_b.node_id:
        return LinkMetrics.from_interconnect("nvlink")
    if link_matrix is not None:
        direct = link_matrix.get((node_a.node_id, node_b.node_id))
        if direct is not None:
            return direct
        rev = link_matrix.get((node_b.node_id, node_a.node_id))
        if rev is not None:
            return rev
    if node_b.node_id in node_a.peer_links:
        return node_a.peer_links[node_b.node_id]
    if node_a.node_id in node_b.peer_links:
        return node_b.peer_links[node_a.node_id]
    # Conservative default when no link measurement was supplied.
    return LinkMetrics.from_interconnect("ethernet_1g")


def cluster_high_speed_islands(
    nodes: Sequence[HeteroNodeProfile],
    link_matrix: Mapping[tuple[str, str], LinkMetrics] | None = None,
    *,
    min_bw_gbps: float = HIGH_SPEED_ISLAND_MIN_BW_GBPS,
    max_rtt_ms: float = HIGH_SPEED_ISLAND_MAX_RTT_MS,
) -> tuple[IslandCluster, ...]:
    """Group nodes connected by ``>= 20 Gbps`` & ``< 1ms`` RTT into TP islands."""
    n = len(nodes)
    if n == 0:
        raise HeteroClusterError("cannot cluster an empty node list")
    visited = [False] * n
    islands: list[IslandCluster] = []

    for start in range(n):
        if visited[start]:
            continue
        comp_indices: list[int] = []
        queue = [start]
        visited[start] = True
        while queue:
            cur = queue.pop(0)
            comp_indices.append(cur)
            for nxt in range(n):
                if visited[nxt]:
                    continue
                link = _lookup_link(nodes[cur], nodes[nxt], link_matrix)
                if link.bw_gbps >= min_bw_gbps and link.rtt_ms < max_rtt_ms:
                    visited[nxt] = True
                    queue.append(nxt)
        comp_indices.sort()
        comp_nodes = [nodes[i] for i in comp_indices]
        if len(comp_nodes) == 1:
            islands.append(
                IslandCluster(
                    island_id=f"island-{len(islands)}",
                    node_ids=(comp_nodes[0].node_id,),
                    min_internal_bw_gbps=float("inf"),
                    max_internal_rtt_ms=0.0,
                    interconnect_type="local",
                    tp_degree=1,
                )
            )
            continue

        min_bw = float("inf")
        max_rtt = 0.0
        interconnect = "roce_ib"
        for i in range(len(comp_nodes)):
            for j in range(i + 1, len(comp_nodes)):
                lk = _lookup_link(comp_nodes[i], comp_nodes[j], link_matrix)
                if lk.bw_gbps < min_bw:
                    min_bw = lk.bw_gbps
                    interconnect = lk.interconnect_type
                if lk.rtt_ms > max_rtt:
                    max_rtt = lk.rtt_ms
        islands.append(
            IslandCluster(
                island_id=f"island-{len(islands)}",
                node_ids=tuple(nd.node_id for nd in comp_nodes),
                min_internal_bw_gbps=min_bw,
                max_internal_rtt_ms=max_rtt,
                interconnect_type=interconnect,
                tp_degree=len(comp_nodes),
            )
        )
    return tuple(islands)


# ---------------------------------------------------------------------------
# Joint Compute + Bandwidth Non-Uniform PP Layer Solver
# ---------------------------------------------------------------------------


def stage_layer_latency_ms(
    *,
    num_layers: int,
    bytes_per_layer: float,
    flops_per_layer: float,
    bw_gbps: float,
    tflops: float,
) -> float:
    """Compute stage latency (ms): ``L * (bytes/bw + flops/tflops)``."""
    bw_s = float(bytes_per_layer) / (float(bw_gbps) * 1e9)
    comp_s = float(flops_per_layer) / (float(tflops) * 1e12)
    return float(num_layers) * (bw_s + comp_s) * 1000.0


def allocate_layers_joint_hetero(
    num_layers: int,
    memory_budgets: Sequence[int],
    bandwidths_gbps: Sequence[float],
    tflops_list: Sequence[float],
    bytes_per_layer: float,
    flops_per_layer: float,
    *,
    extra_stage_bytes: Sequence[int] | None = None,
) -> tuple[int, ...]:
    """Optimal min-max water-filling for joint compute + bandwidth PP allocation.

    Minimizes ``max_i (L_i * bytes_per_layer / bw_i + L_i * flops_per_layer / tflops_i)``
    subject to strict per-stage feasibility ``L_i * bytes_per_layer + extra_i <= memory_budgets[i]``
    and ``L_i >= 1``. Raises :class:`HeteroClusterError` when the cluster cannot
    fit the model within usable VRAM budgets.
    """
    stages = len(memory_budgets)
    if stages <= 0 or len(bandwidths_gbps) != stages or len(tflops_list) != stages:
        raise HeteroClusterError(
            "memory_budgets, bandwidths_gbps, and tflops_list must have equal non-zero length"
        )
    if num_layers < stages:
        raise HeteroClusterError(
            f"cannot distribute {num_layers} layers across {stages} pipeline stages"
        )
    if any(bw <= 0.0 for bw in bandwidths_gbps) or any(tf <= 0.0 for tf in tflops_list):
        raise HeteroClusterError("stage bandwidths and TFLOPS must be positive")
    if bytes_per_layer <= 0.0 or flops_per_layer < 0.0:
        raise HeteroClusterError("bytes_per_layer must be positive and flops_per_layer non-negative")

    extras = list(extra_stage_bytes) if extra_stage_bytes is not None else [0] * stages
    if len(extras) != stages:
        raise HeteroClusterError("extra_stage_bytes length must match number of stages")

    layer_sz = float(bytes_per_layer)
    effective_mem = [int(memory_budgets[i]) - int(extras[i]) for i in range(stages)]
    max_cap = [int(math.floor(float(m) / layer_sz)) if m > 0 else 0 for m in effective_mem]

    if stages == 1:
        if max_cap[0] < num_layers:
            required = int(math.ceil(num_layers * layer_sz)) + extras[0]
            raise HeteroClusterError(
                f"insufficient VRAM on single stage: need {required} B, "
                f"available weight budget {memory_budgets[0]} B"
            )
        return (num_layers,)

    if any(cap < 1 for cap in max_cap):
        deficit_stages = [i for i, cap in enumerate(max_cap) if cap < 1]
        raise HeteroClusterError(
            f"stages {deficit_stages} lack VRAM for even 1 layer "
            f"(bytes_per_layer={int(math.ceil(layer_sz))} B)"
        )
    if sum(max_cap) < num_layers:
        required = int(math.ceil(num_layers * layer_sz)) + sum(extras)
        avail = sum(max(0, m) for m in memory_budgets)
        raise HeteroClusterError(
            f"cluster aggregate feasible VRAM cannot fit {num_layers} layers: "
            f"max_feasible_layers={sum(max_cap)} < {num_layers} "
            f"(required ~{required} B vs available {avail} B)"
        )

    unit_cost_ms = [
        stage_layer_latency_ms(
            num_layers=1,
            bytes_per_layer=layer_sz,
            flops_per_layer=flops_per_layer,
            bw_gbps=bandwidths_gbps[i],
            tflops=tflops_list[i],
        )
        for i in range(stages)
    ]

    counts = [1] * stages
    remaining = num_layers - stages
    for _ in range(remaining):
        best_idx = -1
        best_cost = float("inf")
        best_headroom = -1.0
        for idx in range(stages):
            if counts[idx] >= max_cap[idx]:
                continue
            projected = (counts[idx] + 1) * unit_cost_ms[idx]
            headroom = float(effective_mem[idx]) - (counts[idx] + 1) * layer_sz
            if projected < best_cost - 1e-12 or (
                abs(projected - best_cost) <= 1e-12 and headroom > best_headroom
            ):
                best_cost = projected
                best_headroom = headroom
                best_idx = idx
        if best_idx < 0:
            raise HeteroClusterError("insufficient aggregate VRAM capacity for remaining layers")
        counts[best_idx] += 1
    return tuple(counts)


# ---------------------------------------------------------------------------
# 1F1B Micro-Batch Pipeline Schedule & Pipelined Executor
# ---------------------------------------------------------------------------


def build_1f1b_schedule(
    *,
    num_stages: int,
    stage_rtt_ms: float,
    max_stage_compute_ms: float,
    activation_bytes_per_micro_batch: int,
    min_stage_activation_budget_bytes: int,
    max_micro_batches: int = 512,
) -> Pipeline1F1BSchedule:
    """Compute optimal 1F1B micro-batch count ``M`` to hide inter-stage RTT.

    Guarantees ``M >= ceil(2 * stage_rtt_ms / max_stage_compute_ms)`` whenever
    stage VRAM activation budget permits, and builds deterministic per-stage
    warmup / steady_1f1b / cooldown execution steps.
    """
    if num_stages <= 0:
        raise HeteroClusterError("num_stages must be positive")
    if stage_rtt_ms < 0.0 or max_stage_compute_ms <= 0.0:
        raise HeteroClusterError("stage_rtt_ms must be >= 0 and max_stage_compute_ms > 0")
    if activation_bytes_per_micro_batch <= 0:
        raise HeteroClusterError("activation_bytes_per_micro_batch must be positive")
    if max_micro_batches <= 0:
        raise HeteroClusterError("max_micro_batches must be positive")

    if num_stages == 1:
        step = MicroBatchStep(
            step_idx=0,
            stage_rank=0,
            micro_batch_id=0,
            phase="steady_1f1b",
            recv_from=None,
            send_to=None,
        )
        return Pipeline1F1BSchedule(
            num_stages=1,
            num_micro_batches=1,
            min_micro_batches_for_rtt=1,
            max_micro_batches_for_vram=max(
                1, min_stage_activation_budget_bytes // activation_bytes_per_micro_batch
            ),
            stage_rtt_ms=float(stage_rtt_ms),
            max_stage_compute_ms=float(max_stage_compute_ms),
            estimated_bubble_fraction=0.0,
            estimated_throughput_gain=1.0,
            stage_schedules=((step,),),
        )

    min_m_rtt = max(
        1,
        int(math.ceil((2.0 * float(stage_rtt_ms)) / float(max_stage_compute_ms))),
    )
    max_m_vram = max(
        1,
        int(min_stage_activation_budget_bytes) // int(activation_bytes_per_micro_batch),
    )
    target_m = max(num_stages, min_m_rtt)
    chosen_m = max(1, min(target_m, max_m_vram, int(max_micro_batches)))

    # Pipeline fill + RTT overhead amortized across M micro-batches.
    fill_ms = float(num_stages - 1) * (float(max_stage_compute_ms) + float(stage_rtt_ms))
    total_pipelined_ms = float(chosen_m) * float(max_stage_compute_ms) + fill_ms
    bubble_fraction = fill_ms / max(1e-6, total_pipelined_ms)
    single_mb_ms = float(num_stages) * float(max_stage_compute_ms) + float(num_stages - 1) * float(
        stage_rtt_ms
    )
    throughput_gain = single_mb_ms / (total_pipelined_ms / float(chosen_m))

    all_stages: list[tuple[MicroBatchStep, ...]] = []
    for s in range(num_stages):
        warmup_count = min(chosen_m, num_stages - 1 - s)
        cooldown_start = max(warmup_count, chosen_m - (num_stages - 1 - s))
        steps: list[MicroBatchStep] = []
        for m in range(chosen_m):
            if m < warmup_count:
                phase = "warmup"
            elif m >= cooldown_start and warmup_count > 0:
                phase = "cooldown"
            else:
                phase = "steady_1f1b"
            steps.append(
                MicroBatchStep(
                    step_idx=m,
                    stage_rank=s,
                    micro_batch_id=m,
                    phase=phase,
                    recv_from=s - 1 if s > 0 else None,
                    send_to=s + 1 if s < num_stages - 1 else None,
                )
            )
        all_stages.append(tuple(steps))

    return Pipeline1F1BSchedule(
        num_stages=num_stages,
        num_micro_batches=chosen_m,
        min_micro_batches_for_rtt=min_m_rtt,
        max_micro_batches_for_vram=max_m_vram,
        stage_rtt_ms=float(stage_rtt_ms),
        max_stage_compute_ms=float(max_stage_compute_ms),
        estimated_bubble_fraction=bubble_fraction,
        estimated_throughput_gain=throughput_gain,
        stage_schedules=tuple(all_stages),
    )


@dataclass(slots=True)
class PipelinedPPStats:
    """Execution telemetry for :class:`PipelinedPPExecutor`."""

    micro_batches_executed: int = 0
    compute_time_ms: float = 0.0
    comm_time_ms: float = 0.0
    wall_time_ms: float = 0.0


class PipelinedPPExecutor:
    """Execute ``M`` micro-batches over a pipeline stage via Layer 0 P2P.

    Delegates every wire send/recv directly to the supplied collective group
    (``send_activation`` / ``recv_activation_into``) using per-micro-batch tags
    and optional background send overlap so high-RTT WAN/Ethernet links stay
    saturated with in-flight micro-batches.
    """

    def __init__(
        self,
        *,
        stage_rank: int,
        pp_size: int,
        collective: Any,
        stage_fn: Callable[..., Any],
        base_tag: int = 1000,
        overlap_send: bool = True,
    ) -> None:
        if pp_size <= 0 or not 0 <= stage_rank < pp_size:
            raise HeteroClusterError(
                f"invalid stage_rank={stage_rank} for pp_size={pp_size}"
            )
        self.stage_rank = int(stage_rank)
        self.pp_size = int(pp_size)
        self.collective = collective
        self._stage_fn = stage_fn
        self._base_tag = int(base_tag)
        self._overlap_send = bool(overlap_send)
        self.stats = PipelinedPPStats()

        params = inspect.signature(stage_fn).parameters
        positional = [
            p
            for p in params.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        self._accepts_mb_idx = len(positional) >= 2

    def _invoke_stage(self, tensor: Any, mb_idx: int) -> Any:
        if self._accepts_mb_idx:
            return self._stage_fn(tensor, mb_idx)
        return self._stage_fn(tensor)

    def run_micro_batches(
        self,
        buffers: Sequence[Any],
        *,
        schedule: Pipeline1F1BSchedule | None = None,
    ) -> list[Any]:
        """Run ``M`` micro-batches through this stage.

        - Stage 0 receives ``M`` input tensors and forwards activations to stage 1.
        - Middle stages receive into ``M`` pre-allocated buffers from ``stage-1``
          and forward activations to ``stage+1``.
        - Last stage receives into ``M`` pre-allocated buffers from ``stage-1``
          and returns the list of ``M`` final outputs.
        """
        if not buffers:
            return []
        if schedule is not None and schedule.num_stages != self.pp_size:
            raise HeteroClusterError(
                f"schedule num_stages ({schedule.num_stages}) != pp_size ({self.pp_size})"
            )

        t_wall0 = time.perf_counter()
        is_first = self.stage_rank == 0
        is_last = self.stage_rank == self.pp_size - 1
        outputs: list[Any] = []
        pending_sends: list[Future[float]] = []

        use_send_thread = self._overlap_send and not is_last and len(buffers) > 1
        send_pool = ThreadPoolExecutor(max_workers=1) if use_send_thread else None

        def _timed_send(tensor: Any, dst: int, tag: int) -> float:
            tc0 = time.perf_counter()
            self.collective.send_activation(tensor, dst=dst, tag=tag)
            return (time.perf_counter() - tc0) * 1000.0

        try:
            for mb_idx, buf in enumerate(buffers):
                tag = self._base_tag + mb_idx
                if is_first:
                    stage_in = buf
                else:
                    tc0 = time.perf_counter()
                    stage_in = self.collective.recv_activation_into(
                        buf, src=self.stage_rank - 1, tag=tag
                    )
                    self.stats.comm_time_ms += (time.perf_counter() - tc0) * 1000.0

                t_comp0 = time.perf_counter()
                stage_out = self._invoke_stage(stage_in, mb_idx)
                self.stats.compute_time_ms += (time.perf_counter() - t_comp0) * 1000.0
                outputs.append(stage_out)

                if not is_last:
                    if send_pool is not None:
                        pending_sends.append(
                            send_pool.submit(_timed_send, stage_out, self.stage_rank + 1, tag)
                        )
                    else:
                        self.stats.comm_time_ms += _timed_send(
                            stage_out, self.stage_rank + 1, tag
                        )

            for fut in pending_sends:
                self.stats.comm_time_ms += fut.result()
        finally:
            if send_pool is not None:
                send_pool.shutdown(wait=True)

        self.stats.micro_batches_executed += len(buffers)
        self.stats.wall_time_ms += (time.perf_counter() - t_wall0) * 1000.0
        return outputs


# ---------------------------------------------------------------------------
# Internal Performance Estimators & Disaggregated Prefill -> Decode Planner
# ---------------------------------------------------------------------------


def _cross_pool_transfer_metrics(
    pre_pool: Sequence[HeteroNodeProfile],
    dec_pool: Sequence[HeteroNodeProfile],
    link_matrix: Mapping[tuple[str, str], LinkMetrics] | None,
) -> tuple[float, float, float]:
    """Return ``(max_rtt_ms, aggregate_bw_mbps, per_link_min_bw_mbps)`` across disjoint pairs.

    When both pools use TP/PP with multiple ranks, rank pairs transfer their
    sharded KV slices concurrently across independent NIC/fabric links.
    """
    pairs = min(len(pre_pool), len(dec_pool))
    if pairs <= 1:
        lk = _stage_link(pre_pool, dec_pool, link_matrix)
        return lk.rtt_ms, lk.bw_mbps, lk.bw_mbps

    # Greedy maximum-weight disjoint matching across (pre_i, dec_j)
    candidates: list[tuple[float, float, int, int]] = []
    for i, a in enumerate(pre_pool):
        for j, b in enumerate(dec_pool):
            lk = _lookup_link(a, b, link_matrix)
            candidates.append((lk.bw_mbps, -lk.rtt_ms, i, j))
    candidates.sort(reverse=True)

    used_pre: set[int] = set()
    used_dec: set[int] = set()
    agg_bw = 0.0
    min_bw = float("inf")
    max_rtt = 0.0
    for bw_mbps, neg_rtt, i, j in candidates:
        if i in used_pre or j in used_dec:
            continue
        used_pre.add(i)
        used_dec.add(j)
        agg_bw += bw_mbps
        min_bw = min(min_bw, bw_mbps)
        max_rtt = max(max_rtt, -neg_rtt)
        if len(used_pre) == pairs:
            break
    return max_rtt, agg_bw, min_bw


def _stage_link(
    stage_a: Sequence[HeteroNodeProfile],
    stage_b: Sequence[HeteroNodeProfile],
    link_matrix: Mapping[tuple[str, str], LinkMetrics] | None,
) -> LinkMetrics:
    """Select the P2P handoff link between two adjacent pipeline stages."""
    best: LinkMetrics | None = None
    for a in stage_a:
        for b in stage_b:
            lk = _lookup_link(a, b, link_matrix)
            if best is None or lk.bw_mbps > best.bw_mbps or (
                lk.bw_mbps == best.bw_mbps and lk.rtt_ms < best.rtt_ms
            ):
                best = lk
    assert best is not None
    return best


def _estimate_pool_times(
    pool_nodes: Sequence[HeteroNodeProfile],
    placements: Sequence[HeteroStagePlacement],
    model: HeteroModelSpec,
    link_matrix: Mapping[tuple[str, str], LinkMetrics] | None,
) -> tuple[float, float, float, str]:
    """Return ``(prefill_ttft_ms, decode_tpot_ms, comm_ms_per_token, bottleneck_node_id)``."""
    node_map = {n.node_id: n for n in pool_nodes}
    stages: dict[int, list[HeteroStagePlacement]] = {}
    for p in placements:
        stages.setdefault(p.pp_rank, []).append(p)

    ordered_pp = sorted(stages)
    prefill_flops_per_layer = float(model.prompt_len * model.batch_size) * model.flops_per_token_per_layer
    decode_flops_per_layer = float(model.batch_size) * model.flops_per_token_per_layer

    total_prefill_ms = 0.0
    total_decode_ms = 0.0
    total_comm_decode_ms = 0.0
    worst_stage_ms = -1.0
    bottleneck = placements[0].node_id

    for pp_idx in ordered_pp:
        members = stages[pp_idx]
        tp_sz = members[0].tp_size
        n_layers = members[0].num_layers

        # Intra-stage TP AllReduce cost (2 syncs/layer)
        tp_decode_comm_ms = 0.0
        tp_prefill_comm_ms = 0.0
        if tp_sz > 1:
            max_rtt = 0.0
            min_bw_mbps = float("inf")
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    lk = _lookup_link(node_map[members[i].node_id], node_map[members[j].node_id], link_matrix)
                    max_rtt = max(max_rtt, lk.rtt_ms)
                    min_bw_mbps = min(min_bw_mbps, lk.bw_mbps)
            bw_bytes_s = max(1.0, (min_bw_mbps * 1e6) / 8.0)
            dec_bytes = float(model.batch_size * model.activation_bytes_per_token)
            pre_bytes = float(model.prompt_len * model.batch_size * model.activation_bytes_per_token)
            ring_factor = 2.0 * float(tp_sz - 1) / float(tp_sz)
            tp_decode_comm_ms = 2.0 * n_layers * (max_rtt + (ring_factor * dec_bytes / bw_bytes_s) * 1000.0)
            tp_prefill_comm_ms = 2.0 * n_layers * (max_rtt + (ring_factor * pre_bytes / bw_bytes_s) * 1000.0)

        stage_prefill = 0.0
        stage_decode = 0.0
        stage_bn = members[0].node_id
        for m in members:
            nd = node_map[m.node_id]
            w_bytes = float(m.estimated_weight_bytes)
            # Prefill reads weights once + executes prompt_len * batch_size FLOPs / tp_sz
            pre_ms = (
                w_bytes / (nd.memory_bandwidth_gbps * 1e9)
                + (n_layers * prefill_flops_per_layer / float(tp_sz)) / (nd.fp16_tflops * 1e12)
            ) * 1000.0
            # Decode streams weights once per token + executes batch_size FLOPs / tp_sz
            dec_ms = (
                w_bytes / (nd.memory_bandwidth_gbps * 1e9)
                + (n_layers * decode_flops_per_layer / float(tp_sz)) / (nd.fp16_tflops * 1e12)
            ) * 1000.0
            if pre_ms > stage_prefill:
                stage_prefill = pre_ms
            if dec_ms > stage_decode:
                stage_decode = dec_ms
                stage_bn = m.node_id

        total_prefill_ms += stage_prefill + tp_prefill_comm_ms
        total_decode_ms += stage_decode + tp_decode_comm_ms
        total_comm_decode_ms += tp_decode_comm_ms
        if stage_decode + tp_decode_comm_ms > worst_stage_ms:
            worst_stage_ms = stage_decode + tp_decode_comm_ms
            bottleneck = stage_bn

    # Inter-stage P2P activation hops
    for idx in range(len(ordered_pp) - 1):
        src_nodes = [node_map[m.node_id] for m in stages[ordered_pp[idx]]]
        dst_nodes = [node_map[m.node_id] for m in stages[ordered_pp[idx + 1]]]
        lk = _stage_link(src_nodes, dst_nodes, link_matrix)
        codec = recommend_wire_codec(bw_mbps=lk.bw_mbps)
        ratio = _CODEC_WIRE_RATIO[codec]
        bw_bytes_s = max(1.0, (lk.bw_mbps * 1e6) / 8.0)
        one_way_ms = lk.rtt_ms * 0.5
        dec_wire = float(model.batch_size * model.activation_bytes_per_token) * ratio
        pre_wire = float(model.prompt_len * model.batch_size * model.activation_bytes_per_token) * ratio
        hop_dec_ms = one_way_ms + (dec_wire / bw_bytes_s) * 1000.0
        hop_pre_ms = one_way_ms + (pre_wire / bw_bytes_s) * 1000.0
        total_decode_ms += hop_dec_ms
        total_prefill_ms += hop_pre_ms
        total_comm_decode_ms += hop_dec_ms

    # Return-token broadcast back from last stage to stage 0 (8 bytes, one-way RTT/2)
    if len(ordered_pp) > 1:
        first_nodes = [node_map[m.node_id] for m in stages[ordered_pp[0]]]
        last_nodes = [node_map[m.node_id] for m in stages[ordered_pp[-1]]]
        ret_lk = _stage_link(last_nodes, first_nodes, link_matrix)
        ret_ms = ret_lk.rtt_ms * 0.5
        total_decode_ms += ret_ms
        total_comm_decode_ms += ret_ms

    return total_prefill_ms, total_decode_ms, total_comm_decode_ms, bottleneck


def _build_pool_placements(
    pool_nodes: Sequence[HeteroNodeProfile],
    model: HeteroModelSpec,
    link_matrix: Mapping[tuple[str, str], LinkMetrics] | None,
    *,
    role: str,
    rank_offset: int,
) -> tuple[tuple[HeteroStagePlacement, ...], tuple[str, ...]]:
    """Build strictly feasible TP / Hybrid / Joint-PP placements for one node pool."""
    pool_islands = cluster_high_speed_islands(pool_nodes, link_matrix)
    node_map = {n.node_id: n for n in pool_nodes}

    # Expand islands into stage groups: keep an island as TP if kv_heads divides it,
    # bandwidth spread inside the island is <= 3x, and VRAM fits; else split to PP.
    def _build_stage_groups(allow_island_tp: bool) -> list[tuple[str, list[HeteroNodeProfile]]]:
        groups: list[tuple[str, list[HeteroNodeProfile]]] = []
        for isl in pool_islands:
            members = [node_map[nid] for nid in isl.node_ids]
            if len(members) == 1:
                groups.append((isl.island_id, members))
                continue
            bws = [m.memory_bandwidth_gbps for m in members]
            bw_ratio = max(bws) / max(1e-6, min(bws))
            if (
                allow_island_tp
                and model.num_kv_heads % len(members) == 0
                and bw_ratio <= 3.0
            ):
                groups.append((isl.island_id, members))
            else:
                for m in members:
                    groups.append((isl.island_id, [m]))
        return groups

    stage_groups = _build_stage_groups(allow_island_tp=True)

    # Compute effective stage memory budgets, bandwidths, and TFLOPS.
    def _solve_for_groups(
        groups: list[tuple[str, list[HeteroNodeProfile]]]
    ) -> tuple[tuple[HeteroStagePlacement, ...], tuple[str, ...]]:
        pp_sz = len(groups)
        mem_budgets: list[int] = []
        eff_bws: list[float] = []
        eff_tfs: list[float] = []
        extras: list[int] = []

        for g_idx, (_, members) in enumerate(groups):
            tp_sz = len(members)
            min_node_budget = min(
                m.usable_vram_bytes - model.kv_reserve_bytes_per_node for m in members
            )
            mem_budgets.append(min_node_budget * tp_sz)
            # TP scales effective aggregate bandwidth & TFLOPS with mild 4% sync efficiency margin
            tp_eff = 1.0 if tp_sz == 1 else (0.96 * float(tp_sz))
            eff_bws.append(min(m.memory_bandwidth_gbps for m in members) * tp_eff)
            eff_tfs.append(min(m.fp16_tflops for m in members) * tp_eff)
            extra = model.embed_lm_head_bytes if (g_idx == 0 or g_idx == pp_sz - 1) else 0
            extras.append(extra)

        layer_counts = allocate_layers_joint_hetero(
            model.num_layers,
            mem_budgets,
            eff_bws,
            eff_tfs,
            model.bytes_per_layer,
            model.amortized_flops_per_layer,
            extra_stage_bytes=extras,
        )

        # Inter-stage wire codecs
        codecs: list[str] = []
        for idx in range(pp_sz - 1):
            lk = _stage_link(groups[idx][1], groups[idx + 1][1], link_matrix)
            codecs.append(recommend_wire_codec(bw_mbps=lk.bw_mbps))

        placements: list[HeteroStagePlacement] = []
        cursor = 0
        cur_rank = rank_offset
        for pp_idx, ((isl_id, members), count) in enumerate(zip(groups, layer_counts, strict=True)):
            tp_sz = len(members)
            extra_per_rank = int(math.ceil(extras[pp_idx] / float(tp_sz)))
            weight_per_rank = int(math.ceil((count * model.bytes_per_layer) / float(tp_sz))) + extra_per_rank
            out_codec = codecs[pp_idx] if pp_idx < len(codecs) else "off"
            for tp_idx, nd in enumerate(members):
                lat_ms = stage_layer_latency_ms(
                    num_layers=count,
                    bytes_per_layer=model.bytes_per_layer / float(tp_sz),
                    flops_per_layer=model.amortized_flops_per_layer / float(tp_sz),
                    bw_gbps=nd.memory_bandwidth_gbps,
                    tflops=nd.fp16_tflops,
                )
                placements.append(
                    HeteroStagePlacement(
                        rank=cur_rank,
                        node_id=nd.node_id,
                        accelerator=nd.accelerator,
                        island_id=isl_id,
                        role=role,
                        tp_rank=tp_idx,
                        tp_size=tp_sz,
                        pp_rank=pp_idx,
                        pp_size=pp_sz,
                        layer_start=cursor,
                        layer_end=cursor + count,
                        estimated_weight_bytes=weight_per_rank,
                        estimated_kv_budget_bytes=max(0, nd.usable_vram_bytes - weight_per_rank),
                        estimated_stage_latency_ms=lat_ms,
                        outgoing_codec=out_codec,
                    )
                )
                cur_rank += 1
            cursor += count
        return tuple(placements), tuple(codecs)

    try:
        return _solve_for_groups(stage_groups)
    except HeteroClusterError:
        # If intra-island TP wasted heterogeneous VRAM inside an island, fall back to
        # full PP across individual nodes before declaring cluster OOM.
        if any(len(g[1]) > 1 for g in stage_groups):
            pp_only_groups = _build_stage_groups(allow_island_tp=False)
            return _solve_for_groups(pp_only_groups)
        raise


def plan_disaggregated_prefill_decode(
    *,
    nodes: Sequence[HeteroNodeProfile],
    model: HeteroModelSpec,
    link_matrix: Mapping[tuple[str, str], LinkMetrics] | None = None,
    baseline_ttft_ms: float | None = None,
    baseline_tpot_ms: float | None = None,
) -> DisaggregatedPlan:
    """Evaluate and construct a Disaggregated Prefill -> Decode plan."""
    if len(nodes) < 2:
        return DisaggregatedPlan(
            recommended=False,
            reason="disaggregated prefill/decode requires at least 2 nodes",
            prefill_node_ids=(),
            decode_node_ids=(),
            prefill_placements=(),
            decode_placements=(),
            kv_transfer_codec="off",
            kv_transfer_bytes_raw=0,
            kv_transfer_bytes_wire=0,
            kv_transfer_ms=0.0,
            estimated_ttft_ms=baseline_ttft_ms or 0.0,
            estimated_tpot_ms=baseline_tpot_ms or 0.0,
            baseline_ttft_ms=baseline_ttft_ms or 0.0,
            baseline_tpot_ms=baseline_tpot_ms or 0.0,
            ttft_speedup=1.0,
            tpot_speedup=1.0,
        )

    islands = cluster_high_speed_islands(nodes, link_matrix)
    node_map = {n.node_id: n for n in nodes}

    # Build candidate (prefill_pool, decode_pool) partitions:
    # 1. Island-aligned partitions (keeps NVLink/TB5 islands intact)
    # 2. Node-level partitions ordered by prefill compute affinity
    candidate_partitions: list[tuple[list[HeteroNodeProfile], list[HeteroNodeProfile]]] = []
    if len(islands) >= 2:
        island_groups = [[node_map[nid] for nid in isl.node_ids] for isl in islands]
        island_groups.sort(
            key=lambda g: (
                sum(n.fp16_tflops for n in g),
                sum(n.compute_to_bw_ratio for n in g) / len(g),
                -sum(int(n.unified_memory) for n in g),
            ),
            reverse=True,
        )
        for split_k in range(1, len(island_groups)):
            pre = [nd for grp in island_groups[:split_k] for nd in grp]
            dec = [nd for grp in island_groups[split_k:] for nd in grp]
            candidate_partitions.append((pre, dec))

    ranked_nodes = sorted(
        nodes,
        key=lambda n: (n.fp16_tflops, n.compute_to_bw_ratio, -int(n.unified_memory)),
        reverse=True,
    )
    for split_k in range(1, len(ranked_nodes)):
        candidate_partitions.append((ranked_nodes[:split_k], ranked_nodes[split_k:]))

    best_plan: DisaggregatedPlan | None = None
    best_score = -1.0
    seen_keys: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()

    for pre_pool, dec_pool in candidate_partitions:
        key = (
            tuple(sorted(n.node_id for n in pre_pool)),
            tuple(sorted(n.node_id for n in dec_pool)),
        )
        if key in seen_keys:
            continue
        seen_keys.add(key)

        try:
            pre_places, _ = _build_pool_placements(
                pre_pool, model, link_matrix, role="prefill", rank_offset=0
            )
            dec_places, _ = _build_pool_placements(
                dec_pool, model, link_matrix, role="decode", rank_offset=len(pre_places)
            )
        except HeteroClusterError:
            continue

        pre_ttft_compute, _, _, _ = _estimate_pool_times(pre_pool, pre_places, model, link_matrix)
        _, dec_tpot, _, _ = _estimate_pool_times(dec_pool, dec_places, model, link_matrix)

        cross_rtt_ms, agg_bw_mbps, per_link_bw_mbps = _cross_pool_transfer_metrics(
            pre_pool, dec_pool, link_matrix
        )
        kv_codec = recommend_wire_codec(bw_mbps=per_link_bw_mbps)
        kv_raw = model.kv_cache_bytes_for_seq(model.prompt_len, model.batch_size)
        kv_wire = int(math.ceil(kv_raw * _CODEC_WIRE_RATIO[kv_codec]))
        cross_bw_bytes_s = max(1.0, (agg_bw_mbps * 1e6) / 8.0)
        kv_wire_ms = (float(kv_wire) / cross_bw_bytes_s) * 1000.0
        kv_transfer_ms = (cross_rtt_ms * 0.5) + kv_wire_ms

        # Layer-pipelined async kv_send overlaps layer l transfer with layer l+1 prefill:
        # exact L-stage pipeline makespan = max(T_pre, T_kv_wire) + min(T_pre, T_kv_wire)/L + RTT/2.
        est_ttft = (
            max(pre_ttft_compute, kv_wire_ms)
            + (min(pre_ttft_compute, kv_wire_ms) / float(model.num_layers))
            + (cross_rtt_ms * 0.5)
        )
        est_tpot = dec_tpot
        base_ttft = baseline_ttft_ms if baseline_ttft_ms and baseline_ttft_ms > 0 else est_ttft
        base_tpot = baseline_tpot_ms if baseline_tpot_ms and baseline_tpot_ms > 0 else est_tpot
        ttft_speedup = base_ttft / max(1e-6, est_ttft)
        tpot_speedup = base_tpot / max(1e-6, est_tpot)

        # Evaluate asymmetry between prefill and decode pools.
        pre_tf = sum(n.fp16_tflops for n in pre_pool) / len(pre_pool)
        dec_tf = sum(n.fp16_tflops for n in dec_pool) / len(dec_pool)
        pre_ridge = sum(n.compute_to_bw_ratio for n in pre_pool) / len(pre_pool)
        dec_ridge = sum(n.compute_to_bw_ratio for n in dec_pool) / len(dec_pool)
        tflops_ratio = pre_tf / max(1e-6, dec_tf)
        ridge_ratio = pre_ridge / max(1e-6, dec_ridge)
        has_unified_decode = any(n.unified_memory for n in dec_pool) and any(
            not n.unified_memory for n in pre_pool
        )
        slow_cross_link = cross_rtt_ms >= 5.0

        asymmetric = (
            tflops_ratio >= 1.8
            or ridge_ratio >= 1.35
            or has_unified_decode
            or slow_cross_link
        )
        # Prefer partitions that deliver highest combined TTFT & TPOT speedup
        score = ttft_speedup * 0.5 + tpot_speedup * 0.5
        if has_unified_decode:
            score += 0.15
        if score > best_score:
            best_score = score
            recommended = bool(asymmetric and (ttft_speedup >= 1.02 or tpot_speedup >= 1.02))
            reasons: list[str] = []
            if tflops_ratio >= 1.8:
                reasons.append(f"{tflops_ratio:.1f}x prefill/decode TFLOPS asymmetry")
            if ridge_ratio >= 1.35:
                reasons.append(f"{ridge_ratio:.2f}x compute-to-bandwidth ridge asymmetry")
            if has_unified_decode:
                reasons.append("discrete prefill + unified-memory decode pool")
            if slow_cross_link:
                reasons.append(f"eliminates {cross_rtt_ms:.1f}ms per-token cross-link RTT")
            reason_str = (
                "; ".join(reasons)
                if recommended and reasons
                else (
                    "homogeneous pools yield no disaggregated gain"
                    if not asymmetric
                    else "KV transfer overhead outweighs disaggregated gain"
                )
            )
            best_plan = DisaggregatedPlan(
                recommended=recommended,
                reason=reason_str,
                prefill_node_ids=tuple(n.node_id for n in pre_pool),
                decode_node_ids=tuple(n.node_id for n in dec_pool),
                prefill_placements=pre_places,
                decode_placements=dec_places,
                kv_transfer_codec=kv_codec,
                kv_transfer_bytes_raw=kv_raw,
                kv_transfer_bytes_wire=kv_wire,
                kv_transfer_ms=kv_transfer_ms,
                estimated_ttft_ms=est_ttft,
                estimated_tpot_ms=est_tpot,
                baseline_ttft_ms=base_ttft,
                baseline_tpot_ms=base_tpot,
                ttft_speedup=ttft_speedup,
                tpot_speedup=tpot_speedup,
            )

    if best_plan is None:
        return DisaggregatedPlan(
            recommended=False,
            reason="insufficient aggregate VRAM to replicate full model across prefill and decode pools",
            prefill_node_ids=(),
            decode_node_ids=(),
            prefill_placements=(),
            decode_placements=(),
            kv_transfer_codec="off",
            kv_transfer_bytes_raw=0,
            kv_transfer_bytes_wire=0,
            kv_transfer_ms=0.0,
            estimated_ttft_ms=baseline_ttft_ms or 0.0,
            estimated_tpot_ms=baseline_tpot_ms or 0.0,
            baseline_ttft_ms=baseline_ttft_ms or 0.0,
            baseline_tpot_ms=baseline_tpot_ms or 0.0,
            ttft_speedup=1.0,
            tpot_speedup=1.0,
        )
    return best_plan


# ---------------------------------------------------------------------------
# Multi-Objective Heterogeneous Auto-Parallel Solver
# ---------------------------------------------------------------------------


def plan_hetero_cluster(
    *,
    nodes: Sequence[HeteroNodeProfile],
    model: HeteroModelSpec,
    link_matrix: Mapping[tuple[str, str], LinkMetrics] | None = None,
    strategy: str = "auto",
    prefer_disaggregated: bool = False,
) -> HeteroClusterPlan:
    """Solve jointly for island TP, non-uniform PP, 1F1B schedule, codec & disaggregation."""
    t_start = time.perf_counter_ns()
    if not nodes:
        raise HeteroClusterError("cluster must contain at least one HeteroNodeProfile")
    if strategy not in {"auto", "tp", "pp", "hybrid", "disaggregated"}:
        raise HeteroClusterError(f"unsupported strategy {strategy!r}")

    node_ids = [n.node_id for n in nodes]
    if len(set(node_ids)) != len(node_ids):
        raise HeteroClusterError("duplicate node_id detected in cluster specification")

    world_size = len(nodes)
    islands = cluster_high_speed_islands(nodes, link_matrix)
    node_map = {n.node_id: n for n in nodes}

    def _compute_schedule(
        placements: Sequence[HeteroStagePlacement],
        pp_sz: int,
    ) -> tuple[Pipeline1F1BSchedule, float]:
        if pp_sz <= 1:
            max_lat = max(p.estimated_stage_latency_ms for p in placements)
            min_act_budget = max(1, min(p.estimated_kv_budget_bytes for p in placements))
            act_mb = max(1, model.batch_size * model.activation_bytes_per_token * model.prompt_len)
            sched = build_1f1b_schedule(
                num_stages=1,
                stage_rtt_ms=0.0,
                max_stage_compute_ms=max(1e-3, max_lat),
                activation_bytes_per_micro_batch=act_mb,
                min_stage_activation_budget_bytes=min_act_budget,
            )
            return sched, max_lat

        stages: dict[int, list[HeteroStagePlacement]] = {}
        for p in placements:
            stages.setdefault(p.pp_rank, []).append(p)
        ordered = sorted(stages)
        max_rtt = 0.0
        for idx in range(len(ordered) - 1):
            src_ns = [node_map[m.node_id] for m in stages[ordered[idx]]]
            dst_ns = [node_map[m.node_id] for m in stages[ordered[idx + 1]]]
            max_rtt = max(max_rtt, _stage_link(src_ns, dst_ns, link_matrix).rtt_ms)
        max_stage_ms = max(
            max(m.estimated_stage_latency_ms for m in stages[s]) for s in ordered
        )
        # Activation memory per micro-batch on one stage: hidden activation + transient buffer
        act_mb = max(1, model.batch_size * model.activation_bytes_per_token * 4)
        min_act_budget = max(
            act_mb,
            min(
                max(act_mb, p.estimated_kv_budget_bytes // 4)
                for p in placements
            ),
        )
        sched = build_1f1b_schedule(
            num_stages=pp_sz,
            stage_rtt_ms=max_rtt,
            max_stage_compute_ms=max(1e-3, max_stage_ms),
            activation_bytes_per_micro_batch=act_mb,
            min_stage_activation_budget_bytes=min_act_budget,
        )
        return sched, max_stage_ms

    # Explicit TP mode
    if strategy == "tp":
        if model.num_kv_heads % world_size != 0:
            raise HeteroClusterError(
                f"TP={world_size} requires num_kv_heads ({model.num_kv_heads}) divisible by world_size"
            )
        shard_bytes = int(math.ceil(model.model_weight_bytes / float(world_size)))
        for nd in nodes:
            if shard_bytes + model.kv_reserve_bytes_per_node > nd.usable_vram_bytes:
                raise HeteroClusterError(
                    f"node {nd.node_id!r} cannot fit TP={world_size} shard "
                    f"({shard_bytes} B + {model.kv_reserve_bytes_per_node} B KV > "
                    f"{nd.usable_vram_bytes} B usable)"
                )
        placements = tuple(
            HeteroStagePlacement(
                rank=idx,
                node_id=nd.node_id,
                accelerator=nd.accelerator,
                island_id=islands[0].island_id if len(islands) == 1 else f"island-{idx}",
                role="unified",
                tp_rank=idx,
                tp_size=world_size,
                pp_rank=0,
                pp_size=1,
                layer_start=0,
                layer_end=model.num_layers,
                estimated_weight_bytes=shard_bytes,
                estimated_kv_budget_bytes=max(0, nd.usable_vram_bytes - shard_bytes),
                estimated_stage_latency_ms=stage_layer_latency_ms(
                    num_layers=model.num_layers,
                    bytes_per_layer=model.bytes_per_layer / float(world_size),
                    flops_per_layer=model.amortized_flops_per_layer / float(world_size),
                    bw_gbps=nd.memory_bandwidth_gbps,
                    tflops=nd.fp16_tflops,
                ),
                outgoing_codec="off",
            )
            for idx, nd in enumerate(nodes)
        )
        ttft, tpot, comm_ms, bn = _estimate_pool_times(nodes, placements, model, link_matrix)
        sched, max_stage_ms = _compute_schedule(placements, 1)
        disagg = (
            plan_disaggregated_prefill_decode(
                nodes=nodes,
                model=model,
                link_matrix=link_matrix,
                baseline_ttft_ms=ttft,
                baseline_tpot_ms=tpot,
            )
            if world_size >= 2
            else None
        )
        return HeteroClusterPlan(
            strategy="tp",
            world_size=world_size,
            tp_size=world_size,
            pp_size=1,
            total_layers=model.num_layers,
            model_weight_bytes=model.model_weight_bytes,
            islands=islands,
            placements=placements,
            stage_wire_codecs=(),
            recommended_wire_codec="off",
            schedule_1f1b=sched,
            disaggregated_plan=disagg,
            estimated_prefill_ttft_ms=ttft,
            estimated_decode_tpot_ms=tpot,
            estimated_stage_latency_ms=max_stage_ms,
            estimated_comm_ms_per_token=comm_ms,
            bottleneck_node_id=bn,
            planning_time_us=(time.perf_counter_ns() - t_start) / 1000.0,
        )

    # Explicit PP mode (forces TP=1 on every stage, joint compute+BW allocation)
    if strategy == "pp":
        mem_budgets = [n.usable_vram_bytes - model.kv_reserve_bytes_per_node for n in nodes]
        bws = [n.memory_bandwidth_gbps for n in nodes]
        tfs = [n.fp16_tflops for n in nodes]
        extras = [
            model.embed_lm_head_bytes if (i == 0 or i == world_size - 1) else 0
            for i in range(world_size)
        ]
        layer_counts = allocate_layers_joint_hetero(
            model.num_layers,
            mem_budgets,
            bws,
            tfs,
            model.bytes_per_layer,
            model.amortized_flops_per_layer,
            extra_stage_bytes=extras,
        )
        codecs = tuple(
            recommend_wire_codec(bw_mbps=_lookup_link(nodes[i], nodes[i + 1], link_matrix).bw_mbps)
            for i in range(world_size - 1)
        )
        node_to_isl = {nid: isl.island_id for isl in islands for nid in isl.node_ids}
        placements_list: list[HeteroStagePlacement] = []
        cursor = 0
        for idx, (nd, cnt) in enumerate(zip(nodes, layer_counts, strict=True)):
            w_bytes = int(math.ceil(cnt * model.bytes_per_layer)) + extras[idx]
            lat_ms = stage_layer_latency_ms(
                num_layers=cnt,
                bytes_per_layer=model.bytes_per_layer,
                flops_per_layer=model.amortized_flops_per_layer,
                bw_gbps=nd.memory_bandwidth_gbps,
                tflops=nd.fp16_tflops,
            )
            placements_list.append(
                HeteroStagePlacement(
                    rank=idx,
                    node_id=nd.node_id,
                    accelerator=nd.accelerator,
                    island_id=node_to_isl[nd.node_id],
                    role="unified",
                    tp_rank=0,
                    tp_size=1,
                    pp_rank=idx,
                    pp_size=world_size,
                    layer_start=cursor,
                    layer_end=cursor + cnt,
                    estimated_weight_bytes=w_bytes,
                    estimated_kv_budget_bytes=max(0, nd.usable_vram_bytes - w_bytes),
                    estimated_stage_latency_ms=lat_ms,
                    outgoing_codec=codecs[idx] if idx < len(codecs) else "off",
                )
            )
            cursor += cnt
        placements = tuple(placements_list)
        ttft, tpot, comm_ms, bn = _estimate_pool_times(nodes, placements, model, link_matrix)
        sched, max_stage_ms = _compute_schedule(placements, world_size)
        worst_codec = (
            "int8" if "int8" in codecs else ("fp8" if "fp8" in codecs else "off")
        )
        disagg = (
            plan_disaggregated_prefill_decode(
                nodes=nodes,
                model=model,
                link_matrix=link_matrix,
                baseline_ttft_ms=ttft,
                baseline_tpot_ms=tpot,
            )
            if world_size >= 2
            else None
        )
        return HeteroClusterPlan(
            strategy="pp",
            world_size=world_size,
            tp_size=1,
            pp_size=world_size,
            total_layers=model.num_layers,
            model_weight_bytes=model.model_weight_bytes,
            islands=islands,
            placements=placements,
            stage_wire_codecs=codecs,
            recommended_wire_codec=worst_codec,
            schedule_1f1b=sched,
            disaggregated_plan=disagg,
            estimated_prefill_ttft_ms=ttft,
            estimated_decode_tpot_ms=tpot,
            estimated_stage_latency_ms=max_stage_ms,
            estimated_comm_ms_per_token=comm_ms,
            bottleneck_node_id=bn,
            planning_time_us=(time.perf_counter_ns() - t_start) / 1000.0,
        )

    # Auto / Hybrid / Disaggregated: build optimal unified baseline first.
    unified_placements, stage_codecs = _build_pool_placements(
        nodes, model, link_matrix, role="unified", rank_offset=0
    )
    max_tp = max(p.tp_size for p in unified_placements)
    pp_sz = max(p.pp_size for p in unified_placements)

    if strategy == "hybrid" and (pp_sz < 2 or max_tp < 2):
        raise HeteroClusterError(
            "hybrid strategy requires at least 2 pipeline stages and one high-speed TP island"
        )

    if pp_sz == 1:
        unified_strategy = "tp"
    elif max_tp > 1:
        unified_strategy = "hybrid"
    else:
        unified_strategy = "pp"

    base_ttft, base_tpot, base_comm_ms, base_bn = _estimate_pool_times(
        nodes, unified_placements, model, link_matrix
    )
    base_sched, base_max_stage_ms = _compute_schedule(unified_placements, pp_sz)
    worst_codec = (
        "int8"
        if "int8" in stage_codecs
        else ("fp8" if "fp8" in stage_codecs else "off")
    )

    disagg = (
        plan_disaggregated_prefill_decode(
            nodes=nodes,
            model=model,
            link_matrix=link_matrix,
            baseline_ttft_ms=base_ttft,
            baseline_tpot_ms=base_tpot,
        )
        if world_size >= 2
        else None
    )

    if strategy == "disaggregated" or (
        strategy == "auto" and prefer_disaggregated and disagg is not None and disagg.recommended
    ):
        if disagg is None or not disagg.prefill_placements or not disagg.decode_placements:
            raise HeteroClusterError(
                disagg.reason if disagg is not None else "disaggregated mode requires >= 2 nodes"
            )
        combined = disagg.prefill_placements + disagg.decode_placements
        dec_tp = max(p.tp_size for p in disagg.decode_placements)
        dec_pp = max(p.pp_size for p in disagg.decode_placements)
        dec_sched, dec_max_stage_ms = _compute_schedule(disagg.decode_placements, dec_pp)
        return HeteroClusterPlan(
            strategy="disaggregated",
            world_size=world_size,
            tp_size=dec_tp,
            pp_size=dec_pp,
            total_layers=model.num_layers,
            model_weight_bytes=model.model_weight_bytes,
            islands=islands,
            placements=combined,
            stage_wire_codecs=(disagg.kv_transfer_codec,),
            recommended_wire_codec=disagg.kv_transfer_codec,
            schedule_1f1b=dec_sched,
            disaggregated_plan=disagg,
            estimated_prefill_ttft_ms=disagg.estimated_ttft_ms,
            estimated_decode_tpot_ms=disagg.estimated_tpot_ms,
            estimated_stage_latency_ms=dec_max_stage_ms,
            estimated_comm_ms_per_token=0.0,
            bottleneck_node_id=disagg.decode_node_ids[0],
            planning_time_us=(time.perf_counter_ns() - t_start) / 1000.0,
        )

    return HeteroClusterPlan(
        strategy=unified_strategy,
        world_size=world_size,
        tp_size=max_tp,
        pp_size=pp_sz,
        total_layers=model.num_layers,
        model_weight_bytes=model.model_weight_bytes,
        islands=islands,
        placements=unified_placements,
        stage_wire_codecs=stage_codecs,
        recommended_wire_codec=worst_codec,
        schedule_1f1b=base_sched,
        disaggregated_plan=disagg,
        estimated_prefill_ttft_ms=base_ttft,
        estimated_decode_tpot_ms=base_tpot,
        estimated_stage_latency_ms=base_max_stage_ms,
        estimated_comm_ms_per_token=base_comm_ms,
        bottleneck_node_id=base_bn,
        planning_time_us=(time.perf_counter_ns() - t_start) / 1000.0,
    )


# ---------------------------------------------------------------------------
# Elastic Fault Tolerance & Sub-Millisecond Live Rebalancing
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RebalanceEvent:
    """Immutable record of one elastic cluster membership rebalance."""

    epoch: int
    removed_node_ids: tuple[str, ...]
    removed_ranks: tuple[int, ...]
    active_node_ids: tuple[str, ...]
    rebalance_time_us: float
    new_plan: HeteroClusterPlan


class ElasticHeteroCoordinator:
    """Live rank liveness monitor and deterministic sub-millisecond rebalancer.

    Integrates directly with Layer 0 ``dist.check_hetero_health`` (or a
    collective group's ``peer_liveness()``) in production, and supports an
    injectable ``health_probe`` callable for deterministic fault-injection tests.
    """

    def __init__(
        self,
        *,
        nodes: Sequence[HeteroNodeProfile],
        model: HeteroModelSpec,
        link_matrix: Mapping[tuple[str, str], LinkMetrics] | None = None,
        strategy: str = "auto",
        prefer_disaggregated: bool = False,
        health_probe: Callable[[], Mapping[int, Mapping[str, Any]]] | None = None,
        collective: Any = None,
        max_rtt_ms: float = 2000.0,
    ) -> None:
        if not nodes:
            raise HeteroClusterError("ElasticHeteroCoordinator requires at least one node")
        self._model = model
        self._link_matrix = dict(link_matrix) if link_matrix is not None else None
        self._strategy = strategy
        self._prefer_disaggregated = bool(prefer_disaggregated)
        self._health_probe = health_probe
        self._collective = collective
        self._max_rtt_ms = float(max_rtt_ms)

        self._active_nodes: list[HeteroNodeProfile] = [
            replace(nd, rank=idx) for idx, nd in enumerate(nodes)
        ]
        self._failed_node_ids: list[str] = []
        self._epoch = 0
        self._history: list[RebalanceEvent] = []
        self._current_plan = plan_hetero_cluster(
            nodes=self._active_nodes,
            model=self._model,
            link_matrix=self._link_matrix,
            strategy=self._strategy,
            prefer_disaggregated=self._prefer_disaggregated,
        )

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def active_nodes(self) -> tuple[HeteroNodeProfile, ...]:
        return tuple(self._active_nodes)

    @property
    def failed_node_ids(self) -> tuple[str, ...]:
        return tuple(self._failed_node_ids)

    @property
    def current_plan(self) -> HeteroClusterPlan:
        return self._current_plan

    @property
    def history(self) -> tuple[RebalanceEvent, ...]:
        return tuple(self._history)

    def poll_health(self, *, timeout_ms: int = 2000) -> dict[int, dict[str, Any]]:
        """Query per-rank liveness from injected probe, collective, or Layer 0."""
        if self._health_probe is not None:
            raw = self._health_probe()
            return {
                int(r): {
                    "alive": bool(info.get("alive", False)),
                    "device": str(info.get("device", "unknown")),
                    "rtt_ms": float(info.get("rtt_ms", 0.0)),
                }
                for r, info in raw.items()
            }
        if self._collective is not None and callable(getattr(self._collective, "peer_liveness", None)):
            return self._collective.peer_liveness(timeout_ms=timeout_ms)
        if (
            dist.is_available()
            and dist.is_initialized()
            and callable(getattr(dist, "check_hetero_health", None))
        ):
            raw = dist.check_hetero_health(timeout_ms=int(timeout_ms))
            return {
                int(r): {
                    "alive": bool(info.get("alive", False)),
                    "device": str(info.get("device", "unknown")),
                    "rtt_ms": float(info.get("rtt_ms", 0.0)),
                }
                for r, info in raw.items()
            }
        return {
            nd.rank: {"alive": True, "device": nd.accelerator, "rtt_ms": 0.0}
            for nd in self._active_nodes
        }

    def check_and_rebalance(self, *, timeout_ms: int = 2000) -> RebalanceEvent | None:
        """Poll liveness and rebalance immediately if any active rank failed or stalled."""
        liveness = self.poll_health(timeout_ms=timeout_ms)
        unhealthy_ids: list[str] = []
        for nd in self._active_nodes:
            status = liveness.get(nd.rank)
            if status is None:
                unhealthy_ids.append(nd.node_id)
                continue
            if not status.get("alive", False):
                unhealthy_ids.append(nd.node_id)
                continue
            if float(status.get("rtt_ms", 0.0)) > self._max_rtt_ms:
                unhealthy_ids.append(nd.node_id)
        if not unhealthy_ids:
            return None
        return self.remove_nodes(unhealthy_ids)

    def remove_ranks(self, ranks: Sequence[int]) -> RebalanceEvent:
        """Evict ranks by current logical rank index and recompute plan."""
        rank_set = {int(r) for r in ranks}
        target_ids = [nd.node_id for nd in self._active_nodes if nd.rank in rank_set]
        if not target_ids:
            raise HeteroClusterError(f"no active nodes matched ranks {sorted(rank_set)}")
        return self.remove_nodes(target_ids)

    def remove_nodes(self, node_ids: Sequence[str]) -> RebalanceEvent:
        """Evict failed/stalled nodes and deterministically recompute a feasible plan."""
        t0 = time.perf_counter_ns()
        remove_set = set(node_ids)
        removed_nodes = [nd for nd in self._active_nodes if nd.node_id in remove_set]
        if not removed_nodes:
            raise HeteroClusterError(f"no active nodes matched node_ids {sorted(remove_set)}")

        remaining = [
            replace(nd, rank=new_rank)
            for new_rank, nd in enumerate(
                nd for nd in self._active_nodes if nd.node_id not in remove_set
            )
        ]
        if not remaining:
            raise HeteroClusterError(
                "all cluster nodes failed; cannot rebalance with 0 healthy ranks"
            )

        # Validate & recompute atomically before mutating coordinator state.
        recompute_strategy = self._strategy
        if recompute_strategy == "hybrid" and len(remaining) < 2:
            recompute_strategy = "auto"

        new_plan = plan_hetero_cluster(
            nodes=remaining,
            model=self._model,
            link_matrix=self._link_matrix,
            strategy=recompute_strategy,
            prefer_disaggregated=(self._prefer_disaggregated and len(remaining) >= 2),
        )
        rebalance_us = (time.perf_counter_ns() - t0) / 1000.0

        self._active_nodes = remaining
        self._failed_node_ids.extend(nd.node_id for nd in removed_nodes)
        self._epoch += 1
        self._current_plan = new_plan

        event = RebalanceEvent(
            epoch=self._epoch,
            removed_node_ids=tuple(nd.node_id for nd in removed_nodes),
            removed_ranks=tuple(nd.rank for nd in removed_nodes),
            active_node_ids=tuple(nd.node_id for nd in remaining),
            rebalance_time_us=rebalance_us,
            new_plan=new_plan,
        )
        self._history.append(event)
        return event


def build_radix_replica_spec(
    profile: HeteroNodeProfile,
    *,
    url: str,
    replica_id: str | None = None,
    role: str = "auto",
    capacity: int = 64,
    kv_total_blocks: int = 1024,
    prefixes: Sequence[str] = (),
    group: Any = None,
    kv_connector: str | None = None,
) -> dict[str, Any]:
    """Build a ``RadixReplicaSpec`` JSON payload for ``mega-cp-router`` from a
    :class:`HeteroNodeProfile` and live Layer 0 ``backend="hetero"`` telemetry.

    When ``role="auto"``, assigns ``"decode"`` to unified-memory hosts or
    memory-bandwidth-tilted accelerators (``compute_to_bw_ratio < 140``) and
    ``"prefill"`` to compute-heavy accelerators (``compute_to_bw_ratio >= 140``).
    """
    norm_role = str(role).strip().lower()
    if norm_role == "auto":
        norm_role = (
            "decode"
            if (profile.unified_memory or profile.compute_to_bw_ratio < 140.0)
            else "prefill"
        )
    if norm_role not in {"encoder", "prefill", "decode", "unified"}:
        raise HeteroClusterError(f"unsupported radix replica role {role!r}")

    stats: Mapping[str, Any] = {}
    topo: Mapping[str, Any] = {}
    if dist.is_initialized():
        stats_fn = getattr(dist, "get_hetero_stats", None)
        topo_fn = getattr(dist, "get_hetero_topology", None)
        if callable(stats_fn):
            stats = stats_fn(group=group) or {}
        if callable(topo_fn):
            topo = topo_fn(group=group) or {}

    link_rtt = float(stats.get("link_rtt_ms", 0.0)) if stats else None
    link_bw = float(stats.get("link_bw_mbps", 0.0)) if stats else None
    if link_rtt is not None and link_rtt <= 0.0:
        link_rtt = None
    if link_bw is not None and link_bw <= 0.0:
        link_bw = None

    if link_rtt is None and profile.peer_links:
        link_rtt = max(lk.rtt_ms for lk in profile.peer_links.values())
    if link_bw is None and profile.peer_links:
        link_bw = min(lk.bw_mbps for lk in profile.peer_links.values())

    hetero_rank: int | None = None
    if "rank" in topo:
        hetero_rank = int(topo["rank"])
    elif profile.rank >= 0:
        hetero_rank = int(profile.rank)

    eff_connector = kv_connector
    if eff_connector is None and (hetero_rank is not None or stats):
        eff_connector = "hetero"

    payload: dict[str, Any] = {
        "replica_id": str(replica_id or profile.node_id),
        "url": str(url),
        "role": norm_role,
        "capacity": max(1, int(capacity)),
        "kv_total_blocks": max(1, int(kv_total_blocks)),
        "prefixes": [str(p) for p in prefixes],
        "device_family": str(topo.get("local_device", profile.accelerator)),
        "fp16_tflops": round(float(profile.fp16_tflops), 3),
        "memory_bandwidth_gbps": round(float(profile.memory_bandwidth_gbps), 3),
        "unified_memory": bool(profile.unified_memory),
        "host_id": str(profile.host or socket.gethostname()),
    }
    if hetero_rank is not None:
        payload["hetero_rank"] = hetero_rank
    if link_rtt is not None:
        payload["link_rtt_ms"] = round(link_rtt, 4)
    if link_bw is not None:
        payload["link_bw_mbps"] = round(link_bw, 3)
    if eff_connector is not None:
        payload["kv_connector"] = str(eff_connector)
    return payload


def build_radix_heartbeat(
    replica_id: str,
    *,
    inflight: int = 0,
    queue_depth: int = 0,
    kv_used_blocks: int = 0,
    kv_total_blocks: int | None = None,
    prefixes: Sequence[str] | None = None,
    healthy: bool | None = True,
    group: Any = None,
) -> dict[str, Any]:
    """Build a ``ReplicaHeartbeat`` JSON payload enriched with Layer 0 link RTT/BW."""
    payload: dict[str, Any] = {
        "replica_id": str(replica_id),
        "inflight": max(0, int(inflight)),
        "queue_depth": max(0, int(queue_depth)),
        "kv_used_blocks": max(0, int(kv_used_blocks)),
    }
    if kv_total_blocks is not None:
        payload["kv_total_blocks"] = max(1, int(kv_total_blocks))
    if prefixes is not None:
        payload["prefixes"] = [str(p) for p in prefixes]
    if healthy is not None:
        payload["healthy"] = bool(healthy)

    if dist.is_initialized():
        stats_fn = getattr(dist, "get_hetero_stats", None)
        stats = (stats_fn(group=group) or {}) if callable(stats_fn) else {}
        rtt = float(stats.get("link_rtt_ms", 0.0))
        bw = float(stats.get("link_bw_mbps", 0.0))
        if rtt > 0.0:
            payload["link_rtt_ms"] = round(rtt, 4)
        if bw > 0.0:
            payload["link_bw_mbps"] = round(bw, 3)
    return payload


__all__ = [
    "ACCELERATOR_FAMILIES",
    "AcceleratorSpec",
    "DisaggregatedPlan",
    "ElasticHeteroCoordinator",
    "HIGH_SPEED_ISLAND_MAX_RTT_MS",
    "HIGH_SPEED_ISLAND_MIN_BW_GBPS",
    "HeteroClusterError",
    "HeteroClusterPlan",
    "HeteroModelSpec",
    "HeteroNodeProfile",
    "HeteroStagePlacement",
    "INTERCONNECT_TYPES",
    "IslandCluster",
    "LinkMetrics",
    "MicroBatchStep",
    "Pipeline1F1BSchedule",
    "PipelinedPPExecutor",
    "PipelinedPPStats",
    "RebalanceEvent",
    "WIRE_CODEC_FP8_MIN_MBYTES_S",
    "WIRE_CODEC_OFF_MIN_MBYTES_S",
    "allocate_layers_joint_hetero",
    "apply_wire_codec_to_layer0",
    "build_1f1b_schedule",
    "build_radix_heartbeat",
    "build_radix_replica_spec",
    "cluster_high_speed_islands",
    "estimate_accelerator_profile",
    "normalize_accelerator",
    "plan_disaggregated_prefill_decode",
    "plan_hetero_cluster",
    "profile_local_node",
    "recommend_wire_codec",
    "stage_layer_latency_ms",
]
