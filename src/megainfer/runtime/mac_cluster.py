# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Multi-Mac Thunderbolt 5 cluster discovery, sharding planner, and Graph bridge.

All collective and point-to-point transport runs natively inside Layer 0
``tensorplay.distributed`` (C++ ``ProcessGroupTB`` with dynamic ``librdma.dylib``
Thunderbolt 5 RDMA and non-blocking full-duplex POSIX TCP fallback).
This module contains only MegaInfer cluster orchestration:

1. **Hardware, Bonjour/mDNS & Thunderbolt Topology Discovery**:
   - :func:`probe_local_mac_node`, :func:`probe_thunderbolt_links`,
     :func:`map_thunderbolt_rdma_interfaces` (``SPThunderboltDataType`` +
     ``networksetup -listallhardwareports`` + Metal ``recommended_max_memory``).
   - :func:`discover_bonjour_peers` & :class:`BonjourServiceAdvertiser`
     (OS-native ``_tensorplay._tcp`` mDNS discovery with zero external deps).
2. **Thin Collective Group Consumer** (:class:`MacClusterCollectiveGroup`):
   implements MegaInfer's :class:`~megainfer.runtime.collectives.CollectiveGroup`
   protocol directly over Layer 0 ``tensorplay.distributed`` (``backend="tb"``),
   adding zero-metadata fixed-shape P2P activation relay, 8-byte token
   broadcast, async AllReduce, and fused ``all_reduce_add_rms_norm``.
3. **Bandwidth- & Topology-Aware Heterogeneous Sharding Planner**
   (:func:`plan_mac_cluster_sharding`): models Apple M1-M6 memory bandwidth,
   FP16 compute throughput, 75% GPU working-set budgets, and KV cache reserves
   in O(N log N) to choose among **TP**, **bandwidth-weighted memory-feasible
   PP**, **Hybrid TPxPP** (TP inside TB5 RDMA islands x PP across slower links,
   including asymmetric islands), and **Disaggregated Prefill/Decode**.
4. **Segmented Metal 4 Graph Collective Bridge**
   (:class:`SegmentedGraphExecutor`): interleaves pre-encoded
   ``tensorplay.accelerator.Graph`` segments around collective boundaries with
   zero per-token graph rebuild.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import datetime as _dt
import io
import json
import math
import os
import pickle
import platform
import re
import socket
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import tensorplay as tp
import tensorplay.distributed as dist
from tensorplay.ops import mega as mega_ops

from megainfer.runtime.collectives import CollectiveError

# Apple Silicon unified memory page size (16 KiB) for zero-copy MTLBuffer + MR.
APPLE_PAGE_SIZE = 16 * 1024

# Threshold separating low-latency 1-hop direct write (< 128 KiB, decode) from
# multi-cable striped ring transfers (>= 128 KiB, prefill / KV transfer).
RDMA_STRIPE_THRESHOLD_BYTES = 128 * 1024
MAX_TB5_STRIPES = 4
BONJOUR_SERVICE_TYPE = "_tensorplay._tcp"

_P2P_META_TAG_OFFSET = 10000
_P2P_DATA_TAG_OFFSET = 20000
_P2P_FIXED_TAG_OFFSET = 40000

_DTYPE_TO_CODE: dict[Any, int] = {
    tp.float32: 0,
    tp.float16: 1,
    tp.bfloat16: 2,
    tp.int64: 3,
    tp.int32: 4,
    tp.uint8: 5,
    tp.bool: 6,
}
_CODE_TO_DTYPE: dict[int, Any] = {v: k for k, v in _DTYPE_TO_CODE.items()}


class MacClusterError(CollectiveError):
    """Raised when multi-Mac cluster discovery, planning, or transport fails."""


def _native_pg_tb():
    c_dist = getattr(getattr(tp, "_C", None), "_distributed", None)
    return getattr(c_dist, "ProcessGroupTB", None) if c_dist is not None else None


def _native_tb_options():
    c_dist = getattr(getattr(tp, "_C", None), "_distributed", None)
    return getattr(c_dist, "TBOptions", None) if c_dist is not None else None


# ---------------------------------------------------------------------------
# Apple Silicon M1-M6 Bandwidth & Compute Profile Table
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AppleChipProfile:
    """Estimated sustained unified-memory bandwidth and FP16 throughput."""

    family: str
    memory_bandwidth_gbps: float
    fp16_tflops: float


_APPLE_CHIP_PROFILES: tuple[tuple[str, AppleChipProfile], ...] = (
    ("m6 ultra", AppleChipProfile("M6 Ultra", 1200.0, 140.0)),
    ("m6 max", AppleChipProfile("M6 Max", 680.0, 72.0)),
    ("m6 pro", AppleChipProfile("M6 Pro", 340.0, 36.0)),
    ("m6", AppleChipProfile("M6", 160.0, 18.0)),
    ("m5 ultra", AppleChipProfile("M5 Ultra", 1100.0, 120.0)),
    ("m5 max", AppleChipProfile("M5 Max", 614.0, 60.0)),
    ("m5 pro", AppleChipProfile("M5 Pro", 307.0, 30.0)),
    ("m5", AppleChipProfile("M5", 153.6, 15.0)),
    ("m4 ultra", AppleChipProfile("M4 Ultra", 1092.0, 88.0)),
    ("m4 max", AppleChipProfile("M4 Max", 546.0, 44.0)),
    ("m4 pro", AppleChipProfile("M4 Pro", 273.0, 22.0)),
    ("m4", AppleChipProfile("M4", 120.0, 11.0)),
    ("m3 ultra", AppleChipProfile("M3 Ultra", 819.0, 54.0)),
    ("m3 max", AppleChipProfile("M3 Max", 400.0, 27.0)),
    ("m3 pro", AppleChipProfile("M3 Pro", 150.0, 14.0)),
    ("m3", AppleChipProfile("M3", 100.0, 8.0)),
    ("m2 ultra", AppleChipProfile("M2 Ultra", 800.0, 46.0)),
    ("m2 max", AppleChipProfile("M2 Max", 400.0, 23.0)),
    ("m2 pro", AppleChipProfile("M2 Pro", 200.0, 11.5)),
    ("m2", AppleChipProfile("M2", 100.0, 6.8)),
    ("m1 ultra", AppleChipProfile("M1 Ultra", 800.0, 42.0)),
    ("m1 max", AppleChipProfile("M1 Max", 400.0, 20.8)),
    ("m1 pro", AppleChipProfile("M1 Pro", 200.0, 10.4)),
    ("m1", AppleChipProfile("M1", 68.25, 5.2)),
)


def estimate_apple_chip_profile(
    chip_name: str,
    gpu_cores: int = 0,
) -> AppleChipProfile:
    """Infer sustained memory bandwidth (GB/s) and FP16 TFLOPS for an Apple chip."""
    norm = re.sub(r"\s+", " ", str(chip_name or "").strip().lower())
    for key, profile in _APPLE_CHIP_PROFILES:
        if key in norm:
            # Refine Max/Pro/Ultra core-count variants when core_count is probed.
            if gpu_cores > 0:
                if "max" in key and gpu_cores <= 32:
                    return AppleChipProfile(
                        profile.family,
                        round(profile.memory_bandwidth_gbps * 0.78, 1),
                        round(profile.fp16_tflops * 0.80, 1),
                    )
            return profile
    if gpu_cores >= 60:
        return AppleChipProfile("Apple Ultra", 800.0, 54.0)
    if gpu_cores >= 30:
        return AppleChipProfile("Apple Max", 480.0, 36.0)
    if gpu_cores >= 16:
        return AppleChipProfile("Apple Pro", 240.0, 18.0)
    return AppleChipProfile("Apple Silicon", 120.0, 10.0)


# ---------------------------------------------------------------------------
# Hardware, Thunderbolt 5 & Bonjour/mDNS Discovery
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ThunderboltLink:
    """One active point-to-point Thunderbolt link between two Macs."""

    local_domain_uuid: str
    peer_domain_uuid: str
    receptacle_id: str
    speed_gbps: float
    rdma_interface: str = ""

    @property
    def is_tb5(self) -> bool:
        return self.speed_gbps >= 80.0


@dataclass(frozen=True, slots=True)
class BonjourPeer:
    """Peer discovered via Bonjour/mDNS (``_tensorplay._tcp``)."""

    instance_name: str
    host: str
    port: int
    txt: Mapping[str, str] = field(default_factory=dict)

    @property
    def node_id(self) -> str:
        return str(self.txt.get("node_id") or self.instance_name)

    @property
    def island_id(self) -> str:
        return str(self.txt.get("island_id") or "island-0")


@dataclass(frozen=True, slots=True)
class MacNodeSpec:
    """Hardware and interconnect capabilities of one Apple Silicon node."""

    node_id: str
    hostname: str
    host: str
    port: int
    chip_name: str
    gpu_cores: int
    total_memory_bytes: int
    usable_memory_bytes: int
    rdma_interfaces: tuple[str, ...] = ()
    rdma_available: bool = False
    tb_links: tuple[ThunderboltLink, ...] = ()
    island_id: str = "island-0"
    memory_bandwidth_gbps: float = 0.0
    compute_tflops: float = 0.0
    interconnect_gbps: float = 0.0

    def __post_init__(self) -> None:
        if not self.node_id:
            raise MacClusterError("node_id must be non-empty")
        if self.total_memory_bytes <= 0 or self.usable_memory_bytes <= 0:
            raise MacClusterError("node memory budgets must be positive")
        if self.usable_memory_bytes > self.total_memory_bytes:
            raise MacClusterError("usable_memory_bytes cannot exceed total_memory_bytes")

    @property
    def resolved_bandwidth_gbps(self) -> float:
        if self.memory_bandwidth_gbps > 0.0:
            return float(self.memory_bandwidth_gbps)
        return estimate_apple_chip_profile(self.chip_name, self.gpu_cores).memory_bandwidth_gbps

    @property
    def resolved_tflops(self) -> float:
        if self.compute_tflops > 0.0:
            return float(self.compute_tflops)
        return estimate_apple_chip_profile(self.chip_name, self.gpu_cores).fp16_tflops

    @property
    def resolved_interconnect_gbps(self) -> float:
        if self.interconnect_gbps > 0.0:
            return float(self.interconnect_gbps)
        if self.tb_links:
            return float(max(link.speed_gbps for link in self.tb_links))
        if self.rdma_available:
            return 80.0 * max(1, min(len(self.rdma_interfaces), MAX_TB5_STRIPES))
        return 10.0


def _host_memory_bytes(default_bytes: int = 16 << 30) -> int:
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
        if page_size > 0 and phys_pages > 0:
            return page_size * phys_pages
    except (AttributeError, OSError, ValueError):
        pass
    return default_bytes


def _parse_speed_gbps(raw: Any) -> float:
    text = str(raw or "").strip().lower()
    if not text:
        return 0.0
    digits = []
    for ch in text:
        if ch.isdigit() or ch == ".":
            digits.append(ch)
        elif digits:
            break
    if not digits:
        return 0.0
    try:
        val = float("".join(digits))
    except ValueError:
        return 0.0
    if "mb/s" in text or "mbps" in text:
        return val / 1000.0
    return val


def parse_hardware_ports_output(text: str) -> dict[str, str]:
    """Parse ``networksetup -listallhardwareports`` into ``{'Thunderbolt 1': 'en2', ...}``."""
    mapping: dict[str, str] = {}
    current_port: str | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("Hardware Port:"):
            current_port = line.split(":", 1)[1].strip()
        elif line.startswith("Device:") and current_port:
            dev = line.split(":", 1)[1].strip()
            if dev:
                mapping[current_port] = dev
            current_port = None
    return mapping


def map_thunderbolt_rdma_interfaces(timeout_seconds: float = 2.0) -> dict[str, str]:
    """Return ``{'Thunderbolt N': 'rdma_enX'}`` on macOS (empty off-macOS)."""
    if sys.platform != "darwin":
        return {}
    try:
        raw = subprocess.check_output(
            ["networksetup", "-listallhardwareports"],
            stderr=subprocess.DEVNULL,
            timeout=timeout_seconds,
            text=True,
        )
    except Exception:  # noqa: BLE001
        return {}
    ports = parse_hardware_ports_output(raw)
    return {
        port: f"rdma_{dev}"
        for port, dev in ports.items()
        if port.startswith("Thunderbolt") and dev.startswith("en")
    }


def parse_thunderbolt_profiler_json(
    payload: Mapping[str, Any],
    rdma_port_map: Mapping[str, str] | None = None,
) -> tuple[ThunderboltLink, ...]:
    """Parse ``system_profiler SPThunderboltDataType -json`` output."""
    entries = payload.get("SPThunderboltDataType", ())
    if not isinstance(entries, Sequence):
        return ()
    port_map = rdma_port_map or {}
    links: list[ThunderboltLink] = []
    for bus in entries:
        if not isinstance(bus, Mapping):
            continue
        local_uuid = str(bus.get("domain_uuid_key", "") or "")
        tag_obj = bus.get("receptacle_1_tag")
        receptacle = str(
            tag_obj.get("receptacle_id_key", "")
            if isinstance(tag_obj, Mapping)
            else bus.get("receptacle_id_key", "")
        )
        bus_speed = (
            tag_obj.get("current_speed_key")
            if isinstance(tag_obj, Mapping) and tag_obj.get("current_speed_key")
            else bus.get("current_speed_key")
        )
        rdma_iface = port_map.get(f"Thunderbolt {receptacle}", "") if receptacle else ""
        items = bus.get("_items", ())
        if not isinstance(items, Sequence):
            continue
        for peer in items:
            if not isinstance(peer, Mapping):
                continue
            peer_uuid = str(peer.get("domain_uuid_key", "") or "")
            if not peer_uuid or peer_uuid == local_uuid:
                continue
            speed = _parse_speed_gbps(peer.get("current_speed_key") or bus_speed)
            rec = receptacle or str(peer.get("receptacle_id_key", ""))
            iface = rdma_iface or (port_map.get(f"Thunderbolt {rec}", "") if rec else "")
            links.append(
                ThunderboltLink(
                    local_domain_uuid=local_uuid,
                    peer_domain_uuid=peer_uuid,
                    receptacle_id=rec,
                    speed_gbps=speed,
                    rdma_interface=iface,
                )
            )
    return tuple(links)


def probe_thunderbolt_links(timeout_seconds: float = 2.0) -> tuple[ThunderboltLink, ...]:
    """Probe connected Thunderbolt peers on macOS (returns empty on non-macOS)."""
    if sys.platform != "darwin":
        return ()
    try:
        raw = subprocess.check_output(
            ["system_profiler", "SPThunderboltDataType", "-json"],
            stderr=subprocess.DEVNULL,
            timeout=timeout_seconds,
            text=True,
        )
        rdma_map = map_thunderbolt_rdma_interfaces(timeout_seconds=timeout_seconds)
        return parse_thunderbolt_profiler_json(json.loads(raw), rdma_port_map=rdma_map)
    except Exception:  # noqa: BLE001
        return ()


def parse_dns_sd_browse_output(text: str) -> tuple[str, ...]:
    """Extract unique discovered Bonjour instance names from ``dns-sd -B`` output."""
    names: list[str] = []
    seen: set[str] = set()
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 7 and parts[1].lower() == "add":
            inst = " ".join(parts[6:]).strip()
            if inst and inst not in seen:
                seen.add(inst)
                names.append(inst)
    return tuple(names)


def parse_dns_sd_lookup_output(
    instance_name: str,
    text: str,
) -> BonjourPeer | None:
    """Parse ``dns-sd -L`` lookup output into a :class:`BonjourPeer`."""
    host = ""
    port = 0
    txt: dict[str, str] = {}
    for line in text.splitlines():
        m = re.search(r"can be reached at\s+([^\s:]+):(\d+)", line)
        if m:
            host = m.group(1).rstrip(".")
            port = int(m.group(2))
            continue
        if "=" in line and "can be reached at" not in line and not line.strip().startswith("Lookup"):
            for tok in line.strip().split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    if k:
                        txt[k.strip()] = v.strip()
    if not host or port <= 0:
        return None
    return BonjourPeer(instance_name=instance_name, host=host, port=port, txt=txt)


def discover_bonjour_peers(
    *,
    service_type: str = BONJOUR_SERVICE_TYPE,
    timeout_seconds: float = 1.5,
    static_peers: Sequence[BonjourPeer] = (),
) -> tuple[BonjourPeer, ...]:
    """Discover cluster peers on LAN via macOS Bonjour (``dns-sd``) or static fallback."""
    discovered: dict[str, BonjourPeer] = {p.instance_name: p for p in static_peers}
    if sys.platform != "darwin":
        return tuple(discovered.values())

    try:
        proc = subprocess.Popen(
            ["dns-sd", "-B", service_type, "local."],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        try:
            stdout, _ = proc.communicate(timeout=max(0.2, timeout_seconds * 0.5))
        except subprocess.TimeoutExpired:
            proc.terminate()
            stdout, _ = proc.communicate(timeout=1.0)
        instances = parse_dns_sd_browse_output(stdout or "")
    except Exception:  # noqa: BLE001
        instances = ()

    for inst in instances:
        try:
            lproc = subprocess.Popen(
                ["dns-sd", "-L", inst, service_type, "local."],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            try:
                lout, _ = lproc.communicate(timeout=max(0.2, timeout_seconds * 0.4))
            except subprocess.TimeoutExpired:
                lproc.terminate()
                lout, _ = lproc.communicate(timeout=1.0)
            peer = parse_dns_sd_lookup_output(inst, lout or "")
            if peer is not None:
                discovered[peer.instance_name] = peer
        except Exception:  # noqa: BLE001
            continue
    return tuple(discovered.values())


class BonjourServiceAdvertiser:
    """Advertise this Mac node via OS-native Bonjour ``dns-sd -R``."""

    def __init__(
        self,
        node: MacNodeSpec,
        *,
        service_type: str = BONJOUR_SERVICE_TYPE,
    ) -> None:
        self._node = node
        self._service_type = service_type
        self._proc: subprocess.Popen[str] | None = None

    @property
    def active(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> bool:
        if sys.platform != "darwin" or self._proc is not None:
            return False
        txt_args = [
            f"node_id={self._node.node_id}",
            f"chip={self._node.chip_name.replace(' ', '_')}",
            f"usable_gb={self._node.usable_memory_bytes // (1 << 30)}",
            f"bw_gbps={int(self._node.resolved_bandwidth_gbps)}",
            f"rdma={int(self._node.rdma_available)}",
            f"island_id={self._node.island_id}",
        ]
        try:
            self._proc = subprocess.Popen(
                [
                    "dns-sd",
                    "-R",
                    self._node.node_id,
                    self._service_type,
                    "local.",
                    str(self._node.port),
                    *txt_args,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            return True
        except Exception:  # noqa: BLE001
            self._proc = None
            return False

    def stop(self) -> None:
        if self._proc is None:
            return
        try:
            self._proc.terminate()
            self._proc.wait(timeout=1.0)
        except Exception:  # noqa: BLE001
            try:
                self._proc.kill()
            except Exception:  # noqa: BLE001
                pass
        finally:
            self._proc = None


def probe_local_mac_node(
    *,
    node_id: str | None = None,
    host: str = "127.0.0.1",
    port: int = 29500,
    island_id: str = "island-0",
    usable_fraction: float = 0.75,
) -> MacNodeSpec:
    """Inspect local Apple Silicon (or portable host) hardware capabilities."""
    hostname = socket.gethostname()
    resolved_id = node_id or hostname
    total_mem = _host_memory_bytes()
    usable_mem = int(total_mem * usable_fraction)
    chip_name = platform.processor() or platform.machine() or "apple-silicon"
    gpu_cores = 0

    mps_mod = getattr(tp, "mps", None)
    if mps_mod is not None and callable(getattr(mps_mod, "is_available", None)):
        try:
            if mps_mod.is_available():
                props = mps_mod.get_device_properties()
                if isinstance(props, Mapping):
                    if props.get("name"):
                        chip_name = str(props["name"])
                    if isinstance(props.get("core_count"), int):
                        gpu_cores = int(props["core_count"])
                    rec = props.get("recommended_max_memory")
                    if isinstance(rec, (int, float)) and rec > 0:
                        usable_mem = min(total_mem, int(rec))
        except Exception:  # noqa: BLE001
            pass

    pg_tb = _native_pg_tb()
    rdma_ifaces: tuple[str, ...] = ()
    rdma_ok = False
    if pg_tb is not None:
        try:
            rdma_ifaces = tuple(pg_tb.probe_rdma_devices())
            rdma_ok = bool(pg_tb.is_rdma_available() and rdma_ifaces)
        except Exception:  # noqa: BLE001
            rdma_ifaces = ()
            rdma_ok = False

    tb_links = probe_thunderbolt_links()
    profile = estimate_apple_chip_profile(chip_name, gpu_cores)
    return MacNodeSpec(
        node_id=resolved_id,
        hostname=hostname,
        host=host,
        port=int(port),
        chip_name=chip_name,
        gpu_cores=gpu_cores,
        total_memory_bytes=total_mem,
        usable_memory_bytes=max(1, min(total_mem, usable_mem)),
        rdma_interfaces=rdma_ifaces,
        rdma_available=rdma_ok,
        tb_links=tb_links,
        island_id=island_id,
        memory_bandwidth_gbps=profile.memory_bandwidth_gbps,
        compute_tflops=profile.fp16_tflops,
    )


# ---------------------------------------------------------------------------
# Thin Consumer over Layer 0 tensorplay.distributed (backend="tb")
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ClusterTransportStats:
    transport_name: str
    all_reduces: int = 0
    p2p_sends: int = 0
    p2p_recvs: int = 0
    bytes_sent: int = 0
    bytes_received: int = 0
    rdma_direct_ops: int = 0
    striped_ops: int = 0


def _pickle_to_u8_tensor(obj: Any) -> tp.Tensor:
    buf = io.BytesIO()
    pickle.Pickler(buf, protocol=pickle.HIGHEST_PROTOCOL).dump(obj)
    arr = np.frombuffer(buf.getvalue(), dtype=np.uint8).copy()
    return tp.as_tensor(arr, dtype=tp.uint8)


def _u8_tensor_to_pickle(tensor: tp.Tensor, size: int) -> Any:
    raw = tensor.cpu().numpy().tobytes()[:size]
    return pickle.Unpickler(io.BytesIO(raw)).load()


class MacClusterCollectiveGroup:
    """Thin MegaInfer ``CollectiveGroup`` backed directly by Layer 0 ``ProcessGroupTB``.

    Supports two clean modes with zero duplicated transport logic:
    - **Standard SPMD mode** (default): delegates directly to
      ``tensorplay.distributed`` (``backend="tb"``), using an existing
      ``process_group`` or initializing one via ``dist.init_process_group``.
    - **Standalone native ``ProcessGroupTB`` mode** (when ``store`` is provided
      with ``standalone=True``): binds a native C++ ``ProcessGroupTB`` directly
      on that store so multi-rank subgroups can coexist in one process.
    """

    def __init__(
        self,
        *,
        rank: int = -1,
        world_size: int = -1,
        process_group: Any = None,
        store: Any = None,
        init_method: str | None = None,
        transport: str = "auto",
        group_name: str = "mac_cluster",
        connect_timeout: float = 15.0,
        standalone: bool = False,
    ) -> None:
        if transport not in {"auto", "tb_rdma", "rdma", "tcp", "mac_tcp", "tb_ring"}:
            raise MacClusterError(f"unsupported Mac cluster transport {transport!r}")
        pg_tb_cls = _native_pg_tb()
        if pg_tb_cls is None:
            raise MacClusterError(
                "Layer 0 native ProcessGroupTB is not compiled into tensorplay._C._distributed"
            )

        self._owns_dist_pg = False
        self._process_group: Any = None
        self._native_pg: Any = None
        self._closed = False
        self._timeout_ms = max(1, int(connect_timeout * 1000))

        if standalone:
            if store is None:
                raise MacClusterError("standalone mode requires a C++ Store instance")
            if world_size <= 0 or not 0 <= rank < world_size:
                raise MacClusterError("invalid rank/world_size for standalone MacClusterCollectiveGroup")
            opts_cls = _native_tb_options()
            opts = opts_cls()
            opts.group_name = str(group_name)
            opts.timeout_ms = self._timeout_ms
            if transport in {"tb_rdma", "rdma"}:
                opts.transport = "rdma"
            elif transport in {"tcp", "mac_tcp", "tb_ring"}:
                opts.transport = "tcp"
            else:
                opts.transport = "auto"
            self._native_pg = pg_tb_cls(store, int(rank), int(world_size), opts)
            self.rank = int(rank)
            self.world_size = int(world_size)
        else:
            if process_group is not None:
                self._process_group = process_group
            else:
                if not dist.is_initialized():
                    dist.init_process_group(
                        backend="tb",
                        init_method=init_method,
                        rank=int(rank),
                        world_size=int(world_size),
                        store=store,
                        group_name=str(group_name),
                        timeout=_dt.timedelta(seconds=connect_timeout),
                    )
                    self._owns_dist_pg = True
                self._process_group = dist.group.WORLD
            self.rank = int(dist.get_rank(self._process_group))
            self.world_size = int(dist.get_world_size(self._process_group))
            self._native_pg = getattr(self._process_group, "tb_pg", None)

        self.enabled = self.world_size > 1
        self.active_transport = (
            self._native_pg.active_transport()
            if self._native_pg is not None
            else "tb"
        )

    @property
    def stats(self) -> ClusterTransportStats:
        if self._native_pg is not None:
            raw = self._native_pg.stats()
            return ClusterTransportStats(
                transport_name=str(raw.active_transport),
                all_reduces=int(raw.all_reduces),
                p2p_sends=int(raw.p2p_sends),
                p2p_recvs=int(raw.p2p_recvs),
                bytes_sent=int(raw.bytes_sent),
                bytes_received=int(raw.bytes_received),
                rdma_direct_ops=int(raw.rdma_direct_ops),
                striped_ops=int(raw.striped_ops),
            )
        return ClusterTransportStats(transport_name=self.active_transport)

    def all_reduce(self, tensor: tp.Tensor) -> None:
        if not self.enabled:
            return
        if self._native_pg is not None and tensor.is_contiguous():
            self._native_pg.allreduce([tensor], dist.ReduceOp.SUM, self._timeout_ms).wait(-1)
            return
        if self._process_group is not None:
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=self._process_group)
            return
        buf = tensor.contiguous()
        self._native_pg.allreduce([buf], dist.ReduceOp.SUM, self._timeout_ms).wait(-1)
        tensor.copy_(buf)

    def all_reduce_async(self, tensor: tp.Tensor) -> Any:
        if not self.enabled:
            return None
        if self._process_group is not None:
            return dist.all_reduce(
                tensor, op=dist.ReduceOp.SUM, group=self._process_group, async_op=True
            )
        if not tensor.is_contiguous():
            raise MacClusterError("all_reduce_async requires a contiguous tensor")
        return self._native_pg.allreduce([tensor], dist.ReduceOp.SUM, self._timeout_ms)

    def broadcast_tensor(self, tensor: tp.Tensor, *, src: int = 0) -> None:
        if not self.enabled:
            return
        if self._native_pg is not None and tensor.is_contiguous():
            self._native_pg.broadcast([tensor], int(src), 0, self._timeout_ms).wait(-1)
            return
        if self._process_group is not None:
            dist.broadcast(tensor, src=int(src), group=self._process_group)
            return
        buf = tensor.contiguous()
        self._native_pg.broadcast([buf], int(src), 0, self._timeout_ms).wait(-1)
        tensor.copy_(buf)

    def all_reduce_add_rms_norm(
        self,
        partial: tp.Tensor,
        residual: tp.Tensor,
        weight: tp.Tensor,
        eps: float = 1e-6,
    ) -> tuple[tp.Tensor, tp.Tensor]:
        """AllReduce ``partial`` in place, fuse residual add, and run Layer 0 RMSNorm."""
        self.all_reduce(partial)
        updated = residual + partial
        normed = mega_ops.rms_norm(updated, weight, eps)
        return normed, updated

    def send_activation(self, tensor: tp.Tensor, dst: int, tag: int = 0) -> None:
        """Zero-metadata fixed-shape P2P send for steady-state pipeline decode."""
        buf = tensor.detach()
        if not buf.is_contiguous():
            buf = buf.contiguous()
        wire_tag = _P2P_FIXED_TAG_OFFSET + int(tag)
        if self._native_pg is not None:
            self._native_pg.send_sync(buf, int(dst), wire_tag)
            return
        dist.send(buf, dst=int(dst), group=self._process_group, tag=wire_tag)

    def recv_activation_into(self, out: tp.Tensor, src: int, tag: int = 0) -> tp.Tensor:
        """Zero-metadata fixed-shape P2P recv directly into a pre-allocated buffer."""
        if not out.is_contiguous():
            raise MacClusterError("recv_activation_into requires a contiguous destination tensor")
        wire_tag = _P2P_FIXED_TAG_OFFSET + int(tag)
        if self._native_pg is not None:
            self._native_pg.recv_sync(out, int(src), wire_tag)
            return out
        dist.recv(out, src=int(src), group=self._process_group, tag=wire_tag)
        return out

    def send_tensor(self, tensor: tp.Tensor, dst: int, tag: int = 0) -> None:
        """Send a dynamic-shape activation tensor (with header) to pipeline stage ``dst``."""
        if tensor.dtype not in _DTYPE_TO_CODE:
            raise MacClusterError(f"unsupported tensor dtype for P2P send: {tensor.dtype}")
        buf = tensor.detach()
        if not buf.is_contiguous():
            buf = buf.contiguous()
        shape = tuple(int(d) for d in buf.shape)
        if len(shape) > 8:
            raise MacClusterError("send_tensor supports tensors up to 8 dimensions")
        meta = [int(_DTYPE_TO_CODE[buf.dtype]), len(shape)] + list(shape) + [0] * (8 - len(shape))
        meta_t = tp.tensor(meta, dtype=tp.int64)
        meta_tag = _P2P_META_TAG_OFFSET + int(tag)
        data_tag = _P2P_DATA_TAG_OFFSET + int(tag)
        if self._native_pg is not None:
            self._native_pg.send_sync(meta_t, int(dst), meta_tag)
            self._native_pg.send_sync(buf, int(dst), data_tag)
        else:
            dist.send(meta_t, dst=int(dst), group=self._process_group, tag=meta_tag)
            dist.send(buf, dst=int(dst), group=self._process_group, tag=data_tag)

    def recv_tensor(
        self,
        src: int,
        *,
        device: tp.device | str = "cpu",
        tag: int = 0,
    ) -> tp.Tensor:
        """Receive a dynamic-shape activation tensor from upstream pipeline stage ``src``."""
        meta_t = tp.empty((10,), dtype=tp.int64)
        meta_tag = _P2P_META_TAG_OFFSET + int(tag)
        data_tag = _P2P_DATA_TAG_OFFSET + int(tag)
        if self._native_pg is not None:
            self._native_pg.recv_sync(meta_t, int(src), meta_tag)
        else:
            dist.recv(meta_t, src=int(src), group=self._process_group, tag=meta_tag)
        meta_list = [int(x) for x in meta_t.tolist()]
        dtype_code = meta_list[0]
        ndim = meta_list[1]
        if dtype_code not in _CODE_TO_DTYPE:
            raise MacClusterError(f"unknown dtype code received over P2P: {dtype_code}")
        shape = tuple(meta_list[2 : 2 + ndim])
        out = tp.empty(shape, dtype=_CODE_TO_DTYPE[dtype_code], device=device)
        if self._native_pg is not None:
            self._native_pg.recv_sync(out, int(src), data_tag)
        else:
            dist.recv(out, src=int(src), group=self._process_group, tag=data_tag)
        return out

    def broadcast_object(self, obj: Any, *, src: int = 0) -> Any:
        if not self.enabled:
            return obj
        if self._process_group is not None:
            box = [obj if self.rank == src else None]
            dist.broadcast_object_list(box, src=int(src), group=self._process_group)
            return box[0]
        if self.rank == src:
            payload = _pickle_to_u8_tensor(obj)
            sz_t = tp.tensor([payload.numel()], dtype=tp.int64)
        else:
            sz_t = tp.zeros((1,), dtype=tp.int64)
        self._native_pg.broadcast([sz_t], int(src), 0, self._timeout_ms).wait(-1)
        nbytes = int(sz_t.item())
        if self.rank != src:
            payload = tp.empty((nbytes,), dtype=tp.uint8)
        self._native_pg.broadcast([payload], int(src), 0, self._timeout_ms).wait(-1)
        return obj if self.rank == src else _u8_tensor_to_pickle(payload, nbytes)

    def all_gather_object(self, obj: Any) -> list[Any]:
        if not self.enabled:
            return [obj]
        if self._process_group is not None:
            out: list[Any] = [None] * self.world_size
            dist.all_gather_object(out, obj, group=self._process_group)
            return out
        payload = _pickle_to_u8_tensor(obj)
        local_sz = tp.tensor([payload.numel()], dtype=tp.int64)
        all_sz = tp.empty((self.world_size,), dtype=tp.int64)
        self._native_pg.all_gather_into_tensor(all_sz, local_sz, self._timeout_ms).wait(-1)
        sizes = [int(x) for x in all_sz.tolist()]
        max_sz = max(sizes)
        padded = tp.zeros((max_sz,), dtype=tp.uint8)
        if payload.numel() > 0:
            padded[: payload.numel()].copy_(payload)
        gathered = tp.empty((self.world_size, max_sz), dtype=tp.uint8)
        self._native_pg.all_gather_into_tensor(gathered, padded, self._timeout_ms).wait(-1)
        return [_u8_tensor_to_pickle(gathered[r], sizes[r]) for r in range(self.world_size)]

    def barrier(self) -> None:
        if not self.enabled:
            return
        if self._native_pg is not None:
            self._native_pg.barrier_sync(self._timeout_ms)
        else:
            dist.barrier(group=self._process_group)

    def check_health(self) -> None:
        self.barrier()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.enabled = False
        if self._owns_dist_pg and dist.is_initialized():
            dist.destroy_process_group(self._process_group)
            self._process_group = None
            self._native_pg = None
        elif self._process_group is None and self._native_pg is not None:
            self._native_pg.destroy()
            self._native_pg = None


# ---------------------------------------------------------------------------
# Bandwidth- & Topology-Aware Heterogeneous Multi-Mac Sharding Planner
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RankPlacement:
    """Frozen per-rank model slice and Metal 4 Graph segmentation plan."""

    rank: int
    node_id: str
    island_id: str
    tp_rank: int
    tp_size: int
    pp_rank: int
    pp_size: int
    layer_start: int
    layer_end: int
    estimated_weight_bytes: int
    estimated_kv_budget_bytes: int
    graph_segments_per_layer: int
    role: str = "unified"  # "unified", "prefill", or "decode"

    @property
    def num_layers(self) -> int:
        return self.layer_end - self.layer_start


@dataclass(frozen=True, slots=True)
class MacClusterShardingPlan:
    """Complete sharding, transport, and segmented-graph plan for a Mac cluster."""

    strategy: str  # "tp", "pp", "hybrid", or "disaggregated"
    transport: str  # "tb_rdma" or "tb_tcp"
    stripe_count: int
    world_size: int
    tp_size: int
    pp_size: int
    total_layers: int
    model_weight_bytes: int
    placements: tuple[RankPlacement, ...]
    estimated_decode_tpot_ms: float = 0.0
    estimated_comm_ms_per_token: float = 0.0
    bottleneck_node_id: str = ""
    planning_time_us: float = 0.0
    disaggregated_roles: Mapping[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def allocate_layers_proportionally(
    num_layers: int,
    budgets: Sequence[int],
) -> tuple[int, ...]:
    """Largest-remainder proportional layer split guaranteeing >= 1 layer/stage."""
    stages = len(budgets)
    if stages <= 0:
        raise MacClusterError("at least one stage is required")
    if num_layers < stages:
        raise MacClusterError(
            f"cannot distribute {num_layers} layers across {stages} pipeline stages"
        )
    if any(b <= 0 for b in budgets):
        raise MacClusterError("stage memory budgets must be positive")
    if stages == 1:
        return (num_layers,)

    base = [1] * stages
    remaining = num_layers - stages
    total_budget = float(sum(budgets))
    exact = [(remaining * float(b)) / total_budget for b in budgets]
    floors = [int(math.floor(x)) for x in exact]
    counts = [base[i] + floors[i] for i in range(stages)]
    leftover = num_layers - sum(counts)
    remainders = sorted(
        range(stages),
        key=lambda idx: (exact[idx] - floors[idx], budgets[idx], -idx),
        reverse=True,
    )
    for idx in remainders[:leftover]:
        counts[idx] += 1
    return tuple(counts)


def allocate_layers_bandwidth_weighted(
    num_layers: int,
    memory_budgets: Sequence[int],
    bandwidths_gbps: Sequence[float],
    bytes_per_layer: float,
) -> tuple[int, ...]:
    """Allocate layers proportional to memory bandwidth under strict per-stage VRAM caps.

    Minimizes the bottleneck decode stage time ``max_i (L_i * bytes_per_layer / bw_i)``
    while guaranteeing every stage holds ``>= 1`` layer and fits strictly within its
    usable GPU working set minus KV cache reserve.
    """
    stages = len(memory_budgets)
    if stages <= 0 or len(bandwidths_gbps) != stages:
        raise MacClusterError("memory_budgets and bandwidths_gbps must have matching length")
    if num_layers < stages:
        raise MacClusterError(
            f"cannot distribute {num_layers} layers across {stages} pipeline stages"
        )
    if any(b <= 0 for b in memory_budgets) or any(bw <= 0.0 for bw in bandwidths_gbps):
        raise MacClusterError("stage budgets and bandwidths must be positive")
    if stages == 1:
        return (num_layers,)

    # Maximum layers each stage can safely hold without violating its usable VRAM cap.
    layer_sz = max(1.0, float(bytes_per_layer))
    max_cap = [max(1, int(math.floor(float(mem) / layer_sz))) for mem in memory_budgets]
    if sum(max_cap) < num_layers:
        # Cluster aggregate memory is tight; fall back to memory-proportional split
        # so the caller gets the closest memory-balanced assignment.
        return allocate_layers_proportionally(num_layers, memory_budgets)

    counts = [1] * stages
    remaining = num_layers - stages
    # Greedy water-filling: assign each remaining layer to the feasible stage
    # whose post-assignment stage latency (count + 1) / bw_i is smallest!
    # This is mathematically optimal for minimizing max_i (L_i / bw_i) under
    # integer constraints and per-stage capacity bounds.
    for _ in range(remaining):
        best_idx = -1
        best_cost = float("inf")
        for idx in range(stages):
            if counts[idx] >= max_cap[idx]:
                continue
            projected_cost = (counts[idx] + 1) / float(bandwidths_gbps[idx])
            if projected_cost < best_cost - 1e-12 or (
                abs(projected_cost - best_cost) <= 1e-12
                and (best_idx < 0 or memory_budgets[idx] > memory_budgets[best_idx])
            ):
                best_cost = projected_cost
                best_idx = idx
        if best_idx < 0:
            raise MacClusterError("insufficient aggregate stage capacity for requested layers")
        counts[best_idx] += 1
    return tuple(counts)


def _estimate_plan_perf(
    *,
    strategy: str,
    transport: str,
    stripe_count: int,
    nodes: Sequence[MacNodeSpec],
    placements: Sequence[RankPlacement],
    num_layers: int,
    hidden_size: int = 4096,
) -> tuple[float, float, str]:
    """Return ``(estimated_tpot_ms, comm_ms_per_token, bottleneck_node_id)``."""
    node_map = {n.node_id: n for n in nodes}
    if strategy == "tp":
        # In TP every rank runs all layers with 1/W weight bytes and syncs 2x/layer.
        per_hop_ms = 0.016 if transport == "tb_rdma" else 0.045
        comm_ms = (2.0 * num_layers * per_hop_ms) if len(nodes) > 1 else 0.0
        worst_compute = 0.0
        bottleneck = nodes[0].node_id
        for p in placements:
            bw = node_map[p.node_id].resolved_bandwidth_gbps
            comp_ms = (float(p.estimated_weight_bytes) / (bw * 1e9)) * 1000.0
            if comp_ms > worst_compute:
                worst_compute = comp_ms
                bottleneck = p.node_id
        return worst_compute + comm_ms, comm_ms, bottleneck

    if strategy == "pp":
        per_hop_ms = 0.015 if transport == "tb_rdma" else 0.040
        comm_ms = float(max(0, len(placements) - 1)) * per_hop_ms
        # Sequential single-stream decode sums stage times; pipelined throughput
        # is governed by bottleneck stage. Report total TPOT and bottleneck node.
        total_comp = 0.0
        worst_stage = -1.0
        bottleneck = nodes[0].node_id
        for p in placements:
            bw = node_map[p.node_id].resolved_bandwidth_gbps
            stage_ms = (float(p.estimated_weight_bytes) / (bw * 1e9)) * 1000.0
            total_comp += stage_ms
            if stage_ms > worst_stage:
                worst_stage = stage_ms
                bottleneck = p.node_id
        return total_comp + comm_ms, comm_ms, bottleneck

    if strategy == "hybrid":
        # Group by pp_rank; each stage runs TP inside its TB5 island, then P2P across stages.
        stages: dict[int, list[RankPlacement]] = {}
        for p in placements:
            stages.setdefault(p.pp_rank, []).append(p)
        total_tpot = 0.0
        total_comm = 0.0
        worst_stage = -1.0
        bottleneck = nodes[0].node_id
        for pp_idx in sorted(stages):
            members = stages[pp_idx]
            stage_tp = members[0].tp_size
            stage_layers = members[0].num_layers
            all_rdma = all(node_map[m.node_id].rdma_available for m in members)
            tp_comm = (
                2.0 * stage_layers * (0.016 if all_rdma else 0.045)
                if stage_tp > 1
                else 0.0
            )
            stage_comp = 0.0
            stage_bn = members[0].node_id
            for m in members:
                bw = node_map[m.node_id].resolved_bandwidth_gbps
                c_ms = (float(m.estimated_weight_bytes) / (bw * 1e9)) * 1000.0
                if c_ms > stage_comp:
                    stage_comp = c_ms
                    stage_bn = m.node_id
            stage_total = stage_comp + tp_comm
            total_tpot += stage_total
            total_comm += tp_comm
            if stage_total > worst_stage:
                worst_stage = stage_total
                bottleneck = stage_bn
        pp_hops = max(0, len(stages) - 1) * 0.040
        return total_tpot + pp_hops, total_comm + pp_hops, bottleneck

    # Disaggregated Prefill/Decode: decode TPOT is determined solely by the decode pool.
    decode_members = [p for p in placements if p.role == "decode"] or list(placements)
    decode_bw = sum(node_map[p.node_id].resolved_bandwidth_gbps for p in decode_members)
    decode_bytes = sum(p.estimated_weight_bytes for p in decode_members)
    per_hop_ms = 0.016 if transport == "tb_rdma" else 0.045
    comm_ms = (2.0 * num_layers * per_hop_ms) if len(decode_members) > 1 else 0.0
    tpot_ms = (float(decode_bytes) / max(1.0, decode_bw * 1e9)) * 1000.0 + comm_ms
    bottleneck = min(decode_members, key=lambda p: node_map[p.node_id].resolved_bandwidth_gbps).node_id
    return tpot_ms, comm_ms, bottleneck


def plan_mac_cluster_sharding(
    *,
    nodes: Sequence[MacNodeSpec],
    num_layers: int,
    model_weight_bytes: int,
    num_kv_heads: int,
    kv_reserve_bytes_per_node: int = 2 << 30,
    strategy: str = "auto",
    embed_lm_head_bytes: int = 0,
    bandwidth_weighted: bool = True,
    prefer_disaggregated: bool = False,
) -> MacClusterShardingPlan:
    """Compute optimal TP / PP / Hybrid / Disaggregated placement across 1-16 Macs."""
    t_plan_start = time.perf_counter_ns()
    if not nodes:
        raise MacClusterError("cluster must contain at least one MacNodeSpec")
    if num_layers <= 0 or model_weight_bytes <= 0 or num_kv_heads <= 0:
        raise MacClusterError("model dimensions and weight bytes must be positive")
    if strategy not in {"auto", "tp", "pp", "hybrid", "disaggregated"}:
        raise MacClusterError(f"unsupported sharding strategy {strategy!r}")

    world_size = len(nodes)
    all_rdma = all(n.rdma_available for n in nodes)
    transport = "tb_rdma" if (world_size > 1 and all_rdma) else "tb_tcp"
    min_rdma_links = (
        min((len(n.rdma_interfaces) for n in nodes), default=1)
        if transport == "tb_rdma"
        else 1
    )
    stripe_count = max(1, min(min_rdma_links, MAX_TB5_STRIPES))

    islands: dict[str, list[MacNodeSpec]] = {}
    for node in nodes:
        islands.setdefault(node.island_id, []).append(node)
    island_list = list(islands.values())

    non_embed_bytes = max(1, model_weight_bytes - embed_lm_head_bytes)
    bytes_per_layer = non_embed_bytes / float(num_layers)

    def _can_hybrid_islands(groups: list[list[MacNodeSpec]]) -> bool:
        if len(groups) < 2:
            return False
        has_tp_island = any(len(g) > 1 for g in groups)
        if not has_tp_island:
            return False
        return all(num_kv_heads % len(g) == 0 for g in groups)

    if strategy == "auto":
        if prefer_disaggregated and world_size >= 2:
            chosen = "disaggregated"
        elif _can_hybrid_islands(island_list):
            chosen = "hybrid"
        else:
            min_mem = min(n.usable_memory_bytes for n in nodes)
            max_mem = max(n.usable_memory_bytes for n in nodes)
            min_bw = min(n.resolved_bandwidth_gbps for n in nodes)
            max_bw = max(n.resolved_bandwidth_gbps for n in nodes)
            tp_shard_bytes = math.ceil(model_weight_bytes / world_size)
            tp_fits = (tp_shard_bytes + kv_reserve_bytes_per_node) <= min_mem
            mem_homogeneous = (max_mem / max(1, min_mem)) <= 1.25
            bw_balanced = (max_bw / max(1.0, min_bw)) <= 1.5
            if (
                world_size > 1
                and mem_homogeneous
                and bw_balanced
                and tp_fits
                and (num_kv_heads % world_size == 0)
            ):
                chosen = "tp"
            elif world_size == 1:
                chosen = "tp"
            else:
                chosen = "pp"
    else:
        chosen = strategy

    if chosen == "tp":
        if num_kv_heads % world_size != 0:
            raise MacClusterError(
                f"TP={world_size} requires num_kv_heads ({num_kv_heads}) "
                "divisible by world_size"
            )
        shard_bytes = math.ceil(model_weight_bytes / world_size)
        for node in nodes:
            if world_size > 1 and shard_bytes + kv_reserve_bytes_per_node > node.usable_memory_bytes:
                raise MacClusterError(
                    f"node {node.node_id!r} cannot fit TP={world_size} shard "
                    f"({shard_bytes} B + {kv_reserve_bytes_per_node} B KV > "
                    f"{node.usable_memory_bytes} B usable)"
                )
        placements = tuple(
            RankPlacement(
                rank=idx,
                node_id=node.node_id,
                island_id=node.island_id,
                tp_rank=idx,
                tp_size=world_size,
                pp_rank=0,
                pp_size=1,
                layer_start=0,
                layer_end=num_layers,
                estimated_weight_bytes=shard_bytes,
                estimated_kv_budget_bytes=max(0, node.usable_memory_bytes - shard_bytes),
                graph_segments_per_layer=2 if world_size > 1 else 1,
            )
            for idx, node in enumerate(nodes)
        )
        tpot_ms, comm_ms, bn = _estimate_plan_perf(
            strategy="tp",
            transport=transport,
            stripe_count=stripe_count,
            nodes=nodes,
            placements=placements,
            num_layers=num_layers,
        )
        return MacClusterShardingPlan(
            strategy="tp",
            transport=transport,
            stripe_count=stripe_count,
            world_size=world_size,
            tp_size=world_size,
            pp_size=1,
            total_layers=num_layers,
            model_weight_bytes=model_weight_bytes,
            placements=placements,
            estimated_decode_tpot_ms=tpot_ms,
            estimated_comm_ms_per_token=comm_ms,
            bottleneck_node_id=bn,
            planning_time_us=(time.perf_counter_ns() - t_plan_start) / 1000.0,
        )

    if chosen == "pp":
        budgets = [
            max(1, n.usable_memory_bytes - kv_reserve_bytes_per_node)
            for n in nodes
        ]
        if bandwidth_weighted:
            bws = [n.resolved_bandwidth_gbps for n in nodes]
            layer_counts = allocate_layers_bandwidth_weighted(
                num_layers, budgets, bws, bytes_per_layer
            )
        else:
            layer_counts = allocate_layers_proportionally(num_layers, budgets)
        placements_list: list[RankPlacement] = []
        cursor = 0
        for idx, (node, count) in enumerate(zip(nodes, layer_counts, strict=True)):
            extra = (
                embed_lm_head_bytes
                if (idx == 0 or idx == world_size - 1)
                else 0
            )
            est_w = int(math.ceil(count * bytes_per_layer)) + extra
            placements_list.append(
                RankPlacement(
                    rank=idx,
                    node_id=node.node_id,
                    island_id=node.island_id,
                    tp_rank=0,
                    tp_size=1,
                    pp_rank=idx,
                    pp_size=world_size,
                    layer_start=cursor,
                    layer_end=cursor + count,
                    estimated_weight_bytes=est_w,
                    estimated_kv_budget_bytes=max(0, node.usable_memory_bytes - est_w),
                    graph_segments_per_layer=1,
                )
            )
            cursor += count
        placements = tuple(placements_list)
        tpot_ms, comm_ms, bn = _estimate_plan_perf(
            strategy="pp",
            transport=transport,
            stripe_count=stripe_count,
            nodes=nodes,
            placements=placements,
            num_layers=num_layers,
        )
        return MacClusterShardingPlan(
            strategy="pp",
            transport=transport,
            stripe_count=stripe_count,
            world_size=world_size,
            tp_size=1,
            pp_size=world_size,
            total_layers=num_layers,
            model_weight_bytes=model_weight_bytes,
            placements=placements,
            estimated_decode_tpot_ms=tpot_ms,
            estimated_comm_ms_per_token=comm_ms,
            bottleneck_node_id=bn,
            planning_time_us=(time.perf_counter_ns() - t_plan_start) / 1000.0,
        )

    if chosen == "disaggregated":
        if world_size < 2:
            raise MacClusterError("disaggregated strategy requires at least 2 nodes")
        # Assign highest compute-to-bandwidth ratio nodes that fit the model (or a shard)
        # to prefill, and highest aggregate memory-bandwidth nodes to decode.
        ranked_for_prefill = sorted(
            nodes,
            key=lambda n: (
                n.resolved_tflops / max(1.0, n.resolved_bandwidth_gbps),
                n.resolved_tflops,
                n.usable_memory_bytes,
            ),
            reverse=True,
        )
        # Select minimal prefill pool that can hold the full model + KV reserve.
        prefill_nodes: list[MacNodeSpec] = []
        prefill_mem = 0
        for cand in ranked_for_prefill:
            if len(prefill_nodes) >= world_size - 1:
                break
            prefill_nodes.append(cand)
            prefill_mem += max(1, cand.usable_memory_bytes - kv_reserve_bytes_per_node)
            if prefill_mem >= model_weight_bytes and (
                num_kv_heads % len(prefill_nodes) == 0
            ):
                break
        prefill_ids = {n.node_id for n in prefill_nodes}
        decode_nodes = [n for n in nodes if n.node_id not in prefill_ids]
        if not decode_nodes:
            decode_nodes = [prefill_nodes.pop()]
            prefill_ids = {n.node_id for n in prefill_nodes}

        disagg_placements: list[RankPlacement] = []
        roles: dict[str, str] = {}
        global_rank = 0
        for role_name, pool in (("prefill", prefill_nodes), ("decode", decode_nodes)):
            pool_sz = len(pool)
            use_tp = pool_sz == 1 or (
                num_kv_heads % pool_sz == 0
                and all(
                    math.ceil(model_weight_bytes / pool_sz) + kv_reserve_bytes_per_node
                    <= n.usable_memory_bytes
                    for n in pool
                )
            )
            if use_tp:
                shard_b = math.ceil(model_weight_bytes / pool_sz)
                for tp_idx, node in enumerate(pool):
                    roles[node.node_id] = role_name
                    disagg_placements.append(
                        RankPlacement(
                            rank=global_rank,
                            node_id=node.node_id,
                            island_id=node.island_id,
                            tp_rank=tp_idx,
                            tp_size=pool_sz,
                            pp_rank=0,
                            pp_size=1,
                            layer_start=0,
                            layer_end=num_layers,
                            estimated_weight_bytes=shard_b,
                            estimated_kv_budget_bytes=max(0, node.usable_memory_bytes - shard_b),
                            graph_segments_per_layer=2 if pool_sz > 1 else 1,
                            role=role_name,
                        )
                    )
                    global_rank += 1
            else:
                budgets = [max(1, n.usable_memory_bytes - kv_reserve_bytes_per_node) for n in pool]
                bws = [n.resolved_bandwidth_gbps for n in pool]
                counts = allocate_layers_bandwidth_weighted(
                    num_layers, budgets, bws, bytes_per_layer
                )
                cursor = 0
                for pp_idx, (node, cnt) in enumerate(zip(pool, counts, strict=True)):
                    roles[node.node_id] = role_name
                    est_w = int(math.ceil(cnt * bytes_per_layer))
                    disagg_placements.append(
                        RankPlacement(
                            rank=global_rank,
                            node_id=node.node_id,
                            island_id=node.island_id,
                            tp_rank=0,
                            tp_size=1,
                            pp_rank=pp_idx,
                            pp_size=pool_sz,
                            layer_start=cursor,
                            layer_end=cursor + cnt,
                            estimated_weight_bytes=est_w,
                            estimated_kv_budget_bytes=max(0, node.usable_memory_bytes - est_w),
                            graph_segments_per_layer=1,
                            role=role_name,
                        )
                    )
                    global_rank += 1
                    cursor += cnt

        placements = tuple(disagg_placements)
        tpot_ms, comm_ms, bn = _estimate_plan_perf(
            strategy="disaggregated",
            transport=transport,
            stripe_count=stripe_count,
            nodes=nodes,
            placements=placements,
            num_layers=num_layers,
        )
        return MacClusterShardingPlan(
            strategy="disaggregated",
            transport=transport,
            stripe_count=stripe_count,
            world_size=world_size,
            tp_size=len(decode_nodes),
            pp_size=1,
            total_layers=num_layers,
            model_weight_bytes=model_weight_bytes,
            placements=placements,
            estimated_decode_tpot_ms=tpot_ms,
            estimated_comm_ms_per_token=comm_ms,
            bottleneck_node_id=bn,
            planning_time_us=(time.perf_counter_ns() - t_plan_start) / 1000.0,
            disaggregated_roles=roles,
        )

    # Hybrid TP x PP: TP within each TB5 RDMA island, PP across slower links.
    # Supports both symmetric islands (e.g. 2x TP=2) and asymmetric islands
    # (e.g. 2x M4 Max TB5 island + 1x M3 Ultra over 10GbE).
    if len(island_list) < 2:
        raise MacClusterError("hybrid strategy requires at least 2 islands")
    for group in island_list:
        if num_kv_heads % len(group) != 0:
            raise MacClusterError(
                f"hybrid island TP={len(group)} requires num_kv_heads "
                f"({num_kv_heads}) divisible by island size"
            )
    pp_size = len(island_list)
    island_budgets = [
        max(
            1,
            min(max(1, n.usable_memory_bytes - kv_reserve_bytes_per_node) for n in group)
            * len(group),
        )
        for group in island_list
    ]
    island_bws = [
        min(n.resolved_bandwidth_gbps for n in group) * len(group)
        for group in island_list
    ]
    if bandwidth_weighted:
        stage_layers = allocate_layers_bandwidth_weighted(
            num_layers, island_budgets, island_bws, bytes_per_layer
        )
    else:
        stage_layers = allocate_layers_proportionally(num_layers, island_budgets)

    hybrid_placements: list[RankPlacement] = []
    cursor = 0
    global_rank = 0
    for pp_idx, (group, count) in enumerate(zip(island_list, stage_layers, strict=True)):
        local_tp = len(group)
        stage_bytes = int(math.ceil((count * bytes_per_layer) / local_tp))
        for tp_idx, node in enumerate(group):
            hybrid_placements.append(
                RankPlacement(
                    rank=global_rank,
                    node_id=node.node_id,
                    island_id=node.island_id,
                    tp_rank=tp_idx,
                    tp_size=local_tp,
                    pp_rank=pp_idx,
                    pp_size=pp_size,
                    layer_start=cursor,
                    layer_end=cursor + count,
                    estimated_weight_bytes=stage_bytes,
                    estimated_kv_budget_bytes=max(
                        0, node.usable_memory_bytes - stage_bytes
                    ),
                    graph_segments_per_layer=2 if local_tp > 1 else 1,
                )
            )
            global_rank += 1
        cursor += count

    placements = tuple(hybrid_placements)
    tpot_ms, comm_ms, bn = _estimate_plan_perf(
        strategy="hybrid",
        transport=transport,
        stripe_count=stripe_count,
        nodes=nodes,
        placements=placements,
        num_layers=num_layers,
    )
    max_tp = max(len(g) for g in island_list)
    return MacClusterShardingPlan(
        strategy="hybrid",
        transport=transport,
        stripe_count=stripe_count,
        world_size=world_size,
        tp_size=max_tp,
        pp_size=pp_size,
        total_layers=num_layers,
        model_weight_bytes=model_weight_bytes,
        placements=placements,
        estimated_decode_tpot_ms=tpot_ms,
        estimated_comm_ms_per_token=comm_ms,
        bottleneck_node_id=bn,
        planning_time_us=(time.perf_counter_ns() - t_plan_start) / 1000.0,
    )


# ---------------------------------------------------------------------------
# Segmented Accelerator Graph Executor (bridges Metal 4 Graph <-> Collectives)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class SegmentedGraphStats:
    executions: int = 0
    captured_segments: int = 0
    collective_calls: int = 0
    total_segment_ns: int = 0
    total_collective_ns: int = 0
    uses_metal4_replay: bool = False
    uses_preencoded_metal4: bool = False


class SegmentedGraphExecutor:
    """Interleave pre-captured ``tp.accelerator.Graph`` segments with collectives.

    Each compute segment between collective boundaries is captured ONCE into a
    reusable pre-encoded Metal 4 ``MTL4CommandBuffer`` (or CUDA Graph) using a
    shared graph memory pool. Steady-state decode replays every segment with
    zero per-token graph reconstruction and zero intermediate tensor allocation.
    """

    def __init__(
        self,
        segment_fns: Sequence[Callable[[tp.Tensor], tp.Tensor]],
        collective_hooks: Sequence[Callable[[tp.Tensor], None] | None],
        *,
        sample_input: tp.Tensor,
        capture: bool = True,
    ) -> None:
        if not segment_fns:
            raise MacClusterError("SegmentedGraphExecutor requires at least 1 segment")
        if len(collective_hooks) != len(segment_fns):
            raise MacClusterError(
                "collective_hooks must have the same length as segment_fns"
            )
        self._segment_fns = tuple(segment_fns)
        self._collective_hooks = tuple(collective_hooks)
        self._device = sample_input.device
        self._static_in = sample_input.clone()
        self._static_outs: list[tp.Tensor] = []
        self._graphs: list[Any] = []
        self.stats = SegmentedGraphStats()
        self._captured = False
        if capture and tp.accelerator.is_graph_supported(self._device):
            self._capture_segments()

    @property
    def is_captured(self) -> bool:
        return self._captured

    def _capture_segments(self) -> None:
        from megainfer.runtime.graphs import (
            _create_capture_stream,
            _stream_ctx,
            _sync_stream,
            _wait_stream,
        )

        capture_stream, current_stream = _create_capture_stream(self._device)
        pool = tp.accelerator.graph_pool_handle(self._device)
        cur = self._static_in
        graphs: list[Any] = []
        outs: list[tp.Tensor] = []

        for seg_fn, hook in zip(self._segment_fns, self._collective_hooks, strict=True):
            with _stream_ctx(self._device, capture_stream), tp.inference_mode():
                for _ in range(2):
                    _ = seg_fn(cur)
            _sync_stream(self._device, capture_stream)
            _wait_stream(current_stream, capture_stream)

            g = tp.accelerator.Graph(device=self._device)
            with tp.accelerator.graph(
                g, pool=pool, stream=capture_stream
            ), tp.inference_mode():
                out = seg_fn(cur)
            with _stream_ctx(self._device, capture_stream):
                g.replay()
            _sync_stream(self._device, capture_stream)
            graphs.append(g)
            outs.append(out)
            if hook is not None:
                hook(out)
            cur = out

        self._graphs = graphs
        self._static_outs = outs
        self._captured = True
        self.stats.captured_segments = len(graphs)
        if graphs:
            m4_fn = getattr(graphs[0], "uses_metal4_replay", None)
            pre_fn = getattr(graphs[0], "uses_preencoded_metal4", None)
            self.stats.uses_metal4_replay = bool(callable(m4_fn) and m4_fn())
            self.stats.uses_preencoded_metal4 = (
                bool(pre_fn()) if callable(pre_fn) else self.stats.uses_metal4_replay
            )

    @tp.inference_mode()
    def run(self, x: tp.Tensor) -> tp.Tensor:
        self.stats.executions += 1
        if self._captured:
            if x.data_ptr() != self._static_in.data_ptr():
                self._static_in.copy_(x)
            for idx, (g, hook) in enumerate(
                zip(self._graphs, self._collective_hooks, strict=True)
            ):
                t0 = time.perf_counter_ns()
                g.replay()
                self.stats.total_segment_ns += time.perf_counter_ns() - t0
                if hook is not None:
                    tc = time.perf_counter_ns()
                    hook(self._static_outs[idx])
                    self.stats.total_collective_ns += time.perf_counter_ns() - tc
                    self.stats.collective_calls += 1
            return self._static_outs[-1]

        cur = x
        for seg_fn, hook in zip(
            self._segment_fns, self._collective_hooks, strict=True
        ):
            t0 = time.perf_counter_ns()
            cur = seg_fn(cur)
            self.stats.total_segment_ns += time.perf_counter_ns() - t0
            if hook is not None:
                tc = time.perf_counter_ns()
                hook(cur)
                self.stats.total_collective_ns += time.perf_counter_ns() - tc
                self.stats.collective_calls += 1
        return cur


__all__ = [
    "APPLE_PAGE_SIZE",
    "AppleChipProfile",
    "BONJOUR_SERVICE_TYPE",
    "BonjourPeer",
    "BonjourServiceAdvertiser",
    "ClusterTransportStats",
    "MAX_TB5_STRIPES",
    "MacClusterCollectiveGroup",
    "MacClusterError",
    "MacClusterShardingPlan",
    "MacNodeSpec",
    "RDMA_STRIPE_THRESHOLD_BYTES",
    "RankPlacement",
    "SegmentedGraphExecutor",
    "SegmentedGraphStats",
    "ThunderboltLink",
    "allocate_layers_bandwidth_weighted",
    "allocate_layers_proportionally",
    "discover_bonjour_peers",
    "estimate_apple_chip_profile",
    "map_thunderbolt_rdma_interfaces",
    "parse_dns_sd_browse_output",
    "parse_dns_sd_lookup_output",
    "parse_hardware_ports_output",
    "parse_thunderbolt_profiler_json",
    "plan_mac_cluster_sharding",
    "probe_local_mac_node",
    "probe_thunderbolt_links",
]
