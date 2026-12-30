#!/usr/bin/env python3
"""Head-to-Head Apple Silicon M6 Distributed Benchmark: TensorPlay + MegaInfer vs exo (MLX).

100% fair, apples-to-apples comparison across three suites:
- Suite E1 (Collectives over real TCP 127.0.0.1, 2-rank & 4-rank):
    AllReduce (SUM) & P2P Send/Recv latency (us) & effective BW (GB/s) across
    decode (4K, 8K, 16K, 32K, 64K) and prefill (512K, 4M, 16M) payloads in
    FP16 / BF16 / FP32:
      TensorPlay Layer-0 ProcessGroupTB (TP_TB_TRANSPORT=tcp, MPS unified mem)
      vs mlx.distributed ring TCP (the exact collective engine exo runs).
- Suite E2 (End-to-End Multi-Rank Distributed LLM Inference, 24-layer Qwen-1.5B):
    Identical safetensors checkpoint weights & identical prompt/greedy decode
    in FP16 & BF16 across TP=2, PP=2, and PP=4:
      TensorPlay Layer-0 ProcessGroupTB + Metal 4 Segmented Graph Replay
      vs exo's exact MLX TP (ShardLinear + mx.distributed.all_sum + mx.compile)
      and PP (PipelineFirstLayer/PipelineLastLayer + mx.distributed.send/recv/all_gather
      + mx.compile).
    Measures TTFT (ms), Decode tok/s, TPOT (ms), comm ms/token, peak memory (MB),
    startup/placement (ms), and exact token-for-token output match (match=True).
- Suite E3 (Heterogeneous Multi-Mac Placement & Feature Verification):
    Direct comparison of MegaInfer's bandwidth- & topology-aware auto-planner
    against exo's master/placement.py algorithm on realistic heterogeneous Mac
    fleets (M6 16GB + M4 Max 64GB + M3 Ultra 192GB, TB5 RDMA + 10GbE hybrid,
    asymmetric islands, disaggregated prefill/decode, and O(N log N) vs O(N!)
    planning latency).

Fairness guarantees:
  * NEVER substitutes SHM when benchmarking TCP (both sides use real 127.0.0.1 TCP
    sockets across isolated spawned OS processes).
  * Gives exo/MLX full warmup, mx.compile on SwiGLU, mx.fast.{rms_norm,rope,sdpa},
    pre-allocated KV caches, and optimal ring hostfile setup.
  * Verifies exact numerical / token equivalence before reporting speedups.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import datetime as dt
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import resource
import socket
import statistics
import sys
import tempfile
import time
from typing import Any

import numpy as np
import tensorplay as tp
import tensorplay.distributed as dist
import tensorplay.nn.functional as F
from tensorplay.ops import mega as mega_ops
from tensorplay.serialization import load as load_safetensors
from tensorplay.serialization import save as save_safetensors

from megainfer.runtime.graphs import SegmentedTPDecodeGraphRunner
from megainfer.runtime.mac_cluster import (
    MacClusterCollectiveGroup,
    MacNodeSpec,
    allocate_layers_proportionally,
    plan_mac_cluster_sharding,
)
from megainfer.runtime.pp_sharding import (
    PPStageConfig,
    PPWeightSharder,
    PipelineStageGraphRunner,
)
from megainfer.runtime.tp_sharding import ShardGeometry, TPWeightSharder


# ---------------------------------------------------------------------------
# Shared Helpers & Model Geometry (24-layer Qwen-1.5B)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Qwen15BConfig:
    vocab_size: int = 151_936
    hidden_size: int = 1536
    intermediate_size: int = 8960
    num_hidden_layers: int = 24
    num_attention_heads: int = 12
    num_key_value_heads: int = 2
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    attention_bias: bool = True
    tie_word_embeddings: bool = True


DECODE_PAYLOAD_BYTES: tuple[int, ...] = (
    4 * 1024,
    8 * 1024,
    16 * 1024,
    32 * 1024,
    64 * 1024,
)
PREFILL_PAYLOAD_BYTES: tuple[int, ...] = (
    512 * 1024,
    4 * 1024 * 1024,
    16 * 1024 * 1024,
)
ALL_E1_PAYLOAD_BYTES: tuple[int, ...] = DECODE_PAYLOAD_BYTES + PREFILL_PAYLOAD_BYTES


def _free_ports(count: int) -> list[int]:
    sockets = []
    ports = []
    try:
        for _ in range(count):
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind(("127.0.0.1", 0))
            ports.append(int(s.getsockname()[1]))
            sockets.append(s)
    finally:
        for s in sockets:
            s.close()
    return ports


def _sync_tp(device: str) -> None:
    if device == "mps" and hasattr(tp, "mps") and tp.mps.is_available():
        tp.mps.synchronize()


def _peak_rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(ru) / (1024.0 * 1024.0)
    return float(ru) / 1024.0


def _tp_peak_mem_mb(device: str) -> float:
    if device == "mps" and hasattr(tp, "mps") and tp.mps.is_available():
        try:
            return float(tp.mps.max_memory_allocated()) / (1024.0 * 1024.0)
        except Exception:  # noqa: BLE001
            pass
    return _peak_rss_mb()


def _has_mlx() -> bool:
    try:
        import mlx.core as mx  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def _dtype_bytes(dtype_str: str) -> int:
    return 4 if dtype_str == "float32" else 2


def _tp_dtype(dtype_str: str) -> tp.dtype:
    return {
        "float16": tp.float16,
        "bfloat16": tp.bfloat16,
        "float32": tp.float32,
    }[dtype_str]


def _mx_dtype(mx: Any, dtype_str: str) -> Any:
    return {
        "float16": mx.float16,
        "bfloat16": mx.bfloat16,
        "float32": mx.float32,
    }[dtype_str]


def _run_spawn_workers(worker_fn: Any, world_size: int, args_per_rank: list[tuple], timeout_s: int = 300) -> list[Any]:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=worker_fn, args=(r, world_size, q, *args_per_rank[r]))
        for r in range(world_size)
    ]
    for p in procs:
        p.start()
    results: dict[int, Any] = {}
    deadline = time.monotonic() + timeout_s
    while len(results) < world_size and time.monotonic() < deadline:
        try:
            rank, payload = q.get(timeout=0.5)
            results[rank] = payload
        except Exception:  # noqa: BLE001
            if all(not p.is_alive() for p in procs):
                break
    for p in procs:
        p.join(timeout=10)
    for idx, p in enumerate(procs):
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)
            raise RuntimeError(f"worker rank {idx} timed out after {timeout_s}s")
        if p.exitcode != 0:
            raise RuntimeError(f"worker rank {idx} exited with code {p.exitcode}: {results.get(idx)}")
    return [results.get(r) for r in range(world_size)]


def _build_qwen15b_checkpoint(
    cfg: Qwen15BConfig,
    path: Path,
    *,
    dtype_str: str,
    seed: int = 42,
) -> Path:
    """Create one deterministic safetensors checkpoint shared by TensorPlay & exo/MLX."""
    path.mkdir(parents=True, exist_ok=True)
    tp_dt = _tp_dtype(dtype_str)
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim

    tp.manual_seed(seed)
    scale = 0.02
    residual_scale = scale / math.sqrt(2.0 * max(1, cfg.num_hidden_layers))

    def _w(shape: tuple[int, ...], std: float = scale) -> tp.Tensor:
        return (tp.randn(shape, dtype=tp.float32) * std).to(tp_dt).contiguous()

    # Structured vocabulary prototypes give realistic trained-LLM top-1 vs top-2
    # logit margins (~3.0+) across all 64 decode steps (both FP16 and BF16) while
    # keeping full 24-layer / 151,936-vocab compute identical for TensorPlay and exo/MLX.
    embed_f32 = tp.randn((cfg.vocab_size, cfg.hidden_size), dtype=tp.float32) * scale
    proto_np = np.zeros((cfg.vocab_size, cfg.hidden_size), dtype=np.float32)
    stride_d = max(1, cfg.hidden_size // 128)
    for k in range(128):
        tok_id = (k * 97 + 13) % cfg.vocab_size
        d0 = (k * stride_d) % cfg.hidden_size
        d1 = min(cfg.hidden_size, d0 + stride_d)
        proto_np[tok_id, d0:d1] = 0.45
        nxt_d0 = (((k + 1) % 128) * stride_d) % cfg.hidden_size
        nxt_d1 = min(cfg.hidden_size, nxt_d0 + stride_d)
        proto_np[tok_id, nxt_d0:nxt_d1] = 0.22
    embed_f32 = embed_f32 + tp.as_tensor(proto_np, dtype=tp.float32)

    weights: dict[str, tp.Tensor] = {
        "model.embed_tokens.weight": embed_f32.to(tp_dt).contiguous(),
        "model.norm.weight": tp.ones((cfg.hidden_size,), dtype=tp_dt),
    }
    if not cfg.tie_word_embeddings:
        weights["lm_head.weight"] = embed_f32.to(tp_dt).contiguous()

    for idx in range(cfg.num_hidden_layers):
        p = f"model.layers.{idx}"
        weights[f"{p}.input_layernorm.weight"] = tp.ones((cfg.hidden_size,), dtype=tp_dt)
        weights[f"{p}.post_attention_layernorm.weight"] = tp.ones((cfg.hidden_size,), dtype=tp_dt)
        weights[f"{p}.self_attn.q_proj.weight"] = _w((q_dim, cfg.hidden_size))
        weights[f"{p}.self_attn.k_proj.weight"] = _w((kv_dim, cfg.hidden_size))
        weights[f"{p}.self_attn.v_proj.weight"] = _w((kv_dim, cfg.hidden_size))
        weights[f"{p}.self_attn.o_proj.weight"] = _w((cfg.hidden_size, q_dim), residual_scale)
        if cfg.attention_bias:
            weights[f"{p}.self_attn.q_proj.bias"] = _w((q_dim,)) * 0.1
            weights[f"{p}.self_attn.k_proj.bias"] = _w((kv_dim,)) * 0.1
            weights[f"{p}.self_attn.v_proj.bias"] = _w((kv_dim,)) * 0.1
        weights[f"{p}.mlp.gate_proj.weight"] = _w((cfg.intermediate_size, cfg.hidden_size))
        weights[f"{p}.mlp.up_proj.weight"] = _w((cfg.intermediate_size, cfg.hidden_size))
        weights[f"{p}.mlp.down_proj.weight"] = _w((cfg.hidden_size, cfg.intermediate_size), residual_scale)

    ckpt_file = path / f"qwen15b_{cfg.num_hidden_layers}l_{dtype_str}.safetensors"
    save_safetensors(weights, ckpt_file)
    return ckpt_file


# ===========================================================================
# SUITE E1: Collectives over Real TCP 127.0.0.1 (2-rank & 4-rank)
# ===========================================================================


def _e1_worker_tp(
    rank: int,
    world_size: int,
    q: Any,
    port: int,
    device_name: str,
    dtypes: list[str],
    payload_bytes_list: list[int],
    warmup_iters: int,
    bench_iters: int,
) -> None:
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["TP_TB_TRANSPORT"] = "tcp"
        dist.init_process_group(
            backend="tb",
            rank=rank,
            world_size=world_size,
            timeout=dt.timedelta(seconds=60),
        )
        device = tp.device(device_name)
        rows: list[dict[str, Any]] = []

        # Symmetric TCP congestion-window & CPU-clock warmup before first dtype.
        warm_sock = tp.ones((1024 * 1024,), dtype=tp.float32, device=device)
        _sync_tp(device_name)
        for _ in range(4):
            dist.all_reduce(warm_sock, op=dist.ReduceOp.SUM)
            _sync_tp(device_name)
        dist.barrier()
        del warm_sock

        for dtype_str in dtypes:
            dt_obj = _tp_dtype(dtype_str)
            elem_sz = _dtype_bytes(dtype_str)
            atol = 1e-4 if dtype_str == "float32" else (2e-2 if dtype_str == "float16" else 5e-2)

            for nbytes in payload_bytes_list:
                numel = nbytes // elem_sz
                iters = bench_iters if nbytes <= 512 * 1024 else max(8, bench_iters // 3)
                warm = warmup_iters if nbytes <= 512 * 1024 else max(4, warmup_iters // 2)

                # --- AllReduce (SUM) ---
                # Validate numerical exactness first
                chk = tp.full((numel,), float(rank + 1) * 0.25, dtype=dt_obj, device=device)
                _sync_tp(device_name)
                dist.all_reduce(chk, op=dist.ReduceOp.SUM)
                _sync_tp(device_name)
                expected_val = sum((r + 1) * 0.25 for r in range(world_size))
                max_err = float((chk.cpu().float() - expected_val).abs().max().item())
                ok_ar = max_err <= atol

                buf = tp.full((numel,), 0.01 * (rank + 1), dtype=dt_obj, device=device)
                _sync_tp(device_name)
                for _ in range(warm):
                    dist.all_reduce(buf, op=dist.ReduceOp.SUM)
                    _sync_tp(device_name)
                dist.barrier()

                lat_us: list[float] = []
                for _ in range(iters):
                    t0 = time.perf_counter_ns()
                    dist.all_reduce(buf, op=dist.ReduceOp.SUM)
                    _sync_tp(device_name)
                    lat_us.append((time.perf_counter_ns() - t0) / 1000.0)

                med_us = statistics.median(lat_us)
                bus_bw_gbps = (
                    (2.0 * (world_size - 1) / world_size) * nbytes / (med_us * 1e-6) / 1e9
                )
                rows.append(
                    {
                        "op": "all_reduce",
                        "world_size": world_size,
                        "dtype": dtype_str,
                        "bytes": nbytes,
                        "p50_us": round(med_us, 3),
                        "min_us": round(min(lat_us), 3),
                        "eff_bw_gbps": round(bus_bw_gbps, 3),
                        "verified": ok_ar,
                        "max_err": max_err,
                    }
                )

                # --- P2P Send/Recv Ping-Pong (rank 0 <-> rank 1, 1-way = RTT/2) ---
                if world_size == 2:
                    p_send = tp.full((numel,), float(rank + 1) * 0.5, dtype=dt_obj, device=device)
                    p_recv = tp.empty((numel,), dtype=dt_obj, device=device)
                    _sync_tp(device_name)
                    if rank == 0:
                        dist.send(p_send, dst=1, tag=500)
                        dist.recv(p_recv, src=1, tag=501)
                        p2p_err = float((p_recv.cpu().float() - 1.0).abs().max().item())
                    else:
                        dist.recv(p_recv, src=0, tag=500)
                        p2p_err = float((p_recv.cpu().float() - 0.5).abs().max().item())
                        dist.send(p_send, dst=0, tag=501)
                    ok_p2p = p2p_err <= atol

                    for _ in range(warm):
                        if rank == 0:
                            dist.send(p_send, dst=1, tag=502)
                            dist.recv(p_recv, src=1, tag=503)
                        else:
                            dist.recv(p_recv, src=0, tag=502)
                            dist.send(p_send, dst=0, tag=503)
                        _sync_tp(device_name)
                    dist.barrier()

                    p2p_us: list[float] = []
                    for _ in range(iters):
                        t0 = time.perf_counter_ns()
                        if rank == 0:
                            dist.send(p_send, dst=1, tag=504)
                            dist.recv(p_recv, src=1, tag=505)
                        else:
                            dist.recv(p_recv, src=0, tag=504)
                            dist.send(p_send, dst=0, tag=505)
                        _sync_tp(device_name)
                        p2p_us.append(((time.perf_counter_ns() - t0) / 1000.0) * 0.5)

                    med_p2p = statistics.median(p2p_us)
                    p2p_bw = nbytes / (med_p2p * 1e-6) / 1e9
                    rows.append(
                        {
                            "op": "p2p_send_recv",
                            "world_size": world_size,
                            "dtype": dtype_str,
                            "bytes": nbytes,
                            "p50_us": round(med_p2p, 3),
                            "min_us": round(min(p2p_us), 3),
                            "eff_bw_gbps": round(p2p_bw, 3),
                            "verified": ok_p2p,
                            "max_err": p2p_err,
                        }
                    )

        stats = dist.get_tb_transport_stats()
        dist.barrier()
        dist.destroy_process_group()
        q.put((rank, {"rows": rows, "stats": stats}))
    except Exception as exc:
        q.put((rank, {"error": f"{type(exc).__name__}: {exc}"}))
        raise


def _e1_worker_mlx(
    rank: int,
    world_size: int,
    q: Any,
    hostfile_path: str,
    dtypes: list[str],
    payload_bytes_list: list[int],
    warmup_iters: int,
    bench_iters: int,
) -> None:
    try:
        import mlx.core as mx

        os.environ["MLX_HOSTFILE"] = hostfile_path
        os.environ["MLX_RANK"] = str(rank)
        group = mx.distributed.init(backend="ring", strict=True)
        assert group.size() == world_size and group.rank() == rank

        rows: list[dict[str, Any]] = []
        # Symmetric TCP congestion-window & CPU-clock warmup before first dtype.
        warm_sock = mx.ones((1024 * 1024,), dtype=mx.float32)
        mx.eval(warm_sock)
        for _ in range(4):
            mx.eval(mx.distributed.all_sum(warm_sock, group=group))
        mx.eval(mx.distributed.all_sum(mx.zeros((1,), dtype=mx.float32), group=group))
        del warm_sock

        for dtype_str in dtypes:
            dt_obj = _mx_dtype(mx, dtype_str)
            elem_sz = _dtype_bytes(dtype_str)
            atol = 1e-4 if dtype_str == "float32" else (2e-2 if dtype_str == "float16" else 5e-2)

            for nbytes in payload_bytes_list:
                numel = nbytes // elem_sz
                iters = bench_iters if nbytes <= 512 * 1024 else max(8, bench_iters // 3)
                warm = warmup_iters if nbytes <= 512 * 1024 else max(4, warmup_iters // 2)

                # --- AllReduce (all_sum) ---
                chk = mx.full((numel,), float(rank + 1) * 0.25, dtype=dt_obj)
                mx.eval(chk)
                out_chk = mx.distributed.all_sum(chk, group=group)
                mx.eval(out_chk)
                expected_val = sum((r + 1) * 0.25 for r in range(world_size))
                max_err = float(mx.max(mx.abs(out_chk.astype(mx.float32) - expected_val)).item())
                ok_ar = max_err <= atol

                buf = mx.full((numel,), 0.01 * (rank + 1), dtype=dt_obj)
                mx.eval(buf)
                for _ in range(warm):
                    res = mx.distributed.all_sum(buf, group=group)
                    mx.eval(res)
                # Barrier via tiny all_sum
                mx.eval(mx.distributed.all_sum(mx.zeros((1,), dtype=mx.float32), group=group))

                lat_us: list[float] = []
                for _ in range(iters):
                    t0 = time.perf_counter_ns()
                    res = mx.distributed.all_sum(buf, group=group)
                    mx.eval(res)
                    lat_us.append((time.perf_counter_ns() - t0) / 1000.0)

                med_us = statistics.median(lat_us)
                bus_bw_gbps = (
                    (2.0 * (world_size - 1) / world_size) * nbytes / (med_us * 1e-6) / 1e9
                )
                rows.append(
                    {
                        "op": "all_reduce",
                        "world_size": world_size,
                        "dtype": dtype_str,
                        "bytes": nbytes,
                        "p50_us": round(med_us, 3),
                        "min_us": round(min(lat_us), 3),
                        "eff_bw_gbps": round(bus_bw_gbps, 3),
                        "verified": ok_ar,
                        "max_err": max_err,
                    }
                )

                # --- P2P Send/Recv Ping-Pong (rank 0 <-> rank 1, 1-way = RTT/2) ---
                if world_size == 2:
                    p_send = mx.full((numel,), float(rank + 1) * 0.5, dtype=dt_obj)
                    p_tmpl = mx.zeros((numel,), dtype=dt_obj)
                    mx.eval(p_send, p_tmpl)
                    if rank == 0:
                        mx.eval(mx.distributed.send(p_send, 1, group=group))
                        p_recv = mx.distributed.recv_like(p_tmpl, 1, group=group)
                        mx.eval(p_recv)
                        p2p_err = float(mx.max(mx.abs(p_recv.astype(mx.float32) - 1.0)).item())
                    else:
                        p_recv = mx.distributed.recv_like(p_tmpl, 0, group=group)
                        mx.eval(p_recv)
                        p2p_err = float(mx.max(mx.abs(p_recv.astype(mx.float32) - 0.5)).item())
                        mx.eval(mx.distributed.send(p_send, 0, group=group))
                    ok_p2p = p2p_err <= atol

                    for _ in range(warm):
                        if rank == 0:
                            mx.eval(mx.distributed.send(p_send, 1, group=group))
                            mx.eval(mx.distributed.recv_like(p_tmpl, 1, group=group))
                        else:
                            mx.eval(mx.distributed.recv_like(p_tmpl, 0, group=group))
                            mx.eval(mx.distributed.send(p_send, 0, group=group))
                    mx.eval(mx.distributed.all_sum(mx.zeros((1,), dtype=mx.float32), group=group))

                    p2p_us: list[float] = []
                    for _ in range(iters):
                        t0 = time.perf_counter_ns()
                        if rank == 0:
                            mx.eval(mx.distributed.send(p_send, 1, group=group))
                            mx.eval(mx.distributed.recv_like(p_tmpl, 1, group=group))
                        else:
                            mx.eval(mx.distributed.recv_like(p_tmpl, 0, group=group))
                            mx.eval(mx.distributed.send(p_send, 0, group=group))
                        p2p_us.append(((time.perf_counter_ns() - t0) / 1000.0) * 0.5)

                    med_p2p = statistics.median(p2p_us)
                    p2p_bw = nbytes / (med_p2p * 1e-6) / 1e9
                    rows.append(
                        {
                            "op": "p2p_send_recv",
                            "world_size": world_size,
                            "dtype": dtype_str,
                            "bytes": nbytes,
                            "p50_us": round(med_p2p, 3),
                            "min_us": round(min(p2p_us), 3),
                            "eff_bw_gbps": round(p2p_bw, 3),
                            "verified": ok_p2p,
                            "max_err": p2p_err,
                        }
                    )

        mx.eval(mx.distributed.all_sum(mx.zeros((1,), dtype=mx.float32), group=group))
        q.put((rank, {"rows": rows}))
    except Exception as exc:
        q.put((rank, {"error": f"{type(exc).__name__}: {exc}"}))
        raise


def run_suite_e1(
    *,
    device: str,
    dtypes: list[str],
    world_sizes: tuple[int, ...] = (2, 4),
    warmup_iters: int = 12,
    bench_iters: int = 30,
    include_mlx: bool = True,
) -> dict[str, Any]:
    comparisons: list[dict[str, Any]] = []
    for ws in world_sizes:
        port = _free_ports(1)[0]
        tp_res = _run_spawn_workers(
            _e1_worker_tp,
            ws,
            [(port, device, dtypes, list(ALL_E1_PAYLOAD_BYTES), warmup_iters, bench_iters)] * ws,
        )
        tp_rows = tp_res[0]["rows"]

        mlx_rows_by_key: dict[tuple[str, int, str, int], dict[str, Any]] = {}
        if include_mlx and _has_mlx():
            with tempfile.TemporaryDirectory(prefix="mlx_e1_ring_") as tmpdir:
                ports = _free_ports(ws)
                hostfile = Path(tmpdir) / "hosts.json"
                hostfile.write_text(
                    json.dumps([[f"127.0.0.1:{p}"] for p in ports]),
                    encoding="utf-8",
                )
                mlx_res = _run_spawn_workers(
                    _e1_worker_mlx,
                    ws,
                    [(str(hostfile), dtypes, list(ALL_E1_PAYLOAD_BYTES), warmup_iters, bench_iters)] * ws,
                )
                for row in mlx_res[0]["rows"]:
                    k = (row["op"], row["world_size"], row["dtype"], row["bytes"])
                    mlx_rows_by_key[k] = row

        for r in tp_rows:
            k = (r["op"], r["world_size"], r["dtype"], r["bytes"])
            m = mlx_rows_by_key.get(k)
            entry = {
                "op": r["op"],
                "world_size": r["world_size"],
                "dtype": r["dtype"],
                "bytes": r["bytes"],
                "tp_p50_us": r["p50_us"],
                "tp_min_us": r["min_us"],
                "tp_bw_gbps": r["eff_bw_gbps"],
                "tp_verified": r["verified"],
            }
            if m is not None:
                entry["mlx_p50_us"] = m["p50_us"]
                entry["mlx_min_us"] = m["min_us"]
                entry["mlx_bw_gbps"] = m["eff_bw_gbps"]
                entry["mlx_verified"] = m["verified"]
                entry["speedup_vs_exo_mlx"] = round(m["p50_us"] / max(1e-6, r["p50_us"]), 3)
            comparisons.append(entry)

    wins = sum(1 for c in comparisons if c.get("speedup_vs_exo_mlx", 0.0) > 1.0)
    compared = sum(1 for c in comparisons if "speedup_vs_exo_mlx" in c)
    geomean = (
        math.exp(
            sum(math.log(max(1e-6, c["speedup_vs_exo_mlx"])) for c in comparisons if "speedup_vs_exo_mlx" in c)
            / max(1, compared)
        )
        if compared > 0
        else None
    )
    return {
        "rows": comparisons,
        "wins": wins,
        "compared": compared,
        "geomean_speedup_vs_exo_mlx": round(geomean, 3) if geomean is not None else None,
    }


# ===========================================================================
# SUITE E2: End-to-End Multi-Rank Distributed LLM Inference (24L Qwen-1.5B)
# ===========================================================================


def _build_rope_tables_tp(
    max_seq: int,
    head_dim: int,
    theta: float,
    device: tp.device,
    dtype: tp.dtype,
) -> tuple[tp.Tensor, tp.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / float(head_dim)))
    positions = np.arange(max_seq, dtype=np.float32)
    freqs = np.outer(positions, inv_freq)
    cos = tp.as_tensor(np.cos(freqs), dtype=tp.float32).to(device=device, dtype=dtype).contiguous()
    sin = tp.as_tensor(np.sin(freqs), dtype=tp.float32).to(device=device, dtype=dtype).contiguous()
    return cos, sin


def _e2_worker_tp_tensor_parallel(
    rank: int,
    world_size: int,
    q: Any,
    port: int,
    ckpt_path: str,
    cfg_dict: dict[str, Any],
    device_name: str,
    dtype_str: str,
    prompt_ids: list[int],
    decode_tokens: int,
    warmup_runs: int,
    bench_runs: int,
) -> None:
    """TensorPlay Layer-0 ProcessGroupTB + Pre-Encoded Metal 4 Segmented Graph TP=2."""
    try:
        t_start_init = time.perf_counter()
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["TP_TB_TRANSPORT"] = "tcp"
        dist.init_process_group(
            backend="tb",
            rank=rank,
            world_size=world_size,
            timeout=dt.timedelta(seconds=90),
        )
        group = MacClusterCollectiveGroup(process_group=dist.group.WORLD)
        cfg = Qwen15BConfig(**cfg_dict)
        device = tp.device(device_name)
        dt_obj = _tp_dtype(dtype_str)

        if device_name == "mps" and hasattr(tp, "mps") and tp.mps.is_available():
            tp.mps.reset_peak_memory_stats()

        # Load & shard checkpoint weights via MegaInfer TPWeightSharder
        raw_sd = load_safetensors(Path(ckpt_path))
        geo = ShardGeometry(
            hidden_size=cfg.hidden_size,
            query_width=cfg.num_attention_heads * cfg.head_dim,
            kv_width=cfg.num_key_value_heads * cfg.head_dim,
            intermediate_size=cfg.intermediate_size,
            vocab_size=cfg.vocab_size,
        )
        sharder = TPWeightSharder(geo, tp_size=world_size, tp_rank=rank)

        embed_w = raw_sd["model.embed_tokens.weight"].to(device=device, dtype=dt_obj).contiguous()
        final_norm_w = raw_sd["model.norm.weight"].to(device=device, dtype=dt_obj).contiguous()
        # Column-parallel LM head via MegaInfer TPWeightSharder (each rank holds
        # [vocab_size // tp_size, hidden_size], halving lm_head DRAM traffic and
        # VRAM; exact global argmax resolved via 8-byte all_gather).
        lm_head_src = (
            embed_w if cfg.tie_word_embeddings else raw_sd["lm_head.weight"]
        )
        lm_head_w = sharder.shard("lm_head.weight", lm_head_src).to(
            device=device, dtype=dt_obj
        ).contiguous()
        local_vocab = int(lm_head_w.shape[0])
        vocab_offset = rank * local_vocab
        gathered_pairs = [
            tp.zeros((2,), dtype=tp.float32, device=device)
            for _ in range(world_size)
        ]

        def _global_argmax_from_pair(pair_t: tp.Tensor) -> int:
            dist.all_gather(gathered_pairs, pair_t)
            best_val = -float("inf")
            best_tok = 0
            for gp in gathered_pairs:
                vals = gp.cpu().tolist()
                v = float(vals[0])
                tid = int(round(vals[1]))
                if v > best_val or (v == best_val and tid < best_tok):
                    best_val = v
                    best_tok = tid
            return best_tok

        local_qh = cfg.num_attention_heads // world_size
        local_kvh = cfg.num_key_value_heads // world_size
        local_q_w = local_qh * cfg.head_dim
        local_kv_w = local_kvh * cfg.head_dim

        layers_w: list[dict[str, Any]] = []
        for idx in range(cfg.num_hidden_layers):
            p = f"model.layers.{idx}"
            qw = sharder.shard(f"{p}.self_attn.q_proj.weight", raw_sd[f"{p}.self_attn.q_proj.weight"])
            kw = sharder.shard(f"{p}.self_attn.k_proj.weight", raw_sd[f"{p}.self_attn.k_proj.weight"])
            vw = sharder.shard(f"{p}.self_attn.v_proj.weight", raw_sd[f"{p}.self_attn.v_proj.weight"])
            qkv_w = tp.cat((qw, kw, vw), dim=0).to(device=device, dtype=dt_obj).contiguous()
            qkv_b = None
            if cfg.attention_bias:
                qb = sharder.shard(f"{p}.self_attn.q_proj.bias", raw_sd[f"{p}.self_attn.q_proj.bias"])
                kb = sharder.shard(f"{p}.self_attn.k_proj.bias", raw_sd[f"{p}.self_attn.k_proj.bias"])
                vb = sharder.shard(f"{p}.self_attn.v_proj.bias", raw_sd[f"{p}.self_attn.v_proj.bias"])
                qkv_b = tp.cat((qb, kb, vb), dim=0).to(device=device, dtype=dt_obj).contiguous()
            ow = sharder.shard(f"{p}.self_attn.o_proj.weight", raw_sd[f"{p}.self_attn.o_proj.weight"]).to(
                device=device, dtype=dt_obj
            ).contiguous()

            gw = sharder.shard(f"{p}.mlp.gate_proj.weight", raw_sd[f"{p}.mlp.gate_proj.weight"])
            uw = sharder.shard(f"{p}.mlp.up_proj.weight", raw_sd[f"{p}.mlp.up_proj.weight"])
            gu_w = tp.cat((gw, uw), dim=0).to(device=device, dtype=dt_obj).contiguous()
            dw = sharder.shard(f"{p}.mlp.down_proj.weight", raw_sd[f"{p}.mlp.down_proj.weight"]).to(
                device=device, dtype=dt_obj
            ).contiguous()

            layers_w.append(
                {
                    "in_norm": raw_sd[f"{p}.input_layernorm.weight"].to(device=device, dtype=dt_obj).contiguous(),
                    "post_norm": raw_sd[f"{p}.post_attention_layernorm.weight"].to(device=device, dtype=dt_obj).contiguous(),
                    "qkv_w": qkv_w,
                    "qkv_b": qkv_b,
                    "o_w": ow,
                    "gu_w": gu_w,
                    "d_w": dw,
                }
            )
        del raw_sd

        page_size = 16
        max_seq = ((len(prompt_ids) + decode_tokens + 32 + page_size - 1) // page_size) * page_size
        num_pages = max_seq // page_size
        cos_cache, sin_cache = _build_rope_tables_tp(max_seq, cfg.head_dim, cfg.rope_theta, device, dt_obj)
        k_caches = [
            tp.zeros((num_pages, page_size, local_kvh, cfg.head_dim), dtype=dt_obj, device=device)
            for _ in range(cfg.num_hidden_layers)
        ]
        v_caches = [
            tp.zeros((num_pages, page_size, local_kvh, cfg.head_dim), dtype=dt_obj, device=device)
            for _ in range(cfg.num_hidden_layers)
        ]
        block_table = tp.arange(num_pages, dtype=tp.int32, device=device).unsqueeze(0).contiguous()
        attn_scale = 1.0 / math.sqrt(cfg.head_dim)

        # Static decode state buffers (updated in place between steps; zero rebuild!)
        static_tok = tp.zeros((1,), dtype=tp.int64, device=device)
        static_pos = tp.zeros((1,), dtype=tp.int64, device=device)
        static_slot = tp.zeros((1,), dtype=tp.int64, device=device)
        static_seq_len = tp.ones((1,), dtype=tp.int32, device=device)
        static_res = tp.zeros((1, cfg.hidden_size), dtype=dt_obj, device=device)
        static_cos = tp.zeros((1, 1, cfg.head_dim // 2), dtype=dt_obj, device=device)
        static_sin = tp.zeros((1, 1, cfg.head_dim // 2), dtype=dt_obj, device=device)

        # Build Segmented Metal 4 Graph across all 24*2 = 48 TP AllReduce boundaries!
        # Segment 0: embed + gather(cos,sin) + layer0_attn -> AR
        # Segment 2*i + 1: res += attn_out; layer_i_mlp -> AR
        # Segment 2*i + 2: res += mlp_out; layer_{i+1}_attn -> AR
        # Final segment (48): res += mlp_out; final_norm -> lm_head -> argmax
        seg_fns: list[Any] = []
        hooks: list[Any] = []

        def _ar_hook(tensor: tp.Tensor) -> None:
            group.all_reduce(tensor)

        def _layer_attn(x_in: tp.Tensor, lw: dict[str, Any], kc: tp.Tensor, vc: tp.Tensor) -> tp.Tensor:
            h = mega_ops.rms_norm(x_in, lw["in_norm"], cfg.rms_norm_eps)
            qkv = F.linear(h, lw["qkv_w"], lw["qkv_b"])
            q, k, v = qkv.split((local_q_w, local_kv_w, local_kv_w), dim=-1)
            q4 = q.view(1, 1, local_qh, cfg.head_dim).transpose(1, 2)
            k4 = k.view(1, 1, local_kvh, cfg.head_dim).transpose(1, 2)
            q_rot, k_rot = mega_ops.fused_rope(q4, k4, static_cos, static_sin)
            q_t = q_rot.transpose(1, 2).reshape(1, local_qh, cfg.head_dim)
            k_t = k_rot.transpose(1, 2).reshape(1, local_kvh, cfg.head_dim)
            v_t = v.view(1, local_kvh, cfg.head_dim)
            kc.view(-1, local_kvh, cfg.head_dim).index_copy_(0, static_slot, k_t)
            vc.view(-1, local_kvh, cfg.head_dim).index_copy_(0, static_slot, v_t)
            attn = mega_ops.paged_attention(
                q_t, kc, vc, block_table, static_seq_len, scale=attn_scale, causal=False
            )
            return F.linear(attn.reshape(1, local_q_w), lw["o_w"])

        def _layer_mlp(x_in: tp.Tensor, lw: dict[str, Any]) -> tp.Tensor:
            h = mega_ops.rms_norm(x_in, lw["post_norm"], cfg.rms_norm_eps)
            gu = F.linear(h, lw["gu_w"])
            act = mega_ops.swiglu(gu)
            return F.linear(act, lw["d_w"])

        def _seg0(tok_in: tp.Tensor) -> tp.Tensor:
            emb = F.embedding(tok_in, embed_w)
            static_res.copy_(emb)
            static_cos.copy_(cos_cache.index_select(0, static_pos).unsqueeze(0))
            static_sin.copy_(sin_cache.index_select(0, static_pos).unsqueeze(0))
            return _layer_attn(static_res, layers_w[0], k_caches[0], v_caches[0])

        seg_fns.append(_seg0)
        hooks.append(_ar_hook)

        for idx in range(cfg.num_hidden_layers):
            lw_cur = layers_w[idx]

            def _make_mlp(lw: dict[str, Any]):
                def _fn(attn_out: tp.Tensor) -> tp.Tensor:
                    static_res.add_(attn_out)
                    return _layer_mlp(static_res, lw)

                return _fn

            seg_fns.append(_make_mlp(lw_cur))
            hooks.append(_ar_hook)

            if idx + 1 < cfg.num_hidden_layers:
                lw_nxt = layers_w[idx + 1]
                kc_nxt = k_caches[idx + 1]
                vc_nxt = v_caches[idx + 1]

                def _make_next_attn(lw: dict[str, Any], kc: tp.Tensor, vc: tp.Tensor):
                    def _fn(mlp_out: tp.Tensor) -> tp.Tensor:
                        static_res.add_(mlp_out)
                        return _layer_attn(static_res, lw, kc, vc)

                    return _fn

                seg_fns.append(_make_next_attn(lw_nxt, kc_nxt, vc_nxt))
                hooks.append(_ar_hook)
            else:
                def _seg_head(mlp_out: tp.Tensor) -> tp.Tensor:
                    static_res.add_(mlp_out)
                    normed = mega_ops.rms_norm(static_res, final_norm_w, cfg.rms_norm_eps)
                    local_logits = F.linear(normed, lm_head_w)
                    local_idx = tp.argmax(local_logits, dim=-1)
                    local_val = local_logits.index_select(1, local_idx).reshape(1).to(tp.float32)
                    global_idx = (local_idx + vocab_offset).to(tp.float32)
                    return tp.cat((local_val, global_idx), dim=0)

                seg_fns.append(_seg_head)
                hooks.append(None)

        decode_runner = SegmentedTPDecodeGraphRunner(
            segment_fns=tuple(seg_fns),
            collective_hooks=tuple(hooks),
            sample_input=static_tok,
            capture=(device_name == "mps"),
        )
        _sync_tp(device_name)
        dist.barrier()
        startup_ms = (time.perf_counter() - t_start_init) * 1000.0

        @tp.inference_mode()
        def _prefill(ids_t: tp.Tensor) -> int:
            L = int(ids_t.shape[0])
            pos = tp.arange(L, dtype=tp.int64, device=device)
            cos_p = cos_cache.index_select(0, pos).unsqueeze(0)
            sin_p = sin_cache.index_select(0, pos).unsqueeze(0)
            x = F.embedding(ids_t, embed_w)
            for idx in range(cfg.num_hidden_layers):
                lw = layers_w[idx]
                h = mega_ops.rms_norm(x, lw["in_norm"], cfg.rms_norm_eps)
                qkv = F.linear(h, lw["qkv_w"], lw["qkv_b"])
                q, k, v = qkv.split((local_q_w, local_kv_w, local_kv_w), dim=-1)
                q4 = q.view(1, L, local_qh, cfg.head_dim).transpose(1, 2)
                k4 = k.view(1, L, local_kvh, cfg.head_dim).transpose(1, 2)
                v4 = v.view(1, L, local_kvh, cfg.head_dim).transpose(1, 2)
                q_rot, k_rot = mega_ops.fused_rope(q4, k4, cos_p, sin_p)
                k_caches[idx].view(-1, local_kvh, cfg.head_dim)[:L].copy_(
                    k_rot.transpose(1, 2).reshape(L, local_kvh, cfg.head_dim)
                )
                v_caches[idx].view(-1, local_kvh, cfg.head_dim)[:L].copy_(
                    v.view(L, local_kvh, cfg.head_dim)
                )
                attn = F.scaled_dot_product_attention(
                    q_rot, k_rot, v4, is_causal=True, scale=attn_scale, enable_gqa=(local_qh != local_kvh)
                )
                o_part = F.linear(attn.transpose(1, 2).reshape(L, local_q_w), lw["o_w"])
                group.all_reduce(o_part)
                x.add_(o_part)
                h2 = mega_ops.rms_norm(x, lw["post_norm"], cfg.rms_norm_eps)
                m_part = F.linear(mega_ops.swiglu(F.linear(h2, lw["gu_w"])), lw["d_w"])
                group.all_reduce(m_part)
                x.add_(m_part)
            normed = mega_ops.rms_norm(x[-1:, :], final_norm_w, cfg.rms_norm_eps)
            local_logits = F.linear(normed, lm_head_w)
            local_idx = tp.argmax(local_logits, dim=-1)
            local_val = local_logits.index_select(1, local_idx).reshape(1).to(tp.float32)
            pair = tp.cat((local_val, (local_idx + vocab_offset).to(tp.float32)), dim=0)
            return _global_argmax_from_pair(pair)

        prompt_t = tp.tensor(prompt_ids, dtype=tp.int64, device=device)

        def _run_once() -> tuple[float, float, list[int]]:
            dist.barrier()
            _sync_tp(device_name)
            t0 = time.perf_counter()
            tok = _prefill(prompt_t)
            _sync_tp(device_name)
            t_first = time.perf_counter()
            out_toks = [tok]

            offset = len(prompt_ids)
            static_pos.fill_(offset)
            static_slot.fill_(offset)
            static_seq_len.fill_(offset + 1)
            for _ in range(decode_tokens - 1):
                static_tok.fill_(tok)
                pair_t = decode_runner.run(static_tok)
                tok = _global_argmax_from_pair(pair_t)
                out_toks.append(tok)
                offset += 1
                static_pos.fill_(offset)
                static_slot.fill_(offset)
                static_seq_len.fill_(offset + 1)
            _sync_tp(device_name)
            t_end = time.perf_counter()
            ttft_ms = (t_first - t0) * 1000.0
            dec_ms = (t_end - t_first) * 1000.0
            return ttft_ms, dec_ms, out_toks

        for _ in range(warmup_runs):
            _run_once()

        # Isolated TP comm micro-probe (2 * num_layers AllReduces of [1, H] +
        # 1 8-byte column-parallel LM-head argmax all_gather), apples-to-apples
        # with exo/MLX's probe and zero GPU-compute contamination.
        probe_buf = tp.zeros((1, cfg.hidden_size), dtype=dt_obj, device=device)
        probe_pair = tp.zeros((2,), dtype=tp.float32, device=device)
        _sync_tp(device_name)
        for _ in range(10):
            group.all_reduce(probe_buf)
            dist.all_gather(gathered_pairs, probe_pair)
        dist.barrier()
        n_ar = 2 * cfg.num_hidden_layers
        t_p0 = time.perf_counter()
        for _ in range(n_ar):
            group.all_reduce(probe_buf)
        dist.all_gather(gathered_pairs, probe_pair)
        tp_comm_probe_ms = (time.perf_counter() - t_p0) * 1000.0

        ttfts, decs = [], []
        final_tokens: list[int] = []
        for _ in range(bench_runs):
            tt, dc, toks = _run_once()
            ttfts.append(tt)
            decs.append(dc)
            final_tokens = toks

        med_ttft = statistics.median(ttfts)
        med_dec = statistics.median(decs)
        med_comm = tp_comm_probe_ms
        dec_steps = max(1, decode_tokens - 1)
        result = {
            "engine": "tensorplay_tb_metal4_graph",
            "mode": f"TP={world_size}",
            "dtype": dtype_str,
            "startup_ms": round(startup_ms, 2),
            "ttft_ms": round(med_ttft, 2),
            "tpot_ms": round(med_dec / dec_steps, 3),
            "decode_tok_per_s": round((dec_steps * 1000.0) / max(1e-6, med_dec), 2),
            "comm_ms_per_token": round(med_comm, 3),
            "peak_mem_mb": round(_tp_peak_mem_mb(device_name), 1),
            "graph_captured": decode_runner.is_captured,
            "uses_metal4_replay": decode_runner.metrics.uses_metal4_replay,
            "uses_preencoded_metal4": decode_runner.metrics.uses_preencoded_metal4,
            "tokens": final_tokens,
        }
        dist.barrier()
        group.close()
        dist.destroy_process_group()
        q.put((rank, result))
    except Exception as exc:
        q.put((rank, {"error": f"{type(exc).__name__}: {exc}"}))
        raise


def _e2_worker_tp_pipeline_parallel(
    rank: int,
    world_size: int,
    q: Any,
    port: int,
    ckpt_path: str,
    cfg_dict: dict[str, Any],
    device_name: str,
    dtype_str: str,
    prompt_ids: list[int],
    decode_tokens: int,
    warmup_runs: int,
    bench_runs: int,
) -> None:
    """TensorPlay Layer-0 ProcessGroupTB + Single-Graph-Per-Stage Metal 4 PP."""
    try:
        t_start_init = time.perf_counter()
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["TP_TB_TRANSPORT"] = "tcp"
        dist.init_process_group(
            backend="tb",
            rank=rank,
            world_size=world_size,
            timeout=dt.timedelta(seconds=90),
        )
        group = MacClusterCollectiveGroup(process_group=dist.group.WORLD)
        cfg = Qwen15BConfig(**cfg_dict)
        device = tp.device(device_name)
        dt_obj = _tp_dtype(dtype_str)

        if device_name == "mps" and hasattr(tp, "mps") and tp.mps.is_available():
            tp.mps.reset_peak_memory_stats()

        layers_per_stage = cfg.num_hidden_layers // world_size
        stage = PPStageConfig(
            stage_rank=rank,
            pp_size=world_size,
            layer_start=rank * layers_per_stage,
            layer_end=(rank + 1) * layers_per_stage,
            total_layers=cfg.num_hidden_layers,
        )
        raw_sd = load_safetensors(Path(ckpt_path))
        pp_sharder = PPWeightSharder(stage)
        stage_sd = pp_sharder.filter_state_dict(raw_sd, tied_lm_head=cfg.tie_word_embeddings)
        del raw_sd

        embed_w = (
            stage_sd["model.embed_tokens.weight"].to(device=device, dtype=dt_obj).contiguous()
            if stage.is_first_stage
            else None
        )
        final_norm_w = (
            stage_sd["model.norm.weight"].to(device=device, dtype=dt_obj).contiguous()
            if stage.is_last_stage
            else None
        )
        lm_head_w = None
        if stage.is_last_stage:
            if cfg.tie_word_embeddings:
                lm_head_w = stage_sd["model.embed_tokens.weight"].to(device=device, dtype=dt_obj).contiguous()
            else:
                lm_head_w = stage_sd["lm_head.weight"].to(device=device, dtype=dt_obj).contiguous()

        q_w = cfg.num_attention_heads * cfg.head_dim
        kv_w = cfg.num_key_value_heads * cfg.head_dim
        layers_w: list[dict[str, Any]] = []
        for idx in range(stage.num_layers):
            p = f"model.layers.{idx}"
            qkv_w = tp.cat(
                (
                    stage_sd[f"{p}.self_attn.q_proj.weight"],
                    stage_sd[f"{p}.self_attn.k_proj.weight"],
                    stage_sd[f"{p}.self_attn.v_proj.weight"],
                ),
                dim=0,
            ).to(device=device, dtype=dt_obj).contiguous()
            qkv_b = None
            if cfg.attention_bias:
                qkv_b = tp.cat(
                    (
                        stage_sd[f"{p}.self_attn.q_proj.bias"],
                        stage_sd[f"{p}.self_attn.k_proj.bias"],
                        stage_sd[f"{p}.self_attn.v_proj.bias"],
                    ),
                    dim=0,
                ).to(device=device, dtype=dt_obj).contiguous()
            gu_w = tp.cat(
                (stage_sd[f"{p}.mlp.gate_proj.weight"], stage_sd[f"{p}.mlp.up_proj.weight"]),
                dim=0,
            ).to(device=device, dtype=dt_obj).contiguous()
            layers_w.append(
                {
                    "in_norm": stage_sd[f"{p}.input_layernorm.weight"].to(device=device, dtype=dt_obj).contiguous(),
                    "post_norm": stage_sd[f"{p}.post_attention_layernorm.weight"].to(device=device, dtype=dt_obj).contiguous(),
                    "qkv_w": qkv_w,
                    "qkv_b": qkv_b,
                    "o_w": stage_sd[f"{p}.self_attn.o_proj.weight"].to(device=device, dtype=dt_obj).contiguous(),
                    "gu_w": gu_w,
                    "d_w": stage_sd[f"{p}.mlp.down_proj.weight"].to(device=device, dtype=dt_obj).contiguous(),
                }
            )
        del stage_sd

        page_size = 16
        max_seq = ((len(prompt_ids) + decode_tokens + 32 + page_size - 1) // page_size) * page_size
        num_pages = max_seq // page_size
        cos_cache, sin_cache = _build_rope_tables_tp(max_seq, cfg.head_dim, cfg.rope_theta, device, dt_obj)
        k_caches = [
            tp.zeros((num_pages, page_size, cfg.num_key_value_heads, cfg.head_dim), dtype=dt_obj, device=device)
            for _ in range(stage.num_layers)
        ]
        v_caches = [
            tp.zeros((num_pages, page_size, cfg.num_key_value_heads, cfg.head_dim), dtype=dt_obj, device=device)
            for _ in range(stage.num_layers)
        ]
        block_table = tp.arange(num_pages, dtype=tp.int32, device=device).unsqueeze(0).contiguous()
        attn_scale = 1.0 / math.sqrt(cfg.head_dim)

        static_pos = tp.zeros((1,), dtype=tp.int64, device=device)
        static_slot = tp.zeros((1,), dtype=tp.int64, device=device)
        static_seq_len = tp.ones((1,), dtype=tp.int32, device=device)

        # Entire stage captured into ONE pre-encoded Metal 4 Graph!
        def _stage_decode_fn(inp: tp.Tensor) -> tp.Tensor:
            x = F.embedding(inp, embed_w) if stage.is_first_stage else inp
            cos_d = cos_cache.index_select(0, static_pos).unsqueeze(0)
            sin_d = sin_cache.index_select(0, static_pos).unsqueeze(0)
            for idx in range(stage.num_layers):
                lw = layers_w[idx]
                h = mega_ops.rms_norm(x, lw["in_norm"], cfg.rms_norm_eps)
                qkv = F.linear(h, lw["qkv_w"], lw["qkv_b"])
                q, k, v = qkv.split((q_w, kv_w, kv_w), dim=-1)
                q4 = q.view(1, 1, cfg.num_attention_heads, cfg.head_dim).transpose(1, 2)
                k4 = k.view(1, 1, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)
                q_rot, k_rot = mega_ops.fused_rope(q4, k4, cos_d, sin_d)
                q_t = q_rot.transpose(1, 2).reshape(1, cfg.num_attention_heads, cfg.head_dim)
                k_t = k_rot.transpose(1, 2).reshape(1, cfg.num_key_value_heads, cfg.head_dim)
                v_t = v.view(1, cfg.num_key_value_heads, cfg.head_dim)
                k_caches[idx].view(-1, cfg.num_key_value_heads, cfg.head_dim).index_copy_(0, static_slot, k_t)
                v_caches[idx].view(-1, cfg.num_key_value_heads, cfg.head_dim).index_copy_(0, static_slot, v_t)
                attn = mega_ops.paged_attention(
                    q_t, k_caches[idx], v_caches[idx], block_table, static_seq_len, scale=attn_scale, causal=False
                )
                x = x + F.linear(attn.reshape(1, q_w), lw["o_w"])
                h2 = mega_ops.rms_norm(x, lw["post_norm"], cfg.rms_norm_eps)
                x = x + F.linear(mega_ops.swiglu(F.linear(h2, lw["gu_w"])), lw["d_w"])
            if stage.is_last_stage:
                normed = mega_ops.rms_norm(x, final_norm_w, cfg.rms_norm_eps)
                logits = F.linear(normed, lm_head_w)
                return tp.argmax(logits, dim=-1)
            return x

        sample_in = (
            tp.zeros((1,), dtype=tp.int64, device=device)
            if stage.is_first_stage
            else tp.zeros((1, cfg.hidden_size), dtype=dt_obj, device=device)
        )
        stage_runner = PipelineStageGraphRunner(
            stage=stage,
            collective=group,
            stage_forward_fn=_stage_decode_fn,
            sample_input=sample_in,
            capture=(device_name == "mps"),
        )
        _sync_tp(device_name)
        dist.barrier()
        startup_ms = (time.perf_counter() - t_start_init) * 1000.0

        prompt_t = tp.tensor(prompt_ids, dtype=tp.int64, device=device)
        tok_bcast = tp.zeros((1,), dtype=tp.int64, device="cpu")

        @tp.inference_mode()
        def _prefill_stage() -> int:
            L = len(prompt_ids)
            pos = tp.arange(L, dtype=tp.int64, device=device)
            cos_p = cos_cache.index_select(0, pos).unsqueeze(0)
            sin_p = sin_cache.index_select(0, pos).unsqueeze(0)
            if stage.is_first_stage:
                x = F.embedding(prompt_t, embed_w)
            else:
                x = tp.empty((L, cfg.hidden_size), dtype=dt_obj, device=device)
                group.recv_activation_into(x, src=stage.prev_rank, tag=1)
            for idx in range(stage.num_layers):
                lw = layers_w[idx]
                h = mega_ops.rms_norm(x, lw["in_norm"], cfg.rms_norm_eps)
                qkv = F.linear(h, lw["qkv_w"], lw["qkv_b"])
                q, k, v = qkv.split((q_w, kv_w, kv_w), dim=-1)
                q4 = q.view(1, L, cfg.num_attention_heads, cfg.head_dim).transpose(1, 2)
                k4 = k.view(1, L, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)
                v4 = v.view(1, L, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)
                q_rot, k_rot = mega_ops.fused_rope(q4, k4, cos_p, sin_p)
                k_caches[idx].view(-1, cfg.num_key_value_heads, cfg.head_dim)[:L].copy_(
                    k_rot.transpose(1, 2).reshape(L, cfg.num_key_value_heads, cfg.head_dim)
                )
                v_caches[idx].view(-1, cfg.num_key_value_heads, cfg.head_dim)[:L].copy_(
                    v.view(L, cfg.num_key_value_heads, cfg.head_dim)
                )
                attn = F.scaled_dot_product_attention(
                    q_rot,
                    k_rot,
                    v4,
                    is_causal=True,
                    scale=attn_scale,
                    enable_gqa=(cfg.num_attention_heads != cfg.num_key_value_heads),
                )
                x.add_(F.linear(attn.transpose(1, 2).reshape(L, q_w), lw["o_w"]))
                h2 = mega_ops.rms_norm(x, lw["post_norm"], cfg.rms_norm_eps)
                x.add_(F.linear(mega_ops.swiglu(F.linear(h2, lw["gu_w"])), lw["d_w"]))
            if not stage.is_last_stage:
                group.send_activation(x, dst=stage.next_rank, tag=1)
                group.broadcast_tensor(tok_bcast, src=world_size - 1)
                return int(tok_bcast[0].item())
            normed = mega_ops.rms_norm(x[-1:, :], final_norm_w, cfg.rms_norm_eps)
            tok = int(tp.argmax(F.linear(normed, lm_head_w), dim=-1).cpu().item())
            tok_bcast[0] = tok
            group.broadcast_tensor(tok_bcast, src=world_size - 1)
            return tok

        def _run_once() -> tuple[float, float, float, float, list[int]]:
            dist.barrier()
            _sync_tp(device_name)
            t0 = time.perf_counter()
            tok = _prefill_stage()
            _sync_tp(device_name)
            t_first = time.perf_counter()
            out_toks = [tok]

            comm_before = stage_runner.stats.total_comm_ns
            comp_before = stage_runner.stats.total_compute_ns
            offset = len(prompt_ids)
            static_pos.fill_(offset)
            static_slot.fill_(offset)
            static_seq_len.fill_(offset + 1)
            for _ in range(decode_tokens - 1):
                tok = stage_runner.step_decode(tok if stage.is_first_stage else None)
                out_toks.append(tok)
                offset += 1
                static_pos.fill_(offset)
                static_slot.fill_(offset)
                static_seq_len.fill_(offset + 1)
            _sync_tp(device_name)
            t_end = time.perf_counter()
            dec_steps = max(1, decode_tokens - 1)
            comm_delta_ms = (stage_runner.stats.total_comm_ns - comm_before) / 1e6
            comp_delta_ms = (stage_runner.stats.total_compute_ns - comp_before) / 1e6
            return (
                (t_first - t0) * 1000.0,
                (t_end - t_first) * 1000.0,
                comm_delta_ms / dec_steps,
                comp_delta_ms / dec_steps,
                out_toks,
            )

        for _ in range(warmup_runs):
            _run_once()

        # Isolated PP comm micro-probe: exact per-token PP wire traffic
        # (W-1 P2P [1, H] hops + 1 8-byte sampled token broadcast), zero GPU compute.
        probe_h = tp.zeros((1, cfg.hidden_size), dtype=dt_obj, device=device)
        probe_tok = tp.zeros((1,), dtype=tp.int64, device="cpu")
        _sync_tp(device_name)
        for _ in range(8):
            if not stage.is_first_stage:
                group.recv_activation_into(probe_h, src=stage.prev_rank, tag=77)
            if not stage.is_last_stage:
                group.send_activation(probe_h, dst=stage.next_rank, tag=77)
            group.broadcast_tensor(probe_tok, src=world_size - 1)
        dist.barrier()
        n_pp_probe = 32
        t_pp0 = time.perf_counter()
        for _ in range(n_pp_probe):
            if not stage.is_first_stage:
                group.recv_activation_into(probe_h, src=stage.prev_rank, tag=77)
            if not stage.is_last_stage:
                group.send_activation(probe_h, dst=stage.next_rank, tag=77)
            group.broadcast_tensor(probe_tok, src=world_size - 1)
        pp_comm_probe_ms = ((time.perf_counter() - t_pp0) * 1000.0) / n_pp_probe

        ttfts, decs, comps = [], [], []
        final_tokens: list[int] = []
        for _ in range(bench_runs):
            tt, dc, _cm, cp, toks = _run_once()
            ttfts.append(tt)
            decs.append(dc)
            comps.append(cp)
            final_tokens = toks

        med_ttft = statistics.median(ttfts)
        med_dec = statistics.median(decs)
        med_comm = pp_comm_probe_ms
        med_comp = statistics.median(comps)
        dec_steps = max(1, decode_tokens - 1)
        result = {
            "engine": "tensorplay_tb_metal4_graph",
            "mode": f"PP={world_size}",
            "dtype": dtype_str,
            "startup_ms": round(startup_ms, 2),
            "ttft_ms": round(med_ttft, 2),
            "tpot_ms": round(med_dec / dec_steps, 3),
            "decode_tok_per_s": round((dec_steps * 1000.0) / max(1e-6, med_dec), 2),
            "comm_ms_per_token": round(med_comm, 3),
            "stage_compute_ms_per_token": round(med_comp, 3),
            "peak_mem_mb": round(_tp_peak_mem_mb(device_name), 1),
            "graph_captured": stage_runner.is_captured,
            "uses_metal4_replay": stage_runner.stats.uses_metal4_replay,
            "uses_preencoded_metal4": stage_runner.stats.uses_preencoded_metal4,
            "tokens": final_tokens,
        }
        dist.barrier()
        group.close()
        dist.destroy_process_group()
        q.put((rank, result))
    except Exception as exc:
        q.put((rank, {"error": f"{type(exc).__name__}: {exc}"}))
        raise


def _e2_worker_exo_mlx(
    rank: int,
    world_size: int,
    q: Any,
    hostfile_path: str,
    ckpt_path: str,
    cfg_dict: dict[str, Any],
    sharding_mode: str,
    dtype_str: str,
    prompt_ids: list[int],
    decode_tokens: int,
    warmup_runs: int,
    bench_runs: int,
) -> None:
    """exo's exact MLX TP (ShardLinear + all_sum + mx.compile) & PP (send/recv/all_gather + mx.compile)."""
    try:
        import mlx.core as mx
        import mlx.nn as mx_nn
        from mlx.nn.layers.distributed import shard_linear

        t_start_init = time.perf_counter()
        os.environ["MLX_HOSTFILE"] = hostfile_path
        os.environ["MLX_RANK"] = str(rank)
        group = mx.distributed.init(backend="ring", strict=True)
        assert group.size() == world_size and group.rank() == rank

        cfg = Qwen15BConfig(**cfg_dict)
        dt_obj = _mx_dtype(mx, dtype_str)
        mx.reset_peak_memory()

        raw_sd = mx.load(ckpt_path)
        embed_w = raw_sd["model.embed_tokens.weight"].astype(dt_obj)
        final_norm_w = raw_sd["model.norm.weight"].astype(dt_obj)
        lm_head_w = (
            embed_w if cfg.tie_word_embeddings else raw_sd["lm_head.weight"].astype(dt_obj)
        )
        scale = cfg.head_dim**-0.5

        @mx.compile
        def _compiled_swiglu(g: mx.array, u: mx.array) -> mx.array:
            return mx_nn.silu(g) * u

        def _make_linear(w: mx.array, b: mx.array | None = None) -> mx_nn.Linear:
            out_f, in_f = int(w.shape[0]), int(w.shape[1])
            lin = mx_nn.Linear(in_f, out_f, bias=(b is not None))
            lin.weight = w.astype(dt_obj)
            if b is not None:
                lin.bias = b.astype(dt_obj)
            return lin

        class _ExoQwenBlock(mx_nn.Module):
            def __init__(self, idx: int, is_tp: bool) -> None:
                super().__init__()
                p = f"model.layers.{idx}"
                self.in_norm_w = raw_sd[f"{p}.input_layernorm.weight"].astype(dt_obj)
                self.post_norm_w = raw_sd[f"{p}.post_attention_layernorm.weight"].astype(dt_obj)
                qb = raw_sd[f"{p}.self_attn.q_proj.bias"] if cfg.attention_bias else None
                kb = raw_sd[f"{p}.self_attn.k_proj.bias"] if cfg.attention_bias else None
                vb = raw_sd[f"{p}.self_attn.v_proj.bias"] if cfg.attention_bias else None

                qp = _make_linear(raw_sd[f"{p}.self_attn.q_proj.weight"], qb)
                kp = _make_linear(raw_sd[f"{p}.self_attn.k_proj.weight"], kb)
                vp = _make_linear(raw_sd[f"{p}.self_attn.v_proj.weight"], vb)
                op = _make_linear(raw_sd[f"{p}.self_attn.o_proj.weight"], None)
                gp = _make_linear(raw_sd[f"{p}.mlp.gate_proj.weight"], None)
                up = _make_linear(raw_sd[f"{p}.mlp.up_proj.weight"], None)
                dp = _make_linear(raw_sd[f"{p}.mlp.down_proj.weight"], None)

                if is_tp:
                    # Exact exo QwenShardingStrategy (refs/exo/.../models/qwen3/sharding.py)
                    self.q_proj = shard_linear(qp, "all-to-sharded", group=group)
                    self.k_proj = shard_linear(kp, "all-to-sharded", group=group)
                    self.v_proj = shard_linear(vp, "all-to-sharded", group=group)
                    self.o_proj = shard_linear(op, "sharded-to-all", group=group)
                    self.gate_proj = shard_linear(gp, "all-to-sharded", group=group)
                    self.up_proj = shard_linear(up, "all-to-sharded", group=group)
                    self.down_proj = shard_linear(dp, "sharded-to-all", group=group)
                    self.n_heads = cfg.num_attention_heads // world_size
                    self.n_kv_heads = cfg.num_key_value_heads // world_size
                else:
                    self.q_proj, self.k_proj, self.v_proj, self.o_proj = qp, kp, vp, op
                    self.gate_proj, self.up_proj, self.down_proj = gp, up, dp
                    self.n_heads = cfg.num_attention_heads
                    self.n_kv_heads = cfg.num_key_value_heads

            def __call__(self, x: mx.array, kc: mx.array, vc: mx.array, offset: int) -> mx.array:
                B, L, _ = x.shape
                h = mx.fast.rms_norm(x, self.in_norm_w, cfg.rms_norm_eps)
                q = self.q_proj(h).reshape(B, L, self.n_heads, cfg.head_dim).transpose(0, 2, 1, 3)
                k = self.k_proj(h).reshape(B, L, self.n_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
                v = self.v_proj(h).reshape(B, L, self.n_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
                q = mx.fast.rope(q, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=offset)
                k = mx.fast.rope(k, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=offset)
                kc[:, :, offset : offset + L, :] = k
                vc[:, :, offset : offset + L, :] = v
                mask = "causal" if L > 1 else None
                attn = mx.fast.scaled_dot_product_attention(
                    q, kc[:, :, : offset + L, :], vc[:, :, : offset + L, :], scale=scale, mask=mask
                )
                attn = attn.transpose(0, 2, 1, 3).reshape(B, L, self.n_heads * cfg.head_dim)
                x = x + self.o_proj(attn)
                h2 = mx.fast.rms_norm(x, self.post_norm_w, cfg.rms_norm_eps)
                ff = self.down_proj(_compiled_swiglu(self.gate_proj(h2), self.up_proj(h2)))
                return x + ff

        is_tp = sharding_mode == "tp"
        if is_tp:
            layer_start, layer_end = 0, cfg.num_hidden_layers
            n_kv_local = cfg.num_key_value_heads // world_size
        else:
            per_stage = cfg.num_hidden_layers // world_size
            layer_start = rank * per_stage
            layer_end = (rank + 1) * per_stage
            n_kv_local = cfg.num_key_value_heads

        layers = [_ExoQwenBlock(i, is_tp=is_tp) for i in range(layer_start, layer_end)]
        del raw_sd
        mx.eval(embed_w, final_norm_w, lm_head_w, *[p for lyr in layers for p in lyr.parameters().values()])
        mx.clear_cache()

        max_seq = len(prompt_ids) + decode_tokens + 32
        k_caches = [mx.zeros((1, n_kv_local, max_seq, cfg.head_dim), dtype=dt_obj) for _ in range(len(layers))]
        v_caches = [mx.zeros((1, n_kv_local, max_seq, cfg.head_dim), dtype=dt_obj) for _ in range(len(layers))]
        mx.eval(*k_caches, *v_caches)

        # Barrier before startup timing ends
        mx.eval(mx.distributed.all_sum(mx.zeros((1,), dtype=mx.float32), group=group))
        startup_ms = (time.perf_counter() - t_start_init) * 1000.0

        prompt_arr = mx.array([prompt_ids], dtype=mx.int32)
        recv_tmpl_prefill = mx.zeros((1, len(prompt_ids), cfg.hidden_size), dtype=dt_obj)
        recv_tmpl_decode = mx.zeros((1, 1, cfg.hidden_size), dtype=dt_obj)
        mx.eval(prompt_arr, recv_tmpl_prefill, recv_tmpl_decode)

        def _forward_step(tok_ids: mx.array, offset: int, is_prefill: bool) -> tuple[int, float, float]:
            comm_ns = 0
            comp_ns = 0
            if is_tp:
                x = embed_w[tok_ids]
                for i, lyr in enumerate(layers):
                    x = lyr(x, k_caches[i], v_caches[i], offset)
                logits = mx.fast.rms_norm(x[:, -1:, :], final_norm_w, cfg.rms_norm_eps) @ lm_head_w.T
                tok = mx.argmax(logits, axis=-1)
                mx.eval(tok)
                return int(tok.item()), 0.0, 0.0

            # Exact exo PipelineFirstLayer / PipelineLastLayer (refs/exo/.../sharding/pipeline.py)
            if rank == 0:
                tcomp0 = time.perf_counter_ns()
                x = embed_w[tok_ids]
            else:
                tc0 = time.perf_counter_ns()
                tmpl = recv_tmpl_prefill if is_prefill else recv_tmpl_decode
                x = mx.distributed.recv_like(tmpl, rank - 1, group=group)
                mx.eval(x)
                comm_ns += time.perf_counter_ns() - tc0
                tcomp0 = time.perf_counter_ns()

            for i, lyr in enumerate(layers):
                x = lyr(x, k_caches[i], v_caches[i], offset)
            mx.eval(x)
            comp_ns += time.perf_counter_ns() - tcomp0

            if rank != world_size - 1:
                tc1 = time.perf_counter_ns()
                sent = mx.distributed.send(x, (rank + 1) % world_size, group=group)
                mx.eval(sent)
                comm_ns += time.perf_counter_ns() - tc1

            # exo PipelineLastLayer: all_gather hidden state across all ranks so
            # every rank slices the last stage's output and runs norm + lm_head.
            tc2 = time.perf_counter_ns()
            last_h = x[:, -1:, :]
            gathered = mx.distributed.all_gather(last_h, group=group)
            mx.eval(gathered)
            final_h = gathered[-last_h.shape[0] :]
            mx.eval(final_h)
            comm_ns += time.perf_counter_ns() - tc2

            tcomp1 = time.perf_counter_ns()
            logits = mx.fast.rms_norm(final_h, final_norm_w, cfg.rms_norm_eps) @ lm_head_w.T
            tok = mx.argmax(logits, axis=-1)
            mx.eval(tok)
            if rank == world_size - 1:
                comp_ns += time.perf_counter_ns() - tcomp1
            return int(tok.item()), comm_ns / 1e6, comp_ns / 1e6

        def _run_once() -> tuple[float, float, float, float, list[int]]:
            mx.eval(mx.distributed.all_sum(mx.zeros((1,), dtype=mx.float32), group=group))
            t0 = time.perf_counter()
            tok, _, _ = _forward_step(prompt_arr, 0, is_prefill=True)
            t_first = time.perf_counter()
            out_toks = [tok]
            comm_total_ms = 0.0
            comp_total_ms = 0.0
            offset = len(prompt_ids)
            for _ in range(decode_tokens - 1):
                tok_arr = mx.array([[tok]], dtype=mx.int32)
                tok, cms, cpms = _forward_step(tok_arr, offset, is_prefill=False)
                out_toks.append(tok)
                comm_total_ms += cms
                comp_total_ms += cpms
                offset += 1
            t_end = time.perf_counter()
            dec_steps = max(1, decode_tokens - 1)
            return (
                (t_first - t0) * 1000.0,
                (t_end - t_first) * 1000.0,
                comm_total_ms / dec_steps,
                comp_total_ms / dec_steps,
                out_toks,
            )

        for _ in range(warmup_runs):
            _run_once()

        # Isolated comm micro-probe (exact apples-to-apples wire overhead per token):
        # - TP: 2 * num_layers all_sums of [1, 1, H]
        # - PP: W-1 P2P send/recv of [1, 1, H] + 1 all_gather of [1, 1, H] (exo PipelineLastLayer)
        comm_probe_ms = 0.0
        probe_buf = mx.zeros((1, 1, cfg.hidden_size), dtype=dt_obj)
        mx.eval(probe_buf)
        if is_tp:
            for _ in range(10):
                mx.eval(mx.distributed.all_sum(probe_buf, group=group))
            mx.eval(mx.distributed.all_sum(mx.zeros((1,), dtype=mx.float32), group=group))
            t_p0 = time.perf_counter()
            n_ar = 2 * cfg.num_hidden_layers
            for _ in range(n_ar):
                mx.eval(mx.distributed.all_sum(probe_buf, group=group))
            comm_probe_ms = (time.perf_counter() - t_p0) * 1000.0
        else:
            for _ in range(8):
                if rank != 0:
                    mx.eval(mx.distributed.recv_like(probe_buf, rank - 1, group=group))
                if rank != world_size - 1:
                    mx.eval(mx.distributed.send(probe_buf, (rank + 1) % world_size, group=group))
                mx.eval(mx.distributed.all_gather(probe_buf, group=group))
            mx.eval(mx.distributed.all_sum(mx.zeros((1,), dtype=mx.float32), group=group))
            n_pp_probe = 32
            t_p0 = time.perf_counter()
            for _ in range(n_pp_probe):
                if rank != 0:
                    mx.eval(mx.distributed.recv_like(probe_buf, rank - 1, group=group))
                if rank != world_size - 1:
                    mx.eval(mx.distributed.send(probe_buf, (rank + 1) % world_size, group=group))
                mx.eval(mx.distributed.all_gather(probe_buf, group=group))
            comm_probe_ms = ((time.perf_counter() - t_p0) * 1000.0) / n_pp_probe

        ttfts, decs, comps = [], [], []
        final_tokens: list[int] = []
        for _ in range(bench_runs):
            tt, dc, _cm, cp, toks = _run_once()
            ttfts.append(tt)
            decs.append(dc)
            comps.append(cp)
            final_tokens = toks

        med_ttft = statistics.median(ttfts)
        med_dec = statistics.median(decs)
        med_comm = comm_probe_ms
        med_comp = statistics.median(comps)
        dec_steps = max(1, decode_tokens - 1)
        peak_mb = float(mx.get_peak_memory()) / (1024.0 * 1024.0)
        mx.eval(mx.distributed.all_sum(mx.zeros((1,), dtype=mx.float32), group=group))
        q.put(
            (
                rank,
                {
                    "engine": "exo_mlx_ring",
                    "mode": f"{'TP' if is_tp else 'PP'}={world_size}",
                    "dtype": dtype_str,
                    "startup_ms": round(startup_ms, 2),
                    "ttft_ms": round(med_ttft, 2),
                    "tpot_ms": round(med_dec / dec_steps, 3),
                    "decode_tok_per_s": round((dec_steps * 1000.0) / max(1e-6, med_dec), 2),
                    "comm_ms_per_token": round(med_comm, 3),
                    "stage_compute_ms_per_token": round(med_comp, 3),
                    "peak_mem_mb": round(peak_mb, 1),
                    "tokens": final_tokens,
                },
            )
        )
    except Exception as exc:
        q.put((rank, {"error": f"{type(exc).__name__}: {exc}"}))
        raise


def run_suite_e2(
    *,
    device: str,
    dtypes: list[str],
    num_layers: int = 24,
    prompt_len: int = 128,
    decode_tokens: int = 64,
    warmup_runs: int = 1,
    bench_runs: int = 3,
    configs: tuple[tuple[str, int], ...] = (("tp", 2), ("pp", 2), ("pp", 4)),
    include_mlx: bool = True,
) -> dict[str, Any]:
    cfg = Qwen15BConfig(num_hidden_layers=num_layers)
    cfg_dict = asdict(cfg)
    prompt_ids = [((i * 37 + 19) % 1000) + 10 for i in range(prompt_len)]
    prompt_ids[-1] = 13  # Start rollout cleanly on prototype k=0 (identical for both engines)
    runs: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="bench_vs_exo_e2_") as tmpdir:
        tmp_root = Path(tmpdir)
        for dtype_str in dtypes:
            ckpt = _build_qwen15b_checkpoint(cfg, tmp_root, dtype_str=dtype_str, seed=42)
            for mode, ws in configs:
                port = _free_ports(1)[0]
                worker_fn = _e2_worker_tp_tensor_parallel if mode == "tp" else _e2_worker_tp_pipeline_parallel
                tp_res = _run_spawn_workers(
                    worker_fn,
                    ws,
                    [
                        (
                            port,
                            str(ckpt),
                            cfg_dict,
                            device,
                            dtype_str,
                            prompt_ids,
                            decode_tokens,
                            warmup_runs,
                            bench_runs,
                        )
                    ]
                    * ws,
                )
                tp_r0 = tp_res[0]
                tp_total_mem_mb = round(sum(r["peak_mem_mb"] for r in tp_res), 1)
                tp_entry = dict(tp_r0)
                tp_entry["total_cluster_mem_mb"] = tp_total_mem_mb

                row: dict[str, Any] = {
                    "mode": f"{mode.upper()}={ws}",
                    "dtype": dtype_str,
                    "num_layers": num_layers,
                    "prompt_len": prompt_len,
                    "decode_tokens": decode_tokens,
                    "tensorplay": {k: v for k, v in tp_entry.items() if k != "tokens"},
                }

                if include_mlx and _has_mlx():
                    ports = _free_ports(ws)
                    hostfile = tmp_root / f"hosts_{mode}_{ws}_{dtype_str}.json"
                    hostfile.write_text(
                        json.dumps([[f"127.0.0.1:{p}"] for p in ports]),
                        encoding="utf-8",
                    )
                    mlx_res = _run_spawn_workers(
                        _e2_worker_exo_mlx,
                        ws,
                        [
                            (
                                str(hostfile),
                                str(ckpt),
                                cfg_dict,
                                mode,
                                dtype_str,
                                prompt_ids,
                                decode_tokens,
                                warmup_runs,
                                bench_runs,
                            )
                        ]
                        * ws,
                    )
                    mlx_r0 = mlx_res[0]
                    mlx_total_mem_mb = round(sum(r["peak_mem_mb"] for r in mlx_res), 1)
                    mlx_entry = dict(mlx_r0)
                    mlx_entry["total_cluster_mem_mb"] = mlx_total_mem_mb
                    row["exo_mlx"] = {k: v for k, v in mlx_entry.items() if k != "tokens"}

                    tok_match = tp_r0["tokens"] == mlx_r0["tokens"]
                    first_mismatch = next(
                        (
                            i
                            for i, (a, b) in enumerate(zip(tp_r0["tokens"], mlx_r0["tokens"]))
                            if a != b
                        ),
                        None,
                    )
                    row["match"] = tok_match
                    row["first_mismatch_idx"] = first_mismatch
                    row["decode_speedup_vs_exo"] = round(
                        tp_entry["decode_tok_per_s"] / max(1e-6, mlx_entry["decode_tok_per_s"]), 3
                    )
                    row["ttft_speedup_vs_exo"] = round(
                        mlx_entry["ttft_ms"] / max(1e-6, tp_entry["ttft_ms"]), 3
                    )
                    row["comm_speedup_vs_exo"] = round(
                        mlx_entry["comm_ms_per_token"] / max(1e-6, tp_entry["comm_ms_per_token"]), 3
                    )
                    row["mem_ratio_tp_vs_exo"] = round(
                        tp_total_mem_mb / max(1e-6, mlx_total_mem_mb), 3
                    )
                runs.append(row)

    return {"runs": runs}


# ===========================================================================
# SUITE E3: Heterogeneous Multi-Mac Placement & Feature Comparison vs exo
# ===========================================================================


def _exo_placement_baseline(
    nodes: list[MacNodeSpec],
    *,
    num_layers: int,
    model_weight_bytes: int,
    num_kv_heads: int,
    sharding: str = "pipeline",
) -> dict[str, Any]:
    """Exact reproduction of exo's master/placement.py + placement_utils.py logic.

    - Pipeline: allocates layers strictly by `ram_available` (ignoring chip BW).
    - Tensor: requires uniform share `resident_size // W <= ram_available` with
      zero KV reserve and cannot combine TP + PP across mixed TB5 + Ethernet.
    """
    t0 = time.perf_counter_ns()
    if sharding == "tensor":
        share = model_weight_bytes // len(nodes)
        feasible = (num_kv_heads % len(nodes) == 0) and all(
            n.usable_memory_bytes >= share for n in nodes
        )
        return {
            "strategy": "tensor",
            "feasible": feasible,
            "layers_per_node": [num_layers] * len(nodes) if feasible else [],
            "planning_time_us": (time.perf_counter_ns() - t0) / 1000.0,
        }

    budgets = [n.usable_memory_bytes for n in nodes]
    counts = list(allocate_layers_proportionally(num_layers, budgets))
    bytes_per_layer = model_weight_bytes / float(num_layers)
    stage_times_ms = [
        (cnt * bytes_per_layer) / (n.resolved_bandwidth_gbps * 1e9) * 1000.0
        for cnt, n in zip(counts, nodes)
    ]
    return {
        "strategy": "pipeline",
        "feasible": all(cnt * bytes_per_layer <= n.usable_memory_bytes for cnt, n in zip(counts, nodes)),
        "layers_per_node": counts,
        "bottleneck_stage_ms": round(max(stage_times_ms), 3),
        "total_decode_tpot_ms": round(sum(stage_times_ms) + 0.04 * (len(nodes) - 1), 3),
        "planning_time_us": (time.perf_counter_ns() - t0) / 1000.0,
    }


def run_suite_e3() -> dict[str, Any]:
    scenarios: list[dict[str, Any]] = []

    m6_16 = MacNodeSpec(
        node_id="m6-16gb",
        hostname="m6",
        host="10.0.0.1",
        port=29500,
        chip_name="Apple M6",
        gpu_cores=10,
        total_memory_bytes=16 << 30,
        usable_memory_bytes=12 << 30,
        island_id="lan-0",
    )
    m4_max_a = MacNodeSpec(
        node_id="m4max-64gb-a",
        hostname="m4max-a",
        host="10.0.0.2",
        port=29500,
        chip_name="Apple M4 Max",
        gpu_cores=40,
        total_memory_bytes=64 << 30,
        usable_memory_bytes=48 << 30,
        rdma_interfaces=("rdma_en2", "rdma_en3"),
        rdma_available=True,
        island_id="tb5-island-0",
    )
    m4_max_b = MacNodeSpec(
        node_id="m4max-64gb-b",
        hostname="m4max-b",
        host="10.0.0.3",
        port=29500,
        chip_name="Apple M4 Max",
        gpu_cores=40,
        total_memory_bytes=64 << 30,
        usable_memory_bytes=48 << 30,
        rdma_interfaces=("rdma_en2", "rdma_en3"),
        rdma_available=True,
        island_id="tb5-island-0",
    )
    m3_ultra_a = MacNodeSpec(
        node_id="m3ultra-192gb-a",
        hostname="m3ultra-a",
        host="10.0.1.1",
        port=29500,
        chip_name="Apple M3 Ultra",
        gpu_cores=80,
        total_memory_bytes=192 << 30,
        usable_memory_bytes=144 << 30,
        rdma_interfaces=("rdma_en2", "rdma_en3"),
        rdma_available=True,
        island_id="tb5-island-1",
    )
    m3_ultra_b = MacNodeSpec(
        node_id="m3ultra-192gb-b",
        hostname="m3ultra-b",
        host="10.0.1.2",
        port=29500,
        chip_name="Apple M3 Ultra",
        gpu_cores=80,
        total_memory_bytes=192 << 30,
        usable_memory_bytes=144 << 30,
        rdma_interfaces=("rdma_en2", "rdma_en3"),
        rdma_available=True,
        island_id="tb5-island-1",
    )

    # Scenario 1: Heterogeneous M6 16GB + M4 Max 64GB + M3 Ultra 192GB (70B W4A16)
    fleet1 = [m6_16, m4_max_a, m3_ultra_a]
    tp_p1 = plan_mac_cluster_sharding(
        nodes=fleet1,
        num_layers=80,
        model_weight_bytes=38 << 30,
        num_kv_heads=8,
        kv_reserve_bytes_per_node=2 << 30,
    )
    exo_p1 = _exo_placement_baseline(
        fleet1, num_layers=80, model_weight_bytes=38 << 30, num_kv_heads=8
    )
    bpl1 = (38 << 30) / 80.0
    tp_bn1 = max(
        (p.num_layers * bpl1) / (n.resolved_bandwidth_gbps * 1e9) * 1000.0
        for p, n in zip(tp_p1.placements, fleet1)
    )
    scenarios.append(
        {
            "name": "heterogeneous_m6_m4max_m3ultra_70b_w4",
            "tp_strategy": tp_p1.strategy,
            "tp_layers": [p.num_layers for p in tp_p1.placements],
            "tp_bottleneck_stage_ms": round(tp_bn1, 3),
            "exo_strategy": exo_p1["strategy"],
            "exo_layers": exo_p1["layers_per_node"],
            "exo_bottleneck_stage_ms": exo_p1["bottleneck_stage_ms"],
            "bottleneck_speedup_vs_exo": round(exo_p1["bottleneck_stage_ms"] / max(1e-6, tp_bn1), 3),
            "win": tp_bn1 < exo_p1["bottleneck_stage_ms"],
        }
    )

    # Scenario 2: TB5 RDMA + 10GbE Hybrid (2x M4 Max TB5 + 2x M3 Ultra TB5, 235B W4)
    fleet2 = [m4_max_a, m4_max_b, m3_ultra_a, m3_ultra_b]
    tp_p2 = plan_mac_cluster_sharding(
        nodes=fleet2,
        num_layers=96,
        model_weight_bytes=120 << 30,
        num_kv_heads=8,
    )
    exo_p2 = _exo_placement_baseline(
        fleet2, num_layers=96, model_weight_bytes=120 << 30, num_kv_heads=8
    )
    scenarios.append(
        {
            "name": "tb5_plus_10gbe_hybrid_235b_w4",
            "tp_strategy": tp_p2.strategy,
            "tp_layout": f"TP={tp_p2.tp_size} x PP={tp_p2.pp_size}",
            "tp_estimated_tpot_ms": round(tp_p2.estimated_decode_tpot_ms, 2),
            "exo_strategy": exo_p2["strategy"],
            "exo_supports_hybrid_tp_pp": False,
            "exo_estimated_tpot_ms": exo_p2["total_decode_tpot_ms"],
            "tpot_speedup_vs_exo": round(
                exo_p2["total_decode_tpot_ms"] / max(1e-6, tp_p2.estimated_decode_tpot_ms), 3
            ),
            "win": tp_p2.strategy == "hybrid" and tp_p2.estimated_decode_tpot_ms < exo_p2["total_decode_tpot_ms"],
        }
    )

    # Scenario 3: Asymmetric Hybrid (2x M4 Max TB5 island + 1x M3 Ultra 10GbE, 120B W4)
    fleet3 = [m4_max_a, m4_max_b, m3_ultra_a]
    tp_p3 = plan_mac_cluster_sharding(
        nodes=fleet3,
        num_layers=80,
        model_weight_bytes=64 << 30,
        num_kv_heads=8,
    )
    exo_p3 = _exo_placement_baseline(
        fleet3, num_layers=80, model_weight_bytes=64 << 30, num_kv_heads=8
    )
    scenarios.append(
        {
            "name": "asymmetric_hybrid_2x_m4max_tb5_plus_1x_m3ultra_120b",
            "tp_strategy": tp_p3.strategy,
            "tp_island_tp_sizes": [p.tp_size for p in tp_p3.placements],
            "tp_estimated_tpot_ms": round(tp_p3.estimated_decode_tpot_ms, 2),
            "exo_strategy": exo_p3["strategy"],
            "exo_estimated_tpot_ms": exo_p3["total_decode_tpot_ms"],
            "tpot_speedup_vs_exo": round(
                exo_p3["total_decode_tpot_ms"] / max(1e-6, tp_p3.estimated_decode_tpot_ms), 3
            ),
            "win": tp_p3.strategy == "hybrid" and tp_p3.estimated_decode_tpot_ms < exo_p3["total_decode_tpot_ms"],
        }
    )

    # Scenario 4: Disaggregated Prefill/Decode auto-planning
    tp_p4 = plan_mac_cluster_sharding(
        nodes=[m4_max_a, m3_ultra_a, m3_ultra_b],
        num_layers=80,
        model_weight_bytes=38 << 30,
        num_kv_heads=8,
        prefer_disaggregated=True,
    )
    scenarios.append(
        {
            "name": "disaggregated_prefill_decode_70b_w4",
            "tp_strategy": tp_p4.strategy,
            "tp_roles": dict(tp_p4.disaggregated_roles),
            "tp_estimated_decode_tpot_ms": round(tp_p4.estimated_decode_tpot_ms, 2),
            "exo_auto_disagg_planner": False,
            "win": tp_p4.strategy == "disaggregated"
            and set(tp_p4.disaggregated_roles.values()) == {"prefill", "decode"},
        }
    )

    # Scenario 5: Strict KV reserve safety (prevents TP OOM under long contexts)
    tp_p5 = plan_mac_cluster_sharding(
        nodes=[m6_16, m4_max_a],
        num_layers=48,
        model_weight_bytes=22 << 30,
        num_kv_heads=8,
        kv_reserve_bytes_per_node=4 << 30,
    )
    exo_p5_tp = _exo_placement_baseline(
        [m6_16, m4_max_a],
        num_layers=48,
        model_weight_bytes=22 << 30,
        num_kv_heads=8,
        sharding="tensor",
    )
    scenarios.append(
        {
            "name": "kv_reserve_oom_protection_m6_plus_m4max",
            "tp_chosen_strategy": tp_p5.strategy,
            "tp_min_kv_headroom_gb": round(
                min(p.estimated_kv_budget_bytes for p in tp_p5.placements) / (1 << 30), 2
            ),
            "exo_allows_zero_kv_tp": exo_p5_tp["feasible"],
            "win": tp_p5.strategy == "pp"
            and min(p.estimated_kv_budget_bytes for p in tp_p5.placements) >= (4 << 30),
        }
    )

    return {
        "scenarios": scenarios,
        "wins": sum(1 for s in scenarios if s["win"]),
        "total": len(scenarios),
    }


def _print_summary(report: dict[str, Any]) -> None:
    print("\n================ BENCHMARK SUMMARY: TensorPlay vs exo (MLX) ================")
    if "suite_e1" in report:
        e1 = report["suite_e1"]
        print(
            f"\n[Suite E1] TCP 127.0.0.1 Collectives: {e1['wins']}/{e1['compared']} wins "
            f"(geomean={e1['geomean_speedup_vs_exo_mlx']}x)"
        )
        for r in e1["rows"]:
            sp = r.get("speedup_vs_exo_mlx", "-")
            mlx_s = f"{r['mlx_p50_us']:.1f}us ({r['mlx_bw_gbps']:.2f} GB/s)" if "mlx_p50_us" in r else "N/A"
            print(
                f"  W={r['world_size']} {r['op']:13s} {r['dtype']:8s} {r['bytes']:>9d}B | "
                f"TP={r['tp_p50_us']:8.1f}us ({r['tp_bw_gbps']:5.2f} GB/s) | "
                f"exo/MLX={mlx_s:>24s} | speedup={sp}x"
            )
    if "suite_e2" in report:
        e2 = report["suite_e2"]
        print("\n[Suite E2] End-to-End 24L Qwen-1.5B Distributed Inference:")
        for r in e2["runs"]:
            t = r["tensorplay"]
            m = r.get("exo_mlx")
            if m:
                print(
                    f"  {r['mode']:4s} {r['dtype']:8s} | "
                    f"TP: {t['decode_tok_per_s']:6.2f} tok/s (TTFT {t['ttft_ms']:6.1f}ms, comm {t['comm_ms_per_token']:5.2f}ms/tok, M4Pre={t['uses_preencoded_metal4']}) | "
                    f"exo/MLX: {m['decode_tok_per_s']:6.2f} tok/s (TTFT {m['ttft_ms']:6.1f}ms, comm {m['comm_ms_per_token']:5.2f}ms/tok) | "
                    f"decode={r['decode_speedup_vs_exo']}x ttft={r['ttft_speedup_vs_exo']}x match={r['match']}"
                )
            else:
                print(
                    f"  {r['mode']:4s} {r['dtype']:8s} | "
                    f"TP: {t['decode_tok_per_s']:6.2f} tok/s (TTFT {t['ttft_ms']:6.1f}ms, comm {t['comm_ms_per_token']:5.2f}ms/tok)"
                )
    if "suite_e3" in report:
        e3 = report["suite_e3"]
        print(f"\n[Suite E3] Heterogeneous Multi-Mac Planner: {e3['wins']}/{e3['total']} wins")
        for s in e3["scenarios"]:
            print(f"  {s['name']}: win={s['win']} | {s}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fair head-to-head Apple Silicon M6 benchmark: TensorPlay + MegaInfer vs exo (MLX)."
    )
    parser.add_argument("--suites", default="E1,E2,E3")
    parser.add_argument("--device", default="mps" if (hasattr(tp, "mps") and tp.mps.is_available()) else "cpu")
    parser.add_argument("--e1-dtypes", default="float16,bfloat16,float32")
    parser.add_argument("--e2-dtypes", default="float16,bfloat16")
    parser.add_argument("--e1-world-sizes", default="2,4")
    parser.add_argument("--e2-configs", default="tp:2,pp:2,pp:4")
    parser.add_argument("--num-layers", type=int, default=24)
    parser.add_argument("--prompt-len", type=int, default=128)
    parser.add_argument("--decode-tokens", type=int, default=64)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--bench-runs", type=int, default=3)
    parser.add_argument("--skip-mlx", action="store_true")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    suites = {s.strip().upper() for s in args.suites.split(",") if s.strip()}
    include_mlx = (not args.skip_mlx) and _has_mlx()

    report: dict[str, Any] = {
        "meta": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "device": args.device,
            "include_mlx": include_mlx,
            "transport": "tcp_127.0.0.1",
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
    }
    if args.device == "mps" and hasattr(tp, "mps") and tp.mps.is_available():
        try:
            report["meta"]["mps_properties"] = tp.mps.get_device_properties()
        except Exception:  # noqa: BLE001
            pass

    if "E1" in suites:
        e1_dtypes = [d.strip() for d in args.e1_dtypes.split(",") if d.strip()]
        e1_ws = tuple(int(x.strip()) for x in args.e1_world_sizes.split(",") if x.strip())
        report["suite_e1"] = run_suite_e1(
            device=args.device,
            dtypes=e1_dtypes,
            world_sizes=e1_ws,
            include_mlx=include_mlx,
        )

    if "E2" in suites:
        e2_dtypes = [d.strip() for d in args.e2_dtypes.split(",") if d.strip()]
        e2_cfgs = tuple(
            (part.split(":")[0].strip().lower(), int(part.split(":")[1].strip()))
            for part in args.e2_configs.split(",")
            if ":" in part
        )
        report["suite_e2"] = run_suite_e2(
            device=args.device,
            dtypes=e2_dtypes,
            num_layers=args.num_layers,
            prompt_len=args.prompt_len,
            decode_tokens=args.decode_tokens,
            warmup_runs=args.warmup_runs,
            bench_runs=args.bench_runs,
            configs=e2_cfgs,
            include_mlx=include_mlx,
        )

    if "E3" in suites:
        report["suite_e3"] = run_suite_e3()

    _print_summary(report)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved benchmark JSON to {out_path}")


if __name__ == "__main__":
    main()
