"""Unit tests for Apple Silicon MPS compatibility across MegaInfer."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import tensorplay as tp

from megainfer.adapters.registry import model_spec_from_config
from megainfer.contracts.plan import HardwareSpec, WorkloadProfile
from megainfer.kernels import fallback
from megainfer.kernels.bindings import bind_kernel_plan
from megainfer.kernels.ops import KernelPolicy
from megainfer.planning import build_execution_plan
from megainfer.providers.registry import MPSProvider
from megainfer.runtime.engine import EngineConfig, EngineError
from megainfer.runtime.graphs import (
    _advance_decode_state_portable,
    _relay_decode_batch_portable,
    _relay_speculative_chain_portable,
)


def test_engine_config_allows_mps_graph_without_triton() -> None:
    cfg = EngineConfig(
        model_path=Path("unused"),
        device="mps",
        dtype="float16",
        use_triton=False,
        enable_cuda_graph=True,
        cuda_graph_batch_sizes=(1, 2, 4),
    )
    assert cfg.device == "mps"
    assert cfg.enable_cuda_graph is True
    assert cfg.use_triton is False

    with pytest.raises(EngineError, match="Triton"):
        EngineConfig(
            model_path=Path("unused"),
            device="mps",
            use_triton=True,
            enable_cuda_graph=False,
        )

    with pytest.raises(EngineError, match="CUDA Graphs"):
        EngineConfig(
            model_path=Path("unused"),
            device="cpu",
            use_triton=False,
            enable_cuda_graph=True,
        )


def test_execution_plan_accepts_mps_with_graph_buckets() -> None:
    spec = model_spec_from_config(
        {
            "model_type": "qwen3",
            "vocab_size": 256,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "max_position_embeddings": 256,
        }
    )
    plan = build_execution_plan(
        model_spec=spec,
        hardware=HardwareSpec(
            accelerator="mps",
            device_name="Apple M5 Max",
            compute_capability=(0, 0),
            total_memory_bytes=24 << 30,
        ),
        resident_model_bytes=1 << 20,
        source_dtype="float16",
        dtype="float16",
        workload=WorkloadProfile(
            max_batch_size=4,
            max_sequence_length=256,
            typical_prefill_tokens=64,
            typical_decode_tokens=1,
        ),
        cache_bytes=4 << 20,
        graph_bytes=1 << 20,
        workspace_bytes=1 << 20,
        page_size=16,
        max_batched_tokens=64,
        cuda_graph_buckets=(1, 2, 4),
        kernel_policy=KernelPolicy(use_triton=False),
    )
    assert plan.hardware.accelerator == "mps"
    assert plan.cuda_graph_buckets == (1, 2, 4)
    plan.verify_digest()


def test_mps_provider_probe_reads_device_properties(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_mps = SimpleNamespace(
        is_available=lambda: True,
        synchronize=lambda: None,
        get_device_properties=lambda: {
            "name": "Apple M5 Max",
            "core_count": 32,
            "recommended_max_memory": 24 * 1024**3,
        },
        recommended_max_memory=lambda: 24 * 1024**3,
        driver_allocated_memory=lambda: 2 * 1024**3,
    )
    monkeypatch.setattr(tp, "mps", fake_mps)
    evidence = MPSProvider().probe(device="mps")
    assert evidence.provider == "mps"
    assert evidence.accelerator == "mps"
    assert evidence.device_name == "Apple M5 Max"
    assert evidence.total_memory_bytes == 24 * 1024**3
    assert evidence.free_memory_bytes == 22 * 1024**3
    assert "tensorplay.ops.mega.paged_attention" in evidence.backends
    assert "tensorplay.ops.mega.rms_norm" in evidence.backends
    assert "tensorplay.ops.mega.swiglu" in evidence.backends


def test_portable_bindings_route_through_layer0_ops() -> None:
    from megainfer.kernels import tensorplay_backend

    bindings = bind_kernel_plan(
        KernelPolicy(use_triton=False),
        device="cpu",
        dtype=tp.float32,
    )
    assert bindings.core.rms_norm is tensorplay_backend.rms_norm
    assert bindings.core.silu_and_mul is tensorplay_backend.silu_and_mul
    assert (
        bindings.core.paged_decode_attention
        is tensorplay_backend.paged_decode_attention
    )


def test_rope_and_cache_write_masked_anchor_exactness() -> None:
    """Graph-safe masked KV write handles all-active, mixed (slot-0 collision), and all-inactive."""
    tp.manual_seed(0)
    num_pages, page_size, kv_heads, head_dim = 2, 4, 2, 8
    q_heads = 4
    cos = tp.ones((16, head_dim // 2), dtype=tp.float32)
    sin = tp.zeros((16, head_dim // 2), dtype=tp.float32)

    # Case 1: Mixed active with colliding slot 0 (row 0 active at slot 0, row 1 inactive at slot 0).
    k_cache = tp.full((num_pages, page_size, kv_heads, head_dim), -7.0, dtype=tp.float32)
    v_cache = tp.full((num_pages, page_size, kv_heads, head_dim), -9.0, dtype=tp.float32)
    q = tp.randn((2, q_heads, head_dim), dtype=tp.float32)
    k = tp.randn((2, kv_heads, head_dim), dtype=tp.float32)
    v = tp.randn((2, kv_heads, head_dim), dtype=tp.float32)
    positions = tp.tensor([0, 0], dtype=tp.int64)
    slots = tp.tensor([0, 0], dtype=tp.int64)
    active = tp.tensor([True, False], dtype=tp.bool)

    q_out = fallback.rope_and_cache_write(
        q, k, v, positions, slots, cos, sin, k_cache, v_cache, active
    )
    assert tp.allclose(q_out[0], q[0])
    assert tp.allclose(q_out[1], tp.zeros_like(q[1]))
    assert tp.allclose(k_cache[0, 0], k[0])
    assert tp.allclose(v_cache[0, 0], v[0])
    assert tp.allclose(k_cache[0, 1], tp.full_like(k[0], -7.0))

    # Case 2: All inactive (e.g. graph capture warmup) must leave cache untouched.
    k_before = k_cache.clone()
    v_before = v_cache.clone()
    inactive = tp.tensor([False, False], dtype=tp.bool)
    q_zero = fallback.rope_and_cache_write(
        q, k, v, positions, slots, cos, sin, k_cache, v_cache, inactive
    )
    assert tp.allclose(q_zero, tp.zeros_like(q))
    assert tp.allclose(k_cache, k_before)
    assert tp.allclose(v_cache, v_before)


def test_portable_graph_relays_without_triton() -> None:
    src_ids = tp.tensor([11, 22], dtype=tp.int64)
    src_pos = tp.tensor([5, 9], dtype=tp.int64)
    src_slots = tp.tensor([5, 25], dtype=tp.int64)
    src_bt = tp.tensor([[0, 1, 0, 0], [1, 2, 0, 0]], dtype=tp.int32)
    src_lens = tp.tensor([6, 10], dtype=tp.int32)
    src_act = tp.tensor([True, True], dtype=tp.bool)

    dst_ids = tp.zeros(4, dtype=tp.int64)
    dst_pos = tp.zeros(4, dtype=tp.int64)
    dst_slots = tp.zeros(4, dtype=tp.int64)
    dst_bt = tp.zeros((4, 4), dtype=tp.int32)
    dst_lens = tp.zeros(4, dtype=tp.int32)
    dst_act = tp.zeros(4, dtype=tp.bool)

    _relay_decode_batch_portable(
        src_ids,
        src_pos,
        src_slots,
        src_bt,
        src_lens,
        src_act,
        dst_ids,
        dst_pos,
        dst_slots,
        dst_bt,
        dst_lens,
        dst_act,
    )
    assert dst_ids.tolist() == [11, 22, 0, 0]
    assert dst_lens.tolist() == [6, 10, 1, 1]
    assert dst_act.tolist() == [True, True, False, False]

    record = tp.zeros((3, 4), dtype=tp.int64)
    counter = tp.zeros(1, dtype=tp.int32)
    sampled = tp.tensor([101, 202, 0, 0], dtype=tp.int64)
    _advance_decode_state_portable(
        input_ids=dst_ids,
        positions=dst_pos,
        slot_mapping=dst_slots,
        block_tables=dst_bt,
        sequence_lengths=dst_lens,
        token_active=dst_act,
        sampled=sampled,
        record=record,
        counter=counter,
        mrope_positions=None,
        page_size=4,
    )
    assert record[0].tolist() == [101, 202, 0, 0]
    assert int(counter.item()) == 1
    assert dst_ids.tolist() == [101, 202, 0, 0]
    assert dst_pos.tolist() == [6, 10, 0, 0]
    assert dst_lens.tolist() == [7, 11, 1, 1]

    # Speculative relay
    sp_src = tp.tensor([3, 4, 5], dtype=tp.int64)
    sp_pos = tp.tensor([10, 11, 12], dtype=tp.int64)
    sp_slots = tp.tensor([10, 11, 12], dtype=tp.int64)
    sp_bt = tp.tensor([[0, 1]], dtype=tp.int32)
    sp_dst = tp.zeros_like(sp_src)
    sp_dpos = tp.zeros_like(sp_pos)
    sp_dslots = tp.zeros_like(sp_slots)
    sp_dbt = tp.zeros_like(sp_bt)
    sp_dlens = tp.zeros(3, dtype=tp.int32)
    _relay_speculative_chain_portable(
        sp_src, sp_pos, sp_slots, sp_bt, sp_dst, sp_dpos, sp_dslots, sp_dbt, sp_dlens
    )
    assert sp_dst.tolist() == [3, 4, 5]
    assert sp_dlens.tolist() == [11, 12, 13]


def test_bench_mac_inference_synthetic_cpu_smoke(tmp_path: Path) -> None:
    """Verify the benchmark script's checkpoint builder & Engine loop run end-to-end."""
    import importlib.util
    import sys

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "bench_mac_inference.py"
    spec = importlib.util.spec_from_file_location("bench_mac_inference", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)

    ckpt = mod.build_synthetic_checkpoint(
        mod.SYNTHETIC_PRESETS["tiny"],
        tmp_path / "tiny_qwen3",
        dtype_str="float16",
    )
    metrics = mod.benchmark_megainfer_engine(
        ckpt,
        device="cpu",
        dtype="float16",
        enable_graph=False,
        prompt_text=None,
        prompt_ids=[65, 66, 67, 68, 69, 70],
        decode_tokens=4,
        warmup_runs=1,
        bench_runs=1,
        max_model_len=64,
        max_cache_tokens=64,
        page_size=4,
        mode_label="cpu_smoke",
    )
    assert metrics.prompt_tokens == 6
    assert metrics.decode_tokens == 4
    assert len(metrics.token_ids) == 4
    assert metrics.decode_tok_per_s > 0.0
