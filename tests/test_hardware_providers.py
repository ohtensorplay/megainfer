"""G5 gold tests: hardware provider probing, declarations and evidence lock."""

from __future__ import annotations

import subprocess
import sys

import pytest

from megainfer.contracts.plan import HardwareSpec
from megainfer.providers.registry import (
    CPUProvider,
    CUDAProvider,
    ProviderError,
    ProviderEvidence,
    ProviderRegistry,
    probe_hardware,
)


def test_import_and_cpu_probe_do_not_import_tensorplay() -> None:
    """An unselected provider must not be imported or allocate device memory."""

    code = (
        "import sys;"
        "from megainfer.providers import CPUProvider, probe_hardware;"
        "assert 'tensorplay' not in sys.modules;"
        "e = probe_hardware(device='cpu');"
        "assert e.provider == 'cpu';"
        "assert 'tensorplay' not in sys.modules;"
        "print('clean')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "clean" in result.stdout


def test_cpu_provider_declares_only_portable_backends() -> None:
    cpu = CPUProvider()
    assert cpu.name == "cpu"
    assert cpu.supports(
        dtype="float16", backends=["tensorplay.cublas.linear"]
    )
    assert not cpu.supports(
        dtype="float16",
        backends=["megainfer.triton.batch_invariant_linear"],
    )
    with pytest.raises(ProviderError, match="does not declare backends"):
        cpu.validate(
            dtype="float16",
            backends=["megainfer.triton.batch_invariant_linear"],
        )
    with pytest.raises(ProviderError, match="does not support dtype"):
        cpu.validate(dtype="int8", backends=["tensorplay.cublas.linear"])


def test_cuda_provider_declares_triton_and_portable_backends() -> None:
    cuda = CUDAProvider()
    assert cuda.accelerator == "cuda"
    assert cuda.supports(
        dtype="bfloat16",
        backends=[
            "tensorplay.cublas.linear",
            "megainfer.triton.varlen_paged_flash_prefill",
        ],
    )
    assert not cuda.supports(dtype="float32", backends=[])


def test_evidence_digest_is_stable_and_detects_drift() -> None:
    cpu = CPUProvider()
    first = cpu.probe(total_memory_bytes=8 << 30)
    second = cpu.probe(total_memory_bytes=8 << 30)
    assert first.digest == second.digest
    first.verify(second)

    drifted = cpu.probe(total_memory_bytes=16 << 30)
    assert drifted.digest != first.digest
    with pytest.raises(ProviderError, match="evidence drift"):
        drifted.verify(first)
    assert len(first.digest) == 64


def test_evidence_describe_exposes_small_scalars_only() -> None:
    evidence = CPUProvider().probe()
    description = evidence.describe()
    assert description["provider"] == "cpu"
    assert description["compute_capability"] == (0, 0)
    assert isinstance(description["backends"], tuple)
    assert isinstance(description["digest"], str)


def test_registry_disabled_provider_is_never_constructed() -> None:
    created: list[str] = []

    def make_cpu() -> CPUProvider:
        created.append("cpu")
        return CPUProvider()

    registry = ProviderRegistry({"cpu": make_cpu, "cuda": CUDAProvider}, disabled=("cpu",))
    assert registry.available == ("cuda",)
    with pytest.raises(ProviderError, match="disabled"):
        registry.select(device="cpu")
    assert created == []
    with pytest.raises(ProviderError, match="disabled"):
        registry.select(provider="cpu")
    assert created == []


def test_registry_rejects_unknown_provider_and_accelerator() -> None:
    registry = ProviderRegistry({"cpu": CPUProvider})
    with pytest.raises(ProviderError, match="unknown hardware provider"):
        registry.select(device="cuda")
    with pytest.raises(ProviderError, match="no provider for accelerator"):
        registry.for_accelerator("tpu")


def test_probe_hardware_selects_by_device_without_cuda() -> None:
    evidence = probe_hardware(device="cpu")
    assert evidence.provider == "cpu"
    assert evidence.accelerator == "cpu"


def test_planning_rejects_unsupported_provider_backend() -> None:
    from megainfer.contracts.plan import WorkloadProfile
    from megainfer.kernels.ops import KernelPolicy
    from megainfer.adapters.registry import model_spec_from_config
    from megainfer.planning import build_execution_plan
    from synthetic_fixtures import INKLING2_CONFIG

    spec = model_spec_from_config(INKLING2_CONFIG)
    hardware = HardwareSpec(
        accelerator="cpu",
        device_name="cpu-reference",
        # Keep the compute-capability guard out of the way so this asserts the
        # provider declaration check specifically.
        compute_capability=(8, 0),
        total_memory_bytes=8 << 30,
    )
    with pytest.raises(Exception, match="does not declare backends"):
        build_execution_plan(
            model_spec=spec,
            hardware=hardware,
            resident_model_bytes=1 << 20,
            source_dtype="float16",
            dtype="float16",
            workload=WorkloadProfile(
                max_batch_size=4,
                max_sequence_length=128,
                typical_prefill_tokens=16,
                typical_decode_tokens=1,
            ),
            cache_bytes=1 << 20,
            graph_bytes=0,
            workspace_bytes=1 << 20,
            page_size=4,
            max_batched_tokens=8,
            cuda_graph_buckets=(),
            kernel_policy=KernelPolicy(use_triton=True),
        )


def test_planning_accepts_declared_cuda_backend() -> None:
    from megainfer.contracts.plan import WorkloadProfile
    from megainfer.kernels.ops import KernelPolicy
    from megainfer.adapters.registry import model_spec_from_config
    from megainfer.planning import build_execution_plan
    from synthetic_fixtures import INKLING2_CONFIG

    spec = model_spec_from_config(INKLING2_CONFIG)
    hardware = HardwareSpec(
        accelerator="cuda",
        device_name="test-ampere",
        compute_capability=(8, 6),
        total_memory_bytes=8 << 30,
    )
    plan = build_execution_plan(
        model_spec=spec,
        hardware=hardware,
        resident_model_bytes=1 << 20,
        source_dtype="bfloat16",
        dtype="bfloat16",
        workload=WorkloadProfile(
            max_batch_size=4,
            max_sequence_length=128,
            typical_prefill_tokens=16,
            typical_decode_tokens=1,
        ),
        cache_bytes=1 << 20,
        graph_bytes=0,
        workspace_bytes=1 << 20,
        page_size=4,
        max_batched_tokens=8,
        cuda_graph_buckets=(),
        kernel_policy=KernelPolicy(use_triton=True),
    )
    assert plan.hardware.accelerator == "cuda"


def test_default_registry_includes_all_tensorplay_backends_without_importing() -> None:
    from megainfer.providers.registry import DEFAULT_REGISTRY

    for expected in (
        "cpu",
        "cuda",
        "dcu",
        "rocm",
        "mps",
        "vulkan",
        "musa",
        "corex",
        "gcu",
        "npu",
    ):
        assert expected in DEFAULT_REGISTRY.available
    assert DEFAULT_REGISTRY.select(device="dcu:0").accelerator == "dcu"
    assert DEFAULT_REGISTRY.select(device="hip:0").accelerator == "rocm"
    assert DEFAULT_REGISTRY.select(device="mps").accelerator == "mps"
    assert DEFAULT_REGISTRY.select(device="musa:0").accelerator == "musa"
    assert DEFAULT_REGISTRY.select(device="corex:0").accelerator == "corex"
    assert DEFAULT_REGISTRY.select(device="gcu:0").accelerator == "gcu"
    assert DEFAULT_REGISTRY.select(device="npu:0").accelerator == "npu"
    assert DEFAULT_REGISTRY.select(device="vulkan:0").accelerator == "vulkan"


def test_evidence_digest_is_sealed_into_execution_plan_digest() -> None:
    from megainfer.adapters.registry import model_spec_from_config
    from megainfer.contracts.plan import WorkloadProfile
    from megainfer.kernels.ops import KernelPolicy
    from megainfer.planning import build_execution_plan

    spec = model_spec_from_config(
        {
            "model_type": "llama",
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "max_position_embeddings": 64,
        }
    )
    ev1 = CPUProvider().probe(total_memory_bytes=4 << 30)
    ev2 = CPUProvider().probe(total_memory_bytes=8 << 30)
    common = dict(
        model_spec=spec,
        resident_model_bytes=1 << 20,
        source_dtype="bfloat16",
        dtype="bfloat16",
        workload=WorkloadProfile(
            max_batch_size=2,
            max_sequence_length=32,
            typical_prefill_tokens=8,
            typical_decode_tokens=1,
        ),
        cache_bytes=1 << 20,
        graph_bytes=0,
        workspace_bytes=1 << 20,
        page_size=4,
        max_batched_tokens=8,
        cuda_graph_buckets=(),
        kernel_policy=KernelPolicy(use_triton=False),
    )
    plan_a = build_execution_plan(
        hardware=HardwareSpec(
            accelerator="cpu",
            device_name="cpu-reference",
            compute_capability=(0, 0),
            total_memory_bytes=4 << 30,
            evidence_digest=ev1.digest,
        ),
        **common,
    )
    plan_b = build_execution_plan(
        hardware=HardwareSpec(
            accelerator="cpu",
            device_name="cpu-reference",
            compute_capability=(0, 0),
            total_memory_bytes=4 << 30,
            evidence_digest=ev2.digest,
        ),
        **common,
    )
    assert plan_a.hardware.evidence_digest == ev1.digest
    assert plan_a.plan_digest != plan_b.plan_digest
    plan_a.verify_digest()


def test_qwen35_text_planning_uses_native_layout_and_supports_tp2() -> None:
    from megainfer.adapters.registry import model_spec_from_config
    from megainfer.contracts.plan import TopologySpec, WorkloadProfile
    from megainfer.kernels.ops import KernelPolicy
    from megainfer.planning import build_execution_plan

    spec = model_spec_from_config(
        {
            "model_type": "qwen3_5_text",
            "vocab_size": 128,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "max_position_embeddings": 128,
            "layer_types": ["linear_attention", "full_attention"],
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
        }
    )
    plan = build_execution_plan(
        model_spec=spec,
        hardware=HardwareSpec(
            accelerator="dcu",
            device_name="hygon-bw1000",
            compute_capability=(0, 0),
            total_memory_bytes=64 << 30,
        ),
        topology=TopologySpec(tensor_parallel=2, gpus_per_node=2),
        resident_model_bytes=1 << 20,
        source_dtype="bfloat16",
        dtype="bfloat16",
        workload=WorkloadProfile(
            max_batch_size=8,
            max_sequence_length=128,
            typical_prefill_tokens=32,
            typical_decode_tokens=1,
        ),
        cache_bytes=1 << 20,
        graph_bytes=0,
        workspace_bytes=1 << 20,
        page_size=16,
        max_batched_tokens=64,
        cuda_graph_buckets=(),
        kernel_policy=KernelPolicy(use_triton=False),
    )
    assert plan.hardware.accelerator == "dcu"
    assert plan.topology.tensor_parallel == 2
    assert all(k.weight_layout == "qwen3_5.native-packed.v1" for k in plan.kernels)
