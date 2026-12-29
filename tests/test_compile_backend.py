from __future__ import annotations

import warnings

import pytest
import tensorplay as tp
import tensorplay.nn.functional as F
from tensorplay import nn

from megainfer.runtime.compile_backend import (
    CompileBackendError,
    CompilePolicy,
    compile_model,
)
from megainfer.runtime.engine import EngineConfig, EngineError


class _CudaShaped:
    """Device stand-in whose ``type`` admits the provider's CUDA gate."""

    type = "cuda"


class _Down(nn.Module):
    def __init__(self, weight: tp.Tensor) -> None:
        super().__init__()
        self.weight = weight
        self.bias = None
        self.use_decode_gemv = False


class _MLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int) -> None:
        super().__init__()
        self.gate_up_weight = tp.randn((2 * intermediate, hidden))
        self.down_proj = _Down(tp.randn((hidden, intermediate)))
        self.lora = None
        self.use_decode_gemv = False

    @staticmethod
    def _silu_and_mul(gate_up: tp.Tensor) -> tp.Tensor:
        width = gate_up.shape[-1] // 2
        gate = gate_up[:, :width]
        up = gate_up[:, width:]
        return (gate * gate.sigmoid()) * up

    def forward(
        self,
        hidden_states: tp.Tensor,
        *,
        decode: bool = False,
        lora_slots: tp.Tensor | None = None,
    ) -> tp.Tensor:
        gate_up = F.linear(hidden_states, self.gate_up_weight)
        activated = self._silu_and_mul(gate_up)
        return F.linear(activated, self.down_proj.weight)


class _Model(nn.Module):
    def __init__(self, mlp: _MLP) -> None:
        super().__init__()
        self.mlp = mlp

    def forward(
        self,
        hidden_states: tp.Tensor,
        *,
        decode: bool = False,
        lora_slots: tp.Tensor | None = None,
    ) -> tp.Tensor:
        return self.mlp(
            hidden_states,
            decode=decode,
            lora_slots=lora_slots,
        )


def _close(actual: tp.Tensor, expected: tp.Tensor) -> bool:
    return float((actual - expected).abs().max()) < 1e-6


def _identity_compile(fn):
    return fn


def test_policy_rejects_unknown_backend_and_region() -> None:
    with pytest.raises(CompileBackendError):
        CompilePolicy(backend="unknown")
    with pytest.raises(CompileBackendError):
        CompilePolicy(backend="stax", regions=("attention",))
    with pytest.raises(CompileBackendError):
        CompilePolicy(backend="stax", candidate_tokens=(0,))


def test_engine_config_validates_compile_backend() -> None:
    with pytest.raises(EngineError):
        EngineConfig(model_path="model", compile_backend="unknown")
    with pytest.raises(EngineError):
        EngineConfig(
            model_path="model",
            compile_backend="stax",
            compile_startup_budget_seconds=-1.0,
        )
    with pytest.raises(EngineError, match="prefill-only"):
        EngineConfig(
            model_path="model",
            compile_backend="stax",
            compile_buckets=(8,),
            cuda_graph_batch_sizes=(1, 16),
        )
    with pytest.raises(EngineError, match="max_num_batched_tokens"):
        EngineConfig(
            model_path="model",
            compile_backend="stax",
            compile_buckets=(64,),
            max_num_batched_tokens=32,
            cuda_graph_batch_sizes=(1,),
        )
    with pytest.raises(EngineError):
        EngineConfig(
            model_path="model",
            compile_backend="stax",
            compile_max_artifact_bytes=-1,
        )


def test_engine_buckets_default_to_the_prefill_chunk() -> None:
    default = EngineConfig(
        model_path="model",
        compile_backend="stax",
        prefill_chunk_size=777,
    )
    assert default.compile_buckets == (777,)
    explicit = EngineConfig(
        model_path="model",
        compile_backend="stax",
        compile_buckets=(2048, 1024, 1024),
        max_num_batched_tokens=4096,
    )
    assert explicit.compile_buckets == (1024, 2048)


def test_accepted_region_replaces_forward_and_keeps_accuracy() -> None:
    model = _Model(_MLP(hidden=32, intermediate=64))
    x = tp.randn((8, 32))
    expected = model(x)

    report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8,),
            min_speedup=0.0,
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=_identity_compile,
    )

    assert report.attempted == 1
    assert report.accepted == 1
    assert report.regions[0].accepted
    assert model.mlp._stax_compiled is True
    assert _close(model(x), expected)


def test_accuracy_mismatch_rejects_region() -> None:
    model = _Model(_MLP(hidden=32, intermediate=64))
    x = tp.randn((8, 32))
    expected = model(x)

    def shifted(fn):
        def wrapped(value):
            return fn(value) * 2.0

        return wrapped

    report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8,),
            min_speedup=0.0,
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=shifted,
    )

    assert report.accepted == 0
    assert "accuracy" in report.regions[0].reason
    assert not hasattr(model.mlp, "_stax_compiled")
    assert _close(model(x), expected)


def test_lowering_fallback_warning_rejects_region() -> None:
    model = _Model(_MLP(hidden=32, intermediate=64))

    def fallback(fn):
        warnings.warn(
            "Stax lowering failed; falling back to the graph executor: TypeError",
            stacklevel=2,
        )
        return fn

    report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8,),
            min_speedup=0.0,
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=fallback,
    )

    assert report.accepted == 0
    assert "native lowering missing" in report.regions[0].reason


def test_compile_exception_rejects_region() -> None:
    model = _Model(_MLP(hidden=32, intermediate=64))

    def boom(fn):
        raise RuntimeError("no artifact")

    report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8,),
            min_speedup=0.0,
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=boom,
    )

    assert report.accepted == 0
    assert "no artifact" in report.regions[0].reason


def test_min_speedup_gate_rejects_slower_region() -> None:
    model = _Model(_MLP(hidden=32, intermediate=64))

    def slower(fn):
        def wrapped(value):
            for _ in range(4):
                fn(value)
            return fn(value)

        return wrapped

    report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8,),
            min_speedup=1e9,
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=slower,
    )

    assert report.accepted == 0
    assert "speedup" in report.regions[0].reason


def test_lora_and_moe_shaped_modules_are_not_candidates() -> None:
    model = _Model(_MLP(hidden=32, intermediate=64))
    model.mlp.lora = object()
    report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8,),
            min_speedup=0.0,
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=_identity_compile,
    )
    assert report.attempted == 0

    model.mlp.lora = None
    model.mlp.experts = object()
    report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8,),
            min_speedup=0.0,
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=_identity_compile,
    )
    assert report.attempted == 0


def test_dispatch_keeps_decode_and_small_batches_eager() -> None:
    model = _Model(_MLP(hidden=32, intermediate=64))
    x = tp.randn((8, 32))
    large = tp.randn((16, 32))
    calls = {"count": 0}

    def counting(fn):
        def wrapped(value, *params):
            calls["count"] += 1
            return fn(value, *params)

        return wrapped

    report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(16,),
            min_speedup=0.0,
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=counting,
    )
    assert report.accepted == 1
    calls["count"] = 0

    model(x, decode=True)
    assert calls["count"] == 0
    model(x, decode=False)
    assert calls["count"] == 0
    model(large, decode=False)
    assert calls["count"] == 1


class _BaseSignatureMLP(_MLP):
    def forward(
        self,
        hidden_states: tp.Tensor,
        *,
        decode: bool = False,
    ) -> tp.Tensor:
        return super().forward(hidden_states, decode=decode)


def test_base_forward_without_lora_slots_falls_back_cleanly() -> None:
    mlp = _BaseSignatureMLP(hidden=32, intermediate=64)
    model = _Model(mlp)
    x = tp.randn((8, 32))
    expected = mlp(x, decode=True)

    report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8,),
            min_speedup=0.0,
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=_identity_compile,
    )
    assert report.accepted == 1
    assert _close(mlp(x, decode=True), expected)


class _Proj(nn.Module):
    def __init__(self, out_features: int, in_features: int) -> None:
        super().__init__()
        self.weight = tp.randn((out_features, in_features))
        self.bias = None
        self.use_decode_gemv = False

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        return F.linear(x, self.weight, self.bias)


class _Attn(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.qkv_proj = _Proj(hidden, hidden)
        self.o_proj = _Proj(hidden, hidden)

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        return self.o_proj(self.qkv_proj(x))


class _TensorDownMLP(nn.Module):
    """Qwen3.5-style layout: tensors instead of a down_proj module."""

    def __init__(self, hidden: int, intermediate: int) -> None:
        super().__init__()
        self.gate_up_weight = tp.randn((2 * intermediate, hidden))
        self.down_proj_weight = tp.randn((hidden, intermediate))
        self._silu_and_mul = _MLP._silu_and_mul

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        gate_up = F.linear(x, self.gate_up_weight)
        return F.linear(self._silu_and_mul(gate_up), self.down_proj_weight)


class _BiasedPackedMLP(nn.Module):
    """PackedSwiGLU-style layout: down_weight plus biases."""

    def __init__(self, hidden: int, intermediate: int) -> None:
        super().__init__()
        self.gate_up_weight = tp.randn((2 * intermediate, hidden))
        self.gate_up_bias = tp.randn((2 * intermediate,))
        self.down_weight = tp.randn((hidden, intermediate))
        self.down_bias = tp.randn((hidden,))
        self._silu_and_mul = _MLP._silu_and_mul

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        gate_up = F.linear(x, self.gate_up_weight, self.gate_up_bias)
        return F.linear(
            self._silu_and_mul(gate_up),
            self.down_weight,
            self.down_bias,
        )


def test_tensor_down_layout_is_covered() -> None:
    mlp = _TensorDownMLP(hidden=32, intermediate=64)
    model = _Model(mlp)
    x = tp.randn((8, 32))
    expected = mlp(x)
    report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8,),
            regions=("dense_mlp",),
            min_speedup=0.0,
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=_identity_compile,
    )
    assert report.accepted == 1
    assert _close(mlp(x), expected)


def test_bias_variants_do_not_share_an_artifact() -> None:
    plain = _MLP(hidden=32, intermediate=64)
    biased = _BiasedPackedMLP(hidden=32, intermediate=64)
    model = _Model(plain)
    model.biased = biased
    probe = tp.randn((8, 32))
    expected = biased(probe)
    calls = {"count": 0}

    def counting(fn):
        calls["count"] += 1
        return fn

    report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8,),
            min_speedup=0.0,
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=counting,
    )

    assert report.accepted == 2
    assert calls["count"] == 2
    assert _close(plain(probe), plain._eager_forward(probe, decode=False))
    assert _close(biased(probe), expected)


def test_biased_packed_layout_and_attention_projections() -> None:
    mlp = _BiasedPackedMLP(hidden=32, intermediate=64)
    model = _Model(mlp)
    model.attn = _Attn(hidden=32)
    x = tp.randn((8, 32))
    mlp_expected = mlp(x)
    qkv_expected = model.attn.qkv_proj(x)
    o_weight = model.attn.o_proj.weight
    qkv_out = model.attn.qkv_proj(x)
    o_expected = F.linear(qkv_out, o_weight)

    report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8,),
            min_speedup=0.0,
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=_identity_compile,
    )

    assert report.accepted == 3
    assert _close(mlp(x), mlp_expected)
    assert _close(model.attn.qkv_proj(x), qkv_expected)
    assert _close(model.attn.o_proj(qkv_out), o_expected)


def test_decode_gemv_flag_does_not_block_prefill_coverage() -> None:
    mlp = _MLP(hidden=32, intermediate=64)
    mlp.use_decode_gemv = True
    model = _Model(mlp)
    model.attn = _Attn(hidden=32)
    model.attn.qkv_proj.use_decode_gemv = True
    x = tp.randn((8, 32))
    expected = mlp(x)

    report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8,),
            min_speedup=0.0,
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=_identity_compile,
    )

    assert report.accepted == 3
    assert mlp._stax_compiled is True
    assert model.attn.qkv_proj._stax_compiled is True
    assert _close(mlp(x), expected)


def test_quantized_and_custom_linear_layouts_are_skipped() -> None:
    quantized = _MLP(hidden=32, intermediate=64)
    quantized.gate_up_int4 = object()
    model = _Model(quantized)
    report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8,),
            regions=("dense_mlp",),
            min_speedup=0.0,
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=_identity_compile,
    )
    assert report.attempted == 0

    custom = _MLP(hidden=32, intermediate=64)
    custom._linear = object()
    model = _Model(custom)
    report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8,),
            regions=("dense_mlp",),
            min_speedup=0.0,
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=_identity_compile,
    )
    assert report.attempted == 0


def test_region_selection_can_limit_attention_only() -> None:
    model = _Model(_MLP(hidden=32, intermediate=64))
    model.attn = _Attn(hidden=32)
    report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8,),
            regions=("attn_proj",),
            min_speedup=0.0,
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=_identity_compile,
    )
    assert report.attempted == 2
    assert report.accepted == 2
    assert not hasattr(model.mlp, "_stax_compiled")
    assert model.attn.qkv_proj._stax_compiled is True


def test_vision_region_is_opt_in_and_does_not_double_compile() -> None:
    model = _Model(_MLP(hidden=32, intermediate=64))
    model.tower = nn.Sequential(_BiasedPackedMLP(hidden=32, intermediate=64))
    tower_input = tp.randn((8, 32))
    tower_expected = model.tower(tower_input)

    default_report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            regions=("dense_mlp",),
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8,),
            min_speedup=0.0,
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=_identity_compile,
    )
    assert default_report.attempted == 1
    assert not hasattr(model.tower[0], "_stax_compiled")

    vision_report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            regions=("vision_mlp",),
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8,),
            min_speedup=0.0,
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=_identity_compile,
    )
    assert vision_report.attempted == 1
    assert vision_report.accepted == 1
    assert model.tower[0]._stax_compiled is True
    assert _close(model.tower(tower_input), tower_expected)

    combined_report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            regions=("dense_mlp", "vision_mlp"),
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8,),
            min_speedup=0.0,
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=_identity_compile,
    )
    assert combined_report.attempted == 2
    assert {item.region for item in combined_report.regions} == {"mlp", "tower.0"}


def test_compiled_region_reads_live_weights_instead_of_baked_constants() -> None:
    mlp = _MLP(hidden=32, intermediate=64)
    model = _Model(mlp)
    captured: list[tuple[tp.Tensor, ...]] = []

    def capturing(fn):
        def wrapped(value, *params):
            captured.append(params)
            return fn(value, *params)

        return wrapped

    report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8,),
            min_speedup=0.0,
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=capturing,
    )
    assert report.accepted == 1
    weight, bias, down_weight, down_bias = captured[-1]
    assert bias is None and down_bias is None
    assert weight.data_ptr() == mlp.gate_up_weight.data_ptr()
    assert down_weight.data_ptr() == mlp.down_proj.weight.data_ptr()
    assert weight.requires_grad and down_weight.requires_grad

    x = tp.randn((8, 32))
    expected = mlp._eager_forward(x, decode=False)
    with tp.no_grad():
        mlp.gate_up_weight.add_(0.25)
        mlp.down_proj.weight.add_(0.25)
    mutated = mlp._eager_forward(x, decode=False)
    assert not _close(mutated, expected)
    assert _close(mlp(x), mutated)


def test_runtime_failure_falls_back_to_eager_and_reports_once() -> None:
    mlp = _MLP(hidden=32, intermediate=64)
    model = _Model(mlp)

    state = {"fail": False}

    def failing_compile(fn):
        def wrapped(value, *params):
            if state["fail"]:
                raise RuntimeError("kernel died")
            return fn(value, *params)

        return wrapped

    report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8,),
            min_speedup=0.0,
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=failing_compile,
    )
    assert report.accepted == 1
    x = tp.randn((8, 32))
    expected = mlp._eager_forward(x, decode=False)
    state["fail"] = True

    assert _close(mlp(x), expected)
    assert report.regions[0].runtime_fallbacks == 1
    assert mlp._stax_degraded is True
    assert _close(mlp(x), expected)
    assert report.regions[0].runtime_fallbacks == 1
    assert report.regions[0].runtime_calls == 0
    assert mlp._stax_buckets == ()
    assert report.regions[0].buckets == ()
    assert report.regions[0].dispatch_tokens is None


def test_startup_budget_stops_compilation() -> None:
    model = _Model(_MLP(hidden=32, intermediate=64))
    model.tower = nn.Sequential(_BiasedPackedMLP(hidden=32, intermediate=64))
    report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            regions=("dense_mlp", "vision_mlp"),
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8,),
            startup_budget_seconds=1e-12,
            min_speedup=0.0,
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=_identity_compile,
    )
    assert report.attempted == 2
    assert report.accepted == 0
    assert all("budget" in item.reason for item in report.regions)


def test_equal_shapes_share_one_artifact_and_one_admission() -> None:
    mlp = _MLP(hidden=32, intermediate=64)
    twin = _MLP(hidden=32, intermediate=64)
    model = _Model(mlp)
    model.twin = twin
    x = tp.randn((8, 32))
    calls = {"count": 0}

    def counting(fn):
        calls["count"] += 1
        return fn

    report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8,),
            min_speedup=0.0,
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=counting,
    )

    assert report.attempted == 2
    assert report.accepted == 2
    assert calls["count"] == 1
    assert mlp._stax_buckets == twin._stax_buckets == (8,)
    assert report.regions[1].artifact_bytes == 0
    assert not _close(mlp(x), twin(x))


def test_buckets_below_the_floor_are_not_compiled() -> None:
    model = _Model(_MLP(hidden=32, intermediate=64))
    calls = {"count": 0}

    def counting(fn):
        calls["count"] += 1
        return fn

    report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            verify_capture=False,
            min_tokens=32,
            candidate_tokens=(8, 16),
            min_speedup=0.0,
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=counting,
    )

    assert calls["count"] == 0
    assert report.attempted == 1
    assert report.accepted == 0
    assert "compile floor" in report.regions[0].reason
    assert not hasattr(model.mlp, "_stax_compiled")


def test_report_dict_exposes_memory_and_admitted_buckets() -> None:
    model = _Model(_MLP(hidden=32, intermediate=64))
    report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8,),
            min_speedup=0.0,
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=_identity_compile,
    )
    data = report.as_dict()
    assert data["backend"] == "stax"
    assert data["memory_bytes"] >= 0
    assert data["artifact_bytes"] >= 0
    assert data["regions"][0]["buckets"] == [8]
    assert data["regions"][0]["runtime_fallbacks"] == 0


def test_multiple_buckets_dispatch_only_matching_shapes() -> None:
    mlp = _MLP(hidden=32, intermediate=64)
    model = _Model(mlp)
    calls = {"count": 0}

    def counting(fn):
        calls["count"] += 1
        return fn

    report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8, 16),
            min_speedup=0.0,
            dynamic=False,
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=counting,
    )

    assert report.accepted == 1
    assert report.regions[0].buckets == (8, 16)
    assert calls["count"] == 2

    for tokens in (8, 16):
        x = tp.randn((tokens, 32))
        assert tuple(mlp(x).shape) == (tokens, 32)
        assert _close(mlp(x), mlp._eager_forward(x, decode=False))

    unlisted = tp.randn((12, 32))
    assert _close(mlp(unlisted), mlp._eager_forward(unlisted, decode=False))
    assert report.regions[0].runtime_calls == 4


def test_three_dimensional_input_and_late_adapter_stay_eager() -> None:
    mlp = _MLP(hidden=32, intermediate=64)
    model = _Model(mlp)
    compiled_calls = {"count": 0}

    def counting_compile(fn):
        def wrapped(value, *params):
            compiled_calls["count"] += 1
            return fn(value, *params)

        return wrapped

    report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8,),
            min_speedup=0.0,
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=counting_compile,
    )
    assert report.accepted == 1

    x = tp.randn((8, 32))
    assert _close(mlp(x), mlp._eager_forward(x, decode=False))
    assert report.regions[0].runtime_calls == 1
    assert compiled_calls["count"] > 0
    admitted_calls = compiled_calls["count"]

    batched = tp.randn((8, 2, 32))
    with pytest.raises(RuntimeError):
        mlp(batched)
    assert report.regions[0].runtime_calls == 1
    assert compiled_calls["count"] == admitted_calls

    mlp.lora = object()
    assert _close(mlp(x), mlp._eager_forward(x, decode=False))
    assert report.regions[0].runtime_calls == 1


def test_second_pass_reports_already_compiled_without_reinstalling() -> None:
    mlp = _MLP(hidden=32, intermediate=64)
    model = _Model(mlp)
    policy = CompilePolicy(
        backend="stax",
        verify_capture=False,
        min_tokens=8,
        candidate_tokens=(8,),
        min_speedup=0.0,
    )
    first = compile_model(
        model,
        policy=policy,
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=_identity_compile,
    )
    assert first.accepted == 1
    eager = mlp._eager_forward

    second = compile_model(
        model,
        policy=policy,
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=_identity_compile,
    )

    assert second.attempted == 1
    assert second.accepted == 0
    assert "already compiled" in second.regions[0].reason
    assert mlp._eager_forward is eager
    x = tp.randn((8, 32))
    assert _close(mlp(x), eager(x, decode=False))


def test_disabled_policy_is_a_noop() -> None:
    model = _Model(_MLP(hidden=32, intermediate=64))
    report = compile_model(
        model,
        policy=CompilePolicy(backend="none"),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=_identity_compile,
    )
    assert report.as_dict()["backend"] == "none"
    assert report.attempted == 0


def test_module_device_and_dtype_inspect_linear_submodules() -> None:
    from megainfer.runtime.compile_backend import StaxCompileProvider

    class _LinearMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_proj = nn.Linear(16, 64, bias=False, dtype=tp.bfloat16)
            self.down_proj = nn.Linear(32, 16, bias=False, dtype=tp.bfloat16)

        @staticmethod
        def _silu_and_mul(gate_up: tp.Tensor) -> tp.Tensor:
            gate, up = gate_up.chunk(2, dim=-1)
            return F.silu(gate) * up

        def forward(self, x: tp.Tensor) -> tp.Tensor:
            return self.down_proj(self._silu_and_mul(self.gate_up_proj(x)))

    mlp = _LinearMLP()
    assert StaxCompileProvider._module_device(mlp) == tp.device("cpu")
    assert StaxCompileProvider._module_dtype(mlp) == tp.bfloat16

    class _NestedParams(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.inner = nn.Linear(8, 8, bias=False, dtype=tp.float16)

    nested = _NestedParams()
    assert StaxCompileProvider._module_device(nested) == tp.device("cpu")
    assert StaxCompileProvider._module_dtype(nested) == tp.float16


def test_dynamic_mode_shares_one_artifact_and_dispatches_arbitrary_lengths() -> None:
    mlp = _MLP(hidden=32, intermediate=64)
    model = _Model(mlp)
    calls = {"count": 0}

    def counting(fn):
        calls["count"] += 1
        return fn

    report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8, 16),
            min_speedup=0.0,
            dynamic=True,
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=counting,
    )

    assert report.accepted == 1
    assert report.regions[0].dynamic is True
    assert report.regions[0].buckets == (8, 16)
    # One shared dynamic artifact serves every probed bucket.
    assert calls["count"] == 1

    # Arbitrary unlisted token count >= dispatch_tokens hits the dynamic artifact.
    unlisted = tp.randn((13, 32))
    assert _close(mlp(unlisted), mlp._eager_forward(unlisted, decode=False))
    assert report.regions[0].runtime_calls == 1

    # Below dispatch_tokens stays on the eager path.
    small = tp.randn((4, 32))
    assert _close(mlp(small), mlp._eager_forward(small, decode=False))
    assert report.regions[0].runtime_calls == 1


def test_manifest_model_prefill_dense_mlp_subgraph_lowering() -> None:
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _Buf:
        name: str

    @dataclass(frozen=True)
    class _Call:
        op: str
        inputs: tuple[str, ...]
        outputs: tuple[str, ...]
        weights: tuple[str, ...] = ()
        attrs: dict[str, object] = None  # type: ignore[assignment]

        def __post_init__(self) -> None:
            if self.attrs is None:
                object.__setattr__(self, "attrs", {})

    @dataclass(frozen=True)
    class _ProgDecl:
        name: str
        calls: tuple[_Call, ...]

    @dataclass(frozen=True)
    class _Manifest:
        buffers: tuple[_Buf, ...]
        programs: tuple[_ProgDecl, ...]

    @dataclass(frozen=True)
    class _Step:
        fn: object
        in_slots: tuple[int, ...]
        out_slots: tuple[int, ...]
        host_break: bool = False

    @dataclass(frozen=True)
    class _Lowered:
        name: str
        num_slots: int
        input_slot: int
        output_slot: int
        steps: tuple[_Step, ...]
        aux_tap_by_step: dict[int, tuple[int, ...]] | None = None

    w_gu = tp.randn((128, 32)) * 0.05
    w_dn = tp.randn((32, 64)) * 0.05
    steps = (
        _Step(fn=lambda b, c, x: F.linear(x, w_gu), in_slots=(0,), out_slots=(1,)),
        _Step(
            fn=lambda b, c, gu: (gu[:, :64] * gu[:, :64].sigmoid()) * gu[:, 64:],
            in_slots=(1,),
            out_slots=(2,),
        ),
        _Step(fn=lambda b, c, act: F.linear(act, w_dn), in_slots=(2,), out_slots=(3,)),
    )
    prog = _Lowered(name="prefill", num_slots=4, input_slot=0, output_slot=3, steps=steps)

    class _FakeManifestModel:
        def __init__(self) -> None:
            self.manifest = _Manifest(
                buffers=(_Buf("x"), _Buf("gu"), _Buf("act"), _Buf("out")),
                programs=(
                    _ProgDecl(
                        name="prefill",
                        calls=(
                            _Call("linear", ("x",), ("gu",), ("layers.0.mlp.gate_up.weight",)),
                            _Call("silu_mul", ("gu",), ("act",)),
                            _Call("linear", ("act",), ("out",), ("layers.0.mlp.down_proj.weight",)),
                        ),
                    ),
                ),
            )
            self._weight_map = {
                "layers.0.mlp.gate_up.weight": w_gu,
                "layers.0.mlp.down_proj.weight": w_dn,
            }
            self._prefill_program = prog
            self._programs = {"prefill": prog}

        def run(self, x: tp.Tensor, *, all_decode: bool = False) -> tp.Tensor:
            batch = type("B", (), {"all_decode": all_decode, "lora_slots": None})()
            slots = [None] * self._prefill_program.num_slots
            slots[0] = x
            for step in self._prefill_program.steps:
                args = tuple(slots[i] for i in step.in_slots)
                slots[step.out_slots[0]] = step.fn(batch, None, *args)
            return slots[3]

    fake = _FakeManifestModel()
    x = tp.randn((12, 32))
    expected = fake.run(x)

    report = compile_model(
        fake,
        policy=CompilePolicy(
            backend="stax",
            regions=("dense_mlp",),
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8,),
            min_speedup=0.0,
            dynamic=True,
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=_identity_compile,
    )
    assert report.attempted == 1
    assert report.accepted == 1
    assert fake._stax_manifest_compiled is True
    # 3 eager steps collapsed into 1 fused Stax step.
    assert len(fake._prefill_program.steps) == 1
    assert _close(fake.run(x), expected)
    assert report.regions[0].runtime_calls == 1
    # Decode batch still uses the eager step sequence.
    assert _close(fake.run(x, all_decode=True), expected)
    assert report.regions[0].runtime_calls == 1


def test_non_cuda_accelerator_device_is_admitted_and_cpu_rejected() -> None:
    class _NpuShaped:
        type = "npu"

    model = _Model(_MLP(hidden=32, intermediate=64))
    npu_report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8,),
            min_speedup=0.0,
        ),
        dtype="float32",
        device=_NpuShaped(),
        compile_fn=_identity_compile,
    )
    assert npu_report.accepted == 1

    cpu_model = _Model(_MLP(hidden=32, intermediate=64))
    cpu_report = compile_model(
        cpu_model,
        policy=CompilePolicy(
            backend="stax",
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8,),
            min_speedup=0.0,
        ),
        dtype="float32",
        device=tp.device("cpu"),
        compile_fn=_identity_compile,
    )
    assert cpu_report.accepted == 0
    assert "accelerator device" in cpu_report.regions[0].reason


def test_compile_decode_policy_validation_and_nn_module_dispatch() -> None:
    with pytest.raises(CompileBackendError):
        CompilePolicy(backend="stax", compile_decode=True, decode_buckets=())
    with pytest.raises(CompileBackendError):
        CompilePolicy(backend="stax", compile_decode=True, decode_buckets=(0, 4))

    mlp = _MLP(hidden=32, intermediate=64)
    model = _Model(mlp)
    report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8,),
            min_speedup=0.0,
            compile_decode=True,
            decode_buckets=(1, 4, 8),
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=_identity_compile,
    )
    assert report.accepted == 1
    ev = report.regions[0]
    assert ev.buckets == (8,)
    assert ev.decode_buckets == (1, 4, 8)
    assert mlp._stax_decode_buckets == (1, 4, 8)

    for b in (1, 4, 8):
        x_dec = tp.randn((b, 32))
        assert _close(mlp(x_dec, decode=True), mlp._eager_forward(x_dec, decode=True))
    assert ev.decode_calls == 3

    # Unadmitted decode bucket B=3 stays eager cleanly.
    x_unadmitted = tp.randn((3, 32))
    assert _close(
        mlp(x_unadmitted, decode=True),
        mlp._eager_forward(x_unadmitted, decode=True),
    )
    assert ev.decode_calls == 3

    # Prefill dispatch stays tracked independently.
    x_pre = tp.randn((12, 32))
    assert _close(mlp(x_pre, decode=False), mlp._eager_forward(x_pre, decode=False))
    assert ev.runtime_calls == 1


def test_manifest_model_decode_rmsnorm_swiglu_subgraph_lowering() -> None:
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _Buf:
        name: str

    @dataclass(frozen=True)
    class _Call:
        op: str
        inputs: tuple[str, ...]
        outputs: tuple[str, ...]
        weights: tuple[str, ...] = ()
        attrs: dict[str, object] = None  # type: ignore[assignment]

        def __post_init__(self) -> None:
            if self.attrs is None:
                object.__setattr__(self, "attrs", {})

    @dataclass(frozen=True)
    class _ProgDecl:
        name: str
        calls: tuple[_Call, ...]

    @dataclass(frozen=True)
    class _Manifest:
        buffers: tuple[_Buf, ...]
        programs: tuple[_ProgDecl, ...]

    @dataclass(frozen=True)
    class _Step:
        fn: object
        in_slots: tuple[int, ...]
        out_slots: tuple[int, ...]
        host_break: bool = False

    @dataclass(frozen=True)
    class _Lowered:
        name: str
        num_slots: int
        input_slot: int
        output_slot: int
        steps: tuple[_Step, ...]
        aux_tap_by_step: dict[int, tuple[int, ...]] | None = None

    h, inter = 32, 64
    rms_w = tp.ones((h,))
    w_gu = tp.randn((2 * inter, h)) * 0.05
    w_dn = tp.randn((h, inter)) * 0.05

    def _rms(b, c, x):
        xf = x.float()
        return (xf * tp.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)).to(x.dtype) * rms_w

    prefill_steps = (
        _Step(fn=lambda b, c, x: F.linear(x, w_gu), in_slots=(0,), out_slots=(2,)),
        _Step(
            fn=lambda b, c, gu: (gu[:, :inter] * gu[:, :inter].sigmoid()) * gu[:, inter:],
            in_slots=(2,),
            out_slots=(3,),
        ),
        _Step(fn=lambda b, c, act: F.linear(act, w_dn), in_slots=(3,), out_slots=(4,)),
    )
    decode_steps = (
        _Step(fn=_rms, in_slots=(0,), out_slots=(1,)),
        _Step(fn=lambda b, c, xn: F.linear(xn, w_gu), in_slots=(1,), out_slots=(2,)),
        _Step(
            fn=lambda b, c, gu: (gu[:, :inter] * gu[:, :inter].sigmoid()) * gu[:, inter:],
            in_slots=(2,),
            out_slots=(3,),
        ),
        _Step(fn=lambda b, c, act: F.linear(act, w_dn), in_slots=(3,), out_slots=(4,)),
    )
    prefill_prog = _Lowered(name="prefill", num_slots=5, input_slot=0, output_slot=4, steps=prefill_steps)
    decode_prog = _Lowered(name="decode", num_slots=5, input_slot=0, output_slot=4, steps=decode_steps)

    class _FakeDecodeManifestModel:
        def __init__(self) -> None:
            self.manifest = _Manifest(
                buffers=(_Buf("x"), _Buf("xn"), _Buf("gu"), _Buf("act"), _Buf("out")),
                programs=(
                    _ProgDecl(
                        name="prefill",
                        calls=(
                            _Call("linear", ("x",), ("gu",), ("layers.0.mlp.gate_up.weight",)),
                            _Call("silu_mul", ("gu",), ("act",)),
                            _Call("linear", ("act",), ("out",), ("layers.0.mlp.down_proj.weight",)),
                        ),
                    ),
                    _ProgDecl(
                        name="decode",
                        calls=(
                            _Call("rms_norm", ("x",), ("xn",), ("layers.0.post_norm.weight",), {"eps": 1e-6}),
                            _Call("linear", ("xn",), ("gu",), ("layers.0.mlp.gate_up.weight",)),
                            _Call("silu_mul", ("gu",), ("act",)),
                            _Call("linear", ("act",), ("out",), ("layers.0.mlp.down_proj.weight",)),
                        ),
                    ),
                ),
            )
            self._weight_map = {
                "layers.0.post_norm.weight": rms_w,
                "layers.0.mlp.gate_up.weight": w_gu,
                "layers.0.mlp.down_proj.weight": w_dn,
            }
            self._prefill_program = prefill_prog
            self._decode_program = decode_prog
            self._programs = {"prefill": prefill_prog, "decode": decode_prog}

        def run_decode(self, x: tp.Tensor, *, lora_slots: object = None) -> tp.Tensor:
            batch = type("B", (), {"all_decode": True, "lora_slots": lora_slots})()
            slots = [None] * self._decode_program.num_slots
            slots[0] = x
            for step in self._decode_program.steps:
                args = tuple(slots[i] for i in step.in_slots)
                slots[step.out_slots[0]] = step.fn(batch, None, *args)
            return slots[4]

    fake = _FakeDecodeManifestModel()
    x4 = tp.randn((4, h))
    expected4 = fake.run_decode(x4)

    report = compile_model(
        fake,
        policy=CompilePolicy(
            backend="stax",
            regions=("dense_mlp",),
            verify_capture=False,
            min_tokens=8,
            candidate_tokens=(8,),
            min_speedup=0.0,
            compile_decode=True,
            decode_buckets=(1, 4, 8),
        ),
        dtype="float32",
        device=_CudaShaped(),
        compile_fn=_identity_compile,
    )
    assert report.attempted == 2
    assert report.accepted == 2
    assert fake._stax_manifest_decode_compiled is True
    # 4 decode steps (rms_norm -> linear -> silu_mul -> linear) collapsed to 1 fused step.
    assert len(fake._decode_program.steps) == 1
    decode_ev = [r for r in report.regions if r.region.startswith("manifest.decode.")][0]
    assert decode_ev.decode_buckets == (1, 4, 8)
    assert _close(fake.run_decode(x4), expected4)
    assert decode_ev.decode_calls == 1
    # Active LoRA slots bypass the fused decode artifact cleanly.
    assert _close(fake.run_decode(x4, lora_slots=object()), expected4)
    assert decode_ev.decode_calls == 1
