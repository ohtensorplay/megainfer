from __future__ import annotations

from dataclasses import dataclass

import tensorplay
import tensorplay.nn.functional as F

from megainfer.kernels.bindings import bind_kernel_plan
from megainfer.kernels.ops import KernelPolicy
from megainfer.models.components.parameters import frozen_parameter
from megainfer.runtime.compile_backend import CompilePolicy, compile_model

pytestmark = __import__("pytest").mark.skipif(
    not tensorplay.cuda.is_available(),
    reason="the Stax provider needs a CUDA device",
)


class _CompileableMLP(tensorplay.nn.Module):
    def __init__(
        self,
        hidden: int,
        inter: int,
        *,
        bindings,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.gate_up_weight = frozen_parameter(
            (2 * inter, hidden),
            device=tensorplay.device("cuda"),
            dtype=tensorplay.bfloat16,
        )
        self.down_weight = frozen_parameter(
            (hidden, inter),
            device=tensorplay.device("cuda"),
            dtype=tensorplay.bfloat16,
        )
        self.gate_up_bias = (
            frozen_parameter(
                (2 * inter,),
                device=tensorplay.device("cuda"),
                dtype=tensorplay.bfloat16,
            )
            if bias
            else None
        )
        self.down_bias = (
            frozen_parameter(
                (hidden,),
                device=tensorplay.device("cuda"),
                dtype=tensorplay.bfloat16,
            )
            if bias
            else None
        )
        with tensorplay.no_grad():
            self.gate_up_weight.copy_(
                tensorplay.randn(
                    (2 * inter, hidden), device="cuda", dtype=tensorplay.bfloat16
                )
                * 0.05
            )
            self.down_weight.copy_(
                tensorplay.randn(
                    (hidden, inter), device="cuda", dtype=tensorplay.bfloat16
                )
                * 0.05
            )
            if bias:
                self.gate_up_bias.copy_(
                    tensorplay.randn(
                        (2 * inter,), device="cuda", dtype=tensorplay.bfloat16
                    )
                    * 0.05
                )
                self.down_bias.copy_(
                    tensorplay.randn(
                        (hidden,), device="cuda", dtype=tensorplay.bfloat16
                    )
                    * 0.05
                )
        self._linear = tensorplay.nn.functional.linear
        self._silu_and_mul = bindings.core.silu_and_mul

    def forward(self, x: tensorplay.Tensor, *, decode: bool = False) -> tensorplay.Tensor:
        del decode
        gate_up = self._linear(x, self.gate_up_weight, self.gate_up_bias)
        return self._linear(self._silu_and_mul(gate_up), self.down_weight, self.down_bias)


class _Layer(tensorplay.nn.Module):
    def __init__(self, mlp: _CompileableMLP) -> None:
        super().__init__()
        self.mlp = mlp


class _VisionModel(tensorplay.nn.Module):
    def __init__(self, mlp: _CompileableMLP) -> None:
        super().__init__()
        self.vision_mlp = mlp


def _model(tokens: int, hidden: int = 256, inter: int = 512, *, bias: bool = False):
    bindings = bind_kernel_plan(
        KernelPolicy(use_triton=True),
        device="cuda",
        dtype=tensorplay.bfloat16,
    )
    mlp = _CompileableMLP(hidden, inter, bindings=bindings, bias=bias)
    return _Layer(mlp), mlp, tokens


def _compile(model, mlp, tokens, min_speedup: float, *, regions=("dense_mlp",)):
    return compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            regions=regions,
            candidate_tokens=(tokens,),
            min_tokens=tokens,
            min_speedup=min_speedup,
        ),
        dtype="bfloat16",
        device=mlp.gate_up_weight.device,
    )


def test_admitted_region_matches_eager_and_skips_decode() -> None:
    model, mlp, tokens = _model(128)
    report = _compile(model, mlp, tokens, 0.0)
    assert report.accepted == 1
    assert report.regions[0].buckets == (tokens,)
    assert report.regions[0].dynamic is True
    assert report.regions[0].reason == ""

    x = tensorplay.randn((tokens, 256), device="cuda", dtype=tensorplay.bfloat16)
    with tensorplay.inference_mode():
        expected = mlp._eager_forward(x, decode=False)
        actual = mlp(x, decode=False)
    tensorplay.cuda.synchronize()
    assert tuple(actual.shape) == tuple(expected.shape)
    error = float(
        (actual.float() - expected.float()).abs().max()
        / max(float(expected.float().abs().max()), 1.0)
    )
    assert error <= 2e-2
    assert report.regions[0].runtime_calls == 1
    assert report.regions[0].runtime_fallbacks == 0

    # Dynamic unlisted prefill token count >= dispatch_tokens reuses the same artifact.
    x_dyn = tensorplay.randn((tokens + 53, 256), device="cuda", dtype=tensorplay.bfloat16)
    with tensorplay.inference_mode():
        expected_dyn = mlp._eager_forward(x_dyn, decode=False)
        actual_dyn = mlp(x_dyn, decode=False)
    tensorplay.cuda.synchronize()
    assert tuple(actual_dyn.shape) == tuple(expected_dyn.shape)
    error_dyn = float(
        (actual_dyn.float() - expected_dyn.float()).abs().max()
        / max(float(expected_dyn.float().abs().max()), 1.0)
    )
    assert error_dyn <= 2e-2
    assert report.regions[0].runtime_calls == 2

    with tensorplay.inference_mode():
        decoded = mlp(x, decode=True)
        decoded_eager = mlp._eager_forward(x, decode=True)
    assert tuple(decoded.shape) == tuple(decoded_eager.shape)
    assert report.regions[0].runtime_calls == 2
    assert report.regions[0].runtime_fallbacks == 0


def test_default_gate_admits_real_dense_and_vision_mlps_with_bounded_vram() -> None:
    # Real dense MLP (1024 -> 2816 -> 1024) at M=1024 beats the 1.05x default gate
    # with bounded shared-arena VRAM.
    dense_model, dense_mlp, dense_tokens = _model(1024, hidden=1024, inter=2816, bias=False)
    dense_report = _compile(dense_model, dense_mlp, dense_tokens, 1.05)
    assert dense_report.accepted == 1
    assert dense_report.regions[0].speedup is not None
    assert dense_report.regions[0].speedup >= 1.05
    assert (dense_report.regions[0].artifact_bytes or 0) < 64 * 1024 * 1024

    # Real biased vision MLP (3584 -> 4608 -> 3584) at M=1024 lowers cleanly via
    # fused SwiGLU GEMM with bias and stays accurate across dynamic token counts.
    bindings = bind_kernel_plan(
        KernelPolicy(use_triton=True),
        device="cuda",
        dtype=tensorplay.bfloat16,
    )
    v_mlp = _CompileableMLP(3584, 4608, bindings=bindings, bias=True)
    v_model = _VisionModel(v_mlp)
    v_report = _compile(v_model, v_mlp, 1024, 1.0, regions=("vision_mlp",))
    assert v_report.accepted == 1
    assert v_report.regions[0].speedup is not None
    assert v_report.regions[0].speedup >= 1.0
    assert (v_report.regions[0].artifact_bytes or 0) < 64 * 1024 * 1024

    x_vis = tensorplay.randn((1152, 3584), device="cuda", dtype=tensorplay.bfloat16)
    with tensorplay.inference_mode():
        actual = v_mlp(x_vis, decode=False)
        expected = v_mlp._eager_forward(x_vis, decode=False)
    tensorplay.cuda.synchronize()
    error = float(
        (actual.float() - expected.float()).abs().max()
        / max(float(expected.float().abs().max()), 1.0)
    )
    assert error <= 2e-2


def test_manifest_model_prefill_subgraph_cuda_lowering() -> None:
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

    bindings = bind_kernel_plan(
        KernelPolicy(use_triton=True),
        device="cuda",
        dtype=tensorplay.bfloat16,
    )
    dev = tensorplay.device("cuda")
    h, inter = 1024, 2816
    w_gu = tensorplay.randn((2 * inter, h), device=dev, dtype=tensorplay.bfloat16) * 0.05
    w_dn = tensorplay.randn((h, inter), device=dev, dtype=tensorplay.bfloat16) * 0.05
    steps = (
        _Step(fn=lambda b, c, x: F.linear(x, w_gu), in_slots=(0,), out_slots=(1,)),
        _Step(fn=lambda b, c, gu: bindings.core.silu_and_mul(gu), in_slots=(1,), out_slots=(2,)),
        _Step(fn=lambda b, c, act: F.linear(act, w_dn), in_slots=(2,), out_slots=(3,)),
    )
    prog = _Lowered(name="prefill", num_slots=4, input_slot=0, output_slot=3, steps=steps)

    class _CudaManifestModel:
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

        def run(self, x: tensorplay.Tensor, *, all_decode: bool = False) -> tensorplay.Tensor:
            batch = type("B", (), {"all_decode": all_decode, "lora_slots": None})()
            slots = [None] * self._prefill_program.num_slots
            slots[0] = x
            for step in self._prefill_program.steps:
                args = tuple(slots[i] for i in step.in_slots)
                slots[step.out_slots[0]] = step.fn(batch, None, *args)
            return slots[3]

    model = _CudaManifestModel()
    x = tensorplay.randn((1152, h), device=dev, dtype=tensorplay.bfloat16)
    with tensorplay.inference_mode():
        expected = model.run(x)

    report = compile_model(
        model,
        policy=CompilePolicy(
            backend="stax",
            regions=("dense_mlp",),
            candidate_tokens=(1024,),
            min_tokens=1024,
            min_speedup=1.05,
        ),
        dtype="bfloat16",
        device=dev,
    )
    assert report.accepted == 1
    assert model._stax_manifest_compiled is True
    assert len(model._prefill_program.steps) == 1
    with tensorplay.inference_mode():
        actual = model.run(x)
    tensorplay.cuda.synchronize()
    error = float(
        (actual.float() - expected.float()).abs().max()
        / max(float(expected.float().abs().max()), 1.0)
    )
    assert error <= 2e-2
    assert report.regions[0].runtime_calls == 1
