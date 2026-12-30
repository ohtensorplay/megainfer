"""Opt-in Stax compile provider for text-model, vision-tower, and ManifestModel regions.

Stax lowers hot SwiGLU MLP, vision MLP, and projection regions through dynamic
symbolic shapes and megakernel/fused-GEMM elevation. A region enters the engine
only after these cold-path checks pass:

1. ``tensorplay.compile(backend="stax", strict_native=True)`` returns a native
   artifact instead of silently falling back to the graph executor.
2. The artifact matches the eager kernel output within the dtype tolerance.
3. The artifact returns the expected shape for every probed bucket (and, in
   dynamic mode, across arbitrary variable sequence lengths without recompiling).
4. The artifact can be captured and replayed inside a unified
   ``tensorplay.accelerator.Graph``.
5. The artifact beats ``min_speedup`` on that bucket (median of paired runs).

Any failure rejects the region and leaves the eager path untouched, so an
enabled provider can cost startup time but cannot change serving semantics.
By default (``compile_decode=False``), decode Accelerator Graph replay stays
untouched while prefill and vision-encode subgraphs share a single compiled
dynamic artifact per shape signature and a single ``SharedScratchArena`` across
layers. When ``compile_decode=True`` is explicitly enabled, continuous-batching
``B >= 1`` decode SwiGLU MLP and ``RMSNorm + SwiGLU`` subgraphs (including
``ManifestModel._decode_program``) are additionally probed inside
``tensorplay.accelerator.Graph`` capture/replay and admitted per decode bucket.

Regions:

* ``dense_mlp`` — SwiGLU dense MLPs across ``nn.Module`` layers (``down_proj``
  module, ``down_proj_weight`` tensor or ``down_weight`` tensor layouts) and
  ``ManifestModel`` prefill ``linear -> silu_mul -> linear`` subgraphs.
* ``attn_proj`` — the ``qkv_proj`` and ``o_proj`` linear maps of attention
  modules. The attention kernel itself stays a hand-written kernel.
* ``vision_mlp`` — SwiGLU MLPs inside multimodal vision towers (both packed
  ``_silu_and_mul`` modules and ``_TowerMLP`` gated/ungated vision MLPs),
  supporting dynamic token counts and 3-D ``[B, N, C]`` spatial token grids.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import gc
import hashlib
import inspect
import logging
from pathlib import Path
import time
import warnings
from collections.abc import Callable, Iterable
from typing import Any

import tensorplay
import tensorplay.nn.functional as F
from tensorplay import nn

from megainfer.observability import log_event

_LOGGER = logging.getLogger("megainfer.runtime.compile")


def compiled_identity_digest(
    *,
    backend: str,
    regions: tuple[str, ...],
    buckets: tuple[int, ...],
    dtype: str,
    device_name: str,
    model_digest: str,
    tolerance: float | None,
    min_speedup: float,
    compile_decode: bool = False,
    decode_buckets: tuple[int, ...] = (),
) -> str:
    """Bind the compile provider's implementation and policy to one digest.

    Computed during DISCOVER so the draft and the seal derive the same value
    without compiling anything. Reading the provider source makes a lowering
    change a detectable artifact drift.
    """

    digest = hashlib.sha256()
    source = Path(__file__).read_bytes()
    digest.update(hashlib.sha256(source).digest())
    parts: list[str] = [
        backend,
        ",".join(sorted(regions)),
        ",".join(str(bucket) for bucket in sorted(buckets)),
        dtype,
        device_name,
        model_digest,
        "" if tolerance is None else repr(tolerance),
        repr(min_speedup),
    ]
    if compile_decode:
        parts.append("decode=1")
        parts.append(",".join(str(b) for b in sorted(set(decode_buckets))))
    for part in parts:
        digest.update(part.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


COMPILE_BACKENDS = ("none", "stax")
COMPILE_REGIONS = ("dense_mlp", "attn_proj", "vision_mlp")
_ACCELERATOR_DEVICE_TYPES = frozenset(
    {
        "cuda",
        "rocm",
        "metax",
        "corex",
        "dcu",
        "vulkan",
        "mps",
        "mlu",
        "npu",
        "musa",
        "gcu",
        "privateuseone",
    }
)

_NON_TEXT_TOWERS = ("vision", "audio", "encoder", "tower", "merger")

CompileFn = Callable[[Callable[..., Any]], Callable[..., Any]]


class CompileBackendError(RuntimeError):
    """Raised when a compile policy is malformed."""


@dataclass(slots=True)
class _Decision:
    """Admission outcome for one shape signature, reused by every module."""

    buckets: dict[int, Any]
    dynamic_artifact: Any | None
    output_tail: tuple[int, ...] | None
    error: float | None
    speedup: float | None
    notes: str
    decode_buckets: dict[int, Any] = None  # type: ignore[assignment]
    decode_speedup: float | None = None

    def __post_init__(self) -> None:
        if self.decode_buckets is None:
            self.decode_buckets = {}


@dataclass(frozen=True, slots=True)
class CompilePolicy:
    """Cold-path policy for the Stax provider."""

    backend: str = "none"
    regions: tuple[str, ...] = COMPILE_REGIONS
    tolerance: float | None = None
    min_speedup: float = 1.05
    min_tokens: int = 1024
    candidate_tokens: tuple[int, ...] = (1024,)
    verify_capture: bool = True
    startup_budget_seconds: float = 0.0
    max_artifact_bytes: int = 2 * 1024**3
    dynamic: bool = True
    use_megakernel: bool = True
    compile_decode: bool = False
    decode_buckets: tuple[int, ...] = (1, 4, 8, 16)

    def __post_init__(self) -> None:
        object.__setattr__(self, "regions", tuple(self.regions))
        if self.backend not in COMPILE_BACKENDS:
            raise CompileBackendError(
                f"compile backend must be one of {COMPILE_BACKENDS}"
            )
        unknown = set(self.regions) - set(COMPILE_REGIONS)
        if unknown:
            raise CompileBackendError(f"unknown compile regions: {sorted(unknown)}")
        if self.backend != "none" and not self.regions:
            raise CompileBackendError("a compile backend requires regions")
        if self.tolerance is not None and self.tolerance <= 0.0:
            raise CompileBackendError("compile tolerance must be positive")
        if self.min_speedup < 0.0:
            raise CompileBackendError("compile min_speedup cannot be negative")
        if self.min_tokens <= 0:
            raise CompileBackendError("compile min_tokens must be positive")
        if any(tokens <= 0 for tokens in self.candidate_tokens):
            raise CompileBackendError("compile token buckets must be positive")
        if self.startup_budget_seconds < 0.0:
            raise CompileBackendError(
                "compile startup_budget_seconds cannot be negative"
            )
        if self.max_artifact_bytes < 0:
            raise CompileBackendError("compile max_artifact_bytes cannot be negative")
        object.__setattr__(
            self,
            "candidate_tokens",
            tuple(sorted(set(self.candidate_tokens))),
        )
        if not self.candidate_tokens:
            raise CompileBackendError("compile candidate_tokens cannot be empty")
        if any(tokens <= 0 for tokens in self.candidate_tokens):
            raise CompileBackendError("compile candidate_tokens must be positive")
        object.__setattr__(
            self,
            "decode_buckets",
            tuple(sorted(set(self.decode_buckets))),
        )
        if any(tokens <= 0 for tokens in self.decode_buckets):
            raise CompileBackendError("compile decode_buckets must be positive")
        if self.compile_decode and not self.decode_buckets:
            raise CompileBackendError(
                "compile_decode=True requires non-empty decode_buckets"
            )

    @property
    def enabled(self) -> bool:
        return self.backend != "none"


@dataclass(slots=True)
class RegionEvidence:
    """Admission evidence for one candidate region."""

    region: str
    accepted: bool
    reason: str = ""
    compile_seconds: float = 0.0
    max_relative_error: float | None = None
    speedup: float | None = None
    dispatch_tokens: int | None = None
    artifact_bytes: int | None = None
    buckets: tuple[int, ...] = ()
    runtime_calls: int = 0
    runtime_fallbacks: int = 0
    dynamic: bool = False
    decode_buckets: tuple[int, ...] = ()
    decode_speedup: float | None = None
    decode_calls: int = 0


@dataclass(slots=True)
class CompileReport:
    """Outcome of the cold-path compile pass."""

    backend: str = "none"
    attempted: int = 0
    accepted: int = 0
    compile_seconds: float = 0.0
    artifact_bytes: int = 0
    memory_bytes: int = 0
    regions: tuple[RegionEvidence, ...] = ()

    @classmethod
    def disabled(cls) -> CompileReport:
        return cls()

    @classmethod
    def failed(cls, backend: str, reason: str) -> CompileReport:
        return cls(
            backend=backend,
            attempted=1,
            accepted=0,
            regions=(RegionEvidence(region="startup", accepted=False, reason=reason),),
        )

    @property
    def enabled(self) -> bool:
        return self.backend != "none"

    def as_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "attempted": self.attempted,
            "accepted": self.accepted,
            "compile_seconds": round(self.compile_seconds, 3),
            "artifact_bytes": self.artifact_bytes,
            "memory_bytes": self.memory_bytes,
            "regions": [
                {
                    "region": item.region,
                    "accepted": item.accepted,
                    "reason": item.reason,
                    "compile_seconds": round(item.compile_seconds, 3),
                    "max_relative_error": item.max_relative_error,
                    "speedup": item.speedup,
                    "dispatch_tokens": item.dispatch_tokens,
                    "artifact_bytes": item.artifact_bytes,
                    "buckets": list(item.buckets),
                    "runtime_calls": item.runtime_calls,
                    "runtime_fallbacks": item.runtime_fallbacks,
                    "dynamic": item.dynamic,
                    "decode_buckets": list(item.decode_buckets),
                    "decode_speedup": item.decode_speedup,
                    "decode_calls": item.decode_calls,
                }
                for item in self.regions
            ],
        }


@dataclass(frozen=True, slots=True)
class _LinearBinding:
    weight: Any
    bias: Any | None = None


@dataclass(frozen=True, slots=True)
class _MLPBinding:
    gate_up: _LinearBinding
    down: _LinearBinding
    intermediate: int


def _linear_binding(module: Any) -> _LinearBinding | None:
    weight = getattr(module, "weight", None)
    if weight is None:
        return None
    return _LinearBinding(weight=weight, bias=getattr(module, "bias", None))


def _dense_mlp_binding(module: Any) -> _MLPBinding | None:
    if not hasattr(module, "_silu_and_mul"):
        return None
    if hasattr(module, "experts"):
        return None
    if getattr(module, "lora", None) is not None:
        return None
    if getattr(module, "gate_up_int4", None) is not None:
        return None
    if getattr(module, "down_proj_int4", None) is not None:
        return None
    # A model that pins a specific linear kernel (for example the
    # batch-invariant path) keeps it; Stax must not silently swap it.
    linear = getattr(module, "_linear", None)
    if linear is not None and linear is not F.linear:
        return None

    if hasattr(module, "gate_up_proj"):
        gate_up = _linear_binding(module.gate_up_proj)
    elif hasattr(module, "gate_up_weight"):
        gate_up = _LinearBinding(
            weight=module.gate_up_weight,
            bias=getattr(module, "gate_up_bias", None),
        )
    else:
        return None

    if hasattr(module, "down_proj"):
        down = _linear_binding(module.down_proj)
    elif hasattr(module, "down_proj_weight"):
        down = _LinearBinding(
            weight=module.down_proj_weight,
            bias=getattr(module, "down_proj_bias", None),
        )
    elif hasattr(module, "down_weight"):
        down = _LinearBinding(
            weight=module.down_weight,
            bias=getattr(module, "down_bias", None),
        )
    else:
        return None
    if gate_up is None or down is None:
        return None
    return _MLPBinding(
        gate_up=gate_up,
        down=down,
        intermediate=int(gate_up.weight.shape[0]) // 2,
    )


def _named_modules(model: Any) -> Iterable[tuple[str, Any]]:
    named = getattr(model, "named_modules", None)
    if callable(named):
        yield from named()
        return
    stack: list[tuple[str, Any]] = [("", model)]
    while stack:
        prefix, module = stack.pop()
        yield prefix, module
        children = getattr(module, "_modules", None)
        if isinstance(children, dict):
            for name, child in children.items():
                if child is not None:
                    stack.append((f"{prefix}.{name}" if prefix else name, child))


def _runtime_alias(value: Any) -> Any:
    """Return a storage-sharing alias that Stax treats as a runtime input.

    Stax folds a tensor that does not require grad into the artifact as a
    constant. For model weights that means the compiled region keeps its own
    copy on device and pins the math to the values present at startup. A
    ``requires_grad`` alias shares storage, so the artifact reads the live
    weights instead: no per-region weight copy, weight updates stay visible,
    and equal-shaped regions share code-cache entries across layers.
    """

    if value is None or getattr(value, "requires_grad", False):
        return value
    return nn.Parameter(value.detach(), requires_grad=True)


def _functional_mlp(
    binding: _MLPBinding,
) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    """Express the SwiGLU MLP with lowerable tensorplay ops.

    Weights are explicit runtime inputs (see ``_runtime_alias``). Both
    standard Stax lowering and ``stax.megakernel`` pattern elevation recognize
    this canonical ``F.linear -> silu*up -> F.linear`` graph with optional
    biases and 2-D/3-D activations.
    """

    gate_up_weight = _runtime_alias(binding.gate_up.weight)
    gate_up_bias = _runtime_alias(binding.gate_up.bias)
    down_weight = _runtime_alias(binding.down.weight)
    down_bias = _runtime_alias(binding.down.bias)
    intermediate = binding.intermediate

    def fn(
        x: Any,
        gate_up_weight: Any,
        gate_up_bias: Any,
        down_weight: Any,
        down_bias: Any,
    ) -> Any:
        gate_up_value = F.linear(x, gate_up_weight, gate_up_bias)
        gate = gate_up_value[..., :intermediate]
        up = gate_up_value[..., intermediate:]
        return F.linear(
            (gate * gate.sigmoid()) * up,
            down_weight,
            down_bias,
        )

    return fn, (gate_up_weight, gate_up_bias, down_weight, down_bias)


def _functional_rmsnorm_mlp(
    binding: _MLPBinding,
    rms_weight: Any,
    eps: float = 1e-6,
) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    """Express ``RMSNorm -> SwiGLU MLP`` with lowerable tensorplay ops."""

    rms_w = _runtime_alias(rms_weight)
    gate_up_weight = _runtime_alias(binding.gate_up.weight)
    gate_up_bias = _runtime_alias(binding.gate_up.bias)
    down_weight = _runtime_alias(binding.down.weight)
    down_bias = _runtime_alias(binding.down.bias)
    intermediate = binding.intermediate
    eps_val = float(eps)

    def fn(
        x: Any,
        rms_w: Any,
        gate_up_weight: Any,
        gate_up_bias: Any,
        down_weight: Any,
        down_bias: Any,
    ) -> Any:
        xf = x.float()
        xn = (xf * tensorplay.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps_val)).to(
            x.dtype
        ) * rms_w
        gate_up_value = F.linear(xn, gate_up_weight, gate_up_bias)
        gate = gate_up_value[..., :intermediate]
        up = gate_up_value[..., intermediate:]
        return F.linear(
            (gate * gate.sigmoid()) * up,
            down_weight,
            down_bias,
        )

    return fn, (rms_w, gate_up_weight, gate_up_bias, down_weight, down_bias)


def _functional_linear(
    binding: _LinearBinding,
) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    weight = _runtime_alias(binding.weight)
    bias = _runtime_alias(binding.bias)

    def fn(x: Any, weight: Any, bias: Any) -> Any:
        return F.linear(x, weight, bias)

    return fn, (weight, bias)


def _forward_parameters(module: Any) -> Any:
    try:
        return inspect.signature(module.forward).parameters
    except (TypeError, ValueError):  # pragma: no cover - exotic callables
        return {}


def _call_eager(module: Any, x: Any, *, decode: bool = False) -> Any:
    parameters = _forward_parameters(module)
    kwargs: dict[str, Any] = {}
    if "decode" in parameters:
        kwargs["decode"] = decode
    if "lora_slots" in parameters:
        kwargs["lora_slots"] = None
    return module(x, **kwargs)


def _eager_callable(
    module: Any,
    *,
    decode: bool = False,
) -> Callable[[Any], Any]:
    """Bind the eager module once so timing does not charge it introspection."""

    parameters = _forward_parameters(module)
    kwargs: dict[str, Any] = {}
    if "decode" in parameters:
        kwargs["decode"] = decode
    if "lora_slots" in parameters:
        kwargs["lora_slots"] = None
    return lambda x: module(x, **kwargs)


def _make_default_compile(*, dynamic: bool, use_megakernel: bool) -> CompileFn:
    options = {"stax.megakernel": True} if use_megakernel else None

    def _compile(fn: Callable[..., Any]) -> Callable[..., Any]:
        return tensorplay.compile(
            fn,
            backend="stax",
            dynamic=dynamic,
            strict_native=True,
            options=options,
        )

    return _compile


def _default_compile(fn: Callable[..., Any]) -> Callable[..., Any]:
    return _make_default_compile(dynamic=True, use_megakernel=True)(fn)


def _accelerator_available() -> bool:
    accel = getattr(tensorplay, "accelerator", None)
    if accel is not None:
        is_avail = getattr(accel, "is_available", None)
        if callable(is_avail):
            try:
                return bool(is_avail())
            except (ImportError, AttributeError, NotImplementedError):
                pass
    return bool(tensorplay.cuda.is_available())


def _sync() -> None:
    if not _accelerator_available():
        return
    accel = getattr(tensorplay, "accelerator", None)
    synchronize = getattr(accel, "synchronize", None) if accel is not None else None
    if callable(synchronize):
        try:
            synchronize()
            return
        except (ImportError, AttributeError, NotImplementedError):
            pass
    if tensorplay.cuda.is_available():
        cuda_sync = getattr(tensorplay.cuda, "synchronize", None)
        if callable(cuda_sync):
            cuda_sync()


def _device_memory_allocated() -> int:
    if not _accelerator_available():
        return 0
    accel = getattr(tensorplay, "accelerator", None)
    mem_fn = getattr(accel, "memory_allocated", None) if accel is not None else None
    if callable(mem_fn):
        try:
            return int(mem_fn())
        except (ImportError, AttributeError, NotImplementedError):
            pass
    if tensorplay.cuda.is_available():
        return int(tensorplay.cuda.memory_allocated())
    return 0


def _empty_device_cache() -> None:
    if not _accelerator_available():
        return
    accel = getattr(tensorplay, "accelerator", None)
    empty_fn = getattr(accel, "empty_cache", None) if accel is not None else None
    if callable(empty_fn):
        try:
            empty_fn()
            return
        except (ImportError, AttributeError, NotImplementedError):
            pass
    if tensorplay.cuda.is_available():
        tensorplay.cuda.empty_cache()


def _time_call(fn: Callable[[Any], Any], x: Any, iterations: int = 20) -> float:
    # Serving always runs inference mode. Timing under autograd would charge
    # both paths for graph construction and can retain large intermediates
    # (the weights are ``requires_grad`` aliases), so measure the mode that is
    # actually deployed.
    with tensorplay.inference_mode():
        for _ in range(3):
            fn(x)
        _sync()
        started = time.perf_counter()
        for _ in range(iterations):
            fn(x)
        _sync()
    return (time.perf_counter() - started) / iterations


def _speedup_ratio(
    eager: Callable[[Any], Any],
    compiled: Callable[[Any], Any],
    value: Any,
    iterations: int = 30,
) -> float:
    """Median of seven paired timings.

    Single-sample ratios swing by several percent on a shared GPU. The median
    admits a region whose typical performance meets the threshold and rejects
    one whose win is only noise.
    """

    ratios = []
    for _ in range(7):
        eager_seconds = _time_call(eager, value, iterations=iterations)
        compiled_seconds = _time_call(compiled, value, iterations=iterations)
        ratios.append(eager_seconds / max(compiled_seconds, 1e-9))
    ratios.sort()
    return ratios[len(ratios) // 2]


def _graph_time_call(
    fn: Callable[[Any], Any],
    x: Any,
    iterations: int = 40,
) -> float | None:
    """Time one callable inside a captured ``accelerator.Graph`` replay."""
    accel = getattr(tensorplay, "accelerator", None)
    device = getattr(x, "device", None)
    if accel is None or not accel.is_graph_supported(device):
        return None
    dev_type = getattr(device, "type", "")
    pool = accel.graph_pool_handle(device)
    if dev_type == "cuda" and tensorplay.cuda.is_available():
        stream = tensorplay.cuda.Stream()
        current = tensorplay.cuda.current_stream()
        stream.wait_stream(current)
        graph_obj = accel.Graph(device=device)
        cap_out = None
        try:
            with tensorplay.cuda.stream(stream), tensorplay.inference_mode():
                for _ in range(3):
                    fn(x)
            stream.synchronize()
            current.wait_stream(stream)
            with (
                accel.graph(graph_obj, pool=pool, stream=stream),
                tensorplay.inference_mode(),
            ):
                cap_out = fn(x)
            with tensorplay.cuda.stream(stream):
                for _ in range(5):
                    graph_obj.replay()
            stream.synchronize()
            started = time.perf_counter()
            with tensorplay.cuda.stream(stream):
                for _ in range(iterations):
                    graph_obj.replay()
            stream.synchronize()
            return (time.perf_counter() - started) / iterations
        except (RuntimeError, NotImplementedError, AttributeError, ValueError, TypeError):
            return None
        finally:
            del cap_out
            try:
                graph_obj.reset()
            except (RuntimeError, AttributeError, NotImplementedError):
                pass
            current.wait_stream(stream)

    graph_obj = accel.Graph(device=device)
    cap_out = None
    try:
        with tensorplay.inference_mode():
            for _ in range(3):
                fn(x)
        _sync()
        with accel.graph(graph_obj, pool=pool), tensorplay.inference_mode():
            cap_out = fn(x)
        for _ in range(5):
            graph_obj.replay()
        _sync()
        started = time.perf_counter()
        for _ in range(iterations):
            graph_obj.replay()
        _sync()
        return (time.perf_counter() - started) / iterations
    except (RuntimeError, NotImplementedError, AttributeError, ValueError, TypeError):
        return None
    finally:
        del cap_out
        try:
            graph_obj.reset()
        except (RuntimeError, AttributeError, NotImplementedError):
            pass


def _decode_speedup_ratio(
    eager: Callable[[Any], Any],
    compiled: Callable[[Any], Any],
    value: Any,
    iterations: int = 40,
) -> float:
    """Measure decode speedup inside Accelerator Graph replay when supported.

    Decode serving executes inside captured Accelerator Graphs where Python
    dispatch overhead is absent; timing inside replay measures the true device
    kernel speedup on small continuous-batching decode buckets (B=1..16).
    """

    ratios: list[float] = []
    for _ in range(5):
        eager_s = _graph_time_call(eager, value, iterations=iterations)
        compiled_s = _graph_time_call(compiled, value, iterations=iterations)
        if eager_s is None or compiled_s is None:
            return _speedup_ratio(eager, compiled, value, iterations=20)
        ratios.append(eager_s / max(compiled_s, 1e-9))
    ratios.sort()
    return ratios[len(ratios) // 2]


def _relative_error(actual: Any, expected: Any) -> float:
    diff = float((actual.float() - expected.float()).abs().max())
    scale = max(float(expected.float().abs().max()), 1.0)
    return diff / scale


def _capture_safe(
    compiled: Callable[..., Any],
    probe: Any,
    params: tuple[Any, ...],
) -> bool:
    """Verify capture and replay safety via the unified accelerator Graph API."""
    accel = getattr(tensorplay, "accelerator", None)
    device = getattr(probe, "device", None)
    if accel is None or not accel.is_graph_supported(device):
        return True
    dev_type = getattr(device, "type", "cuda")
    pool = accel.graph_pool_handle(device)
    if dev_type == "cuda" and tensorplay.cuda.is_available():
        stream = tensorplay.cuda.Stream()
        current = tensorplay.cuda.current_stream()
        stream.wait_stream(current)
        graph_obj = accel.Graph(device=device)
        cap_out = None
        try:
            with tensorplay.cuda.stream(stream), tensorplay.inference_mode():
                for _ in range(2):
                    compiled(probe, *params)
            stream.synchronize()
            current.wait_stream(stream)
            with (
                accel.graph(graph_obj, pool=pool, stream=stream),
                tensorplay.inference_mode(),
            ):
                cap_out = compiled(probe, *params)
            with tensorplay.cuda.stream(stream):
                graph_obj.replay()
            stream.synchronize()
            return True
        except (RuntimeError, NotImplementedError, AttributeError, ValueError, TypeError):
            return False
        finally:
            del cap_out
            try:
                graph_obj.reset()
            except (RuntimeError, AttributeError, NotImplementedError):
                pass
            current.wait_stream(stream)

    graph_obj = accel.Graph(device=device)
    cap_out = None
    try:
        with tensorplay.inference_mode():
            for _ in range(2):
                compiled(probe, *params)
        with accel.graph(graph_obj, pool=pool), tensorplay.inference_mode():
            cap_out = compiled(probe, *params)
        graph_obj.replay()
        return True
    except (RuntimeError, NotImplementedError, AttributeError, ValueError, TypeError):
        return False
    finally:
        del cap_out
        try:
            graph_obj.reset()
        except (RuntimeError, AttributeError, NotImplementedError):
            pass


def _resolve_tolerance(policy: CompilePolicy, dtype: str) -> float:
    if policy.tolerance is not None:
        return policy.tolerance
    return 2e-2 if dtype == "bfloat16" else 5e-3


def _reject(region: str, reason: str, elapsed: float = 0.0) -> RegionEvidence:
    return RegionEvidence(
        region=region,
        accepted=False,
        reason=reason,
        compile_seconds=elapsed,
    )


class StaxCompileProvider:
    """Compile admitted model regions via Stax and report structured evidence."""

    def __init__(
        self,
        policy: CompilePolicy,
        *,
        compile_fn: CompileFn | None = None,
    ) -> None:
        self.policy = policy
        self._custom_compile_fn = compile_fn is not None
        self._compile_fn = compile_fn or _make_default_compile(
            dynamic=policy.dynamic,
            use_megakernel=policy.use_megakernel,
        )
        self._deadline: float | None = None
        self._artifacts: dict[Any, tuple[Callable[..., Any], int]] = {}
        self._decisions: dict[Any, _Decision] = {}
        self._artifact_bytes_total = 0
        self._artifact_budget_exceeded = False
        self._baseline_alloc: int | None = None

    def _over_deadline(self) -> bool:
        deadline = self._deadline
        return deadline is not None and time.perf_counter() > deadline

    def _over_memory_budget(self) -> bool:
        budget = self.policy.max_artifact_bytes
        if budget <= 0 or self._baseline_alloc is None:
            return self._artifact_budget_exceeded
        if self._artifact_budget_exceeded:
            return True
        if not _accelerator_available():
            return False
        growth = _device_memory_allocated() - self._baseline_alloc
        if growth > budget:
            self._artifact_budget_exceeded = True
            log_event(
                _LOGGER,
                logging.WARNING,
                "engine.compile.memory_budget",
                used_bytes=growth,
                budget_bytes=budget,
            )
            return True
        return False

    def apply(
        self,
        model: Any,
        *,
        dtype: str,
        device: Any,
        enable_lora: bool = False,
    ) -> CompileReport:
        if not self.policy.enabled:
            return CompileReport.disabled()
        if enable_lora:
            return CompileReport(
                backend=self.policy.backend,
                attempted=len(self.policy.regions),
                regions=tuple(
                    _reject(
                        region,
                        "LoRA adapters keep the projection path mutable",
                    )
                    for region in self.policy.regions
                ),
            )
        dev_type = str(getattr(device, "type", "")).lower()
        if dev_type not in _ACCELERATOR_DEVICE_TYPES:
            return CompileReport(
                backend=self.policy.backend,
                attempted=len(self.policy.regions),
                regions=tuple(
                    _reject(region, "Stax regions require an accelerator device")
                    for region in self.policy.regions
                ),
            )

        started = time.perf_counter()
        budget = self.policy.startup_budget_seconds
        self._deadline = started + budget if budget > 0.0 else None
        gc.collect()
        _sync()
        self._baseline_alloc = (
            _device_memory_allocated() if _accelerator_available() else None
        )
        evidence: list[RegionEvidence] = []
        if "dense_mlp" in self.policy.regions:
            evidence.extend(self._apply_dense_mlps(model, dtype))
            evidence.extend(self._apply_manifest_dense_mlps(model, dtype))
            if self.policy.compile_decode:
                evidence.extend(self._apply_manifest_decode_mlps(model, dtype))
        if "attn_proj" in self.policy.regions:
            evidence.extend(self._apply_attention_projections(model, dtype))
        if "vision_mlp" in self.policy.regions:
            evidence.extend(self._apply_vision_mlps(model, dtype))
        gc.collect()
        _sync()
        total = time.perf_counter() - started
        return CompileReport(
            backend=self.policy.backend,
            attempted=len(evidence),
            accepted=sum(1 for item in evidence if item.accepted),
            compile_seconds=total,
            artifact_bytes=self._artifact_bytes_total,
            memory_bytes=(
                max(
                    0,
                    _device_memory_allocated() - self._baseline_alloc,
                )
                if self._baseline_alloc is not None and _accelerator_available()
                else 0
            ),
            regions=tuple(evidence),
        )

    def _apply_dense_mlps(self, model: Any, dtype: str) -> list[RegionEvidence]:
        evidence: list[RegionEvidence] = []
        for name, module in _named_modules(model):
            binding = _dense_mlp_binding(module)
            if binding is None:
                continue
            if any(part in name for part in _NON_TEXT_TOWERS):
                continue
            evidence.append(
                self._admit(
                    name or "<root>",
                    module,
                    lambda binding=binding: _functional_mlp(binding),
                    int(binding.gate_up.weight.shape[1]),
                    dtype,
                    (
                        "mlp",
                        int(binding.gate_up.weight.shape[1]),
                        binding.intermediate,
                        binding.gate_up.bias is not None,
                        binding.down.bias is not None,
                    ),
                    allow_decode=self.policy.compile_decode,
                )
            )
        return evidence

    def _apply_manifest_dense_mlps(
        self,
        model: Any,
        dtype: str,
    ) -> list[RegionEvidence]:
        """Fuse hot ``linear(gate_up) -> silu_mul -> linear(down)`` triples in ManifestModel."""
        prefill_prog = getattr(model, "_prefill_program", None)
        manifest = getattr(model, "manifest", None)
        weight_map = getattr(model, "_weight_map", None)
        if prefill_prog is None or manifest is None or not isinstance(weight_map, dict):
            return []
        if getattr(prefill_prog, "aux_tap_by_step", None):
            return []
        if getattr(model, "_stax_manifest_compiled", False):
            return []

        prog_decl = None
        for p in getattr(manifest, "programs", ()):
            if getattr(p, "name", None) == getattr(prefill_prog, "name", None):
                prog_decl = p
                break
        if prog_decl is None:
            return []

        buffers = getattr(manifest, "buffers", ())
        slot_index = {buf.name: idx for idx, buf in enumerate(buffers)}
        steps = list(getattr(prefill_prog, "steps", ()))
        calls = list(getattr(prog_decl, "calls", ()))
        if not steps or not calls:
            return []

        # Count slot reads across the entire program so we never fold a
        # buffer whose intermediate value is consumed by another step.
        slot_reads: dict[int, int] = {}
        for st in steps:
            for s in st.in_slots:
                slot_reads[s] = slot_reads.get(s, 0) + 1

        # Match (linear(gate_up), silu_mul, linear(down)) patterns from manifest calls
        # to their exact step indices via slot signatures.
        step_index_by_sig: dict[tuple[tuple[int, ...], tuple[int, ...]], list[int]] = {}
        for idx, st in enumerate(steps):
            sig = (tuple(st.in_slots), tuple(st.out_slots))
            step_index_by_sig.setdefault(sig, []).append(idx)

        candidates: list[tuple[int, str, _MLPBinding, int, int]] = []
        used_step_indices: set[int] = set()
        cursor = 0
        c_idx = 0
        while c_idx + 2 < len(calls):
            c0, c1, c2 = calls[c_idx], calls[c_idx + 1], calls[c_idx + 2]
            if (
                getattr(c0, "op", None) == "linear"
                and getattr(c1, "op", None) == "silu_mul"
                and getattr(c2, "op", None) == "linear"
                and len(getattr(c0, "inputs", ())) == 1
                and len(getattr(c0, "outputs", ())) == 1
                and len(getattr(c1, "inputs", ())) == 1
                and len(getattr(c1, "outputs", ())) == 1
                and len(getattr(c2, "inputs", ())) == 1
                and len(getattr(c2, "outputs", ())) == 1
                and c1.inputs[0] == c0.outputs[0]
                and c2.inputs[0] == c1.outputs[0]
                and not getattr(c0, "attrs", {}).get("quant")
                and not getattr(c2, "attrs", {}).get("quant")
            ):
                w0_names = tuple(getattr(c0, "weights", ()))
                w2_names = tuple(getattr(c2, "weights", ()))
                if 1 <= len(w0_names) <= 2 and 1 <= len(w2_names) <= 2:
                    gu_w = weight_map.get(w0_names[0])
                    gu_b = weight_map.get(w0_names[1]) if len(w0_names) == 2 else None
                    dn_w = weight_map.get(w2_names[0])
                    dn_b = weight_map.get(w2_names[1]) if len(w2_names) == 2 else None
                    if (
                        isinstance(gu_w, tensorplay.Tensor)
                        and isinstance(dn_w, tensorplay.Tensor)
                        and gu_w.ndim == 2
                        and dn_w.ndim == 2
                        and int(gu_w.shape[0]) == 2 * int(dn_w.shape[1])
                        and int(gu_w.shape[1]) == int(dn_w.shape[0])
                    ):
                        x_slot = slot_index.get(c0.inputs[0], -1)
                        gu_slot = slot_index.get(c0.outputs[0], -1)
                        act_slot = slot_index.get(c1.outputs[0], -1)
                        out_slot = slot_index.get(c2.outputs[0], -1)
                        if (
                            min(x_slot, gu_slot, act_slot, out_slot) >= 0
                            and slot_reads.get(gu_slot, 0) == 1
                            and slot_reads.get(act_slot, 0) == 1
                        ):
                            found_s0 = None
                            for s_pos in range(cursor, len(steps) - 2):
                                if s_pos in used_step_indices:
                                    continue
                                s0, s1, s2 = steps[s_pos], steps[s_pos + 1], steps[s_pos + 2]
                                if (
                                    s0.in_slots == (x_slot,)
                                    and s0.out_slots == (gu_slot,)
                                    and s1.in_slots == (gu_slot,)
                                    and s1.out_slots == (act_slot,)
                                    and s2.in_slots == (act_slot,)
                                    and s2.out_slots == (out_slot,)
                                    and not (s0.host_break or s1.host_break or s2.host_break)
                                ):
                                    found_s0 = s_pos
                                    break
                            if found_s0 is not None:
                                binding = _MLPBinding(
                                    gate_up=_LinearBinding(weight=gu_w, bias=gu_b),
                                    down=_LinearBinding(weight=dn_w, bias=dn_b),
                                    intermediate=int(dn_w.shape[1]),
                                )
                                region_name = f"manifest.{w0_names[0].rsplit('.', 2)[0]}"
                                candidates.append(
                                    (found_s0, region_name, binding, x_slot, out_slot)
                                )
                                used_step_indices.update((found_s0, found_s0 + 1, found_s0 + 2))
                                cursor = found_s0 + 3
                                c_idx += 3
                                continue
            c_idx += 1

        if not candidates:
            return []

        evidence: list[RegionEvidence] = []
        replacements: dict[int, Any] = {}
        step_cls = type(steps[0])
        shares_decode = bool(
            self.policy.compile_decode
            and getattr(model, "_decode_program", None) is prefill_prog
        )

        for s_pos, region_name, binding, x_slot, out_slot in candidates:
            s0, s1, s2 = steps[s_pos], steps[s_pos + 1], steps[s_pos + 2]

            class _StepTripleAdapter:
                def __init__(self) -> None:
                    self.gate_up_weight = binding.gate_up.weight
                    self.gate_up_bias = binding.gate_up.bias
                    self.down_weight = binding.down.weight
                    self.down_bias = binding.down.bias
                    self.lora = None

                def forward(self, x: Any, *, decode: bool = False) -> Any:
                    del decode
                    gu = s0.fn(None, None, x)
                    act = s1.fn(None, None, gu)
                    return s2.fn(None, None, act)

                def __call__(self, x: Any, *, decode: bool = False) -> Any:
                    return self.forward(x, decode=decode)

            adapter = _StepTripleAdapter()
            ev = self._admit(
                region_name,
                adapter,
                lambda binding=binding: _functional_mlp(binding),
                int(binding.gate_up.weight.shape[1]),
                dtype,
                (
                    "manifest_mlp",
                    int(binding.gate_up.weight.shape[1]),
                    binding.intermediate,
                    binding.gate_up.bias is not None,
                    binding.down.bias is not None,
                ),
                allow_decode=shares_decode,
            )
            evidence.append(ev)
            if ev.accepted:
                compiled_adapter_fwd = adapter.forward
                has_decode_buckets = bool(ev.decode_buckets)

                def _make_fused_step_fn(
                    compiled_fwd=compiled_adapter_fwd,
                    orig0=s0.fn,
                    orig1=s1.fn,
                    orig2=s2.fn,
                    allow_dec=shares_decode and has_decode_buckets,
                ):
                    def _run_step(batch: Any, cache: Any, x: Any) -> Any:
                        if getattr(batch, "lora_slots", None) is not None:
                            return orig2(batch, cache, orig1(batch, cache, orig0(batch, cache, x)))
                        if getattr(batch, "all_decode", False):
                            if allow_dec:
                                return compiled_fwd(x, decode=True)
                            return orig2(batch, cache, orig1(batch, cache, orig0(batch, cache, x)))
                        return compiled_fwd(x, decode=False)

                    return _run_step

                replacements[s_pos] = step_cls(
                    fn=_make_fused_step_fn(),
                    in_slots=(x_slot,),
                    out_slots=(out_slot,),
                    host_break=False,
                )

        if replacements:
            new_steps: list[Any] = []
            idx = 0
            while idx < len(steps):
                fused = replacements.get(idx)
                if fused is not None:
                    new_steps.append(fused)
                    idx += 3
                else:
                    new_steps.append(steps[idx])
                    idx += 1
            model._prefill_program = replace(prefill_prog, steps=tuple(new_steps))
            if getattr(model, "_decode_program", None) is prefill_prog:
                model._decode_program = model._prefill_program
            programs = getattr(model, "_programs", None)
            if isinstance(programs, dict) and prefill_prog.name in programs:
                programs[prefill_prog.name] = model._prefill_program
            model._stax_manifest_compiled = True

        return evidence

    def _apply_manifest_decode_mlps(
        self,
        model: Any,
        dtype: str,
    ) -> list[RegionEvidence]:
        """Fuse ``[rms_norm ->] linear(gate_up) -> silu_mul -> linear(down)`` in ``ManifestModel._decode_program``."""
        decode_prog = getattr(model, "_decode_program", None)
        prefill_prog = getattr(model, "_prefill_program", None)
        manifest = getattr(model, "manifest", None)
        weight_map = getattr(model, "_weight_map", None)
        if (
            decode_prog is None
            or decode_prog is prefill_prog
            or manifest is None
            or not isinstance(weight_map, dict)
        ):
            return []
        if getattr(decode_prog, "aux_tap_by_step", None):
            return []
        if getattr(model, "_stax_manifest_decode_compiled", False):
            return []

        prog_decl = None
        for p in getattr(manifest, "programs", ()):
            if getattr(p, "name", None) == getattr(decode_prog, "name", None):
                prog_decl = p
                break
        if prog_decl is None:
            return []

        buffers = getattr(manifest, "buffers", ())
        slot_index = {buf.name: idx for idx, buf in enumerate(buffers)}
        steps = list(getattr(decode_prog, "steps", ()))
        calls = list(getattr(prog_decl, "calls", ()))
        if not steps or not calls:
            return []

        slot_reads: dict[int, int] = {}
        for st in steps:
            for s in st.in_slots:
                slot_reads[s] = slot_reads.get(s, 0) + 1

        default_eps = float(
            getattr(getattr(manifest, "metadata", None), "rms_norm_eps", 1e-6)
        )
        # Each entry: (start_step, span, region_name, binding, rms_w, eps, x_slot, out_slot)
        candidates: list[tuple[int, int, str, _MLPBinding, Any | None, float, int, int]] = []
        used_step_indices: set[int] = set()
        cursor = 0
        c_idx = 0

        def _extract_mlp_triple(c_gu: Any, c_act: Any, c_dn: Any) -> tuple[_MLPBinding, str] | None:
            if not (
                getattr(c_gu, "op", None) == "linear"
                and getattr(c_act, "op", None) == "silu_mul"
                and getattr(c_dn, "op", None) == "linear"
                and len(getattr(c_gu, "inputs", ())) == 1
                and len(getattr(c_gu, "outputs", ())) == 1
                and len(getattr(c_act, "inputs", ())) == 1
                and len(getattr(c_act, "outputs", ())) == 1
                and len(getattr(c_dn, "inputs", ())) == 1
                and len(getattr(c_dn, "outputs", ())) == 1
                and c_act.inputs[0] == c_gu.outputs[0]
                and c_dn.inputs[0] == c_act.outputs[0]
                and not getattr(c_gu, "attrs", {}).get("quant")
                and not getattr(c_dn, "attrs", {}).get("quant")
            ):
                return None
            w0_names = tuple(getattr(c_gu, "weights", ()))
            w2_names = tuple(getattr(c_dn, "weights", ()))
            if not (1 <= len(w0_names) <= 2 and 1 <= len(w2_names) <= 2):
                return None
            gu_w = weight_map.get(w0_names[0])
            gu_b = weight_map.get(w0_names[1]) if len(w0_names) == 2 else None
            dn_w = weight_map.get(w2_names[0])
            dn_b = weight_map.get(w2_names[1]) if len(w2_names) == 2 else None
            if not (
                isinstance(gu_w, tensorplay.Tensor)
                and isinstance(dn_w, tensorplay.Tensor)
                and gu_w.ndim == 2
                and dn_w.ndim == 2
                and int(gu_w.shape[0]) == 2 * int(dn_w.shape[1])
                and int(gu_w.shape[1]) == int(dn_w.shape[0])
            ):
                return None
            binding = _MLPBinding(
                gate_up=_LinearBinding(weight=gu_w, bias=gu_b),
                down=_LinearBinding(weight=dn_w, bias=dn_b),
                intermediate=int(dn_w.shape[1]),
            )
            return binding, w0_names[0]

        while c_idx + 2 < len(calls):
            matched_four = False
            if c_idx + 3 < len(calls):
                c_rms, c0, c1, c2 = (
                    calls[c_idx],
                    calls[c_idx + 1],
                    calls[c_idx + 2],
                    calls[c_idx + 3],
                )
                triple = _extract_mlp_triple(c0, c1, c2)
                if (
                    triple is not None
                    and getattr(c_rms, "op", None) == "rms_norm"
                    and len(getattr(c_rms, "inputs", ())) == 1
                    and len(getattr(c_rms, "outputs", ())) == 1
                    and c0.inputs[0] == c_rms.outputs[0]
                    and len(getattr(c_rms, "weights", ())) == 1
                ):
                    binding, w0_name = triple
                    rms_w = weight_map.get(c_rms.weights[0])
                    if (
                        isinstance(rms_w, tensorplay.Tensor)
                        and rms_w.ndim == 1
                        and int(rms_w.shape[0]) == int(binding.gate_up.weight.shape[1])
                    ):
                        x_slot = slot_index.get(c_rms.inputs[0], -1)
                        norm_slot = slot_index.get(c_rms.outputs[0], -1)
                        gu_slot = slot_index.get(c0.outputs[0], -1)
                        act_slot = slot_index.get(c1.outputs[0], -1)
                        out_slot = slot_index.get(c2.outputs[0], -1)
                        if (
                            min(x_slot, norm_slot, gu_slot, act_slot, out_slot) >= 0
                            and slot_reads.get(norm_slot, 0) == 1
                            and slot_reads.get(gu_slot, 0) == 1
                            and slot_reads.get(act_slot, 0) == 1
                        ):
                            found_s0 = None
                            for s_pos in range(cursor, len(steps) - 3):
                                if s_pos in used_step_indices:
                                    continue
                                sr, s0, s1, s2 = (
                                    steps[s_pos],
                                    steps[s_pos + 1],
                                    steps[s_pos + 2],
                                    steps[s_pos + 3],
                                )
                                if (
                                    sr.in_slots == (x_slot,)
                                    and sr.out_slots == (norm_slot,)
                                    and s0.in_slots == (norm_slot,)
                                    and s0.out_slots == (gu_slot,)
                                    and s1.in_slots == (gu_slot,)
                                    and s1.out_slots == (act_slot,)
                                    and s2.in_slots == (act_slot,)
                                    and s2.out_slots == (out_slot,)
                                    and not (
                                        sr.host_break
                                        or s0.host_break
                                        or s1.host_break
                                        or s2.host_break
                                    )
                                ):
                                    found_s0 = s_pos
                                    break
                            if found_s0 is not None:
                                eps = float(getattr(c_rms, "attrs", {}).get("eps", default_eps))
                                region_name = f"manifest.decode.{w0_name.rsplit('.', 2)[0]}"
                                candidates.append(
                                    (found_s0, 4, region_name, binding, rms_w, eps, x_slot, out_slot)
                                )
                                used_step_indices.update(range(found_s0, found_s0 + 4))
                                cursor = found_s0 + 4
                                c_idx += 4
                                matched_four = True
            if matched_four:
                continue

            c0, c1, c2 = calls[c_idx], calls[c_idx + 1], calls[c_idx + 2]
            triple = _extract_mlp_triple(c0, c1, c2)
            if triple is not None:
                binding, w0_name = triple
                x_slot = slot_index.get(c0.inputs[0], -1)
                gu_slot = slot_index.get(c0.outputs[0], -1)
                act_slot = slot_index.get(c1.outputs[0], -1)
                out_slot = slot_index.get(c2.outputs[0], -1)
                if (
                    min(x_slot, gu_slot, act_slot, out_slot) >= 0
                    and slot_reads.get(gu_slot, 0) == 1
                    and slot_reads.get(act_slot, 0) == 1
                ):
                    found_s0 = None
                    for s_pos in range(cursor, len(steps) - 2):
                        if s_pos in used_step_indices:
                            continue
                        s0, s1, s2 = steps[s_pos], steps[s_pos + 1], steps[s_pos + 2]
                        if (
                            s0.in_slots == (x_slot,)
                            and s0.out_slots == (gu_slot,)
                            and s1.in_slots == (gu_slot,)
                            and s1.out_slots == (act_slot,)
                            and s2.in_slots == (act_slot,)
                            and s2.out_slots == (out_slot,)
                            and not (s0.host_break or s1.host_break or s2.host_break)
                        ):
                            found_s0 = s_pos
                            break
                    if found_s0 is not None:
                        region_name = f"manifest.decode.{w0_name.rsplit('.', 2)[0]}"
                        candidates.append(
                            (found_s0, 3, region_name, binding, None, default_eps, x_slot, out_slot)
                        )
                        used_step_indices.update(range(found_s0, found_s0 + 3))
                        cursor = found_s0 + 3
                        c_idx += 3
                        continue
            c_idx += 1

        if not candidates:
            return []

        evidence: list[RegionEvidence] = []
        replacements: dict[int, tuple[int, Any]] = {}
        step_cls = type(steps[0])

        for s_pos, span, region_name, binding, rms_w, eps, x_slot, out_slot in candidates:
            orig_steps = tuple(steps[s_pos : s_pos + span])

            class _DecodeStepAdapter:
                def __init__(self) -> None:
                    self.gate_up_weight = binding.gate_up.weight
                    self.gate_up_bias = binding.gate_up.bias
                    self.down_weight = binding.down.weight
                    self.down_bias = binding.down.bias
                    self.rms_weight = rms_w
                    self.lora = None

                def forward(self, x: Any, *, decode: bool = True) -> Any:
                    del decode
                    val = x
                    for st in orig_steps:
                        val = st.fn(None, None, val)
                    return val

                def __call__(self, x: Any, *, decode: bool = True) -> Any:
                    return self.forward(x, decode=decode)

            adapter = _DecodeStepAdapter()
            if rms_w is not None:
                builder = lambda binding=binding, rms_w=rms_w, eps=eps: _functional_rmsnorm_mlp(
                    binding, rms_w, eps
                )
                sig = (
                    "manifest_decode_rms_mlp",
                    int(binding.gate_up.weight.shape[1]),
                    binding.intermediate,
                    binding.gate_up.bias is not None,
                    binding.down.bias is not None,
                    float(eps),
                )
            else:
                builder = lambda binding=binding: _functional_mlp(binding)
                sig = (
                    "manifest_decode_mlp",
                    int(binding.gate_up.weight.shape[1]),
                    binding.intermediate,
                    binding.gate_up.bias is not None,
                    binding.down.bias is not None,
                )

            ev = self._admit(
                region_name,
                adapter,
                builder,
                int(binding.gate_up.weight.shape[1]),
                dtype,
                sig,
                allow_prefill=False,
                allow_decode=True,
            )
            evidence.append(ev)
            if ev.accepted and ev.decode_buckets:
                compiled_adapter_fwd = adapter.forward

                def _make_fused_decode_step_fn(
                    compiled_fwd=compiled_adapter_fwd,
                    orig_chain=orig_steps,
                ):
                    def _run_step(batch: Any, cache: Any, x: Any) -> Any:
                        if getattr(batch, "lora_slots", None) is not None:
                            val = x
                            for st in orig_chain:
                                val = st.fn(batch, cache, val)
                            return val
                        return compiled_fwd(x, decode=True)

                    return _run_step

                replacements[s_pos] = (
                    span,
                    step_cls(
                        fn=_make_fused_decode_step_fn(),
                        in_slots=(x_slot,),
                        out_slots=(out_slot,),
                        host_break=False,
                    ),
                )

        if replacements:
            new_steps: list[Any] = []
            idx = 0
            while idx < len(steps):
                rep = replacements.get(idx)
                if rep is not None:
                    span, fused = rep
                    new_steps.append(fused)
                    idx += span
                else:
                    new_steps.append(steps[idx])
                    idx += 1
            model._decode_program = replace(decode_prog, steps=tuple(new_steps))
            programs = getattr(model, "_programs", None)
            if isinstance(programs, dict) and decode_prog.name in programs:
                programs[decode_prog.name] = model._decode_program
            model._stax_manifest_decode_compiled = True

        return evidence

    def _apply_attention_projections(
        self,
        model: Any,
        dtype: str,
    ) -> list[RegionEvidence]:
        evidence: list[RegionEvidence] = []
        for name, module in _named_modules(model):
            if not (hasattr(module, "qkv_proj") and hasattr(module, "o_proj")):
                continue
            if any(part in name for part in _NON_TEXT_TOWERS):
                continue
            for attribute in ("qkv_proj", "o_proj"):
                projection = getattr(module, attribute)
                binding = _linear_binding(projection)
                if binding is None:
                    evidence.append(
                        _reject(
                            f"{name}.{attribute}",
                            "projection uses a specialized decode kernel",
                        )
                    )
                    continue
                evidence.append(
                    self._admit(
                        f"{name}.{attribute}",
                        projection,
                        lambda binding=binding: _functional_linear(binding),
                        int(binding.weight.shape[1]),
                        dtype,
                        (
                            "linear",
                            int(binding.weight.shape[1]),
                            int(binding.weight.shape[0]),
                            binding.bias is not None,
                        ),
                    )
                )
        return evidence

    def _apply_vision_mlps(self, model: Any, dtype: str) -> list[RegionEvidence]:
        evidence: list[RegionEvidence] = []
        for name, module in _named_modules(model):
            if not any(part in name for part in _NON_TEXT_TOWERS):
                continue
            binding = _dense_mlp_binding(module)
            if binding is None:
                continue
            evidence.append(
                self._admit(
                    name,
                    module,
                    lambda binding=binding: _functional_mlp(binding),
                    int(binding.gate_up.weight.shape[1]),
                    dtype,
                    (
                        "mlp",
                        int(binding.gate_up.weight.shape[1]),
                        binding.intermediate,
                        binding.gate_up.bias is not None,
                        binding.down.bias is not None,
                    ),
                )
            )
        return evidence

    def _artifact(
        self,
        key: Any,
        fn: Callable[..., Any],
    ) -> tuple[Callable[..., Any], int]:
        """Compile one artifact per shape signature, shared across modules.

        Weights arrive as runtime inputs, so the same artifact serves every
        layer with the same width and (in dynamic mode) every token count.
        """

        if self._artifact_budget_exceeded:
            raise RuntimeError("artifact memory budget already exceeded")
        cached = self._artifacts.get(key)
        if cached is not None:
            return cached
        compiled = self._compile_fn(fn)
        self._artifacts[key] = (compiled, 0)
        return compiled, 0

    def _record_artifact_bytes(self, key: Any, size: int) -> None:
        entry = self._artifacts.get(key)
        if entry is None:
            return
        previous = entry[1]
        self._artifacts[key] = (entry[0], size)
        self._artifact_bytes_total += size - previous
        budget = self.policy.max_artifact_bytes
        if budget > 0 and self._artifact_bytes_total > budget:
            self._release_artifact(key)
            self._artifact_budget_exceeded = True
            raise RuntimeError(
                f"artifact needs {size} bytes, over the {budget}-byte compile budget"
            )

    def _release_artifact(self, key: Any) -> None:
        entry = self._artifacts.pop(key, None)
        if entry is not None:
            self._artifact_bytes_total = max(
                0,
                self._artifact_bytes_total - entry[1],
            )
            gc.collect()
            _empty_device_cache()

    def _admit(
        self,
        region: str,
        module: Any,
        builder: Callable[[], tuple[Callable[..., Any], tuple[Any, ...]]],
        width: int,
        dtype: str,
        signature: tuple[Any, ...] = (),
        *,
        allow_prefill: bool = True,
        allow_decode: bool = False,
    ) -> RegionEvidence:
        started = time.perf_counter()
        if getattr(module, "_stax_compiled", False):
            return _reject(region, "already compiled by an earlier pass")
        if self._over_deadline():
            return _reject(
                region,
                "compile startup budget exhausted before this region",
            )
        if self._over_memory_budget():
            return _reject(
                region,
                "compile device memory budget already exceeded",
            )
        use_dynamic = bool(self.policy.dynamic)
        decision_key = (*signature, dtype, use_dynamic, allow_prefill, allow_decode)
        decision = self._decisions.get(decision_key)
        if decision is not None:
            if (
                not decision.buckets
                and decision.dynamic_artifact is None
                and not decision.decode_buckets
            ):
                return _reject(
                    region,
                    decision.notes or "no token bucket was admitted",
                    time.perf_counter() - started,
                )
            try:
                fn, params = builder()
                tol = _resolve_tolerance(self.policy, dtype)
                if decision.buckets:
                    tokens = min(decision.buckets)
                    value = tensorplay.randn(
                        (tokens, width),
                        dtype=self._module_dtype(module),
                        device=self._module_device(module),
                    )
                    compiled_probe = (
                        decision.dynamic_artifact
                        if decision.dynamic_artifact is not None
                        else decision.buckets[tokens]
                    )
                    with tensorplay.inference_mode():
                        reference = _call_eager(module, value, decode=False)
                        actual = compiled_probe(value, *params)
                    if tuple(int(dim) for dim in actual.shape) != tuple(
                        int(dim) for dim in reference.shape
                    ) or _relative_error(actual, reference) > tol:
                        return _reject(
                            region,
                            "shared artifact accuracy check failed on this module",
                            time.perf_counter() - started,
                        )
                if decision.decode_buckets:
                    dec_tokens = min(decision.decode_buckets)
                    dec_val = tensorplay.randn(
                        (dec_tokens, width),
                        dtype=self._module_dtype(module),
                        device=self._module_device(module),
                    )
                    dec_probe = decision.decode_buckets[dec_tokens]
                    with tensorplay.inference_mode():
                        dec_ref = _call_eager(module, dec_val, decode=True)
                        dec_act = dec_probe(dec_val, *params)
                    if tuple(int(dim) for dim in dec_act.shape) != tuple(
                        int(dim) for dim in dec_ref.shape
                    ) or _relative_error(dec_act, dec_ref) > tol:
                        return _reject(
                            region,
                            "shared decode artifact accuracy check failed on this module",
                            time.perf_counter() - started,
                        )
            except Exception as exc:  # noqa: BLE001 - keep eager on failure
                return _reject(
                    region,
                    f"{type(exc).__name__}: {exc}",
                    time.perf_counter() - started,
                )
            prefill_tokens = tuple(sorted(decision.buckets))
            decode_tokens = tuple(sorted(decision.decode_buckets))
            evidence = RegionEvidence(
                region=region,
                accepted=True,
                reason=decision.notes,
                compile_seconds=time.perf_counter() - started,
                max_relative_error=decision.error,
                speedup=decision.speedup,
                dispatch_tokens=prefill_tokens[0] if prefill_tokens else None,
                artifact_bytes=0,
                buckets=prefill_tokens,
                dynamic=decision.dynamic_artifact is not None,
                decode_buckets=decode_tokens,
                decode_speedup=decision.decode_speedup,
            )
            self._install(
                module,
                dict(decision.buckets),
                params,
                decision.output_tail,
                evidence,
                dynamic_artifact=decision.dynamic_artifact,
                decode_by_tokens=dict(decision.decode_buckets),
            )
            return evidence

        try:
            fn, params = builder()
            cuda = _accelerator_available()
            compiled_by_tokens: dict[int, Callable[..., Any]] = {}
            decode_by_tokens: dict[int, Callable[..., Any]] = {}
            notes: list[str] = []
            errors: list[float] = []
            speedups: list[float] = []
            decode_speedups: list[float] = []
            accepted_bytes = 0
            output_tail: tuple[int, ...] | None = None
            tolerance = _resolve_tolerance(self.policy, dtype)
            dynamic_artifact: Callable[..., Any] | None = None
            dynamic_key = (*decision_key, "dynamic")

            if allow_prefill:
                for tokens in self.policy.candidate_tokens:
                    if self._over_deadline():
                        notes.append(f"{tokens}: startup budget exhausted")
                        break
                    if self._over_memory_budget():
                        notes.append(f"{tokens}: device memory budget exhausted")
                        break
                    if tokens < self.policy.min_tokens:
                        notes.append(
                            f"{tokens}: below the {self.policy.min_tokens}-token "
                            "compile floor"
                        )
                        continue
                    value = tensorplay.randn(
                        (tokens, width),
                        dtype=self._module_dtype(module),
                        device=self._module_device(module),
                    )
                    with tensorplay.inference_mode():
                        reference = _call_eager(module, value, decode=False)
                    if output_tail is None:
                        output_tail = tuple(int(dim) for dim in reference.shape[1:])
                    artifact_key = dynamic_key if use_dynamic else (*decision_key, tokens)
                    is_new = artifact_key not in self._artifacts
                    if is_new and cuda:
                        gc.collect()
                        _sync()
                        allocated_before = _device_memory_allocated()
                    try:
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            with tensorplay.inference_mode():
                                compiled, _ = self._artifact(artifact_key, fn)
                                actual = compiled(value, *params)
                    except Exception as exc:  # noqa: BLE001 - reject this bucket
                        notes.append(f"{tokens}: {type(exc).__name__}: {exc}")
                        if is_new:
                            self._release_artifact(artifact_key)
                        if self._artifact_budget_exceeded:
                            break
                        continue

                    actual_shape = tuple(int(dim) for dim in actual.shape)
                    ref_shape = tuple(int(dim) for dim in reference.shape)
                    error = (
                        _relative_error(actual, reference)
                        if actual_shape == ref_shape
                        else float("inf")
                    )
                    # Drop probe output and break compile-time reference cycles
                    # before measuring resident artifact memory.
                    del actual
                    if is_new and cuda:
                        gc.collect()
                        _sync()
                        try:
                            self._record_artifact_bytes(
                                artifact_key,
                                max(0, _device_memory_allocated() - allocated_before),
                            )
                        except RuntimeError as exc:
                            notes.append(f"{tokens}: {exc}")
                            break
                        if self._over_memory_budget():
                            notes.append(f"{tokens}: device memory budget exhausted")
                            self._release_artifact(artifact_key)
                            break

                    def reject_bucket(
                        message: str,
                        is_new: bool = is_new,
                        artifact_key: Any = artifact_key,
                    ) -> None:
                        notes.append(message)
                        if is_new and not compiled_by_tokens and not decode_by_tokens:
                            self._release_artifact(artifact_key)

                    fallback = [
                        str(item.message)
                        for item in caught
                        if "Stax lowering failed" in str(item.message)
                    ]
                    if fallback:
                        reject_bucket(f"{tokens}: native lowering missing: {fallback[0]}")
                        break
                    if actual_shape != ref_shape:
                        reject_bucket(
                            f"{tokens}: compiled shape {actual_shape} != "
                            f"eager shape {ref_shape}"
                        )
                        continue
                    if error > tolerance:
                        reject_bucket(
                            f"{tokens}: accuracy {error:.3e} exceeds "
                            f"tolerance {tolerance:.3e}"
                        )
                        continue
                    if self.policy.verify_capture:
                        if not _capture_safe(compiled, value, params):
                            reject_bucket(
                                f"{tokens}: artifact cannot be captured and replayed "
                                "in an accelerator Graph"
                            )
                            continue
                        if self._over_memory_budget():
                            reject_bucket(
                                f"{tokens}: capture pushed the pass over the device "
                                "memory budget"
                            )
                            break
                    speedup = _speedup_ratio(
                        _eager_callable(module, decode=False),
                        lambda item, compiled=compiled: compiled(item, *params),
                        value,
                    )
                    if self.policy.min_speedup > 0.0 and speedup < self.policy.min_speedup:
                        reject_bucket(
                            f"{tokens}: speedup {speedup:.3f} below "
                            f"{self.policy.min_speedup:.3f}"
                        )
                        continue
                    compiled_by_tokens[tokens] = compiled
                    if use_dynamic:
                        dynamic_artifact = compiled
                        if accepted_bytes == 0:
                            accepted_bytes = self._artifacts.get(artifact_key, (None, 0))[1]
                    else:
                        accepted_bytes += self._artifacts.get(artifact_key, (None, 0))[1]
                    errors.append(error)
                    speedups.append(speedup)

            if allow_decode and self.policy.compile_decode:
                for batch_size in self.policy.decode_buckets:
                    if self._over_deadline():
                        notes.append(f"decode[{batch_size}]: startup budget exhausted")
                        break
                    if self._over_memory_budget():
                        notes.append(f"decode[{batch_size}]: device memory budget exhausted")
                        break
                    value = tensorplay.randn(
                        (batch_size, width),
                        dtype=self._module_dtype(module),
                        device=self._module_device(module),
                    )
                    with tensorplay.inference_mode():
                        reference = _call_eager(module, value, decode=True)
                    if output_tail is None:
                        output_tail = tuple(int(dim) for dim in reference.shape[1:])
                    artifact_key = (
                        dynamic_key
                        if use_dynamic
                        else (*decision_key, "decode", batch_size)
                    )
                    is_new = artifact_key not in self._artifacts
                    if is_new and cuda:
                        gc.collect()
                        _sync()
                        allocated_before = _device_memory_allocated()
                    try:
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            with tensorplay.inference_mode():
                                compiled, _ = self._artifact(artifact_key, fn)
                                actual = compiled(value, *params)
                    except Exception as exc:  # noqa: BLE001 - reject this decode bucket
                        notes.append(f"decode[{batch_size}]: {type(exc).__name__}: {exc}")
                        if is_new and not compiled_by_tokens and not decode_by_tokens:
                            self._release_artifact(artifact_key)
                        if self._artifact_budget_exceeded:
                            break
                        continue

                    actual_shape = tuple(int(dim) for dim in actual.shape)
                    ref_shape = tuple(int(dim) for dim in reference.shape)
                    error = (
                        _relative_error(actual, reference)
                        if actual_shape == ref_shape
                        else float("inf")
                    )
                    del actual
                    if is_new and cuda:
                        gc.collect()
                        _sync()
                        try:
                            self._record_artifact_bytes(
                                artifact_key,
                                max(0, _device_memory_allocated() - allocated_before),
                            )
                        except RuntimeError as exc:
                            notes.append(f"decode[{batch_size}]: {exc}")
                            break
                        if self._over_memory_budget():
                            notes.append(
                                f"decode[{batch_size}]: device memory budget exhausted"
                            )
                            self._release_artifact(artifact_key)
                            break

                    def reject_decode(
                        message: str,
                        is_new: bool = is_new,
                        artifact_key: Any = artifact_key,
                    ) -> None:
                        notes.append(message)
                        if is_new and not compiled_by_tokens and not decode_by_tokens:
                            self._release_artifact(artifact_key)

                    fallback = [
                        str(item.message)
                        for item in caught
                        if "Stax lowering failed" in str(item.message)
                    ]
                    if fallback:
                        reject_decode(
                            f"decode[{batch_size}]: native lowering missing: {fallback[0]}"
                        )
                        break
                    if actual_shape != ref_shape:
                        reject_decode(
                            f"decode[{batch_size}]: compiled shape {actual_shape} != "
                            f"eager shape {ref_shape}"
                        )
                        continue
                    if error > tolerance:
                        reject_decode(
                            f"decode[{batch_size}]: accuracy {error:.3e} exceeds "
                            f"tolerance {tolerance:.3e}"
                        )
                        continue
                    if self.policy.verify_capture:
                        if not _capture_safe(compiled, value, params):
                            reject_decode(
                                f"decode[{batch_size}]: artifact cannot be captured "
                                "and replayed in an accelerator Graph"
                            )
                            continue
                        if self._over_memory_budget():
                            reject_decode(
                                f"decode[{batch_size}]: capture pushed the pass over "
                                "the device memory budget"
                            )
                            break
                    dec_speedup = _decode_speedup_ratio(
                        _eager_callable(module, decode=True),
                        lambda item, compiled=compiled: compiled(item, *params),
                        value,
                    )
                    if (
                        self.policy.min_speedup > 0.0
                        and dec_speedup < self.policy.min_speedup
                    ):
                        reject_decode(
                            f"decode[{batch_size}]: speedup {dec_speedup:.3f} below "
                            f"{self.policy.min_speedup:.3f}"
                        )
                        continue
                    decode_by_tokens[batch_size] = compiled
                    if not use_dynamic or accepted_bytes == 0:
                        accepted_bytes += self._artifacts.get(artifact_key, (None, 0))[1]
                    errors.append(error)
                    decode_speedups.append(dec_speedup)

            if (compiled_by_tokens or decode_by_tokens) and self._over_memory_budget():
                if use_dynamic:
                    self._release_artifact(dynamic_key)
                else:
                    for tokens in compiled_by_tokens:
                        self._release_artifact((*decision_key, tokens))
                    for batch_size in decode_by_tokens:
                        self._release_artifact((*decision_key, "decode", batch_size))
                self._decisions[decision_key] = _Decision(
                    buckets={},
                    dynamic_artifact=None,
                    output_tail=None,
                    error=None,
                    speedup=None,
                    notes="compile device memory budget exceeded",
                    decode_buckets={},
                    decode_speedup=None,
                )
                return _reject(
                    region,
                    "compile device memory budget exceeded after probing",
                    time.perf_counter() - started,
                )
            notes_text = "; ".join(notes[:6])
            if not compiled_by_tokens and not decode_by_tokens:
                if use_dynamic:
                    self._release_artifact(dynamic_key)
                self._decisions[decision_key] = _Decision(
                    buckets={},
                    dynamic_artifact=None,
                    output_tail=None,
                    error=None,
                    speedup=None,
                    notes=notes_text or "no token bucket was admitted",
                    decode_buckets={},
                    decode_speedup=None,
                )
                return _reject(
                    region,
                    notes_text or "no token bucket was admitted",
                    time.perf_counter() - started,
                )
            accepted_tokens = tuple(sorted(compiled_by_tokens))
            accepted_decode = tuple(sorted(decode_by_tokens))
            min_prefill_speedup = min(speedups) if speedups else None
            min_decode_speedup = min(decode_speedups) if decode_speedups else None
            reported_speedup = (
                min_prefill_speedup
                if min_prefill_speedup is not None
                else min_decode_speedup
            )
            evidence = RegionEvidence(
                region=region,
                accepted=True,
                reason=notes_text,
                compile_seconds=time.perf_counter() - started,
                max_relative_error=max(errors),
                # The worst accepted bucket: a region is never reported faster
                # than a shape it actually dispatches.
                speedup=reported_speedup,
                dispatch_tokens=accepted_tokens[0] if accepted_tokens else None,
                artifact_bytes=accepted_bytes,
                buckets=accepted_tokens,
                dynamic=dynamic_artifact is not None,
                decode_buckets=accepted_decode,
                decode_speedup=min_decode_speedup,
            )
            self._decisions[decision_key] = _Decision(
                buckets=dict(compiled_by_tokens),
                dynamic_artifact=dynamic_artifact,
                output_tail=output_tail,
                error=max(errors),
                speedup=reported_speedup,
                notes=notes_text,
                decode_buckets=dict(decode_by_tokens),
                decode_speedup=min_decode_speedup,
            )
            self._install(
                module,
                compiled_by_tokens,
                params,
                output_tail,
                evidence,
                dynamic_artifact=dynamic_artifact,
                decode_by_tokens=decode_by_tokens,
            )
            return evidence
        except Exception as exc:  # noqa: BLE001 - cold path keeps eager
            return _reject(
                region,
                f"{type(exc).__name__}: {exc}",
                time.perf_counter() - started,
            )

    @staticmethod
    def _module_reference_tensor(module: Any) -> Any:
        for attr in ("gate_up_weight", "weight", "down_proj_weight", "down_weight"):
            tensor = getattr(module, attr, None)
            if tensor is not None and hasattr(tensor, "device") and hasattr(tensor, "dtype"):
                return tensor
        for sub_attr in ("gate_up_proj", "down_proj", "gate_proj", "up_proj"):
            sub = getattr(module, sub_attr, None)
            if sub is None:
                continue
            tensor = getattr(sub, "weight", None)
            if tensor is not None and hasattr(tensor, "device") and hasattr(tensor, "dtype"):
                return tensor
        for accessor in ("parameters", "buffers"):
            fn = getattr(module, accessor, None)
            if callable(fn):
                for tensor in fn():
                    if (
                        tensor is not None
                        and hasattr(tensor, "device")
                        and hasattr(tensor, "dtype")
                    ):
                        return tensor
        return None

    @classmethod
    def _module_device(cls, module: Any) -> Any:
        tensor = cls._module_reference_tensor(module)
        return getattr(tensor, "device", None)

    @classmethod
    def _module_dtype(cls, module: Any) -> Any:
        tensor = cls._module_reference_tensor(module)
        return getattr(tensor, "dtype", None)

    @staticmethod
    def _install(
        module: Any,
        compiled_by_tokens: dict[int, Callable[..., Any]],
        params: tuple[Any, ...],
        output_tail: tuple[int, ...] | None,
        evidence: RegionEvidence,
        *,
        dynamic_artifact: Callable[..., Any] | None = None,
        decode_by_tokens: dict[int, Callable[..., Any]] | None = None,
    ) -> None:
        original = module.forward
        parameters = _forward_parameters(module)
        accepts_decode = "decode" in parameters
        accepts_slots = "lora_slots" in parameters
        accepts_layer = "layer_index" in parameters
        min_dispatch = min(compiled_by_tokens) if compiled_by_tokens else 0
        dynamic_holder: list[Callable[..., Any] | None] = [dynamic_artifact]
        decode_map: dict[int, Callable[..., Any]] = (
            dict(decode_by_tokens) if decode_by_tokens else {}
        )

        def call_original(
            x: Any, decode: bool, lora_slots: Any, layer_index: int = 0
        ) -> Any:
            kwargs: dict[str, Any] = {}
            if accepts_decode:
                kwargs["decode"] = decode
            if accepts_slots:
                kwargs["lora_slots"] = lora_slots
            if accepts_layer:
                kwargs["layer_index"] = layer_index
            return original(x, **kwargs)

        def compiled_forward(
            x: Any,
            *,
            decode: bool = False,
            lora_slots: Any = None,
            layer_index: int = 0,
        ) -> Any:
            # Inputs below the dispatch floor, unadmitted decode buckets, 3-D
            # inputs on 2-D regions, and modules with adapters attached after
            # admission stay on the hand-written kernels.
            tokens = int(x.shape[0]) if x.ndim == 2 else -1
            compiled = None
            is_decode_hit = False
            if tokens >= 0 and getattr(module, "lora", None) is None:
                if decode:
                    compiled = decode_map.get(tokens)
                    is_decode_hit = compiled is not None
                else:
                    compiled = compiled_by_tokens.get(tokens)
                    if (
                        compiled is None
                        and dynamic_holder[0] is not None
                        and tokens >= min_dispatch
                    ):
                        compiled = dynamic_holder[0]
            if compiled is None:
                return call_original(x, decode, lora_slots, layer_index)
            try:
                result = compiled(x, *params)
                expected = (tokens, *(output_tail or ()))
                if tuple(int(dim) for dim in result.shape) != expected:
                    raise RuntimeError(
                        f"compiled output shape {tuple(result.shape)} != "
                        f"expected {expected}"
                    )
            except Exception as exc:  # noqa: BLE001 - serving must not fail
                if is_decode_hit:
                    decode_map.pop(tokens, None)
                    module._stax_decode_buckets = tuple(sorted(decode_map))
                    evidence.decode_buckets = module._stax_decode_buckets
                else:
                    if dynamic_holder[0] is not None:
                        dynamic_holder[0] = None
                        compiled_by_tokens.clear()
                    else:
                        compiled_by_tokens.pop(tokens, None)
                    module._stax_buckets = tuple(sorted(compiled_by_tokens))
                    evidence.buckets = module._stax_buckets
                    if not compiled_by_tokens:
                        evidence.dispatch_tokens = None
                evidence.runtime_fallbacks += 1
                if not getattr(module, "_stax_degraded", False):
                    module._stax_degraded = True
                    log_event(
                        _LOGGER,
                        logging.ERROR,
                        "engine.compile.fallback",
                        region=evidence.region,
                        tokens=tokens,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                return call_original(x, decode, lora_slots, layer_index)
            if is_decode_hit:
                evidence.decode_calls += 1
            else:
                evidence.runtime_calls += 1
            return result

        module._eager_forward = original
        module._stax_compiled = True
        module._stax_degraded = False
        module._stax_buckets = tuple(sorted(compiled_by_tokens))
        module._stax_decode_buckets = tuple(sorted(decode_map))
        module._stax_dynamic = dynamic_artifact is not None
        module.forward = compiled_forward


def compile_model(
    model: Any,
    *,
    policy: CompilePolicy,
    dtype: str,
    device: Any,
    enable_lora: bool = False,
    compile_fn: CompileFn | None = None,
) -> CompileReport:
    """Run the cold-path compile pass. Never raises for a rejected region."""

    provider = StaxCompileProvider(policy, compile_fn=compile_fn)
    return provider.apply(
        model,
        dtype=dtype,
        device=device,
        enable_lora=enable_lora,
    )
