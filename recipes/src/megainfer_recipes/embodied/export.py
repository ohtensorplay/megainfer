# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Hardware-grade Embodied AI deployment exporter & ONNXRuntime verification gate.

Turns trained TensorPlay embodied models into tamper-evident, edge-ready bundles
(e.g. for Unitree Go2 aarch64 ONNXRuntime or Jetson Orin/Thor TensorRT):

* :class:`DeployableLocomotionActor`: strips the privileged critic from
  :class:`AsymmetricActorCritic` and freezes online :class:`EmpiricalNormalization`
  into inline ONNX-exportable affine ops (``50–500 Hz`` zero-Python execution).
* :class:`DeployableJEPAStep`: exports a 1-NFE :class:`ActionConditionedJEPA`
  step graph for edge latent MPC / counterfactual rollout.
* :func:`export_embodied_bundle`: runs ``tensorplay.onnx.export`` -> writes
  ``policy.onnx`` + ``verification_bundle.json`` + ``bundle_manifest.json`` -> locks
  weights, ``EmbodimentNormStats``, ``ActionSafetyEnvelope``, ``onnx_sha256``,
  and deterministic ``GoldenIOSample`` vectors -> verifies numerical consistency in
  ``onnxruntime`` before declaring the bundle deployable.
* :func:`verify_embodied_bundle_onnx`: standalone pre-flight gate runnable on
  the robot's onboard computer before enabling motors.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tensorplay as tp
import tensorplay.nn as nn

from mega_spec.digest import hash_named_tensor_bytes
from mega_spec.embodied import (
    ActionSafetyEnvelope,
    DeploymentVerificationBundle,
    EmbodiedConfigError,
    EmbodimentNormStats,
    GoldenIOSample,
)
from mega_models.embodied.modules import (
    ActionConditionedJEPA,
    AsymmetricActorCritic,
)


class EmbodiedExportError(RuntimeError):
    """Raised when ONNX export or edge numerical gating fails."""


class DeployableLocomotionActor(nn.Module):
    """Stripped deployable System-0.5 actor (frozen obs norm + MLP actor only).

    Omits the privileged critic and stochastic sampling head so the exported
    ``policy.onnx`` matches exact 50–500 Hz deterministic edge control.
    """

    def __init__(self, policy: AsymmetricActorCritic) -> None:
        super().__init__()
        self.actor = policy.actor
        if policy.actor_obs_norm is not None:
            mean = policy.actor_obs_norm._mean.detach().float().clone()
            inv_std = (1.0 / (policy.actor_obs_norm._std.detach().float() + policy.actor_obs_norm.eps)).clone()
        else:
            dim = policy.config.actor_obs_dim
            mean = tp.zeros((1, dim), dtype=tp.float32, device=policy.device)
            inv_std = tp.ones((1, dim), dtype=tp.float32, device=policy.device)
        self.register_buffer("obs_mean", mean)
        self.register_buffer("obs_inv_std", inv_std)

    def forward(self, actor_obs: tp.Tensor) -> tp.Tensor:
        normed = (actor_obs - self.obs_mean) * self.obs_inv_std
        return self.actor(normed)


class DeployableJEPAStep(nn.Module):
    """Single-pass (1 NFE) Action-Conditioned JEPA latent step for ONNX / TRT edge export.

    Precomputes the static block-causal attention mask buffer so ``tensorplay.export``
    and ONNX/TensorRT lower the predictor cleanly with zero Python control flow.
    """

    def __init__(
        self,
        jepa: ActionConditionedJEPA,
        *,
        num_frames: int | None = None,
        tokens_per_frame: int | None = None,
    ) -> None:
        super().__init__()
        self.jepa = jepa
        self.num_frames = int(num_frames or jepa.config.context_frames)
        self.tokens_per_frame = int(tokens_per_frame or jepa.config.tokens_per_frame)
        self.extra_tokens = 1
        self.tokens_per_step = self.tokens_per_frame + self.extra_tokens
        self.predictor_dim = int(jepa.config.predictor_dim)

        from mega_models.embodied.modules import _build_block_causal_mask

        mask = _build_block_causal_mask(
            self.num_frames,
            self.tokens_per_step,
            device=jepa.device,
            dtype=tp.float32,
        )
        self.register_buffer("causal_mask", mask)

    def forward(self, z_seq: tp.Tensor, actions: tp.Tensor) -> tp.Tensor:
        # Static shapes: z_seq [1, T, K, D], actions [1, T, D_act]
        t_steps = self.num_frames
        tps = self.tokens_per_step
        pdim = self.predictor_dim
        z_tok = self.jepa.predictor_embed(z_seq)  # [1, T, K, pdim]
        a_tok = self.jepa.action_encoder(actions).unsqueeze(2)  # [1, T, 1, pdim]
        seq = tp.cat((a_tok, z_tok), dim=2).reshape(1, t_steps * tps, pdim)
        for blk in self.jepa.blocks:
            seq = blk(seq, self.causal_mask)
        seq = self.jepa.predictor_norm(seq).reshape(1, t_steps, tps, pdim)
        return self.jepa.predictor_proj(seq[:, :, self.extra_tokens :, :])


@dataclass(frozen=True, slots=True)
class ExportedBundleReport:
    """Summary returned by :func:`export_embodied_bundle`."""

    bundle_dir: Path
    onnx_path: Path
    verification_path: Path
    manifest_path: Path
    parameter_digest: str
    onnx_sha256: str
    bundle_digest: str
    ort_verified: bool
    max_abs_err: float


def compute_module_parameter_digest(module: nn.Module) -> str:
    """Hash all parameters and buffers of ``module`` into a canonical SHA-256 digest."""
    entries: list[tuple[str, tuple[int, ...], str, bytes]] = []
    for name, tensor in list(module.named_parameters()) + list(module.named_buffers()):
        arr = np.ascontiguousarray(tensor.detach().cpu().numpy())
        entries.append((name, tuple(int(d) for d in arr.shape), str(arr.dtype), arr.tobytes()))
    return hash_named_tensor_bytes(entries)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_sample_inputs(
    example_inputs: Mapping[str, tp.Tensor],
    *,
    num_samples: int,
    seed: int = 0,
) -> list[dict[str, tp.Tensor]]:
    rng = np.random.default_rng(seed)
    samples: list[dict[str, tp.Tensor]] = []
    # First sample is the exact example input; subsequent samples are deterministic probes
    samples.append({k: v.detach().float().cpu().clone() for k, v in example_inputs.items()})
    for _ in range(max(0, num_samples - 1)):
        row: dict[str, tp.Tensor] = {}
        for k, v in example_inputs.items():
            arr = rng.standard_normal(tuple(int(d) for d in v.shape)).astype(np.float32) * 0.25
            row[k] = tp.from_numpy(arr)
        samples.append(row)
    return samples


def export_embodied_bundle(
    module: nn.Module,
    example_inputs: Mapping[str, tp.Tensor],
    out_dir: str | Path,
    *,
    embodiment_id: str,
    model_type: str,
    norm_stats: EmbodimentNormStats,
    safety_envelope: ActionSafetyEnvelope | None = None,
    control_hz: float = 50.0,
    num_golden_samples: int = 4,
    golden_tol: float = 1e-4,
    opset_version: int = 17,
    verify_ort: bool = True,
    enforce_safety_on_golden: bool = False,
) -> ExportedBundleReport:
    """Export a TensorPlay embodied module to ONNX + tamper-evident verification bundle.

    Produces three artifacts inside ``out_dir``:
    * ``policy.onnx`` — checked ONNX graph for aarch64 ONNXRuntime or TensorRT
    * ``verification_bundle.json`` — SHA-256 locked :class:`DeploymentVerificationBundle`
    * ``bundle_manifest.json`` — top-level manifest binding ``onnx_sha256``,
      input/output tensor names and shapes, ``parameter_digest``, and ``bundle_digest``
    """
    from tensorplay.export import export as tp_export
    import tensorplay.onnx as tp_onnx

    norm_stats.validate()
    if safety_envelope is not None:
        safety_envelope.validate()
    if not example_inputs:
        raise EmbodiedConfigError("example_inputs must be non-empty")

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    onnx_path = out_root / "policy.onnx"
    verification_path = out_root / "verification_bundle.json"
    manifest_path = out_root / "bundle_manifest.json"

    # Export on CPU float32 for deterministic, hardware-portable ONNX artifacts
    export_mod = module.eval().to("cpu")
    input_names = list(example_inputs.keys())
    input_tensors = tuple(example_inputs[k].detach().float().cpu() for k in input_names)
    input_shapes = {k: [int(d) for d in example_inputs[k].shape] for k in input_names}

    exported_program = tp_export(export_mod, *input_tensors)
    tp_onnx.export(
        exported_program,
        str(onnx_path),
        input_names=input_names,
        output_names=["output"],
        opset_version=int(opset_version),
        check_model=True,
    )

    param_digest = compute_module_parameter_digest(export_mod)
    onnx_sha = _sha256_file(onnx_path)

    # Record deterministic golden I/O vectors directly from TensorPlay eager execution
    probe_inputs = _make_sample_inputs(example_inputs, num_samples=num_golden_samples)
    golden_samples: list[GoldenIOSample] = []
    output_shape: list[int] = []
    with tp.inference_mode():
        for idx, inp_map in enumerate(probe_inputs):
            args = tuple(inp_map[k] for k in input_names)
            out_t = export_mod(*args).detach().float().cpu()
            if idx == 0:
                output_shape = [int(d) for d in out_t.shape]
            golden_samples.append(
                GoldenIOSample(
                    sample_id=f"golden_{idx}",
                    inputs={k: tuple(float(x) for x in inp_map[k].reshape(-1).tolist()) for k in input_names},
                    expected_output=tuple(float(x) for x in out_t.reshape(-1).tolist()),
                    max_abs_tol=float(golden_tol),
                )
            )

    bundle = DeploymentVerificationBundle(
        model_type=model_type,
        embodiment_id=embodiment_id,
        parameter_digest=param_digest,
        norm_stats=norm_stats,
        golden_samples=tuple(golden_samples),
        safety_envelope=safety_envelope,
        control_hz=float(control_hz),
    )
    bundle_digest = bundle.digest()

    verification_path.write_text(
        json.dumps(bundle.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest = {
        "format": "megainfer-embodied-bundle-v1",
        "embodiment_id": embodiment_id,
        "model_type": model_type,
        "control_hz": float(control_hz),
        "onnx_file": onnx_path.name,
        "onnx_sha256": onnx_sha,
        "verification_file": verification_path.name,
        "bundle_digest": bundle_digest,
        "parameter_digest": param_digest,
        "norm_digest": norm_stats.digest(),
        "input_names": input_names,
        "input_shapes": input_shapes,
        "output_name": "output",
        "output_shape": output_shape,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    ort_verified = False
    max_err = 0.0
    if verify_ort:
        ok, errs, max_err = _run_ort_verification(
            out_root, enforce_safety=enforce_safety_on_golden
        )
        if not ok:
            raise EmbodiedExportError(
                f"ONNXRuntime verification gate failed for {onnx_path}: {'; '.join(errs)}"
            )
        ort_verified = True

    return ExportedBundleReport(
        bundle_dir=out_root,
        onnx_path=onnx_path,
        verification_path=verification_path,
        manifest_path=manifest_path,
        parameter_digest=param_digest,
        onnx_sha256=onnx_sha,
        bundle_digest=bundle_digest,
        ort_verified=ort_verified,
        max_abs_err=max_err,
    )


def _run_ort_verification(
    bundle_dir: Path,
    *,
    enforce_safety: bool = False,
) -> tuple[bool, list[str], float]:
    import onnxruntime as ort

    manifest_path = bundle_dir / "bundle_manifest.json"
    if not manifest_path.is_file():
        return False, ["missing bundle_manifest.json"], float("inf")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    onnx_path = bundle_dir / str(manifest["onnx_file"])
    verification_path = bundle_dir / str(manifest["verification_file"])
    if not onnx_path.is_file() or not verification_path.is_file():
        return False, ["missing policy.onnx or verification_bundle.json"], float("inf")

    actual_sha = _sha256_file(onnx_path)
    if actual_sha != str(manifest["onnx_sha256"]):
        return (
            False,
            [f"onnx_sha256 mismatch: expected {manifest['onnx_sha256']}, got {actual_sha}"],
            float("inf"),
        )

    try:
        bundle = DeploymentVerificationBundle.from_dict(
            json.loads(verification_path.read_text(encoding="utf-8"))
        )
    except Exception as exc:
        return False, [f"verification bundle integrity failed: {exc}"], float("inf")

    if bundle.digest() != str(manifest["bundle_digest"]):
        return False, ["manifest bundle_digest mismatch"], float("inf")

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_shapes = manifest["input_shapes"]
    observed_max = 0.0

    def _predict(flat_inputs: Mapping[str, Sequence[float]]) -> tuple[float, ...]:
        nonlocal observed_max
        feed = {
            name: np.asarray(flat_inputs[name], dtype=np.float32).reshape(input_shapes[name])
            for name in manifest["input_names"]
        }
        out = sess.run([manifest["output_name"]], feed)[0]
        return tuple(float(x) for x in out.reshape(-1).tolist())

    ok, errs = bundle.verify_bundle(_predict, enforce_safety=enforce_safety)
    if ok:
        for s in bundle.golden_samples:
            got = _predict(s.inputs)
            err = max(abs(a - b) for a, b in zip(got, s.expected_output))
            observed_max = max(observed_max, err)
    return ok, errs, observed_max


def verify_embodied_bundle_onnx(
    bundle_dir: str | Path,
    *,
    enforce_safety: bool = False,
) -> tuple[bool, list[str]]:
    """Pre-flight integrity & ONNXRuntime numerical verification gate for an exported bundle."""
    ok, errs, _ = _run_ort_verification(Path(bundle_dir), enforce_safety=enforce_safety)
    return ok, errs


@dataclass(frozen=True, slots=True)
class TrtExportReport:
    """Summary returned by :func:`export_embodied_trt_engine`."""

    bundle_dir: Path
    engine_path: Path
    engine_meta_path: Path
    manifest_path: Path
    verification_path: Path
    precision: str
    engine_sha256: str
    bundle_digest: str
    trt_verified: bool
    max_abs_err: float


def export_embodied_trt_engine(
    module: nn.Module,
    example_inputs: Mapping[str, tp.Tensor],
    out_dir: str | Path,
    *,
    embodiment_id: str,
    model_type: str,
    norm_stats: EmbodimentNormStats,
    safety_envelope: ActionSafetyEnvelope | None = None,
    control_hz: float = 50.0,
    precision: str = "fp16",
    cuda_graph: bool = True,
    fallback_backend: str = "eager",
    dynamic_shapes: Mapping[str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] | None = None,
    num_golden_samples: int = 4,
    golden_tol: float = 1e-2,
    verify_trt: bool = True,
    enforce_safety_on_golden: bool = False,
) -> TrtExportReport:
    """Compile and export a TensorPlay embodied module directly to TensorRT AOT.

    Bypasses ONNX entirely via ``tensorplay-tensorrt``: writes
    ``policy.engine`` + ``policy.engine.json`` + ``verification_bundle.json`` +
    ``bundle_manifest.json`` and optionally verifies numerical consistency with
    :func:`tensorplay_tensorrt.load_runner`.
    """
    try:
        from tensorplay_tensorrt import load_runner
    except ImportError as exc:
        raise EmbodiedExportError(
            "export_embodied_trt_engine requires tensorplay-tensorrt"
        ) from exc

    norm_stats.validate()
    if safety_envelope is not None:
        safety_envelope.validate()
    if not example_inputs:
        raise EmbodiedConfigError("example_inputs must be non-empty")

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    engine_base = out_root / "policy.engine"
    verification_path = out_root / "verification_bundle.json"
    manifest_path = out_root / "bundle_manifest.json"

    acc = tp.accelerator.current_accelerator(check_available=True)
    device = acc.type if acc is not None else "cpu"
    export_mod = module.eval().to(device)
    input_names = list(example_inputs.keys())
    input_tensors = tuple(
        example_inputs[k].detach().float().to(device) for k in input_names
    )
    input_shapes = {k: [int(d) for d in example_inputs[k].shape] for k in input_names}

    # Record eager golden vectors on the target device first.
    probe_inputs = _make_sample_inputs(example_inputs, num_samples=num_golden_samples)
    golden_samples: list[GoldenIOSample] = []
    output_shape: list[int] = []
    with tp.inference_mode():
        for idx, inp_map in enumerate(probe_inputs):
            args = tuple(inp_map[k].to(device) for k in input_names)
            out_t = export_mod(*args).detach().float().cpu()
            if idx == 0:
                output_shape = [int(d) for d in out_t.shape]
            golden_samples.append(
                GoldenIOSample(
                    sample_id=f"golden_{idx}",
                    inputs={
                        k: tuple(float(x) for x in inp_map[k].reshape(-1).tolist())
                        for k in input_names
                    },
                    expected_output=tuple(float(x) for x in out_t.reshape(-1).tolist()),
                    max_abs_tol=float(golden_tol),
                )
            )

    from tensorplay.export import export as tp_export
    from tensorplay_tensorrt.runtime import build_engine
    from tensorplay_tensorrt.runtime.runner import Runner
    from tensorplay_tensorrt.settings import CompilationSettings

    # Export with frozen weights so policy.engine is a standalone, single-input
    # AOT binary ready for edge deployment (zero separate weight files needed).
    ep = tp_export(export_mod.to("cpu").eval(), *(t.detach().float().cpu() for t in input_tensors))
    orig_gm = ep.graph_module
    # Replace lifted parameter/buffer placeholders with contiguous numpy arrays
    # so tensorplay-tensorrt bakes them directly as TRT constant layers.
    state = dict(ep.state_dict) if hasattr(ep, "state_dict") else {}
    from tensorplay.graph import Graph, GraphModule

    sig_inputs = list(getattr(getattr(ep, "graph_signature", None), "inputs_to_parameters", {}).keys())
    sig_bufs = list(getattr(getattr(ep, "graph_signature", None), "inputs_to_buffers", {}).keys())
    lifted_map: dict[str, np.ndarray] = {}
    gs = getattr(ep, "graph_signature", None)
    if gs is not None:
        for ph_name, param_name in getattr(gs, "inputs_to_parameters", {}).items():
            if param_name in state:
                lifted_map[ph_name] = np.ascontiguousarray(
                    state[param_name].detach().float().cpu().numpy()
                )
        for ph_name, buf_name in getattr(gs, "inputs_to_buffers", {}).items():
            if buf_name in state:
                lifted_map[ph_name] = np.ascontiguousarray(
                    state[buf_name].detach().float().cpu().numpy()
                )

    def _replace_refs(val: Any, mapping: Mapping[str, Any]) -> Any:
        if isinstance(val, list):
            return [_replace_refs(x, mapping) for x in val]
        if isinstance(val, tuple):
            return tuple(_replace_refs(x, mapping) for x in val)
        if hasattr(val, "op") and hasattr(val, "name"):
            return mapping.get(val.name, val)
        return val

    # If lifted weights are present, fold them directly into the graph as numpy
    # constants; otherwise compile the original GraphModule directly.
    if lifted_map:
        frozen_g = Graph()
        env_map: dict[str, Any] = {}
        user_samples: list[tp.Tensor] = []
        sample_idx = 0
        for node in orig_gm.graph.nodes:
            if node.op == "placeholder":
                if node.name in lifted_map:
                    env_map[node.name] = lifted_map[node.name]
                else:
                    env_map[node.name] = frozen_g.placeholder(input_names[sample_idx])
                    user_samples.append(input_tensors[sample_idx])
                    sample_idx += 1
            elif node.op == "call_function":
                args = tuple(_replace_refs(a, env_map) for a in node.args)
                kwargs = {k: _replace_refs(v, env_map) for k, v in node.kwargs.items()}
                env_map[node.name] = frozen_g.call_function(node.target, args, kwargs)
            elif node.op == "call_method":
                args = tuple(_replace_refs(a, env_map) for a in node.args)
                kwargs = {k: _replace_refs(v, env_map) for k, v in node.kwargs.items()}
                env_map[node.name] = frozen_g.call_method(node.target, args, kwargs)
            elif node.op == "output":
                frozen_g.output(_replace_refs(node.args[0], env_map))
        compile_gm = GraphModule({}, frozen_g)
        compile_inputs = user_samples
    else:
        compile_gm = orig_gm
        compile_inputs = list(input_tensors)

    settings = CompilationSettings(
        precision=precision,
        cuda_graph=cuda_graph,
        fallback_backend=fallback_backend,
        pass_through_build_failures=True,
        cache_dir=str(out_root / ".trt_cache"),
        dynamic_shapes=dict(dynamic_shapes) if dynamic_shapes is not None else None,
    )
    plan = build_engine(compile_gm, compile_inputs, settings)
    runner = Runner(plan, settings)
    eng_path_str, meta_path_str = runner.save(str(engine_base))
    eng_path = Path(eng_path_str)
    meta_path = Path(meta_path_str)
    eng_sha = _sha256_file(eng_path)
    param_digest = compute_module_parameter_digest(export_mod)

    bundle = DeploymentVerificationBundle(
        model_type=model_type,
        embodiment_id=embodiment_id,
        parameter_digest=param_digest,
        norm_stats=norm_stats,
        golden_samples=tuple(golden_samples),
        safety_envelope=safety_envelope,
        control_hz=float(control_hz),
    )
    bundle_digest = bundle.digest()
    verification_path.write_text(
        json.dumps(bundle.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest = {
        "format": "megainfer-embodied-trt-bundle-v1",
        "embodiment_id": embodiment_id,
        "model_type": model_type,
        "control_hz": float(control_hz),
        "precision": precision,
        "engine_file": eng_path.name,
        "engine_meta_file": meta_path.name,
        "engine_sha256": eng_sha,
        "verification_file": verification_path.name,
        "bundle_digest": bundle_digest,
        "parameter_digest": param_digest,
        "norm_digest": norm_stats.digest(),
        "input_names": input_names,
        "input_shapes": input_shapes,
        "output_name": "output",
        "output_shape": output_shape,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    trt_verified = False
    max_err = 0.0
    if verify_trt:
        ok, errs, max_err = verify_embodied_bundle_trt(
            out_root, enforce_safety=enforce_safety_on_golden
        )
        if not ok:
            raise EmbodiedExportError(
                f"TensorRT verification gate failed for {eng_path}: {'; '.join(errs)}"
            )
        trt_verified = True

    return TrtExportReport(
        bundle_dir=out_root,
        engine_path=eng_path,
        engine_meta_path=meta_path,
        manifest_path=manifest_path,
        verification_path=verification_path,
        precision=precision,
        engine_sha256=eng_sha,
        bundle_digest=bundle_digest,
        trt_verified=trt_verified,
        max_abs_err=max_err,
    )


def verify_embodied_bundle_trt(
    bundle_dir: str | Path,
    *,
    enforce_safety: bool = False,
) -> tuple[bool, list[str], float]:
    """Pre-flight integrity & TensorRT AOT numerical verification gate."""
    try:
        from tensorplay_tensorrt import load_runner
    except ImportError:
        return False, ["tensorplay-tensorrt not installed"], float("inf")

    root = Path(bundle_dir)
    manifest_path = root / "bundle_manifest.json"
    if not manifest_path.is_file():
        return False, ["missing bundle_manifest.json"], float("inf")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    eng_path = root / str(manifest["engine_file"])
    verification_path = root / str(manifest["verification_file"])
    if not eng_path.is_file() or not verification_path.is_file():
        return False, ["missing policy.engine or verification_bundle.json"], float("inf")
    actual_sha = _sha256_file(eng_path)
    if actual_sha != str(manifest["engine_sha256"]):
        return (
            False,
            [f"engine_sha256 mismatch: expected {manifest['engine_sha256']}, got {actual_sha}"],
            float("inf"),
        )
    bundle = DeploymentVerificationBundle.from_dict(
        json.loads(verification_path.read_text(encoding="utf-8"))
    )
    if bundle.digest() != str(manifest["bundle_digest"]):
        return False, ["manifest bundle_digest mismatch"], float("inf")

    runner = load_runner(str(eng_path))
    input_shapes = manifest["input_shapes"]
    observed_max = 0.0

    def _predict(flat_inputs: Mapping[str, Sequence[float]]) -> tuple[float, ...]:
        args = [
            tp.from_numpy(
                np.asarray(flat_inputs[name], dtype=np.float32).reshape(
                    input_shapes[name]
                )
            ).to("cuda")
            for name in manifest["input_names"]
        ]
        out = runner(*args).detach().float().cpu()
        return tuple(float(x) for x in out.reshape(-1).tolist())

    ok, errs = bundle.verify_bundle(_predict, enforce_safety=enforce_safety)
    if ok:
        for s in bundle.golden_samples:
            got = _predict(s.inputs)
            err = max(abs(a - b) for a, b in zip(got, s.expected_output))
            observed_max = max(observed_max, err)
    return ok, errs, observed_max


__all__ = [
    "DeployableJEPAStep",
    "DeployableLocomotionActor",
    "EmbodiedExportError",
    "ExportedBundleReport",
    "TrtExportReport",
    "compute_module_parameter_digest",
    "export_embodied_bundle",
    "export_embodied_trt_engine",
    "verify_embodied_bundle_onnx",
    "verify_embodied_bundle_trt",
]
