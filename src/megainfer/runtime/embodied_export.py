# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Hardware-grade Embodied AI deployment exporter & ONNXRuntime parity gate.

Turns trained TensorPlay embodied models into tamper-evident, edge-ready bundles
(e.g. for Unitree Go2 aarch64 ONNXRuntime or Jetson Orin/Thor TensorRT):

* :class:`DeployableLocomotionActor`: strips the privileged critic from
  :class:`AsymmetricActorCritic` and freezes online :class:`EmpiricalNormalization`
  into inline ONNX-exportable affine ops (``50–500 Hz`` zero-Python execution).
* :class:`DeployableJEPAStep`: exports a 1-NFE :class:`ActionConditionedJEPA`
  step graph for edge latent MPC / counterfactual rollout.
* :func:`export_embodied_bundle`: runs ``tensorplay.onnx.export`` -> writes
  ``policy.onnx`` + ``parity_bundle.json`` + ``bundle_manifest.json`` -> locks
  weights, ``EmbodimentNormStats``, ``ActionSafetyEnvelope``, ``onnx_sha256``,
  and deterministic ``GoldenIOSample`` vectors -> verifies numerical parity in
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

from megainfer.contracts.digest import hash_named_tensor_bytes
from megainfer.contracts.embodied import (
    ActionSafetyEnvelope,
    DeploymentParityBundle,
    EmbodiedConfigError,
    EmbodimentNormStats,
    GoldenIOSample,
)
from megainfer.contracts.embodied_modules import (
    ActionConditionedJEPA,
    AsymmetricActorCritic,
)


class EmbodiedExportError(RuntimeError):
    """Raised when ONNX export or edge parity gating fails."""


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

        from megainfer.contracts.embodied_modules import _build_block_causal_mask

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
    parity_path: Path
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
    """Export a TensorPlay embodied module to ONNX + tamper-evident parity bundle.

    Produces three artifacts inside ``out_dir``:
    * ``policy.onnx`` — checked ONNX graph for aarch64 ONNXRuntime or TensorRT
    * ``parity_bundle.json`` — SHA-256 locked :class:`DeploymentParityBundle`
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
    parity_path = out_root / "parity_bundle.json"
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

    bundle = DeploymentParityBundle(
        model_type=model_type,
        embodiment_id=embodiment_id,
        parameter_digest=param_digest,
        norm_stats=norm_stats,
        golden_samples=tuple(golden_samples),
        safety_envelope=safety_envelope,
        control_hz=float(control_hz),
    )
    bundle_digest = bundle.digest()

    parity_path.write_text(
        json.dumps(bundle.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest = {
        "format": "megainfer-embodied-bundle-v1",
        "embodiment_id": embodiment_id,
        "model_type": model_type,
        "control_hz": float(control_hz),
        "onnx_file": onnx_path.name,
        "onnx_sha256": onnx_sha,
        "parity_file": parity_path.name,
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
        ok, errs, max_err = _run_ort_parity(
            out_root, enforce_safety=enforce_safety_on_golden
        )
        if not ok:
            raise EmbodiedExportError(
                f"ONNXRuntime parity gate failed for {onnx_path}: {'; '.join(errs)}"
            )
        ort_verified = True

    return ExportedBundleReport(
        bundle_dir=out_root,
        onnx_path=onnx_path,
        parity_path=parity_path,
        manifest_path=manifest_path,
        parameter_digest=param_digest,
        onnx_sha256=onnx_sha,
        bundle_digest=bundle_digest,
        ort_verified=ort_verified,
        max_abs_err=max_err,
    )


def _run_ort_parity(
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
    parity_path = bundle_dir / str(manifest["parity_file"])
    if not onnx_path.is_file() or not parity_path.is_file():
        return False, ["missing policy.onnx or parity_bundle.json"], float("inf")

    actual_sha = _sha256_file(onnx_path)
    if actual_sha != str(manifest["onnx_sha256"]):
        return (
            False,
            [f"onnx_sha256 mismatch: expected {manifest['onnx_sha256']}, got {actual_sha}"],
            float("inf"),
        )

    try:
        bundle = DeploymentParityBundle.from_dict(
            json.loads(parity_path.read_text(encoding="utf-8"))
        )
    except Exception as exc:
        return False, [f"parity bundle integrity failed: {exc}"], float("inf")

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

    ok, errs = bundle.verify_parity(_predict, enforce_safety=enforce_safety)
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
    """Pre-flight integrity & ONNXRuntime numerical parity gate for an exported bundle."""
    ok, errs, _ = _run_ort_parity(Path(bundle_dir), enforce_safety=enforce_safety)
    return ok, errs


__all__ = [
    "DeployableJEPAStep",
    "DeployableLocomotionActor",
    "EmbodiedExportError",
    "ExportedBundleReport",
    "compute_module_parameter_digest",
    "export_embodied_bundle",
    "verify_embodied_bundle_onnx",
]
