# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Hardware-grade deployment tests: TensorPlay -> ONNX -> ORT verification + C++17 MGEM edge codec."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
import tensorplay as tp

from mega_spec import (
    ActionSafetyEnvelope,
    EmbodiedPolicyFrame,
    EmbodimentNormStats,
    JEPAGeometry,
    LocomotionPolicyGeometry,
)
from mega_models.embodied.modules import (
    ActionConditionedJEPA,
    AsymmetricActorCritic,
)
from megainfer_recipes.embodied.runtime import PolicyStreamCodec
from megainfer_recipes.embodied.export import (
    DeployableJEPAStep,
    DeployableLocomotionActor,
    export_embodied_bundle,
    verify_embodied_bundle_onnx,
)


def test_go2_locomotion_actor_onnx_export_ort_verify_and_tamper_gate(tmp_path: Path) -> None:
    """Export Go2 12-DoF AsymmetricActorCritic (with frozen obs norm) -> ONNX -> ORT check."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    geom = LocomotionPolicyGeometry(
        actor_obs_dim=45,
        critic_obs_dim=96,
        action_dim=12,
        actor_hidden_dims=(64, 32),
        critic_hidden_dims=(64, 32),
        activation="elu",
        control_hz=50.0,
        embodiment_id="unitree_go2",
    )
    policy = AsymmetricActorCritic(geom, device="cpu", dtype=tp.float32)
    # Populate running Welford obs statistics so frozen affine norm is non-trivial
    policy.update_normalization(tp.randn((64, 45), dtype=tp.float32) * 2.0 + 0.5)
    assert policy.actor_obs_norm is not None
    norm_stats = policy.actor_obs_norm.export_state_stats("unitree_go2", action_dim=12)

    actor_deploy = DeployableLocomotionActor(policy)
    safety = ActionSafetyEnvelope(
        min_values=(-3.0,) * 12,
        max_values=(3.0,) * 12,
        max_delta_per_step=(0.5,) * 12,
    )

    bundle_dir = tmp_path / "go2_policy_bundle"
    report = export_embodied_bundle(
        actor_deploy,
        {"actor_obs": tp.randn((1, 45), dtype=tp.float32)},
        bundle_dir,
        embodiment_id="unitree_go2",
        model_type="locomotion_ac",
        norm_stats=norm_stats,
        safety_envelope=safety,
        control_hz=50.0,
        num_golden_samples=4,
        golden_tol=1e-4,
        verify_ort=True,
    )
    assert report.ort_verified is True
    assert report.max_abs_err < 1e-4
    assert report.onnx_path.is_file()
    assert report.verification_path.is_file()
    assert report.manifest_path.is_file()

    ok, errs = verify_embodied_bundle_onnx(bundle_dir)
    assert ok is True and errs == []

    # Verify tampering policy.onnx fails the pre-flight SHA-256 gate
    raw = report.onnx_path.read_bytes()
    report.onnx_path.write_bytes(raw + b"\x00")
    ok_bad, errs_bad = verify_embodied_bundle_onnx(bundle_dir)
    assert ok_bad is False and any("onnx_sha256 mismatch" in e for e in errs_bad)


def test_action_conditioned_jepa_1nfe_onnx_export_and_ort_check(tmp_path: Path) -> None:
    """Export 1-NFE Action-Conditioned JEPA latent world model -> ONNX -> ORT verification."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    jepa_cfg = JEPAGeometry(
        latent_dim=16,
        action_dim=4,
        state_dim=0,
        predictor_dim=32,
        predictor_layers=2,
        predictor_heads=4,
        tokens_per_frame=4,
        context_frames=2,
    )
    jepa = ActionConditionedJEPA(jepa_cfg, device="cpu", dtype=tp.float32)
    deploy_jepa = DeployableJEPAStep(jepa)
    norm_stats = EmbodimentNormStats(
        embodiment_id="unitree_go2",
        mode="mean_std",
        action_mean=(0.0,) * 4,
        action_std=(1.0,) * 4,
    )

    report = export_embodied_bundle(
        deploy_jepa,
        {
            "z_seq": tp.randn((1, 2, 4, 16), dtype=tp.float32),
            "actions": tp.randn((1, 2, 4), dtype=tp.float32),
        },
        tmp_path / "jepa_bundle",
        embodiment_id="unitree_go2",
        model_type="jepa_ac",
        norm_stats=norm_stats,
        control_hz=20.0,
        num_golden_samples=3,
        golden_tol=1e-4,
        verify_ort=True,
    )
    assert report.ort_verified is True
    assert report.max_abs_err < 1e-4


def test_cpp17_mgem_codec_cross_language_roundtrip_and_safety_guard(tmp_path: Path) -> None:
    """Compile C++17 mgem_codec.h and verify Python -> C++ MGEM decoding + safety + watchdog."""
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("no C++17 compiler available")

    header_dir = Path(__file__).resolve().parents[1] / "src" / "megainfer" / "runtime" / "csrc"
    assert (header_dir / "mgem_codec.h").is_file()

    frame = EmbodiedPolicyFrame(
        embodiment_id="unitree_go2",
        obs_ts_ns=1_000_000_000,
        infer_done_ts_ns=1_012_000_000,
        policy_version=19,
        chunk_horizon=2,
        action_dim=4,
        actions=((0.15, -0.25, 2.5, -0.1), (0.2, 0.3, -0.4, 0.5)),
        frozen_prefix_steps=1,
        safety_epoch=3,
        source="policy",
        norm_digest="b" * 64,
    )
    wire_path = tmp_path / "frame.mgem"
    wire_path.write_bytes(PolicyStreamCodec.encode(frame))

    cpp_src = tmp_path / "test_mgem.cpp"
    cpp_src.write_text(
        r"""
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>
#include "mgem_codec.h"

int main(int argc, char** argv) {
  assert(argc == 2);
  std::ifstream ifs(argv[1], std::ios::binary);
  std::vector<uint8_t> buf((std::istreambuf_iterator<char>(ifs)), {});

  mgem::PolicyFrame f;
  std::string err;
  bool ok = mgem::decode_frame(buf.data(), buf.size(), f, &err);
  if (!ok) {
    std::cerr << "decode failed: " << err << "\n";
    return 1;
  }
  assert(f.embodiment_id == "unitree_go2");
  assert(f.obs_ts_ns == 1000000000LL);
  assert(f.infer_done_ts_ns == 1012000000LL);
  assert(f.policy_version == 19);
  assert(f.chunk_horizon == 2);
  assert(f.action_dim == 4);
  assert(f.frozen_prefix_steps == 1);
  assert(f.safety_epoch == 3);
  assert(f.norm_digest == std::string(64, 'b'));
  assert(std::fabs(f.step_ptr(0)[0] - 0.15f) < 1e-5f);
  assert(std::fabs(f.step_ptr(0)[2] - 2.5f) < 1e-5f);
  assert(std::fabs(f.step_ptr(1)[3] - 0.5f) < 1e-5f);

  mgem::ActionSafetyGuard guard(
      {-1.0f, -1.0f, -1.0f, -1.0f},
      {1.0f, 1.0f, 1.0f, 1.0f},
      {0.2f, 0.2f, 0.2f, 0.2f},
      100000000LL /* 100ms watchdog */);
  guard.set_safety_epoch(3);
  guard.set_expected_norm_digest(std::string(64, 'b'));

  std::string reason;
  assert(guard.accept_frame(f, 1050000000LL, &reason));
  assert(!guard.accept_frame(f, 1200000000LL, &reason));  // stale > 100ms
  guard.set_safety_epoch(4);
  assert(!guard.accept_frame(f, 1050000000LL, &reason));  // wrong safety_epoch

  // Step 0 action (0.15, -0.25, 2.5, -0.1) clamped from 0.0 by slew limit 0.2
  auto safe0 = guard.sanitize(f.step_ptr(0), 4);
  assert(std::fabs(safe0[0] - 0.15f) < 1e-5f);
  assert(std::fabs(safe0[1] - (-0.2f)) < 1e-5f);
  assert(std::fabs(safe0[2] - 0.2f) < 1e-5f);
  assert(std::fabs(safe0[3] - (-0.1f)) < 1e-5f);

  // Watchdog decay shrinks action smoothly toward safe zero
  auto decayed = guard.watchdog_decay(0.5f);
  assert(std::fabs(decayed[2] - 0.1f) < 1e-5f);
  return 0;
}
""",
        encoding="utf-8",
    )

    bin_path = tmp_path / "test_mgem"
    compile_res = subprocess.run(
        [cxx, "-std=c++17", "-Wall", "-Wextra", f"-I{header_dir}", str(cpp_src), "-o", str(bin_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert compile_res.returncode == 0, compile_res.stderr

    run_res = subprocess.run([str(bin_path), str(wire_path)], capture_output=True, text=True, check=False)
    assert run_res.returncode == 0, run_res.stderr
