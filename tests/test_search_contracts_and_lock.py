# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for SSOT search contracts, offline kernel verification, and manifest pinning."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from megainfer.contracts.search import (
    EvidenceError,
    EvidenceLedger,
    HardwareTarget,
    SearchContractError,
    SearchDimension,
    SearchSpaceSpec,
    VerificationGate,
)
from megainfer.manifest import (
    benchmark_kernel_candidate,
    compile_hf_config_to_manifest,
    promote_kernel_to_manifest,
    verify_package_with_lock,
)
from megainfer.pack import main as pack_main


def _tiny_hf_config() -> dict[str, object]:
    return {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
    }


def test_search_contracts_are_pure_stdlib_gpu_free() -> None:
    code = (
        "import sys\n"
        "import megainfer.contracts.search as s\n"
        "for bad in ('tensorplay', 'triton', 'fastapi', 'megainfer.runtime', 'megainfer.kernels'):\n"
        "    assert bad not in sys.modules, f'leaked {bad}'\n"
        "hw = s.HardwareTarget(accelerator='cuda', device_name='RTX 5090', compute_capability='sm120')\n"
        "assert hw.fingerprint == 'cuda:sm120:rtx_5090:1'\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_search_space_validation_and_gate_evaluation() -> None:
    space = SearchSpaceSpec(
        name="demo_kernel_space",
        target_kind="inference_kernel",
        dimensions=(
            SearchDimension("block_m", "categorical", choices=(32, 64, 128), default=64),
            SearchDimension("use_fp8", "bool", default=False),
            SearchDimension("stages", "int_range", low=2, high=4, step=1, default=2),
        ),
        primary_metric="latency_ms",
        direction="minimize",
    )
    resolved = space.validate_params({"block_m": 128})
    assert resolved == {"block_m": 128, "stages": 2, "use_fp8": False}
    assert len(space.candidate_digest(resolved)) == 64

    with pytest.raises(SearchContractError):
        space.validate_params({"block_m": 999})

    gate = VerificationGate(max_abs_diff=1e-3, min_cosine=0.999, min_speedup_ratio=1.05)
    ok, checks = gate.evaluate(
        {"finite": True, "max_abs_diff": 5e-4, "cosine_sim": 0.9999, "speedup_vs_baseline": 1.2}
    )
    assert ok and all(c.passed for c in checks)

    ok_bad, checks_bad = gate.evaluate(
        {"finite": True, "max_abs_diff": 0.05, "cosine_sim": 0.9999, "speedup_vs_baseline": 1.2}
    )
    assert not ok_bad
    assert [c.name for c in checks_bad if not c.passed] == ["max_abs_diff"]


def test_offline_kernel_verify_promote_manifest_and_cli_lock(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    manifest = compile_hf_config_to_manifest(_tiny_hf_config(), dtype="float32")
    manifest.save(pkg / "manifest.json")

    good_kernel = tmp_path / "post_scale_good.py"
    good_kernel.write_text(
        "def run(x):\n    return [v * 1.0 for v in x]\n",
        encoding="utf-8",
    )
    bad_kernel = tmp_path / "post_scale_bad.py"
    bad_kernel.write_text(
        "def run(x):\n    return [v * 3.5 for v in x]\n",
        encoding="utf-8",
    )

    space = SearchSpaceSpec(
        name="post_norm_custom_kernel",
        target_kind="inference_kernel",
        dimensions=(SearchDimension("variant", "categorical", choices=("good", "bad"), default="good"),),
        primary_metric="latency_ms",
        direction="minimize",
    )
    hw = HardwareTarget(accelerator="cpu", device_name="ci", world_size=1)
    gate = VerificationGate(max_abs_diff=1e-5, min_cosine=0.9999)
    ledger = EvidenceLedger(tmp_path / "trials.jsonl")

    ref_fn = lambda xs: [v * 1.0 for v in xs]
    sample_in = ([0.5, -1.25, 2.0, 0.75],)

    bad_trial, _ = benchmark_kernel_candidate(
        candidate_id="cand-bad",
        kernel_name="post_scale",
        source_file=bad_kernel,
        reference_fn=ref_fn,
        inputs=sample_in,
        space=space,
        hardware=hw,
        model_digest=manifest.manifest_digest,
        workload_signature="decode_b1",
        gate=gate,
        params={"variant": "bad"},
        ledger=ledger,
    )
    assert not bad_trial.passed
    assert any(g.name == "max_abs_diff" and not g.passed for g in bad_trial.gates)

    good_trial, _ = benchmark_kernel_candidate(
        candidate_id="cand-good",
        kernel_name="post_scale",
        source_file=good_kernel,
        reference_fn=ref_fn,
        inputs=sample_in,
        space=space,
        hardware=hw,
        model_digest=manifest.manifest_digest,
        workload_signature="decode_b1",
        gate=gate,
        params={"variant": "good"},
        ledger=ledger,
    )
    assert good_trial.passed

    lock_path = tmp_path / "evidence.lock.json"
    sealed, report, lock = promote_kernel_to_manifest(
        pkg,
        kernel_name="post_scale",
        source_file=good_kernel,
        entrypoint="run",
        target="cpu",
        wire_post_norm=True,
        evidence_lock_path=lock_path,
        winner_trial=good_trial,
        check_weights=False,
    )
    assert report.ok
    assert report.num_kernels_verified == 1
    assert any(c.op == "custom_kernel" and c.kernel == "post_scale" for c in sealed.program("decode").calls)
    assert lock is not None

    verified_report, verified_lock = verify_package_with_lock(
        pkg, lock_path, check_weights=False
    )
    assert verified_report.ok
    assert verified_lock.lock_digest == lock.lock_digest

    # CLI verify-lock must pass cleanly
    assert pack_main(["verify-lock", str(lock_path), "--package", str(pkg), "--no-weight-check", "--json"]) == 0

    # Tampering with kernel file on disk breaks lock verification
    (pkg / "kernels" / good_kernel.name).write_text("def run(x):\n    return x\n", encoding="utf-8")
    with pytest.raises((EvidenceError, ValueError)):
        verify_package_with_lock(pkg, lock_path, check_weights=False)

    # Agent feedback summary exposes both winner and rejection diagnostics
    summary = ledger.summarize_for_agent()
    assert summary["admitted_trials"] == 1
    assert summary["rejected_trials"] == 1
    assert summary["best"]["candidate_id"] == "cand-good"
    assert summary["rejection_counts"]["max_abs_diff"] == 1


def test_engine_startup_enforces_evidence_lock_fail_closed(tmp_path: Path) -> None:
    from megainfer.runtime.engine import Engine, EngineConfig, EngineError

    pkg = tmp_path / "locked_pkg"
    pkg.mkdir()
    (pkg / "config.json").write_text(json.dumps(_tiny_hf_config()), encoding="utf-8")
    manifest = compile_hf_config_to_manifest(_tiny_hf_config(), dtype="float32")
    manifest.save(pkg / "manifest.json")

    good_kernel = tmp_path / "post_scale_ok.py"
    good_kernel.write_text("def run(x):\n    return [v * 1.0 for v in x]\n", encoding="utf-8")
    space = SearchSpaceSpec(
        name="post_norm_lock_space",
        target_kind="inference_kernel",
        dimensions=(SearchDimension("variant", "categorical", choices=("ok",), default="ok"),),
        primary_metric="latency_ms",
        direction="minimize",
    )
    winner_trial, _ = benchmark_kernel_candidate(
        candidate_id="cand-ok",
        kernel_name="post_scale",
        source_file=good_kernel,
        reference_fn=lambda xs: [v * 1.0 for v in xs],
        inputs=([0.5, -1.25],),
        space=space,
        hardware=HardwareTarget(accelerator="cpu", device_name="ci", world_size=1),
        model_digest=manifest.manifest_digest,
        workload_signature="decode_b1",
        gate=VerificationGate(max_abs_diff=1e-5, min_cosine=0.9999),
        params={"variant": "ok"},
    )
    lock_path = pkg / "evidence.lock.json"
    promote_kernel_to_manifest(
        pkg,
        kernel_name="post_scale",
        source_file=good_kernel,
        entrypoint="run",
        target="cpu",
        wire_post_norm=True,
        evidence_lock_path=lock_path,
        winner_trial=winner_trial,
        check_weights=False,
    )

    # Explicit missing lock path must fail closed.
    with pytest.raises(EngineError, match="evidence lock file not found"):
        Engine(
            EngineConfig(
                model_path=pkg,
                device="cpu",
                use_triton=False,
                enable_cuda_graph=False,
                evidence_lock_path=tmp_path / "missing.lock.json",
            )
        )

    # Tampered evidence.lock.json with auto-discovered pkg/evidence.lock.json must fail closed.
    tampered = json.loads(lock_path.read_text(encoding="utf-8"))
    tampered["lock_digest"] = "0" * 64
    lock_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(EngineError, match="evidence lock verification failed"):
        Engine(EngineConfig(model_path=pkg, device="cpu", use_triton=False, enable_cuda_graph=False))
