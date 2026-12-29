# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Offline kernel verification, manifest pinning, and evidence-lock checks.

Connects Agent-driven offline kernel search to MegaInfer's Kern-style
``manifest.json`` + ``kernels/`` packaging without introducing any online
autotuning or search into production cold-start or request hot paths.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import shutil
import time
from typing import Any, Callable, Mapping, Sequence

from tp_observability.search import (
    EvidenceError,
    EvidenceLedger,
    EvidenceLockEntry,
    HardwareTarget,
    OptimizationEvidenceLock,
    PinnedArtifact,
    SearchSpaceSpec,
    TrialEvidence,
    VerificationGate,
    sha256_file,
)
from megainfer.manifest.schema import (
    MANIFEST_FILENAME,
    KernelArtifactDecl,
    ManifestError,
    ModelPackageManifest,
    ProgramCall,
    ProgramDecl,
)
from megainfer.manifest.verify import (
    ManifestVerificationReport,
    verify_manifest_package,
)


def _load_callable_from_file(path: Path, entrypoint: str) -> Callable[..., Any]:
    spec = importlib.util.spec_from_file_location(
        f"megainfer._candidate_kernel_{path.stem}",
        path,
    )
    if spec is None or spec.loader is None:
        raise ManifestError(f"cannot import candidate kernel from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, entrypoint, None)
    if not callable(fn):
        raise ManifestError(
            f"candidate kernel {path} has no callable entrypoint {entrypoint!r}"
        )
    return fn


def _flatten_floats(tensor: Any) -> list[float]:
    if hasattr(tensor, "detach"):
        tensor = tensor.detach()
    if hasattr(tensor, "to"):
        tensor = tensor.to("cpu")
    if hasattr(tensor, "flatten"):
        tensor = tensor.flatten()
    if hasattr(tensor, "tolist"):
        raw = tensor.tolist()
    else:
        raw = list(tensor)
    if isinstance(raw, (int, float)):
        return [float(raw)]
    return [float(v) for v in raw]


def _numeric_metrics(reference: Any, candidate: Any) -> dict[str, Any]:
    ref_vals = _flatten_floats(reference)
    cand_vals = _flatten_floats(candidate)
    if len(ref_vals) != len(cand_vals):
        return {
            "finite": False,
            "max_abs_diff": float("inf"),
            "max_rel_diff": float("inf"),
            "cosine_sim": 0.0,
        }
    if not all(math.isfinite(v) for v in cand_vals):
        return {
            "finite": False,
            "max_abs_diff": float("inf"),
            "max_rel_diff": float("inf"),
            "cosine_sim": 0.0,
        }
    max_abs = 0.0
    max_rel = 0.0
    dot = 0.0
    norm_r = 0.0
    norm_c = 0.0
    for r, c in zip(ref_vals, cand_vals, strict=True):
        diff = abs(r - c)
        if diff > max_abs:
            max_abs = diff
        rel = diff / max(abs(r), 1e-6)
        if rel > max_rel:
            max_rel = rel
        dot += r * c
        norm_r += r * r
        norm_c += c * c
    denom = math.sqrt(norm_r) * math.sqrt(norm_c)
    cosine = 1.0 if denom == 0.0 and max_abs == 0.0 else (dot / denom if denom > 0 else 0.0)
    return {
        "finite": True,
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "cosine_sim": cosine,
    }


def _median_latency_ms(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    warmup: int = 2,
    repeats: int = 5,
    sync_fn: Callable[[], None] | None = None,
) -> tuple[Any, float]:
    out = None
    for _ in range(max(warmup, 0)):
        out = fn(*args, **kwargs)
        if sync_fn is not None:
            sync_fn()
    samples: list[float] = []
    for _ in range(max(repeats, 1)):
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        if sync_fn is not None:
            sync_fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    return out, samples[len(samples) // 2]


def benchmark_kernel_candidate(
    *,
    candidate_id: str,
    kernel_name: str,
    source_file: str | Path,
    reference_fn: Callable[..., Any],
    inputs: Sequence[Any],
    space: SearchSpaceSpec,
    hardware: HardwareTarget,
    model_digest: str,
    workload_signature: str,
    gate: VerificationGate,
    entrypoint: str = "run",
    target: str = "portable",
    params: Mapping[str, Any] | None = None,
    kwargs: Mapping[str, Any] | None = None,
    warmup: int = 2,
    repeats: int = 5,
    sync_fn: Callable[[], None] | None = None,
    proposer: str = "agent",
    parent_id: str = "",
    rationale: str = "",
    ledger: EvidenceLedger | None = None,
) -> tuple[TrialEvidence, PinnedArtifact]:
    """Black-box verify and time a candidate kernel file against a reference."""

    src_path = Path(source_file)
    digest = sha256_file(src_path)
    pinned = PinnedArtifact(
        name=kernel_name,
        path=f"kernels/{src_path.name}",
        sha256=digest,
        target=target,
        entrypoint=entrypoint,
    )

    in_args = tuple(inputs)
    in_kwargs = dict(kwargs or {})
    ref_out, ref_ms = _median_latency_ms(
        reference_fn, in_args, in_kwargs, warmup=warmup, repeats=repeats, sync_fn=sync_fn
    )
    cand_fn = _load_callable_from_file(src_path, entrypoint)
    cand_out, cand_ms = _median_latency_ms(
        cand_fn, in_args, in_kwargs, warmup=warmup, repeats=repeats, sync_fn=sync_fn
    )

    metrics = _numeric_metrics(ref_out, cand_out)
    speedup = (ref_ms / cand_ms) if cand_ms > 0.0 else 0.0
    observations = {
        **metrics,
        "latency_ms": cand_ms,
        "reference_latency_ms": ref_ms,
        "speedup_vs_baseline": speedup,
    }
    passed, checks = gate.evaluate(observations, is_baseline=(proposer == "baseline"))

    trial = TrialEvidence.create(
        candidate_id=candidate_id,
        parent_id=parent_id,
        target_kind=space.target_kind,
        space_digest=space.space_digest,
        hardware_fingerprint=hardware.fingerprint,
        model_digest=model_digest,
        workload_signature=workload_signature,
        proposer=proposer,
        params=dict(params or {"kernel": kernel_name, "entrypoint": entrypoint}),
        pinned_artifacts=(pinned,),
        gates=checks,
        passed=passed,
        metrics={
            "cosine_sim": float(metrics["cosine_sim"]),
            "latency_ms": float(cand_ms),
            "max_abs_diff": float(metrics["max_abs_diff"]) if metrics["finite"] else 1e9,
            "reference_latency_ms": float(ref_ms),
        },
        primary_metric=space.primary_metric,
        direction=space.direction,
        speedup_vs_baseline=speedup,
        rationale=rationale,
    )
    if ledger is not None:
        ledger.append(trial)
    return trial, pinned


def _wire_post_norm_kernel(
    programs: tuple[ProgramDecl, ...],
    kernel_name: str,
) -> tuple[ProgramDecl, ...]:
    updated: list[ProgramDecl] = []
    for prog in programs:
        calls = list(prog.calls)
        already = any(
            c.op == "custom_kernel" and c.kernel == kernel_name for c in calls
        )
        if not already:
            insert_at = next(
                (i for i, c in enumerate(calls) if c.op == "sample_gather"),
                len(calls),
            )
            buf = calls[insert_at].inputs[0] if insert_at < len(calls) and calls[insert_at].inputs else "hidden"
            calls.insert(
                insert_at,
                ProgramCall(
                    op="custom_kernel",
                    inputs=(buf,),
                    outputs=(buf,),
                    kernel=kernel_name,
                ),
            )
        updated.append(
            ProgramDecl(
                name=prog.name,
                inputs=prog.inputs,
                outputs=prog.outputs,
                calls=tuple(calls),
            )
        )
    return tuple(updated)


def promote_kernel_to_manifest(
    package_path: str | Path,
    *,
    kernel_name: str,
    source_file: str | Path,
    entrypoint: str = "run",
    target: str = "portable",
    wire_post_norm: bool = False,
    evidence_lock_path: str | Path | None = None,
    winner_trial: TrialEvidence | None = None,
    baseline_trial: TrialEvidence | None = None,
    check_weights: bool = False,
) -> tuple[ModelPackageManifest, ManifestVerificationReport, OptimizationEvidenceLock | None]:
    """Copy a verified kernel into ``kernels/``, re-seal ``manifest.json``, and optionally lock."""

    pkg_path = Path(package_path)
    pkg_dir = pkg_path.parent if pkg_path.is_file() else pkg_path
    manifest_file = pkg_dir / MANIFEST_FILENAME
    manifest = ModelPackageManifest.load(manifest_file)

    src = Path(source_file)
    if not src.is_file():
        raise ManifestError(f"kernel source file not found: {src}")

    kernels_dir = pkg_dir / "kernels"
    kernels_dir.mkdir(parents=True, exist_ok=True)
    dst = kernels_dir / src.name
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)

    rel_path = f"kernels/{dst.name}"
    digest = sha256_file(dst)
    new_decl = KernelArtifactDecl(
        name=kernel_name,
        path=rel_path,
        sha256=digest,
        target=target,
        entrypoint=entrypoint,
    )
    existing = [k for k in manifest.kernels if k.name != kernel_name]
    existing.append(new_decl)

    programs = (
        _wire_post_norm_kernel(manifest.programs, kernel_name)
        if wire_post_norm
        else manifest.programs
    )
    sealed = ModelPackageManifest.create(
        metadata=manifest.metadata,
        weights=manifest.weights,
        states=manifest.states,
        buffers=manifest.buffers,
        programs=programs,
        kernels=tuple(existing),
        parallelism=manifest.parallelism,
    )
    sealed.save(manifest_file)
    _, report = verify_manifest_package(pkg_dir, check_weights=check_weights)

    lock: OptimizationEvidenceLock | None = None
    if evidence_lock_path is not None:
        lock_file = Path(evidence_lock_path)
        if winner_trial is None:
            raise ManifestError("winner_trial is required when updating evidence_lock_path")
        entry = EvidenceLockEntry.from_trials(winner_trial, baseline_trial)
        if lock_file.is_file():
            lock = OptimizationEvidenceLock.load(lock_file, verify=True).upsert(entry)
        else:
            lock = OptimizationEvidenceLock.create([entry])
        lock.verify(base_dir=pkg_dir)
        lock.save(lock_file)

    return sealed, report, lock


def verify_package_with_lock(
    package_path: str | Path,
    lock_path: str | Path,
    *,
    check_weights: bool = True,
) -> tuple[ManifestVerificationReport, OptimizationEvidenceLock]:
    """Cold GPU-free verification that manifest + evidence lock + kernels agree."""

    pkg_path = Path(package_path)
    pkg_dir = pkg_path.parent if pkg_path.is_file() else pkg_path
    manifest, report = verify_manifest_package(pkg_dir, check_weights=check_weights)
    lock = OptimizationEvidenceLock.load(lock_path, verify=True, base_dir=pkg_dir)

    manifest_kernels = {k.name: k for k in manifest.kernels}
    for entry in lock.entries:
        for art in entry.pinned_artifacts:
            declared = manifest_kernels.get(art.name)
            if declared is None:
                raise EvidenceError(
                    f"evidence lock references kernel {art.name!r} absent from manifest.json"
                )
            if declared.sha256 != art.sha256 or declared.path != art.path:
                raise EvidenceError(
                    f"manifest/lock kernel mismatch for {art.name!r}: "
                    f"manifest=({declared.path}, {declared.sha256[:12]}) vs "
                    f"lock=({art.path}, {art.sha256[:12]})"
                )
    return report, lock


__all__ = [
    "benchmark_kernel_candidate",
    "promote_kernel_to_manifest",
    "verify_package_with_lock",
]
