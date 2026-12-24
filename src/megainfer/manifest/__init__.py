"""Kern-style verifiable, model-agnostic package manifest and runtime.

Cold-path schema, verification, and compilation stay GPU-free (zero
``tensorplay`` import); :class:`ManifestModel` and :class:`ManifestRuntime`
are imported lazily on first access.
"""

from __future__ import annotations

import importlib

from megainfer.manifest.compiler import (
    compile_checkpoint_to_manifest,
    compile_hf_config_to_manifest,
    read_safetensors_shapes,
    try_compile_day0_manifest,
)
from megainfer.manifest.schema import (
    MANIFEST_FILENAME,
    MANIFEST_SCHEMA_VERSION,
    BufferDecl,
    KernelArtifactDecl,
    ManifestError,
    ManifestMetadata,
    ModelPackageManifest,
    ParallelismDecl,
    ProgramCall,
    ProgramDecl,
    ReadoutHeadDecl,
    StateDecl,
    WeightDecl,
    has_manifest,
    hash_file_sha256,
)
from megainfer.manifest.search_lock import (
    benchmark_kernel_candidate,
    promote_kernel_to_manifest,
    verify_package_with_lock,
)
from megainfer.manifest.verify import (
    ManifestVerificationReport,
    manifest_to_model_spec,
    verify_manifest,
    verify_manifest_package,
)

_LAZY_EXPORTS = {
    "CandidatePathSelector": ".dflash2",
    "DFlash2BlockPredictor": ".dflash2",
    "DFlash2Config": ".dflash2",
    "DSparkBlockPredictor": ".dspark",
    "GroupedDynamicCausalConv": ".dflash2",
    "ManifestModel": ".runtime",
    "ManifestMultiTokenPredictor": ".mtp",
    "ManifestRuntime": ".runtime",
}


def __getattr__(name: str):
    module = _LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(module, __name__), name)


__all__ = [
    "BufferDecl",
    "CandidatePathSelector",
    "DFlash2BlockPredictor",
    "DFlash2Config",
    "DSparkBlockPredictor",
    "GroupedDynamicCausalConv",
    "KernelArtifactDecl",
    "MANIFEST_FILENAME",
    "MANIFEST_SCHEMA_VERSION",
    "ManifestError",
    "ManifestMetadata",
    "ManifestModel",
    "ManifestMultiTokenPredictor",
    "ManifestRuntime",
    "ManifestVerificationReport",
    "ModelPackageManifest",
    "ParallelismDecl",
    "ProgramCall",
    "ProgramDecl",
    "ReadoutHeadDecl",
    "StateDecl",
    "WeightDecl",
    "benchmark_kernel_candidate",
    "compile_checkpoint_to_manifest",
    "compile_hf_config_to_manifest",
    "has_manifest",
    "hash_file_sha256",
    "manifest_to_model_spec",
    "promote_kernel_to_manifest",
    "read_safetensors_shapes",
    "try_compile_day0_manifest",
    "verify_manifest",
    "verify_manifest_package",
    "verify_package_with_lock",
]
