# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Embodied AI (dual-system VLA runtime, ONNX/TensorRT edge export) recipes."""

from megainfer_recipes.embodied.export import (
    DeployableJEPAStep,
    DeployableLocomotionActor,
    EmbodiedExportError,
    ExportedBundleReport,
    TrtExportReport,
    compute_module_parameter_digest,
    export_embodied_bundle,
    export_embodied_trt_engine,
    verify_embodied_bundle_onnx,
    verify_embodied_bundle_trt,
)
from megainfer_recipes.embodied.runtime import (
    DualSystemPolicyRuntime,
    DualSystemRuntimeConfig,
    PolicyStreamCodec,
    PolicyStreamError,
)

__all__ = [
    "DeployableJEPAStep",
    "DeployableLocomotionActor",
    "DualSystemPolicyRuntime",
    "DualSystemRuntimeConfig",
    "EmbodiedExportError",
    "ExportedBundleReport",
    "PolicyStreamCodec",
    "PolicyStreamError",
    "TrtExportReport",
    "compute_module_parameter_digest",
    "export_embodied_bundle",
    "export_embodied_trt_engine",
    "verify_embodied_bundle_onnx",
    "verify_embodied_bundle_trt",
]
