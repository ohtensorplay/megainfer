# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Smoke tests for isolated megainfer_recipes domain packs."""

from __future__ import annotations

import tensorplay as tp


def test_diffusion_recipe_smoke() -> None:
    from mega_models.diffusion import UniversalDiTModel
    from mega_spec.diffusion import DiTGeometry
    from megainfer_recipes.diffusion import DiffusionEngine, DiffusionGenerationRequest

    model = UniversalDiTModel(
        DiTGeometry(
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            in_channels=8,
            out_channels=8,
            cond_dim=16,
        ),
        device="cpu",
        dtype=tp.float32,
    )
    engine = DiffusionEngine(model)
    res = engine.generate_latents(DiffusionGenerationRequest(shape=(1, 4, 8), num_steps=2))
    assert tuple(res.latents.shape) == (1, 4, 8)
    assert res.total_steps == 2


def test_embodied_physics_cua_recipes_import() -> None:
    from megainfer_recipes.cua import CUARuntimeConfig, CUARuntimeSession, VisualContextWindow
    from megainfer_recipes.embodied import (
        DeployableJEPAStep,
        DeployableLocomotionActor,
        DualSystemPolicyRuntime,
        export_embodied_bundle,
        export_embodied_trt_engine,
    )
    from megainfer_recipes.physics import FieldStreamCodec, PhysicsFieldRuntime

    assert DualSystemPolicyRuntime is not None
    assert DeployableLocomotionActor is not None
    assert DeployableJEPAStep is not None
    assert callable(export_embodied_bundle)
    assert callable(export_embodied_trt_engine)
    assert PhysicsFieldRuntime is not None
    assert FieldStreamCodec is not None
    assert CUARuntimeSession is not None
    assert CUARuntimeConfig is not None
    assert VisualContextWindow is not None
