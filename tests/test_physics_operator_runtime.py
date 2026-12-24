# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for MegaInfer continuous-field physics contracts, modules, and runtime."""

from __future__ import annotations

import pytest
import tensorplay as tp

from megainfer.contracts import (
    NeuralOperatorGeometry,
    PhysicalFieldSpec,
    PhysicsFieldFrame,
    PhysicsGoldenSample,
    PhysicsNormStats,
    PhysicsVerificationBundle,
    PhysicsWorldModelGeometry,
)
from megainfer.contracts.physics_modules import (
    PhysicsGroundedWorldModel,
    UniversalNeuralOperator,
)
from megainfer.runtime import (
    FieldStreamCodec,
    FieldStreamError,
    PhysicsFieldRuntime,
    PhysicsRuntimeConfig,
)


def test_physics_contracts_roundtrip_and_digest():
    geom = NeuralOperatorGeometry(
        coord_dim=3,
        in_channels=4,
        out_channels=3,
        hidden_dim=32,
        num_layers=2,
        num_heads=4,
        num_slices=8,
        geometry_kind="unstructured_mesh",
        use_physics_prompt=True,
        physics_prompt_dim=6,
        time_conditioned=True,
        model_type="transolver_pp",
    )
    assert NeuralOperatorGeometry.from_dict(geom.to_dict()) == geom

    stats = PhysicsNormStats(
        domain_id="car_aero",
        mode="mean_std",
        input_mean=(0.0, 1.0, 2.0, 3.0),
        input_std=(1.0, 2.0, 0.5, 1.0),
        output_mean=(100.0, 0.0, -5.0),
        output_std=(10.0, 2.0, 1.0),
    )
    rebuilt = PhysicsNormStats.from_dict(stats.to_dict())
    assert rebuilt.digest() == stats.digest()
    normed = stats.normalize_output((110.0, 4.0, -4.0))
    denormed = stats.denormalize_output(normed)
    assert pytest.approx(denormed, rel=1e-6) == (110.0, 4.0, -4.0)


def test_universal_neural_operator_forward_and_loss():
    if not hasattr(tp.nn.functional, "physics_attention"):
        pytest.skip("tensorplay.nn.functional.physics_attention not in installed wheel")
    tp.manual_seed(0)
    geom = NeuralOperatorGeometry(
        coord_dim=3,
        in_channels=4,
        out_channels=2,
        hidden_dim=32,
        num_layers=2,
        num_heads=4,
        num_slices=8,
        use_physics_prompt=True,
        physics_prompt_dim=5,
        time_conditioned=True,
    )
    model = UniversalNeuralOperator(geom)
    coords = tp.randn((2, 24, 3))
    feats = tp.randn((2, 24, 4))
    target = tp.randn((2, 24, 2))
    mask = tp.ones((2, 24))
    mask[1, 18:] = 0.0
    prompt = tp.randn((2, 5))
    t_val = tp.tensor([0.1, 0.5])

    loss = model.relative_l2_loss(
        coords, feats, target, point_mask=mask, physics_prompt=prompt, t=t_val
    )
    loss.backward()
    assert float(loss.item()) > 0.0
    assert any(p.grad is not None for p in model.parameters())


def test_physics_grounded_world_model_step():
    if not hasattr(tp.nn.functional, "physics_attention"):
        pytest.skip("tensorplay.nn.functional.physics_attention not in installed wheel")
    tp.manual_seed(1)
    wm_cfg = PhysicsWorldModelGeometry(
        operator=NeuralOperatorGeometry(
            coord_dim=3,
            in_channels=3,
            out_channels=3,
            hidden_dim=32,
            num_layers=2,
            num_heads=4,
            num_slices=8,
        ),
        action_dim=4,
        dt_default=0.05,
        residual_step=True,
        predict_reward=True,
        predict_done=True,
    )
    assert PhysicsWorldModelGeometry.from_dict(wm_cfg.to_dict()) == wm_cfg
    wm = PhysicsGroundedWorldModel(wm_cfg)
    coords = tp.randn((2, 20, 3))
    state = tp.randn((2, 20, 3))
    action = tp.randn((2, 4))
    out = wm.step_field(coords, state, action)
    assert out.next_field.shape == (2, 20, 3)
    assert out.delta_field.shape == (2, 20, 3)
    assert out.reward is not None and out.reward.shape == (2,)
    assert out.done_logits is not None and out.done_logits.shape == (2,)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_field_stream_codec_and_runtime_verification(dtype: str):
    if not hasattr(tp.nn.functional, "physics_attention"):
        pytest.skip("tensorplay.nn.functional.physics_attention not in installed wheel")
    tp.manual_seed(3)
    geom = NeuralOperatorGeometry(
        coord_dim=3,
        in_channels=2,
        out_channels=2,
        hidden_dim=16,
        num_layers=1,
        num_heads=4,
        num_slices=4,
    )
    model = UniversalNeuralOperator(geom)
    stats = PhysicsNormStats(
        domain_id="wing_mesh",
        input_mean=(0.0, 0.0),
        input_std=(1.0, 1.0),
        output_mean=(10.0, -2.0),
        output_std=(2.0, 0.5),
    )
    runtime = PhysicsFieldRuntime(
        model,
        norm_stats=stats,
        config=PhysicsRuntimeConfig(output_dtype=dtype, field_names=("pressure", "shear")),
        model_version=7,
    )

    coords = [(0.1 * i, 0.2 * i, 0.3 * i) for i in range(12)]
    feats = [(1.0, -0.5) for _ in range(12)]
    frame = runtime.predict_frame(coords, feats, geometry_id="wing_mesh")
    assert frame.model_version == 7
    assert frame.norm_digest == stats.digest()

    blob = FieldStreamCodec.encode(frame)
    decoded = FieldStreamCodec.decode(blob)
    assert decoded.geometry_id == "wing_mesh"
    assert decoded.num_points == 12
    assert decoded.field_names == ("pressure", "shear")
    assert decoded.dtype == dtype

    with pytest.raises(FieldStreamError):
        FieldStreamCodec.decode(b"BAD!" + blob[4:])

    # Verification bundle gate
    bundle = PhysicsVerificationBundle(
        model_type="transolver",
        domain_id="wing_mesh",
        parameter_digest="deadbeef",
        norm_stats=stats,
        field_spec=PhysicalFieldSpec(field_names=("pressure", "shear"), units=("Pa", "Pa")),
        golden_samples=(
            PhysicsGoldenSample(
                sample_id="s0",
                coords=frame.coords,
                features=tuple(tuple(r) for r in feats),
                expected_values=frame.values,
                max_rel_l2_tol=1e-5,
            ),
        ),
    )
    ok, failures = bundle.verify_fields(
        lambda c, f: runtime.predict_frame(c, f, geometry_id="wing_mesh").values
    )
    assert ok, failures
