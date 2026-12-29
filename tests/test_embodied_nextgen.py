# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for next-gen Embodied AI SSOT contracts, RTC, VLA, and World Model."""

from __future__ import annotations

import subprocess
import sys

import pytest
import tensorplay as tp

from mega_spec import (
    ActionSafetyEnvelope,
    ActionSpaceSpec,
    DeploymentVerificationBundle,
    DiTGeometry,
    EmbodiedConfigError,
    EmbodiedPolicyFrame,
    EmbodimentNormStats,
    GoldenIOSample,
    JEPAGeometry,
    LocomotionPolicyGeometry,
    MultimodalGeometry,
    ProprioSpec,
    RUAToolProfile,
    TypedRobotJobSpec,
    VLAGeometry,
    VisionTowerGeometry,
    WorldModelGeometry,
)
from mega_models.embodied.modules import (
    ActionConditionedJEPA,
    ActionFlowExpert,
    AsymmetricActorCritic,
    LatentCEMPlanner,
    UniversalVLAModel,
    UniversalWorldModel,
    rtc_prefix_weights,
)
from mega_models.diffusion.cache import RollingTemporalCacheConfig
from megainfer_recipes.embodied.runtime import (
    DualSystemPolicyRuntime,
    DualSystemRuntimeConfig,
    PolicyStreamCodec,
    PolicyStreamError,
)


def _tiny_vla_geometry(*, with_vision: bool = True) -> VLAGeometry:
    mm = (
        MultimodalGeometry(
            vision=VisionTowerGeometry(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                patch_size=4,
                image_size=8,
                text_hidden_size=32,
            )
        )
        if with_vision
        else None
    )
    return VLAGeometry(
        action_expert=DiTGeometry(
            modality="action_chunk",
            in_channels=8,
            out_channels=8,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            patch_size=(1,),
            cond_dim=32,
            pooled_cond_dim=32,
        ),
        action_space=ActionSpaceSpec(
            action_dim=7,
            max_action_dim=8,
            chunk_horizon=8,
            control_hz=20.0,
            representation="relative_eef",
            embodiment_id="franka_fr3",
        ),
        proprio=ProprioSpec(state_dim=14, max_state_dim=16),
        multimodal=mm,
        prefix_cond_dim=32,
        num_embodiments=4,
        default_num_denoise_steps=4,
    )


def test_embodied_contracts_are_pure_stdlib_gpu_free() -> None:
    """Importing mega_spec.embodied must never pull TensorPlay or serving deps."""
    code = (
        "import sys; "
        "import mega_spec.embodied as e; "
        "forbidden = ('tensorplay', 'triton', 'fastapi', 'megainfer.runtime'); "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'unexpected runtime imports: {loaded}'; "
        "p = e.RUAToolProfile(); p.validate(); "
        "j = e.TypedRobotJobSpec(job_id='j1', kind='move_pose', embodiment_id='so101'); j.validate(); "
        "env = e.ActionSafetyEnvelope(min_values=(-1.0,), max_values=(1.0,)); env.validate()"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_embodiment_norm_stats_roundtrip_and_tamper_detection() -> None:
    for mode, kwargs in (
        (
            "mean_std",
            {
                "action_mean": (0.1, -0.2, 0.3),
                "action_std": (0.5, 1.0, 2.0),
                "state_mean": (0.0, 1.0),
                "state_std": (2.0, 0.5),
            },
        ),
        (
            "quantile",
            {
                "action_q01": (-1.0, 0.0, -2.0),
                "action_q99": (1.0, 4.0, 2.0),
                "state_q01": (-5.0, 0.0),
                "state_q99": (5.0, 2.0),
            },
        ),
    ):
        stats = EmbodimentNormStats(embodiment_id="so101", mode=mode, **kwargs)
        raw = (0.35, 1.2, -0.4, 9.0)  # 4th dim is pad passthrough
        normed = stats.normalize_action(raw)
        recovered = stats.denormalize_action(normed)
        assert recovered == pytest.approx(raw, abs=1e-6)

        payload = stats.to_dict()
        restored = EmbodimentNormStats.from_dict(payload)
        assert restored.digest() == stats.digest()

        tampered = dict(payload)
        if mode == "mean_std":
            tampered["action_mean"] = [99.0, -0.2, 0.3]
        else:
            tampered["action_q01"] = [-99.0, 0.0, -2.0]
        with pytest.raises(EmbodiedConfigError, match="digest mismatch"):
            EmbodimentNormStats.from_dict(tampered)


def test_rtc_prefix_weights_and_guided_action_chunk_continuity() -> None:
    w_lin = rtc_prefix_weights(start=2, end=6, total=10, schedule="linear").tolist()
    assert w_lin[:2] == pytest.approx([1.0, 1.0])
    assert w_lin[2:6] == pytest.approx([0.8, 0.6, 0.4, 0.2])
    assert w_lin[6:] == pytest.approx([0.0, 0.0, 0.0, 0.0])

    w_exp = rtc_prefix_weights(start=2, end=6, total=10, schedule="exp").tolist()
    assert w_exp[:2] == pytest.approx([1.0, 1.0])
    assert w_exp[2] > w_exp[3] > w_exp[4] > w_exp[5] > 0.0
    assert w_exp[6:] == pytest.approx([0.0, 0.0, 0.0, 0.0])

    cfg = _tiny_vla_geometry(with_vision=False)
    expert = ActionFlowExpert(cfg, device="cpu", dtype=tp.float32)
    expert.eval()

    proprio = tp.randn((1, 16), dtype=tp.float32)
    prefix = tp.randn((1, 4, 32), dtype=tp.float32)
    noise = tp.randn((1, 8, 8), dtype=tp.float32)
    target_prev = tp.full((1, 8, 8), 2.5, dtype=tp.float32)

    unguided = expert.sample_action_chunk(
        proprio, prefix, num_steps=6, noise=noise, prev_action_chunk=None
    )
    guided = expert.sample_action_chunk(
        proprio,
        prefix,
        num_steps=6,
        noise=noise,
        prev_action_chunk=target_prev,
        inference_delay=2,
        prefix_attention_horizon=5,
        rtc_schedule="exp",
        max_guidance_weight=5.0,
    )
    assert guided.used_rtc is True
    assert guided.frozen_prefix_steps == 2
    assert guided.actions.shape == (1, 8, 8)
    err_unguided = float((unguided.actions[:, :2] - target_prev[:, :2]).square().mean().item())
    err_guided = float((guided.actions[:, :2] - target_prev[:, :2]).square().mean().item())
    assert err_guided < err_unguided


def test_universal_vla_dual_system_and_masked_autograd() -> None:
    cfg = _tiny_vla_geometry(with_vision=True)
    vla = UniversalVLAModel(cfg, device="cpu", dtype=tp.float32)

    pixels = tp.randn((2, 3, 8, 8), dtype=tp.float32)
    text_ctx = tp.randn((2, 4, 32), dtype=tp.float32)
    proprio = tp.randn((2, 16), dtype=tp.float32)
    clean_actions = tp.randn((2, 8, 8), dtype=tp.float32)
    mask = tp.tensor(cfg.action_space.action_mask(), dtype=tp.float32)
    emb_idx = tp.tensor([0, 1], dtype=tp.int64)

    loss = vla.vla_loss(
        clean_actions,
        proprio=proprio,
        pixel_values=pixels,
        text_context=text_ctx,
        embodiment_idx=emb_idx,
        action_mask=mask,
    )
    assert float(loss.item()) > 0.0
    loss.backward()
    assert vla.vision_tower is not None
    assert vla.vision_to_prefix is not None
    assert vla.vision_to_prefix.weight.grad is not None
    assert vla.action_expert.dit.out_proj.weight.grad is not None

    # SDE trajectory export for megaRL Flow-GRPO
    sde = vla.action_expert.sample_sde_trajectory(
        proprio[:1],
        text_ctx[:1],
        embodiment_idx=emb_idx[:1],
        num_steps=4,
    )
    assert sde.trajectory is not None and sde.trajectory.shape == (1, 5, 64)
    assert sde.step_logprobs is not None and sde.step_logprobs.shape == (1, 4)


def test_dual_system_policy_runtime_and_binary_codec() -> None:
    cfg = _tiny_vla_geometry(with_vision=True)
    vla = UniversalVLAModel(cfg, device="cpu", dtype=tp.float32)
    vla.eval()

    stats = EmbodimentNormStats(
        embodiment_id="franka_fr3",
        mode="mean_std",
        action_mean=(0.0,) * 7,
        action_std=(0.5,) * 7,
    )
    runtime = DualSystemPolicyRuntime(
        vla,
        norm_stats=stats,
        config=DualSystemRuntimeConfig(max_prefix_age_ms=500.0, default_num_steps=3),
        policy_version=7,
    )

    with pytest.raises(PolicyStreamError, match="no System-2"):
        runtime.step_action_chunk(tp.randn((1, 16), dtype=tp.float32))

    ts0 = 1_000_000_000
    runtime.update_prefix(
        embodiment_id="franka_fr3",
        pixel_values=tp.randn((1, 3, 8, 8), dtype=tp.float32),
        text_context=tp.randn((1, 3, 32), dtype=tp.float32),
        obs_ts_ns=ts0,
    )
    frame = runtime.step_action_chunk(
        tp.randn((1, 16), dtype=tp.float32),
        embodiment_id="franka_fr3",
        obs_ts_ns=ts0 + 50_000_000,  # +50 ms (fresh)
    )
    assert isinstance(frame, EmbodiedPolicyFrame)
    assert frame.policy_version == 7
    assert frame.chunk_horizon == 8
    assert frame.action_dim == 7
    assert frame.norm_digest == stats.digest()

    wire = PolicyStreamCodec.encode(frame)
    decoded = PolicyStreamCodec.decode(wire)
    assert decoded.embodiment_id == frame.embodiment_id
    assert decoded.policy_version == frame.policy_version
    assert decoded.norm_digest == frame.norm_digest
    for r_orig, r_dec in zip(frame.actions, decoded.actions):
        assert r_dec == pytest.approx(r_orig, abs=1e-5)

    # Stale System-2 prefix rejected
    with pytest.raises(PolicyStreamError, match="stale"):
        runtime.step_action_chunk(
            tp.randn((1, 16), dtype=tp.float32),
            embodiment_id="franka_fr3",
            obs_ts_ns=ts0 + 900_000_000,  # +900 ms > 500 ms
        )

    # Safety epoch bump invalidates cached prefix
    assert runtime.bump_safety_epoch() == 1
    with pytest.raises(PolicyStreamError, match="no System-2"):
        runtime.step_action_chunk(tp.randn((1, 16), dtype=tp.float32), embodiment_id="franka_fr3")


def test_universal_world_model_training_and_rolling_kv_rollout() -> None:
    wm_cfg = WorldModelGeometry(
        dit=DiTGeometry(
            modality="world_latent",
            in_channels=12,
            out_channels=12,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            patch_size=(1,),
            cond_dim=32,
            pooled_cond_dim=32,
        ),
        action_dim=7,
        latent_dim=12,
        frame_chunk_size=4,
        context_frames=2,
        sink_frames=1,
    )
    wm = UniversalWorldModel(wm_cfg, device="cpu", dtype=tp.float32)

    ctx_lat = tp.randn((2, 2, 12), dtype=tp.float32)
    actions = tp.randn((2, 4, 7), dtype=tp.float32)
    tgt_lat = tp.randn((2, 4, 12), dtype=tp.float32)
    tgt_rew = tp.tensor([0.5, 1.0], dtype=tp.float32)
    tgt_done = tp.tensor([0.0, 1.0], dtype=tp.float32)

    loss = wm.world_model_loss(
        ctx_lat,
        actions,
        tgt_lat,
        target_reward=tgt_rew,
        target_done=tgt_done,
    )
    assert float(loss.item()) > 0.0
    loss.backward()
    assert wm.action_proj.weight.grad is not None
    assert wm.reward_head is not None and wm.reward_head.weight.grad is not None
    assert wm.done_head is not None and wm.done_head.weight.grad is not None

    wm.eval()
    tcache = RollingTemporalCacheConfig(max_window_tokens=8, sink_tokens=2)
    step1 = wm.step_chunk(ctx_lat[:1], actions[:1], num_steps=3, temporal_cache=tcache)
    assert step1.next_latents.shape == (1, 4, 12)
    assert step1.reward is not None and step1.reward.shape == (1,)
    assert step1.done_logits is not None and step1.done_logits.shape == (1,)


def test_locomotion_asymmetric_actor_critic_and_norm_export() -> None:
    loco_cfg = LocomotionPolicyGeometry.from_dict(
        {
            "actor_obs_dim": 12,
            "critic_obs_dim": 18,
            "action_dim": 6,
            "actor_hidden_dims": [32, 16],
            "critic_hidden_dims": [32, 16],
            "control_hz": 100.0,
            "embodiment_id": "unitree_g1",
        }
    )
    ac = AsymmetricActorCritic(loco_cfg, device="cpu", dtype=tp.float32)
    a_obs = tp.randn((8, 12), dtype=tp.float32)
    c_obs = tp.randn((8, 18), dtype=tp.float32)

    ac.update_normalization(a_obs, c_obs)
    actions, logp, mu, std = ac.act(a_obs)
    assert actions.shape == (8, 6)
    assert logp.shape == (8,)
    assert mu.shape == (8, 6) and std.shape == (8, 6)

    ev_lp, ent, vals, _, _ = ac.evaluate_actions(a_obs, c_obs, actions)
    assert ev_lp.shape == (8,) and ent.shape == (8,) and vals.shape == (8,)
    (ev_lp.mean() + vals.mean() + ent.mean()).backward()
    assert ac.log_std.grad is not None

    det = ac.act_inference(a_obs)
    assert det.shape == (8, 6)
    assert ac.actor_obs_norm is not None
    stats = ac.actor_obs_norm.export_state_stats("unitree_g1", action_dim=6)
    assert stats.state_dim == 12
    assert EmbodimentNormStats.from_dict(stats.to_dict()).digest() == stats.digest()


def test_deployment_verification_bundle_and_safety_envelope() -> None:
    env = ActionSafetyEnvelope(
        min_values=(-1.0, -1.0, -0.5),
        max_values=(1.0, 1.0, 0.5),
        max_delta_per_step=(0.2, 0.2, 0.1),
    )
    ok, _ = env.check_action((0.1, 0.0, 0.0), prev_action=(0.0, 0.0, 0.0))
    assert ok is True
    ok_slew, reason = env.check_action((0.5, 0.0, 0.0), prev_action=(0.0, 0.0, 0.0))
    assert ok_slew is False and "slew" in reason
    clamped = env.clamp_action((2.0, -0.5, 0.9), prev_action=(0.0, 0.0, 0.0))
    assert clamped == pytest.approx((0.2, -0.2, 0.1))

    norm = EmbodimentNormStats(
        embodiment_id="unitree_go2",
        mode="mean_std",
        action_mean=(0.0, 0.0, 0.0),
        action_std=(1.0, 1.0, 1.0),
    )
    sample = GoldenIOSample(
        sample_id="stair_approach_0",
        inputs={"actor": (0.1, -0.2, 0.3)},
        expected_output=(0.2, -0.4, 0.3),
        max_abs_tol=1e-4,
    )
    bundle = DeploymentVerificationBundle(
        model_type="locomotion_ac",
        embodiment_id="unitree_go2",
        parameter_digest="a" * 64,
        norm_stats=norm,
        golden_samples=(sample,),
        safety_envelope=env,
        control_hz=50.0,
    )
    # Roundtrip & tamper detection
    payload = bundle.to_dict()
    restored = DeploymentVerificationBundle.from_dict(payload)
    assert restored.digest() == bundle.digest()

    tampered = dict(payload)
    tampered["control_hz"] = 100.0
    with pytest.raises(EmbodiedConfigError, match="digest mismatch"):
        DeploymentVerificationBundle.from_dict(tampered)

    # Exact frontend passes verification + safety gate
    passed, errs = restored.verify_bundle(lambda inp: (inp["actor"][0] * 2.0, inp["actor"][1] * 2.0, inp["actor"][2]))
    assert passed is True and errs == []

    # Sign-flipped C++ frontend fails verification gate
    failed, errs2 = restored.verify_bundle(lambda inp: (-inp["actor"][0] * 2.0, inp["actor"][1] * 2.0, inp["actor"][2]))
    assert failed is False and any("max_abs_err" in e for e in errs2)

    # Out-of-bounds action caught by safety envelope
    unsafe_bundle = DeploymentVerificationBundle(
        model_type="locomotion_ac",
        embodiment_id="unitree_go2",
        parameter_digest="a" * 64,
        norm_stats=norm,
        golden_samples=(
            GoldenIOSample(
                sample_id="unsafe_0",
                inputs={"actor": (0.0,)},
                expected_output=(2.5, 0.0, 0.0),
                max_abs_tol=1e-4,
            ),
        ),
        safety_envelope=env,
    )
    ok_u, errs_u = unsafe_bundle.verify_bundle(lambda _inp: (2.5, 0.0, 0.0))
    assert ok_u is False and any("safety_envelope" in e for e in errs_u)


def test_action_conditioned_jepa_ema_and_latent_cem_planner() -> None:
    vision = VisionTowerGeometry(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        patch_size=4,
        image_size=8,
        text_hidden_size=16,
    )
    jepa_cfg = JEPAGeometry(
        latent_dim=16,
        action_dim=4,
        state_dim=6,
        predictor_dim=32,
        predictor_layers=2,
        predictor_heads=4,
        tokens_per_frame=4,
        context_frames=2,
        rollout_steps=2,
        vision=vision,
        predict_reward=True,
        predict_done=True,
    )
    jepa = ActionConditionedJEPA(jepa_cfg, device="cpu", dtype=tp.float32)

    # Vision encode -> 4 patches per frame + EMA target encoder stays stop-grad
    frames = tp.randn((2, 4, 3, 8, 8), dtype=tp.float32)
    z_seq = jepa.encode_frames(frames, use_target=False)
    assert z_seq.shape == (2, 4, 4, 16)
    with tp.no_grad():
        z_tgt = jepa.encode_frames(frames, use_target=True)
    assert z_tgt.shape == (2, 4, 4, 16)

    actions = tp.randn((2, 3, 4), dtype=tp.float32)
    states = tp.randn((2, 3, 6), dtype=tp.float32)
    loss, diag = jepa.jepa_loss(
        z_seq,
        actions,
        states=states,
        rollout_steps=2,
        target_reward=tp.tensor([0.5, 1.0], dtype=tp.float32),
        target_done=tp.tensor([0.0, 1.0], dtype=tp.float32),
    )
    assert float(loss.item()) > 0.0
    assert "jepa/tf_loss" in diag and "jepa/rollout_loss" in diag
    loss.backward()
    assert jepa.predictor_proj.weight.grad is not None
    assert jepa.target_encoder is not None
    assert all(p.grad is None for p in jepa.target_encoder.parameters())

    # EMA update moves target weights cleanly without error
    jepa.ema_update(decay=0.9)

    # Zero-shot Latent CEM / MPC planner with ActionSafetyEnvelope
    jepa.eval()
    safety = ActionSafetyEnvelope(
        min_values=(-0.5, -0.5, -0.5, -0.5),
        max_values=(0.5, 0.5, 0.5, 0.5),
        max_delta_per_step=(0.25, 0.25, 0.25, 0.25),
    )
    planner = LatentCEMPlanner(
        jepa,
        horizon=3,
        num_samples=24,
        num_elites=6,
        num_iters=3,
        safety_envelope=safety,
    )
    z0 = tp.randn((1, 2, 4, 16), dtype=tp.float32)
    true_actions = tp.tensor([[[0.2, -0.1, 0.15, -0.2], [0.3, -0.2, 0.1, -0.1], [0.4, -0.1, 0.2, 0.0]]])
    goal = jepa.predict_rollout(z0, true_actions)[:, -1]
    plan = planner.plan(z0, goal)
    assert plan.best_actions.shape == (3, 4)
    assert plan.best_cost <= plan.initial_mean_cost
    # Verify every planned step satisfies ActionSafetyEnvelope (bounds + slew rate)
    prev = (0.0, 0.0, 0.0, 0.0)
    for row in plan.best_actions.tolist():
        ok, reason = safety.check_action(row, prev_action=prev)
        assert ok, reason
        prev = tuple(row)
