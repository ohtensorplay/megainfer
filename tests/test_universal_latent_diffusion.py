# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for Universal Latent Diffusion (UNet2D, AutoencoderKL, Scheduler),
DINOv2 UniversalVisionTower, UNetStageCache, and DiffusionEngine.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import tensorplay as tp

from megainfer.contracts import (
    AutoencoderKLGeometry,
    DiffusionConfigError,
    DiffusionSchedulerSpec,
    UNet2DGeometry,
    VisionTowerGeometry,
)
from megainfer.contracts.diffusion_modules import (
    UnifiedDiffusionScheduler,
    UniversalAutoencoderKL,
    UniversalUNet2D,
)
from megainfer.contracts.multimodal_modules import UniversalVisionTower
from megainfer.diffusion_cache import (
    CalibratorConfig,
    UNetStageCacheConfig,
    UNetStageCacheContext,
)
from megainfer.runtime.diffusion_engine import (
    DiffusionEngine,
    UNetReconstructRequest,
)


def _tiny_unet_cfg() -> UNet2DGeometry:
    return UNet2DGeometry(
        sample_size=8,
        in_channels=8,
        out_channels=4,
        layers_per_block=1,
        block_out_channels=(16, 32, 32),
        down_block_types=("DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D"),
        up_block_types=("AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D"),
        attention_head_dim=8,
        norm_num_groups=8,
    )


def _tiny_vae_cfg() -> AutoencoderKLGeometry:
    return AutoencoderKLGeometry(
        in_channels=3,
        out_channels=3,
        latent_channels=4,
        block_out_channels=(16, 32),
        layers_per_block=1,
        norm_num_groups=8,
        scaling_factor=0.18215,
    )


def test_geometry_contracts_validate_and_parse() -> None:
    unet_cfg = UNet2DGeometry.from_dict(
        {
            "sample_size": 32,
            "in_channels": 8,
            "out_channels": 4,
            "layers_per_block": 2,
            "block_out_channels": [32, 64],
            "down_block_types": ["DownBlock2D", "AttnDownBlock2D"],
            "up_block_types": ["AttnUpBlock2D", "UpBlock2D"],
            "attention_head_dim": 16,
            "norm_num_groups": 16,
        }
    )
    assert unet_cfg.time_embed_dim == 128

    with pytest.raises(DiffusionConfigError):
        UNet2DGeometry(block_out_channels=(10,), norm_num_groups=8).validate()

    vae_cfg = AutoencoderKLGeometry.from_dict(
        {
            "in_channels": 3,
            "out_channels": 3,
            "latent_channels": 4,
            "block_out_channels": [16, 32, 32],
            "layers_per_block": 1,
            "norm_num_groups": 8,
        }
    )
    assert vae_cfg.downsample_factor == 4

    sched_spec = DiffusionSchedulerSpec.from_dict(
        {"T": 1000, "schedule": "cosine", "prediction_type": "sample", "sampler": "ddim"}
    )
    assert sched_spec.num_train_timesteps == 1000


def test_universal_unet2d_student_teacher_and_grad() -> None:
    cfg = _tiny_unet_cfg()
    model = UniversalUNet2D(cfg)
    x_t = tp.randn(2, 4, 8, 8)
    ref = tp.randn(2, 4, 8, 8)
    t = tp.tensor([50, 200], dtype=tp.long)

    # Student mode (ref=None auto-pads zeros to in_channels=8)
    y_student = model(x_t, t)
    y_zero_ref = model(x_t, t, tp.zeros_like(x_t))
    assert tuple(y_student.shape) == (2, 4, 8, 8)
    assert float((y_student - y_zero_ref).abs().max().item()) < 1e-6

    # Teacher mode + backward differentiability
    y_teacher = model(x_t, t, ref)
    loss = y_teacher.square().mean()
    loss.backward()
    assert model.conv_in.weight.grad is not None
    assert float(model.conv_in.weight.grad.abs().sum().item()) > 0.0


def test_unified_scheduler_samplers_and_trajectory() -> None:
    sched = UnifiedDiffusionScheduler(
        DiffusionSchedulerSpec(num_train_timesteps=100, schedule="cosine", prediction_type="sample")
    )
    z0 = tp.randn(2, 4, 4, 4)
    eps = tp.randn(2, 4, 4, 4)
    t = tp.full((2,), 40, dtype=tp.long)
    x_start = sched.q_sample(z0, t, eps)

    # Perfect oracle model predicting z0
    oracle = lambda x_t, tt: z0
    out_ddim, traj = sched.rollout(oracle, x_start, 40, 4, return_traj=True, sampler="ddim")
    assert len(traj) == 4
    assert float((out_ddim - z0).abs().max().item()) < 1e-5

    out_anchor = sched.rollout(oracle, x_start, 40, 4, sampler="anchor", noise0=eps)
    assert float((out_anchor - z0).abs().max().item()) < 1e-5

    fresh = [tp.randn_like(z0) for _ in range(4)]
    out_ddpm = sched.rollout(oracle, x_start, 40, 4, sampler="ddpm", fresh=fresh)
    assert float((out_ddpm - z0).abs().max().item()) < 1e-5

    # Flow matching Euler mode
    fm = UnifiedDiffusionScheduler(
        DiffusionSchedulerSpec(
            num_train_timesteps=100,
            schedule="flow_matching",
            prediction_type="velocity",
            default_sampler="euler",
        )
    )
    x_fm = fm.q_sample(z0, t, eps)
    out_fm = fm.rollout(lambda xt, tt: eps - z0, x_fm, 40, 4, sampler="euler")
    assert float((out_fm - z0).abs().max().item()) < 1e-4


def test_universal_autoencoder_kl_roundtrip() -> None:
    vae = UniversalAutoencoderKL(_tiny_vae_cfg(), requires_grad=False)
    img = tp.rand(2, 3, 16, 16)
    z = vae.encode_latents(img, deterministic=True)
    assert tuple(z.shape) == (2, 4, 8, 8)
    rec = vae.decode_latents(z)
    assert tuple(rec.shape) == (2, 3, 16, 16)
    assert float(rec.min().item()) >= 0.0 and float(rec.max().item()) <= 1.0


def test_unet_stage_cache_and_diffusion_engine() -> None:
    unet = UniversalUNet2D(_tiny_unet_cfg()).eval()
    vae = UniversalAutoencoderKL(_tiny_vae_cfg(), requires_grad=False)
    sched = UnifiedDiffusionScheduler(DiffusionSchedulerSpec(num_train_timesteps=100))
    cache_cfg = UNetStageCacheConfig(
        enabled=True,
        branch_depth=1,
        cache_interval=2,
        warmup_steps=1,
        calibrator=CalibratorConfig(kind="taylorseer", order=1, max_warmup_steps=1),
    )
    engine = DiffusionEngine(
        unet,
        vae=vae,
        scheduler=sched,
        default_unet_cache=cache_cfg,
    )
    assert engine.kind == "unet2d"

    z0 = tp.randn(2, 4, 8, 8)
    noise = tp.randn(2, 4, 8, 8)
    res = engine.reconstruct_latents(
        UNetReconstructRequest(
            latents=z0,
            t_start=40,
            num_steps=5,
            noise=noise,
            decode_images=True,
            return_traj=True,
        )
    )
    assert tuple(res.latents.shape) == (2, 4, 8, 8)
    assert res.images is not None and tuple(res.images.shape) == (2, 3, 16, 16)
    assert res.trajectory is not None and len(res.trajectory) == 5
    assert res.cached_steps > 0
    assert res.cache_telemetry is not None and res.cache_telemetry["cached_steps"] == res.cached_steps

    # Verify live weight update bumps version and digest
    old_v = engine.weight_version
    with tp.no_grad():
        new_bias = unet.conv_out.bias.detach().clone() + 0.25
    info = engine.update_weights({"conv_out.bias": new_bias}, partial=True)
    assert info["updated_tensors"] == 1
    assert engine.weight_version == old_v + 1


def test_dinov2_universal_vision_tower_features() -> None:
    cfg = VisionTowerGeometry(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        patch_size=4,
        image_size=16,
        text_hidden_size=32,
        has_class_token=True,
        has_post_layernorm=True,
        use_layer_scale=True,
        num_register_tokens=2,
        interpolate_pos_embed=True,
        projector_type="none",
        vision_prefix="",
    )
    tower = UniversalVisionTower(cfg, device="cpu", dtype=tp.float32, requires_grad=False)
    # Test interpolated non-native resolution (24x24 vs base 16x16)
    img = tp.rand(2, 3, 24, 24)
    feats = tower.forward_features(img)
    assert tuple(feats["cls_token"].shape) == (2, 32)
    assert tuple(feats["patch_tokens"].shape) == (2, 36, 32)
    assert tuple(feats["patch_grid"].shape) == (2, 32, 6, 6)

    g = tower.encode_global_features(img, size=16)
    p = tower.encode_patch_features(img, size=24)
    assert tuple(g.shape) == (2, 32)
    assert tuple(p.shape) == (2, 32, 6, 6)
    norms = g.norm(dim=-1)
    assert float((norms - 1.0).abs().max().item()) < 1e-5


def test_real_sd_vae_and_dinov2_weights_if_available() -> None:
    """Bit-level load & forward sanity against real AD-TP pretrained weights when present."""

    vae_dir = Path("/home/bluemoon/projects/SCI/AD-TP/third_party/sd-vae-ft-mse")
    if vae_dir.exists() and (vae_dir / "diffusion_pytorch_model.safetensors").exists():
        vae = UniversalAutoencoderKL.from_pretrained(vae_dir, device="cpu", requires_grad=False)
        x = tp.full((1, 3, 64, 64), 0.5)
        z = vae.encode_latents(x)
        assert tuple(z.shape) == (1, 4, 8, 8)
        assert tp.isfinite(z).all()

    dino_path = Path("/home/bluemoon/projects/SCI/AD-TP/cache/dino/dinov2_vits14_pretrain.safetensors")
    if dino_path.exists():
        cfg = VisionTowerGeometry.dinov2("vits14")
        tower = UniversalVisionTower(cfg, device="cpu", dtype=tp.float32, requires_grad=False)
        sd = tp.load(dino_path, map_location="cpu")
        loaded = tower.load_hf_tensors(sd)
        assert loaded > 100
        g = tower.encode_global_features(tp.full((1, 3, 224, 224), 0.5), size=224)
        assert tuple(g.shape) == (1, 384)
        assert tp.isfinite(g).all()
