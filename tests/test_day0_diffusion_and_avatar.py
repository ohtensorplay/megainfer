# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for unified Diffusion (DiT / dLLM) & Real-Time Talking Avatar stack.

Covers:
1. ``UniversalDiTModel`` (Flow-Matching Image/Video/Audio DiT): autograd training loss,
   CFG Euler ODE sampling, TeaCache adaptive block skipping, SDE trajectory sampling,
   and RTX 3090 CUDA Graph denoising step replay.
2. ``UniversalBlockDiffusionLM`` (Day-0 Masked/Block Diffusion LLM: LLaDA/Dream style):
   differentiable MDLM loss + parallel confidence-based block unmasking.
3. ``AvatarFlowModel`` (Real-Time Audio-Driven Talking Avatar): differentiable
   Flow-Matching training + multi-chunk streaming with overlap blending + RTX 3090
   CUDA Graph + ``megaRL`` Flow-GRPO (``FlowTrainer`` + ``FlowTrajectoryRollout``).
"""

from __future__ import annotations

import subprocess
import sys

import pytest
import tensorplay as tp

from mega_spec.diffusion import (
    BlockDiffusionLMGeometry,
    AvatarGeometry,
    DiTGeometry,
)
from mega_models.diffusion.dit import (
    AvatarFlowModel,
    UniversalBlockDiffusionLM,
    UniversalDiTModel,
)
from mega_models.diffusion.cache import DiTCacheConfig, TeaCacheConfig


def test_dit_flow_matching_teacache_dllm_and_avatar_cpu() -> None:
    """CPU E2E: DiT + TeaCache + dLLM + Streaming Talking Avatar + zero coupling."""

    # 1. Universal DiT Flow-Matching (train + ODE CFG + TeaCache + SDE trajectory)
    dit_cfg = DiTGeometry(
        modality="video",
        in_channels=16,
        out_channels=16,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        patch_size=(1, 2, 2),
        cond_dim=32,
        pooled_cond_dim=32,
    )
    dit = UniversalDiTModel(dit_cfg, device="cpu", dtype=tp.float32)
    clean = tp.randn((2, 8, 16), dtype=tp.float32)
    ctx = tp.randn((2, 6, 32), dtype=tp.float32)
    null_ctx = tp.zeros_like(ctx)
    pooled = tp.randn((2, 32), dtype=tp.float32)

    loss = dit.flow_matching_loss(clean, context=ctx, pooled_cond=pooled)
    assert float(loss.item()) > 0.0
    loss.backward()
    assert dit.out_proj.weight.grad is not None
    assert dit.blocks[0].cross_attn.q_proj.weight.grad is not None

    dit.eval()
    noise = tp.randn((1, 8, 16), dtype=tp.float32)
    ode_out = dit.sample_ode(
        (1, 8, 16),
        num_steps=6,
        context=ctx[:1],
        null_context=null_ctx[:1],
        pooled_cond=pooled[:1],
        guidance_scale=2.0,
        noise=noise,
        cache=DiTCacheConfig(
            strategy="teacache",
            teacache=TeaCacheConfig(rel_l1_threshold=0.5),
            enable_cross_attn_kv_cache=True,
        ),
    )
    assert ode_out.latents.shape == (1, 8, 16)
    assert ode_out.total_steps == 6

    sde_out = dit.sample_sde_trajectory(
        (2, 8, 16), num_steps=4, context=ctx, pooled_cond=pooled
    )
    assert sde_out.trajectory is not None
    assert sde_out.trajectory.shape == (2, 5, 128)
    assert sde_out.step_logprobs is not None
    assert sde_out.step_logprobs.shape == (2, 4)

    # 2. Universal Block Diffusion LLM (dLLM: LLaDA / Dream style)
    dllm_cfg = BlockDiffusionLMGeometry(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        mask_token_id=63,
        block_size=4,
        num_denoise_steps=3,
    )
    dllm = UniversalBlockDiffusionLM(dllm_cfg, device="cpu", dtype=tp.float32)
    ids = tp.randint(0, 62, (2, 8), dtype=tp.int64)
    d_loss = dllm.masked_diffusion_loss(ids, mask_ratio=0.5)
    assert float(d_loss.item()) > 0.0
    d_loss.backward()
    assert dllm.layers[0].q_proj.weight.grad is not None

    gen_ids = dllm.generate_blocks([1, 2, 3, 4], num_blocks=2)
    assert len(gen_ids) == 8
    assert all(0 <= tok < 63 for tok in gen_ids)

    # 3. Talking Avatar Audio-Driven Streaming Avatar (train + multi-chunk stream)
    dh_cfg = AvatarGeometry(
        dit=DiTGeometry(
            modality="avatar_motion",
            in_channels=32,
            out_channels=32,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            patch_size=(1,),
            cond_dim=32,
            pooled_cond_dim=32,
        ),
        audio_dim=32,
        identity_dim=32,
        motion_dim=32,
        fps=25.0,
        chunk_frames=8,
        overlap_frames=2,
        num_mel_bins=16,
    )
    dh = AvatarFlowModel(dh_cfg, device="cpu", dtype=tp.float32)
    mel = tp.randn((2, 16, 20), dtype=tp.float32)
    ident = tp.randn((2, 32), dtype=tp.float32)
    clean_motion = tp.randn((2, 8, 32), dtype=tp.float32)
    dh_loss = dh.flow_matching_loss(
        clean_motion, mel_features=mel, identity_embed=ident
    )
    assert float(dh_loss.item()) > 0.0
    dh_loss.backward()
    assert dh.audio_frontend[0].weight.grad is not None
    assert dh.identity_proj.weight.grad is not None
    assert dh.dit.out_proj.weight.grad is not None

    dh.eval()
    chunks = list(
        dh.stream_chunks(
            [mel[:1], mel[1:2], mel[:1]],
            ident[:1],
            num_steps=4,
        )
    )
    assert len(chunks) == 3
    assert chunks[0].frames.shape == (1, 6, 32)  # step_frames = 8 - 2 = 6
    assert chunks[1].frames.shape == (1, 6, 32)
    assert chunks[2].frames.shape == (1, 8, 32)  # final chunk emits full tail
    assert chunks[0].lip_energy.shape == (1, 6)

    # 4. Zero serving-runtime coupling check in megaTrain subprocess
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from megatrain.models import "
                "GenericDiTForTraining, GenericBlockDiffusionLMForTraining, "
                "GenericAvatarForTraining; "
                "bad = [m for m in sys.modules if m.startswith(("
                "'megainfer.runtime', 'megainfer.kernels', 'megainfer.gateway', "
                "'megainfer.models', 'triton', 'fastapi'))]; "
                "assert not bad, f'leaked serving imports: {bad}'; print('ZERO_COUPLING_OK')"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "ZERO_COUPLING_OK" in proc.stdout


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA GPU not available")
def test_dit_and_avatar_gpu_cuda_graph_and_flow_grpo_rl() -> None:
    """RTX 3090: DiT & Avatar CUDA Graph + megaRL Flow-GRPO closed loop."""

    dh_cfg = AvatarGeometry(
        dit=DiTGeometry(
            modality="avatar_motion",
            in_channels=16,
            out_channels=16,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            patch_size=(1,),
            cond_dim=32,
            pooled_cond_dim=32,
        ),
        audio_dim=32,
        identity_dim=32,
        motion_dim=16,
        fps=25.0,
        chunk_frames=8,
        overlap_frames=2,
        num_mel_bins=16,
    )
    dh = AvatarFlowModel(dh_cfg, device="cuda", dtype=tp.bfloat16)
    dh.eval()

    mel = tp.randn((1, 16, 20), dtype=tp.bfloat16, device="cuda")
    ident = tp.randn((1, 32), dtype=tp.bfloat16, device="cuda")

    # Verify CUDA Graph denoising matches eager ODE exactly on RTX 3090!
    ctx, pooled = dh.build_conditioning(mel, ident, num_frames=8)
    noise = tp.randn((1, 8, 16), dtype=tp.bfloat16, device="cuda")
    eager_out = dh.dit.sample_ode(
        (1, 8, 16), num_steps=4, context=ctx, pooled_cond=pooled, noise=noise, enable_cuda_graph=False
    )
    graph_out = dh.dit.sample_ode(
        (1, 8, 16), num_steps=4, context=ctx, pooled_cond=pooled, noise=noise, enable_cuda_graph=True
    )
    assert graph_out.used_cuda_graph is True
    max_diff = float((eager_out.latents - graph_out.latents).float().abs().max().item())
    assert max_diff < 1e-2

    # Streaming talking avatar chunks with CUDA Graph on RTX 3090
    streamed = list(dh.stream_chunks([mel, mel], ident, num_steps=4, enable_cuda_graph=True))
    assert len(streamed) == 2
    assert all(c.used_cuda_graph for c in streamed)

    # Flow-GRPO step on Avatar DiT via megarl_recipes.dllm!
    from megarl_recipes.dllm.algorithms.continuous.batching import FlowBatch
    from megarl_recipes.dllm.algorithms.continuous.config import FlowConfig
    from megarl_recipes.dllm.algorithms.continuous.trainer import FlowTrainer
    from megarl.trainer import TrainerConfig

    dh_train = AvatarFlowModel(dh_cfg, device="cuda", dtype=tp.float32)
    fixed_ctx, fixed_pool = dh_train.build_conditioning(
        mel.float(), ident.float(), num_frames=8
    )
    fixed_ctx = fixed_ctx.detach()
    fixed_pool = fixed_pool.detach()

    sde = dh_train.dit.sample_sde_trajectory(
        (2, 8, 16),
        num_steps=3,
        context=fixed_ctx.expand(2, -1, -1),
        pooled_cond=fixed_pool.expand(2, -1),
    )
    assert sde.trajectory is not None and sde.step_logprobs is not None

    def _model_step(model: AvatarFlowModel, latents: tp.Tensor, timesteps: tp.Tensor) -> tp.Tensor:
        bsz = int(latents.shape[0])
        v = model.dit(
            latents.reshape(bsz, 8, 16),
            timesteps,
            context=fixed_ctx.expand(bsz, -1, -1),
            pooled_cond=fixed_pool.expand(bsz, -1),
        )
        return v.reshape(bsz, -1)

    trainer = FlowTrainer(
        dh_train,
        TrainerConfig(device="cuda", learning_rate=1e-3),
        flow_config=FlowConfig(timestep_scale=1000.0),
        model_step_fn=_model_step,
    )
    batch = FlowBatch(
        latents=[sde.trajectory[b].cpu().tolist() for b in range(2)],
        timesteps=[[float(s) for s in sde.sigmas] for _ in range(2)],
        old_logprobs=[sde.step_logprobs[b].cpu().tolist() for b in range(2)],
        loss_mask=[[1, 1, 1], [1, 1, 1]],
        rewards=[1.0, -1.0],
        versions=[0, 0],
    )
    metrics = trainer.update(batch, [1.0, -1.0])
    assert metrics["train/step"] == 1.0
    assert tp.isfinite(tp.tensor(metrics["train/loss"]))
