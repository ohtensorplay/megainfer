# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive verification suite for the independent ``megainfer.diffusion_cache`` package.

Covers:
1. Cold GPU-free import & zero serving-runtime coupling for ``megaTrain``/``megaRL``.
2. 100% lossless Cross-Attention KV-Cache (exact match vs uncached ODE + CFG).
3. DBCache (Fn/Bn Dual-Block Cache) + TaylorSeer + HiCache (damped Hermite) calibrators.
4. TeaCache + FasterCache CFG unconditional-branch cache.
5. Fast-dLLM ``DLLMKVCache`` (Prefix KV-Cache + DualCache) & ``ContiguousPrefixKVCache``.
6. CausVid/Self-Forcing ``RollingTemporalKVCache`` (sink-token preservation + sliding window)
   on CPU and RTX 3090 GPU with ``AvatarFlowModel``.
"""

from __future__ import annotations

import subprocess
import sys

import pytest
import tensorplay as tp

from megainfer.contracts.diffusion import (
    AvatarGeometry,
    BlockDiffusionLMGeometry,
    DiTGeometry,
)
from megainfer.contracts.diffusion_modules import (
    AvatarFlowModel,
    UniversalBlockDiffusionLM,
    UniversalDiTModel,
)
from megainfer.diffusion_cache import (
    CFGCacheConfig,
    CalibratorConfig,
    ContiguousPrefixKVCache,
    DBCacheConfig,
    DiTCacheConfig,
    DLLMCacheConfig,
    DLLMKVCache,
    HiCacheCalibrator,
    RollingTemporalCacheConfig,
    RollingTemporalKVCache,
    TaylorSeerCalibrator,
    TeaCacheConfig,
)


def test_cold_gpu_free_import_and_zero_serving_coupling() -> None:
    """``megainfer.diffusion_cache`` must cold-import without TensorPlay or serving runtime."""

    cold = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, megainfer, megainfer.contracts, megainfer.manifest, "
                "megainfer.diffusion_cache; "
                "assert 'tensorplay' not in sys.modules, 'tensorplay loaded on cold import'; "
                "cfg = megainfer.diffusion_cache.DiTCacheConfig(); cfg.validate(); "
                "print('COLD_OK')"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "COLD_OK" in cold.stdout

    decoupled = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from megainfer.diffusion_cache import DiTCacheSession, DLLMKVCache, "
                "RollingTemporalKVCache; "
                "from megatrain.models.generic_diffusion import "
                "GenericDiTForTraining, GenericBlockDiffusionLMForTraining, "
                "GenericAvatarForTraining; "
                "bad = [m for m in sys.modules if m.startswith(("
                "'megainfer.runtime', 'megainfer.kernels', 'megainfer.gateway', "
                "'megainfer.models', 'triton', 'fastapi'))]; "
                "assert not bad, f'leaked serving imports: {bad}'; "
                "print('DECOUPLED_OK')"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "DECOUPLED_OK" in decoupled.stdout


def test_cross_attn_kv_cache_is_lossless_with_cfg() -> None:
    """Lossless Cross-Attn KV-Cache produces identical outputs while avoiding redundant K/V projections."""

    cfg = DiTGeometry(
        modality="video",
        in_channels=16,
        out_channels=16,
        hidden_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        patch_size=(1, 2, 2),
        cond_dim=32,
        pooled_cond_dim=32,
    )
    dit = UniversalDiTModel(cfg, device="cpu", dtype=tp.float32)
    dit.eval()
    # Confirm inline legacy TeaCache attributes are gone from UniversalDiTModel
    assert not hasattr(dit, "_teacache_prev_mod")
    assert not hasattr(dit, "reset_teacache")

    noise = tp.randn((1, 8, 16), dtype=tp.float32)
    ctx = tp.randn((1, 6, 32), dtype=tp.float32)
    null_ctx = tp.randn((1, 6, 32), dtype=tp.float32)
    pooled = tp.randn((1, 32), dtype=tp.float32)

    ref = dit.sample_ode(
        (1, 8, 16),
        num_steps=6,
        context=ctx,
        null_context=null_ctx,
        pooled_cond=pooled,
        guidance_scale=2.5,
        noise=noise,
        cache=None,
    )
    cached = dit.sample_ode(
        (1, 8, 16),
        num_steps=6,
        context=ctx,
        null_context=null_ctx,
        pooled_cond=pooled,
        guidance_scale=2.5,
        noise=noise,
        cache=DiTCacheConfig(strategy="none", enable_cross_attn_kv_cache=True),
    )

    max_diff = float((ref.latents - cached.latents).abs().max().item())
    assert max_diff < 1e-5
    assert cached.cache_telemetry is not None
    # 3 layers * 2 streams (cond + uncond) computed on step 0, then hit on steps 1..5
    assert cached.cache_telemetry["cross_attn_kv_misses"] == 6
    assert cached.cache_telemetry["cross_attn_kv_hits"] == 30


def test_dbcache_taylorseer_and_hicache_calibrators() -> None:
    """DBCache skips middle blocks; TaylorSeer & HiCache accurately forecast smooth residuals."""

    # 1a. Exact linear trajectory check: TaylorSeer(order=1) recovers exact next value
    a = tp.tensor([1.0, -2.0, 0.5, 3.0], dtype=tp.float32)
    b = tp.tensor([0.4, 0.8, -0.3, 0.1], dtype=tp.float32)
    c = tp.tensor([0.1, -0.05, 0.2, -0.15], dtype=tp.float32)

    linear_taylor = TaylorSeerCalibrator(
        CalibratorConfig(kind="taylorseer", order=1, max_warmup_steps=2)
    )
    for t in range(2):
        linear_taylor.mark_step_begin("cond")
        linear_taylor.update(a + b * float(t), "cond")
    linear_taylor.mark_step_begin("cond")
    assert float(((a + b * 2.0) - linear_taylor.approximate("cond")).abs().max().item()) < 1e-5

    # 1b. Smooth quadratic trajectory: TaylorSeer(order=2) beats 0th-order reuse; HiCache damps
    taylor = TaylorSeerCalibrator(CalibratorConfig(kind="taylorseer", order=2, max_warmup_steps=3))
    hicache = HiCacheCalibrator(
        CalibratorConfig(kind="hicache", order=2, max_warmup_steps=3, hicache_sigma=0.5)
    )
    for t in range(3):
        y_t = a + b * float(t) + c * float(t * t)
        taylor.mark_step_begin("cond")
        taylor.update(y_t, "cond")
        hicache.mark_step_begin("cond")
        hicache.update(y_t, "cond")

    # Predict t = 3 without recomputing
    y_true = a + b * 3.0 + c * 9.0
    y_zero_order = a + b * 2.0 + c * 4.0
    taylor.mark_step_begin("cond")
    hicache.mark_step_begin("cond")
    y_taylor = taylor.approximate("cond")
    y_hi = hicache.approximate("cond")

    err_zero = float((y_true - y_zero_order).abs().max().item())
    err_taylor = float((y_true - y_taylor).abs().max().item())
    assert err_taylor < err_zero * 0.5
    # Damped Hermite (sigma=0.5) produces a distinct damped forecast vs TaylorSeer
    assert float((y_hi - y_taylor).abs().max().item()) > 1e-2

    # 2. End-to-end 4-layer DiT with DBCache (Fn=1, Bn=1) + TaylorSeer / HiCache
    cfg = DiTGeometry(
        modality="image",
        in_channels=16,
        out_channels=16,
        hidden_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        patch_size=(2, 2),
        cond_dim=24,
        pooled_cond_dim=24,
    )
    dit = UniversalDiTModel(cfg, device="cpu", dtype=tp.float32)
    dit.eval()
    noise = tp.randn((1, 6, 16), dtype=tp.float32)
    ctx = tp.randn((1, 4, 24), dtype=tp.float32)
    pooled = tp.randn((1, 24), dtype=tp.float32)

    for kind in ("none", "taylorseer", "hicache"):
        out = dit.sample_ode(
            (1, 6, 16),
            num_steps=10,
            context=ctx,
            pooled_cond=pooled,
            noise=noise,
            cache=DiTCacheConfig(
                strategy="dbcache",
                dbcache=DBCacheConfig(
                    fn_compute_blocks=1,
                    bn_compute_blocks=1,
                    residual_diff_threshold=10.0,  # Force skipping after warmup
                    max_warmup_steps=2,
                    max_continuous_cached_steps=2,
                ),
                calibrator=CalibratorConfig(
                    kind=kind,
                    order=2,
                    max_warmup_steps=2,
                    hicache_sigma=0.5,
                ),
                enable_cross_attn_kv_cache=True,
            ),
        )
        assert tp.isfinite(out.latents).all().item()
        assert out.cache_telemetry is not None
        assert out.cache_telemetry["cached_steps"] > 0
        assert out.cache_telemetry["skipped_block_evals"] > 0
        assert out.cache_telemetry["block_skip_ratio"] > 0.0


def test_teacache_and_fastercache_cfg_reuse() -> None:
    """TeaCache + FasterCache CFG Cache work orthogonally inside DiTCacheSession."""

    cfg = DiTGeometry(
        modality="image",
        in_channels=16,
        out_channels=16,
        hidden_size=48,
        num_hidden_layers=3,
        num_attention_heads=4,
        patch_size=(2, 2),
        cond_dim=24,
        pooled_cond_dim=24,
    )
    dit = UniversalDiTModel(cfg, device="cpu", dtype=tp.float32)
    dit.eval()
    noise = tp.randn((1, 6, 16), dtype=tp.float32)
    ctx = tp.randn((1, 4, 24), dtype=tp.float32)
    null_ctx = tp.zeros_like(ctx)
    pooled = tp.randn((1, 24), dtype=tp.float32)

    out = dit.sample_ode(
        (1, 6, 16),
        num_steps=8,
        context=ctx,
        null_context=null_ctx,
        pooled_cond=pooled,
        guidance_scale=3.0,
        noise=noise,
        cache=DiTCacheConfig(
            strategy="teacache",
            teacache=TeaCacheConfig(rel_l1_threshold=10.0, max_warmup_steps=2),
            cfg_cache=CFGCacheConfig(enabled=True, interval=2, warmup_steps=2),
            enable_cross_attn_kv_cache=True,
        ),
    )
    assert tp.isfinite(out.latents).all().item()
    assert out.cache_telemetry is not None
    assert out.cache_telemetry["cfg_uncond_skips"] == 3  # steps 3, 5, 7
    assert out.cache_telemetry["cached_steps"] > 0
    assert out.cache_telemetry["cross_attn_kv_hits"] > 0


def test_fast_dllm_prefix_dual_kv_cache_and_contiguous_cache() -> None:
    """Fast-dLLM Prefix KV-Cache, DualCache, and DiffusionGemma ContiguousPrefixKVCache."""

    cfg = BlockDiffusionLMGeometry(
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
    dllm = UniversalBlockDiffusionLM(cfg, device="cpu", dtype=tp.float32)
    dllm.eval()

    kv_cache = DLLMKVCache(
        len(dllm.layers), DLLMCacheConfig(enable_prefix_cache=True)
    )
    tokens = dllm.generate_blocks(
        [1, 2, 3, 4],
        num_blocks=2,
        block_size=4,
        steps_per_block=3,
        kv_cache=kv_cache,
    )
    assert len(tokens) == 8
    assert all(0 <= tok < 63 for tok in tokens)
    assert kv_cache.prefix_len == 4 + 8
    assert dllm.last_cache_telemetry is not None
    assert dllm.last_cache_telemetry["prefix_kv_hits"] > 0

    # Verify DualCache suffix assembly (Prefix + Active + Suffix)
    dual = DLLMKVCache(
        2, DLLMCacheConfig(enable_prefix_cache=True, enable_dual_cache=True)
    )
    k_pre = tp.randn((1, 2, 4, 16), dtype=tp.float32)
    v_pre = tp.randn((1, 2, 4, 16), dtype=tp.float32)
    k_act = tp.randn((1, 2, 3, 16), dtype=tp.float32)
    v_act = tp.randn((1, 2, 3, 16), dtype=tp.float32)
    k_suf = tp.randn((1, 2, 5, 16), dtype=tp.float32)
    v_suf = tp.randn((1, 2, 5, 16), dtype=tp.float32)
    for layer_idx in range(2):
        dual.append_prefix(layer_idx, k_pre, v_pre)
        dual.set_suffix(layer_idx, k_suf, v_suf)
    k_all, v_all = dual.attend_kv(0, k_act, v_act)
    assert k_all.shape == (1, 2, 12, 16)
    assert v_all.shape == (1, 2, 12, 16)
    assert dual.prefix_len == 4 and dual.suffix_len == 5

    # Verify ContiguousPrefixKVCache & DiffusionGemma unification
    from megainfer.models.diffusiongemma.model import DiffusionKVCache

    assert issubclass(DiffusionKVCache, ContiguousPrefixKVCache)
    contig = ContiguousPrefixKVCache.allocate_specs(
        layer_num_kv_heads=[2, 4],
        layer_head_dims=[16, 16],
        capacity=32,
        device="cpu",
        dtype=tp.float32,
    )
    assert contig.capacity == 32
    assert contig.nbytes() == (32 * 2 * 16 + 32 * 4 * 16) * 2 * 4


def test_rolling_temporal_kv_cache_and_streaming_avatar_cpu() -> None:
    """RollingTemporalKVCache preserves identity sink tokens while bounding sliding window."""

    # 1. Unit check: sink tokens stay untouched while middle tokens are evicted
    temporal = RollingTemporalKVCache(
        num_layers=2,
        config=RollingTemporalCacheConfig(max_window_tokens=16, sink_tokens=4),
    )
    chunk0_k = tp.arange(8, dtype=tp.float32).reshape(1, 1, 8, 1)
    chunk0_v = chunk0_k.clone()
    for layer_idx in range(2):
        temporal.commit_chunk(layer_idx, chunk0_k, chunk0_v)
    assert temporal.cached_tokens == 8

    for c in range(1, 5):
        ck = tp.full((1, 1, 8, 1), float(100 * c), dtype=tp.float32)
        for layer_idx in range(2):
            temporal.commit_chunk(layer_idx, ck, ck)
    assert temporal.cached_tokens == 16
    k_cat, _ = temporal.attend_kv(0, tp.zeros((1, 1, 2, 1)), tp.zeros((1, 1, 2, 1)))
    assert k_cat.shape == (1, 1, 18, 1)
    # First 4 tokens are the original identity sink tokens [0, 1, 2, 3]
    assert k_cat[0, 0, :4, 0].tolist() == [0.0, 1.0, 2.0, 3.0]
    # Last 8 tokens before current query come from chunk 4 (value 400.0)
    assert k_cat[0, 0, 8:16, 0].tolist() == [400.0] * 8

    # 2. End-to-end streaming AvatarFlowModel with RollingTemporalKVCache + DBCache + TaylorSeer
    av_cfg = AvatarGeometry(
        dit=DiTGeometry(
            modality="avatar_motion",
            in_channels=16,
            out_channels=16,
            hidden_size=48,
            num_hidden_layers=4,
            num_attention_heads=4,
            patch_size=(1,),
            cond_dim=24,
            pooled_cond_dim=24,
        ),
        audio_dim=24,
        identity_dim=24,
        motion_dim=16,
        fps=25.0,
        chunk_frames=8,
        overlap_frames=2,
        num_mel_bins=16,
    )
    avatar = AvatarFlowModel(av_cfg, device="cpu", dtype=tp.float32)
    avatar.eval()

    mels = [tp.randn((1, 16, 20), dtype=tp.float32) for _ in range(4)]
    ident = tp.randn((1, 24), dtype=tp.float32)
    t_cache = RollingTemporalKVCache(
        len(avatar.dit.blocks),
        RollingTemporalCacheConfig(max_window_tokens=16, sink_tokens=4),
    )
    dit_cache_cfg = DiTCacheConfig(
        strategy="dbcache",
        dbcache=DBCacheConfig(
            fn_compute_blocks=1,
            bn_compute_blocks=1,
            residual_diff_threshold=10.0,
            max_warmup_steps=1,
        ),
        calibrator=CalibratorConfig(kind="taylorseer", order=1, max_warmup_steps=1),
        enable_cross_attn_kv_cache=True,
    )

    chunks = list(
        avatar.stream_chunks(
            mels,
            ident,
            num_steps=6,
            cache=dit_cache_cfg,
            temporal_cache=t_cache,
        )
    )
    assert len(chunks) == 4
    assert t_cache.cached_tokens == 16
    assert chunks[0].temporal_kv_tokens_reused == 0
    assert chunks[-1].temporal_kv_tokens_reused > 0
    assert chunks[-1].cache_telemetry is not None
    assert chunks[-1].cache_telemetry["skipped_block_evals"] > 0
    assert chunks[-1].cache_telemetry["cross_attn_kv_hits"] > 0


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA GPU not available")
def test_streaming_avatar_with_dbcache_hicache_and_temporal_kv_gpu() -> None:
    """RTX 3090 bf16 E2E: AvatarFlowModel + DBCache + HiCache + CrossAttnKV + RollingTemporalKV."""

    av_cfg = AvatarGeometry(
        dit=DiTGeometry(
            modality="avatar_motion",
            in_channels=16,
            out_channels=16,
            hidden_size=64,
            num_hidden_layers=4,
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
    avatar = AvatarFlowModel(av_cfg, device="cuda", dtype=tp.bfloat16)
    avatar.eval()

    mels = [tp.randn((1, 16, 20), dtype=tp.bfloat16, device="cuda") for _ in range(3)]
    ident = tp.randn((1, 32), dtype=tp.bfloat16, device="cuda")

    chunks = list(
        avatar.stream_chunks(
            mels,
            ident,
            num_steps=8,
            cache=DiTCacheConfig(
                strategy="dbcache",
                dbcache=DBCacheConfig(
                    fn_compute_blocks=1,
                    bn_compute_blocks=1,
                    residual_diff_threshold=10.0,
                    max_warmup_steps=2,
                    max_continuous_cached_steps=2,
                ),
                calibrator=CalibratorConfig(
                    kind="hicache", order=2, max_warmup_steps=2, hicache_sigma=0.5
                ),
                enable_cross_attn_kv_cache=True,
            ),
            temporal_cache=RollingTemporalCacheConfig(max_window_tokens=16, sink_tokens=4),
        )
    )
    assert len(chunks) == 3
    for ch in chunks:
        assert tp.isfinite(ch.frames.float()).all().item()
    assert chunks[-1].temporal_kv_tokens_reused > 0
    assert chunks[-1].cache_telemetry is not None
    assert chunks[-1].cache_telemetry["block_skip_ratio"] > 0.0
    assert chunks[-1].cache_telemetry["cross_attn_kv_hits"] > 0
