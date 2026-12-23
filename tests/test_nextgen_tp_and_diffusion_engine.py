# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end verification for next-generation convergence:

1. ``ManifestModel`` Megatron-style Tensor Parallel (TP=2) exact parity vs TP=1
   on both Dense GQA + QK-Norm + Bias + Attention Sinks and MoE + Expert Bias.
2. Manifest-First routing in ``load_native_model`` (including TP=2).
3. Unified ``DiffusionEngine`` serving (DiT + DBCache/HiCache, dLLM + Prefix KV,
   Avatar + RollingTemporalKV, zero-disk live ``update_weights``).
4. Rust/Python MGLM v6 protocol frame round-trip for Diffusion/Avatar frames.
5. Removal of legacy ``teacache_threshold`` / ``use_teacache`` fields.
"""

from __future__ import annotations

import inspect
import json
import threading
from pathlib import Path
from typing import Any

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
    CalibratorConfig,
    DBCacheConfig,
    DiTCacheConfig,
    DLLMCacheConfig,
    RollingTemporalCacheConfig,
)
from megainfer.gateway.protocol import FrameType, _encode_frame
from megainfer.kernels.bindings import bind_kernel_plan
from megainfer.kernels.ops import KernelPolicy
from megainfer.manifest.compiler import try_compile_day0_manifest
from megainfer.manifest.runtime import ManifestModel
from megainfer.megainfer_rs import decode_replica_frame_header
from megainfer.models.registry import load_native_model
from megainfer.runtime.batch import BatchPhase, ExecutionBatch
from megainfer.runtime.cache import PagedKVCache
from megainfer.runtime.diffusion_engine import (
    AvatarStreamRequest,
    DiffusionEngine,
    DiffusionGenerationRequest,
    DLLMDenoiseRequest,
)


class _InProcessTPGroup:
    """Two-rank lockstep in-process collective for exact TP=2 numerical parity tests."""

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self._barrier = threading.Barrier(world_size)
        self._slots: list[tp.Tensor | None] = [None] * world_size
        self.reduce_calls: int = 0

    def rank_handle(self, rank: int) -> "_InProcessTPRank":
        return _InProcessTPRank(self, rank)

    def all_reduce(self, rank: int, tensor: tp.Tensor) -> None:
        self._slots[rank] = tensor.clone()
        self._barrier.wait()
        total = self._slots[0].clone()
        for r in range(1, self.world_size):
            total = total + self._slots[r]
        self._barrier.wait()
        tensor.copy_(total)
        if rank == 0:
            self.reduce_calls += 1


class _InProcessTPRank:
    def __init__(self, parent: _InProcessTPGroup, rank: int) -> None:
        self._parent = parent
        self.rank = rank
        self.world_size = parent.world_size
        self.enabled = parent.world_size > 1

    def all_reduce(self, tensor: Any) -> None:
        self._parent.all_reduce(self.rank, tensor)

    def broadcast_object(self, obj: Any, *, src: int = 0) -> Any:
        return obj

    def all_gather_object(self, obj: Any) -> list[Any]:
        return [obj] * self.world_size

    def barrier(self) -> None:
        self._parent._barrier.wait()

    def check_health(self) -> None:
        return None

    def close(self) -> None:
        return None


def _make_prefill_batch(tokens: list[int], device: str = "cpu") -> ExecutionBatch:
    n = len(tokens)
    return ExecutionBatch(
        input_ids=tp.tensor(tokens, dtype=tp.int64, device=device),
        positions=tp.arange(n, dtype=tp.int64, device=device),
        slot_mapping=tp.arange(n, dtype=tp.int64, device=device),
        block_tables=tp.tensor([[0]], dtype=tp.int32, device=device),
        sequence_lengths=tp.tensor([n], dtype=tp.int32, device=device),
        token_active=tp.ones((n,), dtype=tp.bool, device=device),
        query_start_loc=(0, n),
        query_lengths=(n,),
        context_lengths=(0,),
        phases=(BatchPhase.PREFILL,),
        sample_indices=tp.tensor([n - 1], dtype=tp.int64, device=device),
        page_size=16,
    )


def _make_decode_batch(token: int, pos: int, device: str = "cpu") -> ExecutionBatch:
    return ExecutionBatch(
        input_ids=tp.tensor([token], dtype=tp.int64, device=device),
        positions=tp.tensor([pos], dtype=tp.int64, device=device),
        slot_mapping=tp.tensor([pos], dtype=tp.int64, device=device),
        block_tables=tp.tensor([[0]], dtype=tp.int32, device=device),
        sequence_lengths=tp.tensor([pos + 1], dtype=tp.int32, device=device),
        token_active=tp.ones((1,), dtype=tp.bool, device=device),
        query_start_loc=(0, 1),
        query_lengths=(1,),
        context_lengths=(pos,),
        phases=(BatchPhase.DECODE,),
        sample_indices=tp.tensor([0], dtype=tp.int64, device=device),
        page_size=16,
    )


def _build_qwen3_dense_checkpoint(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    hidden, inter, heads, kv_heads, hd, vocab = 32, 64, 4, 2, 8, 48
    cfg = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": 2,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": hd,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "attention_bias": True,
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tp.manual_seed(123)
    tensors: dict[str, tp.Tensor] = {
        "model.embed_tokens.weight": tp.randn((vocab, hidden), dtype=tp.float32) * 0.1,
        "model.norm.weight": tp.ones((hidden,), dtype=tp.float32),
        "lm_head.weight": tp.randn((vocab, hidden), dtype=tp.float32) * 0.1,
    }
    for i in range(2):
        p = f"model.layers.{i}"
        tensors[f"{p}.input_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        tensors[f"{p}.post_attention_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        tensors[f"{p}.self_attn.q_proj.weight"] = tp.randn((heads * hd, hidden), dtype=tp.float32) * 0.1
        tensors[f"{p}.self_attn.k_proj.weight"] = tp.randn((kv_heads * hd, hidden), dtype=tp.float32) * 0.1
        tensors[f"{p}.self_attn.v_proj.weight"] = tp.randn((kv_heads * hd, hidden), dtype=tp.float32) * 0.1
        tensors[f"{p}.self_attn.o_proj.weight"] = tp.randn((hidden, heads * hd), dtype=tp.float32) * 0.1
        tensors[f"{p}.self_attn.q_proj.bias"] = tp.randn((heads * hd,), dtype=tp.float32) * 0.05
        tensors[f"{p}.self_attn.k_proj.bias"] = tp.randn((kv_heads * hd,), dtype=tp.float32) * 0.05
        tensors[f"{p}.self_attn.v_proj.bias"] = tp.randn((kv_heads * hd,), dtype=tp.float32) * 0.05
        tensors[f"{p}.self_attn.o_proj.bias"] = tp.randn((hidden,), dtype=tp.float32) * 0.05
        tensors[f"{p}.self_attn.q_norm.weight"] = tp.ones((hd,), dtype=tp.float32)
        tensors[f"{p}.self_attn.k_norm.weight"] = tp.ones((hd,), dtype=tp.float32)
        tensors[f"{p}.mlp.gate_proj.weight"] = tp.randn((inter, hidden), dtype=tp.float32) * 0.1
        tensors[f"{p}.mlp.up_proj.weight"] = tp.randn((inter, hidden), dtype=tp.float32) * 0.1
        tensors[f"{p}.mlp.down_proj.weight"] = tp.randn((hidden, inter), dtype=tp.float32) * 0.1
    tp.save(tensors, str(root / "model.safetensors"))
    return root


def _build_gpt_oss_moe_checkpoint(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    hidden, moe_inter, heads, kv_heads, hd, vocab, n_exp = 32, 32, 4, 2, 8, 48, 4
    cfg = {
        "model_type": "gpt_oss",
        "architectures": ["GptOssForCausalLM"],
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": moe_inter,
        "num_hidden_layers": 1,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": hd,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "attention_bias": True,
        "num_local_experts": n_exp,
        "num_experts_per_tok": 2,
        "swiglu_limit": 7.0,
        "layer_types": ["full_attention"],
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tp.manual_seed(456)
    p = "model.layers.0"
    tensors: dict[str, tp.Tensor] = {
        "model.embed_tokens.weight": tp.randn((vocab, hidden), dtype=tp.float32) * 0.1,
        "model.norm.weight": tp.ones((hidden,), dtype=tp.float32),
        "lm_head.weight": tp.randn((vocab, hidden), dtype=tp.float32) * 0.1,
        f"{p}.input_layernorm.weight": tp.ones((hidden,), dtype=tp.float32),
        f"{p}.post_attention_layernorm.weight": tp.ones((hidden,), dtype=tp.float32),
        f"{p}.self_attn.q_proj.weight": tp.randn((heads * hd, hidden), dtype=tp.float32) * 0.1,
        f"{p}.self_attn.k_proj.weight": tp.randn((kv_heads * hd, hidden), dtype=tp.float32) * 0.1,
        f"{p}.self_attn.v_proj.weight": tp.randn((kv_heads * hd, hidden), dtype=tp.float32) * 0.1,
        f"{p}.self_attn.o_proj.weight": tp.randn((hidden, heads * hd), dtype=tp.float32) * 0.1,
        f"{p}.self_attn.q_proj.bias": tp.randn((heads * hd,), dtype=tp.float32) * 0.05,
        f"{p}.self_attn.k_proj.bias": tp.randn((kv_heads * hd,), dtype=tp.float32) * 0.05,
        f"{p}.self_attn.v_proj.bias": tp.randn((kv_heads * hd,), dtype=tp.float32) * 0.05,
        f"{p}.self_attn.o_proj.bias": tp.randn((hidden,), dtype=tp.float32) * 0.05,
        f"{p}.self_attn.sinks": tp.randn((heads,), dtype=tp.float32) * 0.2,
        f"{p}.mlp.router.weight": tp.randn((n_exp, hidden), dtype=tp.float32) * 0.1,
        f"{p}.mlp.router.bias": tp.randn((n_exp,), dtype=tp.float32) * 0.05,
        f"{p}.mlp.experts.gate_up_proj": tp.randn((n_exp, hidden, 2 * moe_inter), dtype=tp.float32) * 0.1,
        f"{p}.mlp.experts.gate_up_proj_bias": tp.randn((n_exp, 2 * moe_inter), dtype=tp.float32) * 0.05,
        f"{p}.mlp.experts.down_proj": tp.randn((n_exp, moe_inter, hidden), dtype=tp.float32) * 0.1,
        f"{p}.mlp.experts.down_proj_bias": tp.randn((n_exp, hidden), dtype=tp.float32) * 0.05,
    }
    tp.save(tensors, str(root / "model.safetensors"))
    return root


def _verify_tp2_matches_tp1(ckpt: Path) -> None:
    policy = KernelPolicy(use_triton=False)
    bindings = bind_kernel_plan(policy, device="cpu", dtype=tp.float32)
    manifest = try_compile_day0_manifest(ckpt, dtype="float32")
    assert manifest is not None

    ref_model, _ = ManifestModel.from_manifest(
        manifest,
        ckpt,
        device="cpu",
        dtype=tp.float32,
        kernel_policy=policy,
        kernel_bindings=bindings,
        _already_verified=True,
    )
    ref_cache = PagedKVCache(
        num_layers=ref_model.num_kv_cache_layers,
        num_pages=4,
        page_size=16,
        num_kv_heads=ref_model.config.num_key_value_heads,
        head_dim=ref_model.config.head_dim,
        dtype=tp.float32,
        device="cpu",
    )
    prefill = _make_prefill_batch([1, 5, 9, 13])
    decode = _make_decode_batch(7, pos=4)
    with tp.inference_mode():
        ref_pre = ref_model(prefill, ref_cache)
        ref_dec = ref_model(decode, ref_cache)

    group = _InProcessTPGroup(world_size=2)
    tp_models: list[ManifestModel] = []
    tp_caches: list[PagedKVCache] = []
    for r in range(2):
        m, _ = ManifestModel.from_manifest(
            manifest,
            ckpt,
            device="cpu",
            dtype=tp.float32,
            kernel_policy=policy,
            kernel_bindings=bindings,
            tp_size=2,
            tp_rank=r,
            collective=group.rank_handle(r),
            _already_verified=True,
        )
        assert m.config.num_attention_heads == ref_model.config.num_attention_heads // 2
        assert m.config.num_key_value_heads == ref_model.config.num_key_value_heads // 2
        tp_models.append(m)
        tp_caches.append(
            PagedKVCache(
                num_layers=m.num_kv_cache_layers,
                num_pages=4,
                page_size=16,
                num_kv_heads=m.config.num_key_value_heads,
                head_dim=m.config.head_dim,
                dtype=tp.float32,
                device="cpu",
            )
        )

    pre_outs: list[tp.Tensor | None] = [None, None]
    dec_outs: list[tp.Tensor | None] = [None, None]

    def _run_rank(r: int) -> None:
        with tp.inference_mode():
            pre_outs[r] = tp_models[r](prefill, tp_caches[r])
            dec_outs[r] = tp_models[r](decode, tp_caches[r])

    threads = [threading.Thread(target=_run_rank, args=(r,)) for r in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert group.reduce_calls > 0
    for r in range(2):
        assert pre_outs[r] is not None and dec_outs[r] is not None
        assert float((pre_outs[r] - ref_pre).abs().max().item()) < 1e-4
        assert float((dec_outs[r] - ref_dec).abs().max().item()) < 1e-4


def test_manifest_model_tp2_dense_and_moe_parity(tmp_path: Path) -> None:
    """TP=2 ManifestModel matches TP=1 exactly for Dense GQA+Bias and GPT-OSS MoE+Sinks."""

    dense_ckpt = _build_qwen3_dense_checkpoint(tmp_path / "qwen3_dense")
    _verify_tp2_matches_tp1(dense_ckpt)

    moe_ckpt = _build_gpt_oss_moe_checkpoint(tmp_path / "gpt_oss_moe")
    _verify_tp2_matches_tp1(moe_ckpt)


def test_load_native_model_is_manifest_first_with_tp2(tmp_path: Path) -> None:
    """Standard checkpoints route Manifest-First through load_native_model including TP=2."""

    ckpt = _build_qwen3_dense_checkpoint(tmp_path / "qwen3_router")
    policy = KernelPolicy(use_triton=False)
    bindings = bind_kernel_plan(policy, device="cpu", dtype=tp.float32)
    group = _InProcessTPGroup(world_size=2)

    model, report = load_native_model(
        ckpt,
        device="cpu",
        dtype=tp.float32,
        kernel_policy=policy,
        kernel_bindings=bindings,
        tp_size=2,
        tp_rank=0,
        collective=group.rank_handle(0),
    )
    assert isinstance(model, ManifestModel)
    assert model.tp_size == 2
    assert model.config.num_key_value_heads == 1
    assert report.tensor_count > 0


def test_diffusion_engine_live_weight_sync_legacy_cleanup_and_rust_frames() -> None:
    """DiffusionEngine serves DiT, dLLM & Avatar + zero-disk weight sync + Rust protocol frames."""

    # 1. Verify legacy TeaCache fields/kwargs are gone from contracts
    assert not hasattr(DiTGeometry(), "teacache_threshold")
    assert "use_teacache" not in inspect.signature(UniversalDiTModel.sample_ode).parameters
    assert "use_teacache" not in inspect.signature(AvatarFlowModel.stream_chunks).parameters

    # 2. DiT Engine + DBCache + HiCache + Live Weight Sync
    dit = UniversalDiTModel(
        DiTGeometry(
            modality="image",
            in_channels=16,
            out_channels=16,
            hidden_size=48,
            num_hidden_layers=4,
            num_attention_heads=4,
            patch_size=(2, 2),
            cond_dim=24,
            pooled_cond_dim=24,
        ),
        device="cpu",
        dtype=tp.float32,
    )
    dit_engine = DiffusionEngine(
        dit,
        default_dit_cache=DiTCacheConfig(
            strategy="dbcache",
            dbcache=DBCacheConfig(
                fn_compute_blocks=1,
                bn_compute_blocks=1,
                residual_diff_threshold=10.0,
                max_warmup_steps=2,
            ),
            calibrator=CalibratorConfig(kind="hicache", order=2, max_warmup_steps=2),
            enable_cross_attn_kv_cache=True,
        ),
    )
    res = dit_engine.generate_latents(
        DiffusionGenerationRequest(
            shape=(1, 6, 16),
            num_steps=8,
            context=tp.randn((1, 4, 24), dtype=tp.float32),
            pooled_cond=tp.randn((1, 24), dtype=tp.float32),
        )
    )
    assert res.latents.shape == (1, 6, 16)
    assert res.cached_steps > 0
    assert res.weight_version == 0
    assert res.cache_telemetry is not None and res.cache_telemetry["cross_attn_kv_hits"] > 0

    old_digest = dit_engine.weight_digest
    sync = dit_engine.update_weights(
        {"out_proj.weight": dit.out_proj.weight.detach() + 0.01}
    )
    assert sync["weight_version"] == 1
    assert sync["weight_digest"] != old_digest
    assert dit_engine.snapshot_metrics()["requests_completed"] == 1

    # 3. Block dLLM Engine + Fast-dLLM Prefix KV-Cache
    dllm = UniversalBlockDiffusionLM(
        BlockDiffusionLMGeometry(
            vocab_size=64,
            hidden_size=48,
            intermediate_size=96,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=12,
            mask_token_id=63,
            block_size=4,
            num_denoise_steps=3,
        ),
        device="cpu",
        dtype=tp.float32,
    )
    dllm_engine = DiffusionEngine(
        dllm,
        default_dllm_cache=DLLMCacheConfig(enable_prefix_cache=True),
    )
    d_res = dllm_engine.generate_tokens(DLLMDenoiseRequest(prompt_ids=[1, 2, 3], num_blocks=2))
    assert len(d_res.token_ids) == 8
    assert d_res.cache_telemetry is not None and d_res.cache_telemetry["prefix_kv_hits"] > 0

    # 4. Streaming Avatar Engine + RollingTemporalKVCache
    avatar = AvatarFlowModel(
        AvatarGeometry(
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
        ),
        device="cpu",
        dtype=tp.float32,
    )
    avatar_engine = DiffusionEngine(
        avatar,
        default_dit_cache=DiTCacheConfig(
            strategy="dbcache",
            dbcache=DBCacheConfig(
                fn_compute_blocks=1,
                bn_compute_blocks=1,
                residual_diff_threshold=10.0,
                max_warmup_steps=1,
            ),
            enable_cross_attn_kv_cache=True,
        ),
        default_temporal_cache=RollingTemporalCacheConfig(
            max_window_tokens=16, sink_tokens=4
        ),
    )
    chunks = list(
        avatar_engine.stream_avatar(
            AvatarStreamRequest(
                mel_chunks=[tp.randn((1, 16, 20), dtype=tp.float32) for _ in range(3)],
                identity_embed=tp.randn((1, 24), dtype=tp.float32),
                num_steps=4,
            )
        )
    )
    assert len(chunks) == 3
    assert chunks[-1].temporal_kv_tokens_reused > 0
    assert avatar_engine.snapshot_metrics()["chunks_emitted"] == 3

    # 5. Rust MGLM v6 protocol round-trip for Diffusion / Avatar frames
    for ft in (
        FrameType.SUBMIT_DIFFUSION,
        FrameType.DIFFUSION_RESULT,
        FrameType.SUBMIT_AVATAR_STREAM,
        FrameType.AVATAR_CHUNK,
    ):
        raw = _encode_frame(ft, {"kind": ft.name, "ok": True})
        decoded_kind, body_len = decode_replica_frame_header(raw[:10])
        assert decoded_kind == int(ft)
        assert body_len == len(raw) - 10
