"""Frontier 2025/2026 Day-0 models & Universal Speculative Decoding verification.

Covers:
1. GPT-OSS (OpenAI open-weight MoE): Attention Sinks + Clamped/Biased SwiGLU
   (alpha=1.702, limit=7.0) + Router & Expert Biases + Alternating Sliding
   Window Attention + 3D Experts -> zero-step Engine boot + megaTrain parity
   + Rust verify!
2. Llama-4 iRoPE: NoPE layers (`no_rope_layers`) + QK L2-Norm (`use_qk_norm`)
   + Attention Temperature Tuning (`attn_temperature_tuning`) + 3D Experts +
   Shared Expert -> zero-step Engine boot + megaTrain parity + Rust verify!
3. Universal Day-0 Speculative Decoding on ManifestModel:
   - `speculative_mode="mtp"` with DeepSeek-V3/R1 in-checkpoint MTP
     (`model.layers.{N}.{enorm,hnorm,eh_proj,shared_head.norm,...}`), verifying
     exact greedy token equivalence with `speculative_mode="off"` and live
     draft generation (`speculative_draft_tokens > 0`).
   - `speculative_mode="mtp"` with external `--speculative-model-path`
     EAGLE/MTP draft head.
   - `speculative_mode="dflash"`, `"suffix"`, and `"ngram"` on unseen Day-0
     ManifestModel with exact greedy token equivalence.
   - RTX 3090 GPU CUDA + Triton Day-0 `speculative_mode="mtp"` and `"dflash"`.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import tensorplay as tp
from tensorplay.serialization import save

from megainfer.contracts.request import SamplingParams
from megainfer.kernels.ops import KernelPolicy
from megainfer.manifest import (
    ManifestModel,
    compile_checkpoint_to_manifest,
    verify_manifest_package,
)
from megainfer.runtime.batch import BatchPhase, ExecutionBatch
from megainfer.runtime.cache import PagedKVCache
from megainfer.runtime.engine import Engine, EngineConfig
from synthetic_fixtures import write_tiny_tokenizer


def _add_tokenizer(root: Path) -> None:
    write_tiny_tokenizer(root)
    (root / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "eos_token": "<|content_model_end_sampling|>",
                "pad_token": None,
                "chat_template": "{% for m in messages %}{{ m['content'] }}{% endfor %}",
            }
        ),
        encoding="utf-8",
    )


def _assert_parity_and_train(
    ckpt: Path,
    *,
    tokens: list[int],
    num_layers: int,
    kv_heads: int,
    head_dim: int,
    atol: float = 2e-4,
) -> None:
    from megatrain import BaseTrainer, TrainerConfig, TrainSample, collate
    from megatrain.models import ManifestCausalLMForTraining
    from megatrain.trainer import TensorBatch

    manifest, _ = compile_checkpoint_to_manifest(ckpt, dtype="float32", write=False)
    serving_model, _ = ManifestModel.from_manifest(
        manifest,
        ckpt,
        device="cpu",
        dtype=tp.float32,
        kernel_policy=KernelPolicy(use_triton=False),
    )
    train_model, report = ManifestCausalLMForTraining.from_pretrained(
        ckpt, device="cpu", dtype=tp.float32
    )
    assert report["unexpected"] == 0

    train_logits = train_model(
        TensorBatch(collate([TrainSample(tokens, [1] * len(tokens))]), device="cpu")
    )[0]

    cache = PagedKVCache(
        num_layers=num_layers,
        num_pages=4,
        page_size=4,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        dtype=tp.float32,
        device="cpu",
    )
    pos = tp.arange(len(tokens), dtype=tp.int64)
    batch = ExecutionBatch(
        input_ids=tp.tensor(tokens, dtype=tp.int64),
        positions=pos,
        slot_mapping=pos,
        block_tables=tp.tensor([[0, 1]], dtype=tp.int32),
        sequence_lengths=tp.tensor([len(tokens)], dtype=tp.int32),
        token_active=tp.ones(len(tokens), dtype=tp.bool),
        query_start_loc=(0, len(tokens)),
        query_lengths=(len(tokens),),
        context_lengths=(0,),
        phases=(BatchPhase.PREFILL,),
        page_size=4,
        sample_indices=tp.tensor([len(tokens) - 1], dtype=tp.int64),
    )
    serving_last = serving_model(batch, cache)[-1]
    diff = float((train_logits[-1] - serving_last).abs().max().item())
    assert diff < atol, f"frontier parity diff={diff}"

    trainer = BaseTrainer(train_model, TrainerConfig(device="cpu", learning_rate=1e-3))
    metrics = trainer.train_step(collate([TrainSample(tokens, [0, 1, 1, 1, 1, 1])]))
    assert metrics["train/loss"] > 0.0


def _assert_rust_verify(ckpt: Path) -> None:
    manifest, _ = compile_checkpoint_to_manifest(ckpt, dtype="bfloat16", write=True)
    verified, report = verify_manifest_package(ckpt, check_weights=True)
    assert report.ok
    rust_bin = (
        Path(__file__).resolve().parents[1]
        / "rust"
        / "target"
        / "debug"
        / "megainfer-manifest-verify"
    )
    if rust_bin.is_file():
        res = subprocess.run(
            [str(rust_bin), str(ckpt)],
            check=True,
            capture_output=True,
            text=True,
        )
        assert f"digest={verified.manifest_digest}" in res.stdout
        assert f"digest={manifest.manifest_digest}" in res.stdout


def test_day0_gpt_oss_sinks_clamped_swiglu_sliding_window_and_llama4_irope(
    tmp_path: Path,
) -> None:
    vocab, hidden, moe_inter = 160, 32, 24
    heads, kv_heads, head_dim, num_layers, num_experts = 4, 2, 8, 2, 4
    tokens = [65, 66, 67, 68, 69, 70]
    scale = 0.06

    # 1. GPT-OSS (OpenAI open-weight MoE): sinks + clamped biased SwiGLU +
    #    router/expert bias + alternating sliding_window=3 + 3D experts!
    oss = tmp_path / "day0_gpt_oss"
    oss.mkdir()
    _add_tokenizer(oss)
    (oss / "config.json").write_text(
        json.dumps(
            {
                "model_type": "gpt_oss",
                "architectures": ["GptOssForCausalLM"],
                "vocab_size": vocab,
                "hidden_size": hidden,
                "intermediate_size": moe_inter,
                "moe_intermediate_size": moe_inter,
                "num_local_experts": num_experts,
                "num_experts_per_tok": 2,
                "norm_topk_prob": True,
                "num_hidden_layers": num_layers,
                "num_attention_heads": heads,
                "num_key_value_heads": kv_heads,
                "head_dim": head_dim,
                "max_position_embeddings": 128,
                "sliding_window": 3,
                "layer_types": ["sliding_attention", "full_attention"],
                "rms_norm_eps": 1e-5,
                "rope_theta": 150000.0,
                "swiglu_limit": 7.0,
                "tie_word_embeddings": False,
                "eos_token_id": 159,
            }
        ),
        encoding="utf-8",
    )
    tp.manual_seed(301)
    w_oss: dict[str, tp.Tensor] = {
        "model.embed_tokens.weight": tp.randn((vocab, hidden), dtype=tp.float32) * scale,
        "model.norm.weight": tp.ones((hidden,), dtype=tp.float32),
        "lm_head.weight": tp.randn((vocab, hidden), dtype=tp.float32) * scale,
    }
    for i in range(num_layers):
        p = f"model.layers.{i}"
        w_oss[f"{p}.input_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        w_oss[f"{p}.post_attention_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        w_oss[f"{p}.self_attn.q_proj.weight"] = tp.randn((hidden, hidden), dtype=tp.float32) * scale
        w_oss[f"{p}.self_attn.k_proj.weight"] = (
            tp.randn((kv_heads * head_dim, hidden), dtype=tp.float32) * scale
        )
        w_oss[f"{p}.self_attn.v_proj.weight"] = (
            tp.randn((kv_heads * head_dim, hidden), dtype=tp.float32) * scale
        )
        w_oss[f"{p}.self_attn.o_proj.weight"] = tp.randn((hidden, hidden), dtype=tp.float32) * scale
        w_oss[f"{p}.self_attn.q_proj.bias"] = tp.randn((hidden,), dtype=tp.float32) * scale
        w_oss[f"{p}.self_attn.k_proj.bias"] = (
            tp.randn((kv_heads * head_dim,), dtype=tp.float32) * scale
        )
        w_oss[f"{p}.self_attn.v_proj.bias"] = (
            tp.randn((kv_heads * head_dim,), dtype=tp.float32) * scale
        )
        w_oss[f"{p}.self_attn.o_proj.bias"] = tp.randn((hidden,), dtype=tp.float32) * scale
        w_oss[f"{p}.self_attn.sinks"] = tp.randn((heads,), dtype=tp.float32) * 0.5
        w_oss[f"{p}.mlp.router.weight"] = tp.randn((num_experts, hidden), dtype=tp.float32) * scale
        w_oss[f"{p}.mlp.router.bias"] = tp.randn((num_experts,), dtype=tp.float32) * 0.1
        w_oss[f"{p}.mlp.experts.gate_up_proj"] = (
            tp.randn((num_experts, hidden, 2 * moe_inter), dtype=tp.float32) * scale
        )
        w_oss[f"{p}.mlp.experts.gate_up_proj_bias"] = (
            tp.randn((num_experts, 2 * moe_inter), dtype=tp.float32) * 0.05
        )
        w_oss[f"{p}.mlp.experts.down_proj"] = (
            tp.randn((num_experts, moe_inter, hidden), dtype=tp.float32) * scale
        )
        w_oss[f"{p}.mlp.experts.down_proj_bias"] = (
            tp.randn((num_experts, hidden), dtype=tp.float32) * 0.05
        )
    save(w_oss, oss / "model.safetensors")

    # Zero-step Day-0 Engine boot (NO manifest.json on disk!).
    engine = Engine(
        EngineConfig(
            model_path=str(oss),
            device="cpu",
            dtype="bfloat16",
            use_triton=False,
            enable_cuda_graph=False,
            max_model_len=64,
            max_cache_tokens=64,
            max_num_sequences=2,
            max_num_batched_tokens=32,
            prefill_chunk_size=16,
            mixed_prefill_chunk_size=16,
            page_size=4,
            min_runtime_memory_bytes=1024,
        )
    )
    try:
        assert isinstance(engine.model, ManifestModel)
        req = engine.add_request(
            tokens, max_new_tokens=3, sampling=SamplingParams(temperature=0.0)
        )
        (out,) = engine.run_until_complete((req,))
        assert len(out.token_ids) == 3
    finally:
        engine.close()

    _assert_parity_and_train(
        oss, tokens=tokens, num_layers=num_layers, kv_heads=kv_heads, head_dim=head_dim
    )
    _assert_rust_verify(oss)

    # 2. Llama-4 iRoPE: no_rope_layers=[1, 0] (layer 0 RoPE + QK L2-Norm,
    #    layer 1 NoPE + Attention Temperature Tuning) + 3D experts + shared expert!
    l4 = tmp_path / "day0_llama4_irope"
    l4.mkdir()
    _add_tokenizer(l4)
    (l4 / "config.json").write_text(
        json.dumps(
            {
                "model_type": "day0_llama4_irope",
                "vocab_size": vocab,
                "hidden_size": hidden,
                "intermediate_size": moe_inter,
                "moe_intermediate_size": moe_inter,
                "n_shared_experts": 1,
                "num_local_experts": num_experts,
                "num_experts_per_tok": 2,
                "norm_topk_prob": True,
                "num_hidden_layers": num_layers,
                "num_attention_heads": heads,
                "num_key_value_heads": kv_heads,
                "head_dim": head_dim,
                "max_position_embeddings": 128,
                "rms_norm_eps": 1e-5,
                "rope_theta": 500000.0,
                "no_rope_layers": [1, 0],
                "use_qk_norm": True,
                "attn_temperature_tuning": True,
                "floor_scale": 4.0,
                "attn_scale": 0.25,
                "tie_word_embeddings": False,
                "eos_token_id": 159,
            }
        ),
        encoding="utf-8",
    )
    tp.manual_seed(307)
    w_l4: dict[str, tp.Tensor] = {
        "model.embed_tokens.weight": tp.randn((vocab, hidden), dtype=tp.float32) * scale,
        "model.norm.weight": tp.ones((hidden,), dtype=tp.float32),
        "lm_head.weight": tp.randn((vocab, hidden), dtype=tp.float32) * scale,
    }
    for i in range(num_layers):
        p = f"model.layers.{i}"
        w_l4[f"{p}.input_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        w_l4[f"{p}.post_attention_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        w_l4[f"{p}.self_attn.q_proj.weight"] = tp.randn((hidden, hidden), dtype=tp.float32) * scale
        w_l4[f"{p}.self_attn.k_proj.weight"] = (
            tp.randn((kv_heads * head_dim, hidden), dtype=tp.float32) * scale
        )
        w_l4[f"{p}.self_attn.v_proj.weight"] = (
            tp.randn((kv_heads * head_dim, hidden), dtype=tp.float32) * scale
        )
        w_l4[f"{p}.self_attn.o_proj.weight"] = tp.randn((hidden, hidden), dtype=tp.float32) * scale
        w_l4[f"{p}.mlp.gate.weight"] = tp.randn((num_experts, hidden), dtype=tp.float32) * scale
        w_l4[f"{p}.mlp.experts.gate_up_proj"] = (
            tp.randn((num_experts, 2 * moe_inter, hidden), dtype=tp.float32) * scale
        )
        w_l4[f"{p}.mlp.experts.down_proj"] = (
            tp.randn((num_experts, hidden, moe_inter), dtype=tp.float32) * scale
        )
        w_l4[f"{p}.mlp.shared_expert.gate_proj.weight"] = (
            tp.randn((moe_inter, hidden), dtype=tp.float32) * scale
        )
        w_l4[f"{p}.mlp.shared_expert.up_proj.weight"] = (
            tp.randn((moe_inter, hidden), dtype=tp.float32) * scale
        )
        w_l4[f"{p}.mlp.shared_expert.down_proj.weight"] = (
            tp.randn((hidden, moe_inter), dtype=tp.float32) * scale
        )
    save(w_l4, l4 / "model.safetensors")

    _assert_parity_and_train(
        l4, tokens=tokens, num_layers=num_layers, kv_heads=kv_heads, head_dim=head_dim
    )
    _assert_rust_verify(l4)


def _write_day0_model_with_mtp(
    root: Path,
    *,
    mtp_style: str = "deepseek_inline",  # "deepseek_inline" | "external_eagle"
    dtype: tp.dtype = tp.float32,
    hidden: int = 32,
    inter: int = 64,
    heads: int = 4,
    kv_heads: int = 2,
) -> tuple[Path, Path | None]:
    root.mkdir(parents=True, exist_ok=True)
    _add_tokenizer(root)
    vocab, num_layers = 160, 2
    head_dim = hidden // heads
    (root / "config.json").write_text(
        json.dumps(
            {
                "model_type": "day0_spec_target",
                "vocab_size": vocab,
                "hidden_size": hidden,
                "intermediate_size": inter,
                "num_hidden_layers": num_layers,
                "num_attention_heads": heads,
                "num_key_value_heads": kv_heads,
                "head_dim": head_dim,
                "max_position_embeddings": 128,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "tie_word_embeddings": False,
                "eos_token_id": 159,
            }
        ),
        encoding="utf-8",
    )
    tp.manual_seed(409)
    scale = 0.06
    w: dict[str, tp.Tensor] = {
        "model.embed_tokens.weight": tp.randn((vocab, hidden), dtype=dtype) * scale,
        "model.norm.weight": tp.ones((hidden,), dtype=dtype),
        "lm_head.weight": tp.randn((vocab, hidden), dtype=dtype) * scale,
    }
    for i in range(num_layers):
        p = f"model.layers.{i}"
        w[f"{p}.input_layernorm.weight"] = tp.ones((hidden,), dtype=dtype)
        w[f"{p}.post_attention_layernorm.weight"] = tp.ones((hidden,), dtype=dtype)
        w[f"{p}.self_attn.q_proj.weight"] = tp.randn((hidden, hidden), dtype=dtype) * scale
        w[f"{p}.self_attn.k_proj.weight"] = (
            tp.randn((kv_heads * head_dim, hidden), dtype=dtype) * scale
        )
        w[f"{p}.self_attn.v_proj.weight"] = (
            tp.randn((kv_heads * head_dim, hidden), dtype=dtype) * scale
        )
        w[f"{p}.self_attn.o_proj.weight"] = tp.randn((hidden, hidden), dtype=dtype) * scale
        w[f"{p}.mlp.gate_proj.weight"] = tp.randn((inter, hidden), dtype=dtype) * scale
        w[f"{p}.mlp.up_proj.weight"] = tp.randn((inter, hidden), dtype=dtype) * scale
        w[f"{p}.mlp.down_proj.weight"] = tp.randn((hidden, inter), dtype=dtype) * scale

    mtp_tensors: dict[str, tp.Tensor] = {}
    if mtp_style == "deepseek_inline":
        # DeepSeek-V3 / R1 / MiMo style: MTP layer appended at model.layers.{num_layers}.*
        mp = f"model.layers.{num_layers}"
        mtp_tensors[f"{mp}.enorm.weight"] = tp.ones((hidden,), dtype=dtype)
        mtp_tensors[f"{mp}.hnorm.weight"] = tp.ones((hidden,), dtype=dtype)
        mtp_tensors[f"{mp}.eh_proj.weight"] = tp.randn((hidden, 2 * hidden), dtype=dtype) * scale
        mtp_tensors[f"{mp}.shared_head.norm.weight"] = tp.ones((hidden,), dtype=dtype)
        mtp_tensors[f"{mp}.input_layernorm.weight"] = tp.ones((hidden,), dtype=dtype)
        mtp_tensors[f"{mp}.post_attention_layernorm.weight"] = tp.ones((hidden,), dtype=dtype)
        mtp_tensors[f"{mp}.self_attn.q_proj.weight"] = (
            tp.randn((hidden, hidden), dtype=dtype) * scale
        )
        mtp_tensors[f"{mp}.self_attn.k_proj.weight"] = (
            tp.randn((kv_heads * head_dim, hidden), dtype=dtype) * scale
        )
        mtp_tensors[f"{mp}.self_attn.v_proj.weight"] = (
            tp.randn((kv_heads * head_dim, hidden), dtype=dtype) * scale
        )
        mtp_tensors[f"{mp}.self_attn.o_proj.weight"] = (
            tp.randn((hidden, hidden), dtype=dtype) * scale
        )
        mtp_tensors[f"{mp}.mlp.gate_proj.weight"] = tp.randn((inter, hidden), dtype=dtype) * scale
        mtp_tensors[f"{mp}.mlp.up_proj.weight"] = tp.randn((inter, hidden), dtype=dtype) * scale
        mtp_tensors[f"{mp}.mlp.down_proj.weight"] = tp.randn((hidden, inter), dtype=dtype) * scale
        w.update(mtp_tensors)
        save(w, root / "model.safetensors")
        return root, None

    if mtp_style == "eagle3":
        # Official EAGLE-3 external draft head:
        # - 3-layer target hidden feature fusion fc.weight (H, 3*H)
        # - midlayer taking cat([emb_norm, fused_hidden_norm]) -> q/k/v_proj (*, 2*H)
        # - compressed draft vocab lm_head (draft_vocab, H) + d2t offset table
        save(w, root / "model.safetensors")
        ext_dir = root.parent / f"{root.name}_eagle3"
        ext_dir.mkdir(parents=True, exist_ok=True)
        draft_vocab = 64
        (ext_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "eagle3",
                    "eagle_aux_hidden_state_layer_ids": [0, 1, 1],
                    "draft_vocab_size": draft_vocab,
                }
            ),
            encoding="utf-8",
        )
        mtp_tensors["fc.weight"] = tp.randn((hidden, 3 * hidden), dtype=dtype) * scale
        mtp_tensors["norm.weight"] = tp.ones((hidden,), dtype=dtype)
        mtp_tensors["midlayer.input_layernorm.weight"] = tp.ones((hidden,), dtype=dtype)
        mtp_tensors["midlayer.hidden_norm.weight"] = tp.ones((hidden,), dtype=dtype)
        mtp_tensors["midlayer.post_attention_layernorm.weight"] = tp.ones((hidden,), dtype=dtype)
        mtp_tensors["midlayer.self_attn.q_proj.weight"] = (
            tp.randn((hidden, 2 * hidden), dtype=dtype) * scale
        )
        mtp_tensors["midlayer.self_attn.k_proj.weight"] = (
            tp.randn((kv_heads * head_dim, 2 * hidden), dtype=dtype) * scale
        )
        mtp_tensors["midlayer.self_attn.v_proj.weight"] = (
            tp.randn((kv_heads * head_dim, 2 * hidden), dtype=dtype) * scale
        )
        mtp_tensors["midlayer.self_attn.o_proj.weight"] = (
            tp.randn((hidden, hidden), dtype=dtype) * scale
        )
        mtp_tensors["midlayer.mlp.gate_proj.weight"] = (
            tp.randn((inter, hidden), dtype=dtype) * scale
        )
        mtp_tensors["midlayer.mlp.up_proj.weight"] = (
            tp.randn((inter, hidden), dtype=dtype) * scale
        )
        mtp_tensors["midlayer.mlp.down_proj.weight"] = (
            tp.randn((hidden, inter), dtype=dtype) * scale
        )
        mtp_tensors["lm_head.weight"] = tp.randn((draft_vocab, hidden), dtype=dtype) * scale
        # Map draft ids [0..63] to target ids [64..127] via d2t = +64.
        mtp_tensors["d2t"] = tp.full((draft_vocab,), 64, dtype=tp.int64)
        save(mtp_tensors, ext_dir / "model.safetensors")
        return root, ext_dir

    # External EAGLE-2 / MTP draft head checkpoint passed via --speculative-model-path!
    save(w, root / "model.safetensors")
    ext_dir = root.parent / f"{root.name}_eagle_mtp"
    ext_dir.mkdir(parents=True, exist_ok=True)
    mtp_tensors["mtp.pre_fc_norm_embedding.weight"] = tp.ones((hidden,), dtype=dtype)
    mtp_tensors["mtp.pre_fc_norm_hidden.weight"] = tp.ones((hidden,), dtype=dtype)
    mtp_tensors["mtp.fc.weight"] = tp.randn((hidden, 2 * hidden), dtype=dtype) * scale
    mtp_tensors["mtp.norm.weight"] = tp.ones((hidden,), dtype=dtype)
    mtp_tensors["mtp.layers.0.input_layernorm.weight"] = tp.ones((hidden,), dtype=dtype)
    mtp_tensors["mtp.layers.0.post_attention_layernorm.weight"] = tp.ones((hidden,), dtype=dtype)
    mtp_tensors["mtp.layers.0.self_attn.q_proj.weight"] = (
        tp.randn((hidden, hidden), dtype=dtype) * scale
    )
    mtp_tensors["mtp.layers.0.self_attn.k_proj.weight"] = (
        tp.randn((kv_heads * head_dim, hidden), dtype=dtype) * scale
    )
    mtp_tensors["mtp.layers.0.self_attn.v_proj.weight"] = (
        tp.randn((kv_heads * head_dim, hidden), dtype=dtype) * scale
    )
    mtp_tensors["mtp.layers.0.self_attn.o_proj.weight"] = (
        tp.randn((hidden, hidden), dtype=dtype) * scale
    )
    mtp_tensors["mtp.layers.0.mlp.gate_proj.weight"] = (
        tp.randn((inter, hidden), dtype=dtype) * scale
    )
    mtp_tensors["mtp.layers.0.mlp.up_proj.weight"] = (
        tp.randn((inter, hidden), dtype=dtype) * scale
    )
    mtp_tensors["mtp.layers.0.mlp.down_proj.weight"] = (
        tp.randn((hidden, inter), dtype=dtype) * scale
    )
    save(mtp_tensors, ext_dir / "model.safetensors")
    return root, ext_dir


def test_day0_speculative_decoding_mtp_eagle_dflash_suffix_ngram_cpu(
    tmp_path: Path,
) -> None:
    """All speculative modes (mtp inline, eagle2, eagle3, dflash, suffix, ngram) match greedy."""

    prompt = [65, 66, 67, 68, 65, 66, 67, 68, 65, 66]

    def _run_mode(
        ckpt: Path,
        mode: str,
        *,
        spec_path: Path | None = None,
    ) -> tuple[tuple[int, ...], dict]:
        engine = Engine(
            EngineConfig(
                model_path=str(ckpt),
                device="cpu",
                dtype="bfloat16",
                use_triton=False,
                enable_cuda_graph=False,
                speculative_mode=mode,
                speculative_model_path=str(spec_path) if spec_path else None,
                max_model_len=64,
                max_cache_tokens=64,
                max_num_sequences=2,
                max_num_batched_tokens=32,
                prefill_chunk_size=16,
                mixed_prefill_chunk_size=16,
                page_size=4,
                min_runtime_memory_bytes=1024,
            )
        )
        try:
            assert isinstance(engine.model, ManifestModel)
            req = engine.add_request(
                prompt,
                max_new_tokens=8,
                sampling=SamplingParams(temperature=0.0),
            )
            (out,) = engine.run_until_complete((req,))
            return tuple(out.token_ids), engine.metrics.snapshot()
        finally:
            engine.close()

    # 1. DeepSeek-V3/R1 inline MTP + DFlash + Suffix + Ngram vs exact greedy baseline.
    inline_ckpt, _ = _write_day0_model_with_mtp(
        tmp_path / "inline_mtp", mtp_style="deepseek_inline"
    )
    baseline_tokens, _ = _run_mode(inline_ckpt, "off")
    assert len(baseline_tokens) == 8

    mtp_tokens, mtp_metrics = _run_mode(inline_ckpt, "mtp")
    assert mtp_tokens == baseline_tokens
    assert mtp_metrics["speculative_draft_tokens"] > 0

    for mode in ("dflash", "suffix", "ngram"):
        spec_tokens, spec_metrics = _run_mode(inline_ckpt, mode)
        assert spec_tokens == baseline_tokens, f"{mode} diverged from greedy off"
        assert spec_metrics["speculative_draft_attempts"] > 0

    # 2. External EAGLE-2 / MTP draft head via speculative_model_path.
    ext_ckpt, ext_mtp = _write_day0_model_with_mtp(
        tmp_path / "ext_target", mtp_style="external_eagle"
    )
    ext_base, _ = _run_mode(ext_ckpt, "off")
    ext_tokens, ext_metrics = _run_mode(ext_ckpt, "mtp", spec_path=ext_mtp)
    assert ext_tokens == ext_base
    assert ext_metrics["speculative_draft_tokens"] > 0

    # 3. External EAGLE-3 (3-layer feature fusion + 2H midlayer + compressed d2t vocab)
    #    with K-step autoregressive drafting (num_speculative_tokens > 1).
    e3_ckpt, e3_mtp = _write_day0_model_with_mtp(
        tmp_path / "eagle3_target", mtp_style="eagle3"
    )
    e3_base, _ = _run_mode(e3_ckpt, "off")
    e3_tokens, e3_metrics = _run_mode(e3_ckpt, "mtp", spec_path=e3_mtp)
    assert e3_tokens == e3_base
    assert e3_metrics["speculative_draft_tokens"] > e3_metrics["speculative_draft_attempts"]


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA GPU not available")
def test_day0_gpu_speculative_mtp_and_dflash_match_greedy(tmp_path: Path) -> None:
    """RTX 3090 GPU Triton + CUDA Graph: Day-0 MTP, EAGLE-3 & DFlash match greedy off."""

    ckpt, _ = _write_day0_model_with_mtp(
        tmp_path / "gpu_mtp",
        mtp_style="deepseek_inline",
        dtype=tp.bfloat16,
        hidden=128,
        inter=256,
        heads=4,
        kv_heads=2,
    )
    e3_ckpt, e3_mtp = _write_day0_model_with_mtp(
        tmp_path / "gpu_eagle3",
        mtp_style="eagle3",
        dtype=tp.bfloat16,
        hidden=128,
        inter=256,
        heads=4,
        kv_heads=2,
    )
    prompt = [65, 66, 67, 68, 69, 70, 65, 66, 67, 68]

    def _run_gpu(
        model_dir: Path,
        mode: str,
        *,
        cuda_graph: bool = True,
        spec_path: Path | None = None,
    ) -> tuple[tuple[int, ...], dict]:
        engine = Engine(
            EngineConfig(
                model_path=str(model_dir),
                device="cuda",
                dtype="bfloat16",
                use_triton=True,
                enable_cuda_graph=cuda_graph,
                cuda_graph_batch_sizes=(1, 2),
                speculative_mode=mode,
                speculative_model_path=str(spec_path) if spec_path else None,
                max_model_len=128,
                max_cache_tokens=128,
                max_num_sequences=2,
                max_num_batched_tokens=64,
                prefill_chunk_size=32,
                mixed_prefill_chunk_size=32,
                page_size=16,
                gpu_memory_utilization=0.25,
            )
        )
        try:
            assert isinstance(engine.model, ManifestModel)
            req = engine.add_request(
                prompt,
                max_new_tokens=8,
                sampling=SamplingParams(temperature=0.0),
            )
            (out,) = engine.run_until_complete((req,))
            return tuple(out.token_ids), engine.metrics.snapshot()
        finally:
            engine.close()

    base_tokens, _ = _run_gpu(ckpt, "off", cuda_graph=False)
    mtp_tokens, mtp_metrics = _run_gpu(ckpt, "mtp", cuda_graph=True)
    dflash_tokens, dflash_metrics = _run_gpu(ckpt, "dflash", cuda_graph=True)
    assert mtp_tokens == base_tokens
    assert dflash_tokens == base_tokens
    assert mtp_metrics["speculative_draft_tokens"] > 0
    assert mtp_metrics["graph_steps"] > 0
    assert dflash_metrics["speculative_draft_attempts"] > 0
    assert dflash_metrics["graph_steps"] > 0

    e3_base, _ = _run_gpu(e3_ckpt, "off", cuda_graph=False)
    e3_tokens, e3_metrics = _run_gpu(e3_ckpt, "mtp", cuda_graph=True, spec_path=e3_mtp)
    assert e3_tokens == e3_base
    assert e3_metrics["speculative_draft_tokens"] > e3_metrics["speculative_draft_attempts"]
    assert e3_metrics["graph_steps"] > 0


def _write_day0_hybrid_gdn(
    root: Path,
    *,
    dtype: tp.dtype = tp.float32,
    hidden: int = 64,
    inter: int = 128,
    heads: int = 4,
    kv_heads: int = 2,
    lin_k_heads: int = 2,
    lin_v_heads: int = 4,
    lin_k_dim: int = 16,
    lin_v_dim: int = 16,
    conv_k: int = 4,
) -> Path:
    """Create an unseen Day-0 Hybrid GatedDeltaNet + Full-Attention checkpoint."""

    root.mkdir(parents=True, exist_ok=True)
    vocab = 128
    head_dim = hidden // heads
    k_w = lin_k_heads * lin_k_dim
    v_w = lin_v_heads * lin_v_dim
    conv_w = 2 * k_w + v_w

    cfg = {
        "model_type": "day0_hybrid_gdn",
        "architectures": ["Day0HybridGDNForCausalLM"],
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": 3,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "layer_types": ["linear_attention", "full_attention", "linear_attention"],
        "linear_num_key_heads": lin_k_heads,
        "linear_num_value_heads": lin_v_heads,
        "linear_key_head_dim": lin_k_dim,
        "linear_value_head_dim": lin_v_dim,
        "linear_conv_kernel_dim": conv_k,
        "hidden_act": "silu",
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    _add_tokenizer(root)

    tp.manual_seed(202607)
    s = 0.04
    w: dict[str, tp.Tensor] = {
        "model.embed_tokens.weight": tp.randn((vocab, hidden), dtype=dtype) * s,
        "model.norm.weight": tp.ones((hidden,), dtype=dtype),
        "lm_head.weight": tp.randn((vocab, hidden), dtype=dtype) * s,
    }
    for i, ltype in enumerate(cfg["layer_types"]):
        p = f"model.layers.{i}"
        w[f"{p}.input_layernorm.weight"] = tp.ones((hidden,), dtype=dtype)
        w[f"{p}.post_attention_layernorm.weight"] = tp.ones((hidden,), dtype=dtype)
        if ltype == "linear_attention":
            w[f"{p}.linear_attn.in_proj_qkv.weight"] = tp.randn((conv_w, hidden), dtype=dtype) * s
            w[f"{p}.linear_attn.in_proj_z.weight"] = tp.randn((v_w, hidden), dtype=dtype) * s
            w[f"{p}.linear_attn.in_proj_b.weight"] = tp.randn((lin_v_heads, hidden), dtype=dtype) * s
            w[f"{p}.linear_attn.in_proj_a.weight"] = tp.randn((lin_v_heads, hidden), dtype=dtype) * s
            w[f"{p}.linear_attn.conv1d.weight"] = tp.randn((conv_w, 1, conv_k), dtype=dtype) * s
            w[f"{p}.linear_attn.A_log"] = tp.randn((lin_v_heads,), dtype=tp.float32) * 0.2 - 1.0
            w[f"{p}.linear_attn.dt_bias"] = tp.randn((lin_v_heads,), dtype=tp.float32) * 0.1
            w[f"{p}.linear_attn.norm.weight"] = tp.ones((lin_v_dim,), dtype=tp.float32)
            w[f"{p}.linear_attn.out_proj.weight"] = tp.randn((hidden, v_w), dtype=dtype) * s
        else:
            # Full attention layer with 2x q_proj output gate + QK-Norm (Qwen3.5 style).
            w[f"{p}.self_attn.q_proj.weight"] = tp.randn((2 * hidden, hidden), dtype=dtype) * s
            w[f"{p}.self_attn.k_proj.weight"] = (
                tp.randn((kv_heads * head_dim, hidden), dtype=dtype) * s
            )
            w[f"{p}.self_attn.v_proj.weight"] = (
                tp.randn((kv_heads * head_dim, hidden), dtype=dtype) * s
            )
            w[f"{p}.self_attn.q_norm.weight"] = tp.ones((head_dim,), dtype=dtype)
            w[f"{p}.self_attn.k_norm.weight"] = tp.ones((head_dim,), dtype=dtype)
            w[f"{p}.self_attn.o_proj.weight"] = tp.randn((hidden, hidden), dtype=dtype) * s
        w[f"{p}.mlp.gate_proj.weight"] = tp.randn((inter, hidden), dtype=dtype) * s
        w[f"{p}.mlp.up_proj.weight"] = tp.randn((inter, hidden), dtype=dtype) * s
        w[f"{p}.mlp.down_proj.weight"] = tp.randn((hidden, inter), dtype=dtype) * s
    save(w, root / "model.safetensors")
    return root


def test_day0_hybrid_gated_delta_net_cpu_train_parity_and_rust(tmp_path: Path) -> None:
    """Day-0 Hybrid GatedDeltaNet + Full-Attention: Engine + megaTrain parity + Rust verify."""

    ckpt = _write_day0_hybrid_gdn(tmp_path / "hybrid_gdn_cpu", dtype=tp.bfloat16)
    prompt = [65, 66, 67, 68, 69]

    # 1. megaInfer zero-step Day-0 Engine with HybridCache (prefill + multi-step decode).
    engine = Engine(
        EngineConfig(
            model_path=str(ckpt),
            device="cpu",
            dtype="bfloat16",
            use_triton=False,
            enable_cuda_graph=False,
            max_model_len=64,
            max_cache_tokens=64,
            max_num_sequences=2,
            max_num_batched_tokens=32,
            prefill_chunk_size=16,
            mixed_prefill_chunk_size=16,
            page_size=4,
            min_runtime_memory_bytes=1024,
        )
    )
    try:
        assert isinstance(engine.model, ManifestModel)
        assert hasattr(engine.cache, "gdn")
        req = engine.add_request(
            prompt, max_new_tokens=5, sampling=SamplingParams(temperature=0.0)
        )
        (out,) = engine.run_until_complete((req,))
        engine_tokens = tuple(out.token_ids)
        assert len(engine_tokens) == 5
    finally:
        engine.close()

    # 2. megaTrain autograd parity: greedy autoregressive rollout + backward gradient check.
    from megatrain import TrainSample, collate
    from megatrain.models import ManifestCausalLMForTraining
    from megatrain.trainer import TensorBatch

    train_model, load_report = ManifestCausalLMForTraining.from_pretrained(
        ckpt, device="cpu", dtype=tp.bfloat16
    )
    assert load_report["unexpected"] == 0
    seq = list(prompt)
    train_tokens: list[int] = []
    with tp.no_grad():
        for _ in range(5):
            tb = TensorBatch(collate([TrainSample(seq, [1] * len(seq))]), device="cpu")
            logits = train_model(tb)
            nxt = int(tp.argmax(logits[0, -1]).item())
            train_tokens.append(nxt)
            seq.append(nxt)
    assert tuple(train_tokens) == engine_tokens

    # Verify autograd backward flows through GenericTrainingGatedDeltaNet.
    tb_grad = TensorBatch(
        collate([TrainSample(prompt, [1] * len(prompt))]), device="cpu"
    )
    loss = train_model(tb_grad).float().square().mean()
    loss.backward()
    assert train_model.layers[0].linear_attn.out_proj.weight.grad is not None

    # 3. Rust megainfer-manifest-verify validates HybridCache manifest (paged_kv + recurrent).
    manifest, _ = compile_checkpoint_to_manifest(ckpt, dtype="bfloat16", write=False)
    assert len(manifest.states) == 2
    _assert_rust_verify(ckpt)


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA GPU not available")
def test_day0_hybrid_gated_delta_net_gpu_triton_cuda_graph_and_speculative(
    tmp_path: Path,
) -> None:
    """RTX 3090 GPU: Day-0 Hybrid GDN runs Triton GDN + CUDA Graph + speculative DFlash."""

    ckpt = _write_day0_hybrid_gdn(
        tmp_path / "hybrid_gdn_gpu",
        dtype=tp.bfloat16,
        hidden=128,
        inter=256,
        heads=4,
        kv_heads=2,
        lin_k_heads=2,
        lin_v_heads=4,
        lin_k_dim=32,
        lin_v_dim=32,
    )
    prompt = [65, 66, 67, 68, 65, 66, 67, 68, 65, 66]

    def _run_hybrid_gpu(mode: str, *, cuda_graph: bool) -> tuple[tuple[int, ...], dict]:
        engine = Engine(
            EngineConfig(
                model_path=str(ckpt),
                device="cuda",
                dtype="bfloat16",
                use_triton=True,
                enable_cuda_graph=cuda_graph,
                cuda_graph_batch_sizes=(1, 2),
                speculative_mode=mode,
                max_model_len=128,
                max_cache_tokens=128,
                max_num_sequences=2,
                max_num_batched_tokens=64,
                prefill_chunk_size=32,
                mixed_prefill_chunk_size=32,
                page_size=16,
                gpu_memory_utilization=0.25,
            )
        )
        try:
            assert isinstance(engine.model, ManifestModel)
            req = engine.add_request(
                prompt, max_new_tokens=6, sampling=SamplingParams(temperature=0.0)
            )
            (out,) = engine.run_until_complete((req,))
            return tuple(out.token_ids), engine.metrics.snapshot()
        finally:
            engine.close()

    base_tokens, _ = _run_hybrid_gpu("off", cuda_graph=False)
    graph_tokens, graph_metrics = _run_hybrid_gpu("off", cuda_graph=True)
    dflash_tokens, dflash_metrics = _run_hybrid_gpu("dflash", cuda_graph=True)
    assert graph_tokens == base_tokens
    assert dflash_tokens == base_tokens
    assert graph_metrics["graph_steps"] > 0
    assert dflash_metrics["speculative_draft_attempts"] > 0
