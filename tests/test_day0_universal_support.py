"""Day-0 Universal Model Support Zoo across megaInfer + megaTrain + Rust + GPU.

Tests 7 real-world unseen HuggingFace checkpoint families (NONE registered in
any hardcoded model_type whitelist) with ZERO manual manifest packing:
1. Llama-3.1 style (llama3 RoPE scaling, rope_parameters.rope_theta)
2. Phi-4 style (pre-packed qkv_proj + gate_up_proj + header-detected tied head)
3. DeepSeek-V3 / Qwen2.5-MoE style (routed MoE + shared_expert + sigmoid gate
   + routed_scaling_factor + YaRN RoPE)
4. Llama-4 / Qwen3.5 VLM style (nested text_config + language_model.model.*
   prefix + 3D transposed fused experts + shared_experts + header QK-Norm)
5. Gemma-3 style (nested text_config + GeGLU + Offset-RMSNorm + 4-norm sandwich
   + final_logit_softcapping + QK-Norm)
6. GLM-4 style (header-detected QKV + o_proj bias + partial interleaved RoPE +
   linear RoPE scaling)
7. RTX 3090 CUDA + Triton + CUDA Graph zero-step Day-0 boot + megaTrain + megaRL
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


def _add_tokenizer(root: Path, vocab: int = 160) -> None:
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


def _assert_megatrain_and_manifest_parity(
    ckpt: Path,
    *,
    tokens: list[int],
    num_layers: int,
    kv_heads: int,
    head_dim: int,
    atol: float = 2e-4,
) -> None:
    """Verify ManifestModel (day0) matches megaTrain ManifestCausalLMForTraining."""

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
    train_model, train_report = ManifestCausalLMForTraining.from_pretrained(
        ckpt, device="cpu", dtype=tp.float32
    )
    assert train_report["unexpected"] == 0

    train_batch = TensorBatch(
        collate([TrainSample(tokens, [1] * len(tokens))]), device="cpu"
    )
    train_logits = train_model(train_batch)[0]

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
    max_diff = float((train_logits[-1] - serving_last).abs().max().item())
    assert max_diff < atol, f"train vs manifest parity diff={max_diff}"

    # Verify a real autograd training step succeeds on the Day-0 model.
    trainer = BaseTrainer(train_model, TrainerConfig(device="cpu", learning_rate=1e-3))
    metrics = trainer.train_step(collate([TrainSample(tokens, [0, 1, 1, 1, 1])]))
    assert metrics["train/loss"] > 0.0


def _assert_zero_step_engine_boot(ckpt: Path, tokens: list[int]) -> None:
    """Boot Engine directly from raw HF directory (NO manifest.json on disk!)."""

    assert not (ckpt / "manifest.json").exists()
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
        req = engine.add_request(
            tokens,
            request_id="day0-req",
            max_new_tokens=3,
            sampling=SamplingParams(temperature=0.0),
        )
        (out,) = engine.run_until_complete((req,))
        assert len(out.token_ids) == 3
    finally:
        engine.close()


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


def test_day0_llama3_rope_and_phi4_packed_weights(tmp_path: Path) -> None:
    vocab, hidden, inter = 160, 32, 64
    heads, kv_heads, head_dim, num_layers = 4, 2, 8, 2
    tokens = [65, 66, 67, 68, 69]

    # 1. Llama-3.1 style: llama3 RoPE scaling + rope_parameters.rope_theta.
    l3 = tmp_path / "day0_llama3"
    l3.mkdir()
    _add_tokenizer(l3)
    (l3 / "config.json").write_text(
        json.dumps(
            {
                "model_type": "day0_llama3",
                "vocab_size": vocab,
                "hidden_size": hidden,
                "intermediate_size": inter,
                "num_hidden_layers": num_layers,
                "num_attention_heads": heads,
                "num_key_value_heads": kv_heads,
                "head_dim": head_dim,
                "max_position_embeddings": 128,
                "rms_norm_eps": 1e-5,
                "rope_parameters": {
                    "rope_theta": 500000.0,
                    "rope_type": "llama3",
                    "factor": 8.0,
                    "low_freq_factor": 1.0,
                    "high_freq_factor": 4.0,
                    "original_max_position_embeddings": 64,
                },
                "tie_word_embeddings": False,
                "eos_token_id": 159,
            }
        ),
        encoding="utf-8",
    )
    tp.manual_seed(11)
    scale = 0.06
    w_l3: dict[str, tp.Tensor] = {
        "model.embed_tokens.weight": tp.randn((vocab, hidden), dtype=tp.float32) * scale,
        "model.norm.weight": tp.ones((hidden,), dtype=tp.float32),
        "lm_head.weight": tp.randn((vocab, hidden), dtype=tp.float32) * scale,
    }
    for i in range(num_layers):
        p = f"model.layers.{i}"
        w_l3[f"{p}.input_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        w_l3[f"{p}.post_attention_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        w_l3[f"{p}.self_attn.q_proj.weight"] = tp.randn((hidden, hidden), dtype=tp.float32) * scale
        w_l3[f"{p}.self_attn.k_proj.weight"] = (
            tp.randn((kv_heads * head_dim, hidden), dtype=tp.float32) * scale
        )
        w_l3[f"{p}.self_attn.v_proj.weight"] = (
            tp.randn((kv_heads * head_dim, hidden), dtype=tp.float32) * scale
        )
        w_l3[f"{p}.self_attn.o_proj.weight"] = tp.randn((hidden, hidden), dtype=tp.float32) * scale
        w_l3[f"{p}.mlp.gate_proj.weight"] = tp.randn((inter, hidden), dtype=tp.float32) * scale
        w_l3[f"{p}.mlp.up_proj.weight"] = tp.randn((inter, hidden), dtype=tp.float32) * scale
        w_l3[f"{p}.mlp.down_proj.weight"] = tp.randn((hidden, inter), dtype=tp.float32) * scale
    save(w_l3, l3 / "model.safetensors")

    _assert_zero_step_engine_boot(l3, tokens)
    _assert_megatrain_and_manifest_parity(
        l3, tokens=tokens, num_layers=num_layers, kv_heads=kv_heads, head_dim=head_dim
    )

    # 2. Phi-4 style: pre-packed qkv_proj + gate_up_proj + header-detected tied head!
    phi = tmp_path / "day0_phi4"
    phi.mkdir()
    _add_tokenizer(phi)
    (phi / "config.json").write_text(
        json.dumps(
            {
                "model_type": "day0_phi4",
                "vocab_size": vocab,
                "hidden_size": hidden,
                "intermediate_size": inter,
                "num_hidden_layers": num_layers,
                "num_attention_heads": heads,
                "num_key_value_heads": kv_heads,
                "head_dim": head_dim,
                "max_position_embeddings": 128,
                "rms_norm_eps": 1e-5,
                "rope_theta": 10000.0,
                # Intentionally omit tie_word_embeddings; compiler infers from missing lm_head!
                "eos_token_id": 159,
            }
        ),
        encoding="utf-8",
    )
    qkv_w = hidden + 2 * kv_heads * head_dim
    w_phi: dict[str, tp.Tensor] = {
        "model.embed_tokens.weight": tp.randn((vocab, hidden), dtype=tp.float32) * scale,
        "model.norm.weight": tp.ones((hidden,), dtype=tp.float32),
    }
    for i in range(num_layers):
        p = f"model.layers.{i}"
        w_phi[f"{p}.input_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        w_phi[f"{p}.post_attention_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        w_phi[f"{p}.self_attn.qkv_proj.weight"] = tp.randn((qkv_w, hidden), dtype=tp.float32) * scale
        w_phi[f"{p}.self_attn.o_proj.weight"] = tp.randn((hidden, hidden), dtype=tp.float32) * scale
        w_phi[f"{p}.mlp.gate_up_proj.weight"] = tp.randn((2 * inter, hidden), dtype=tp.float32) * scale
        w_phi[f"{p}.mlp.down_proj.weight"] = tp.randn((hidden, inter), dtype=tp.float32) * scale
    save(w_phi, phi / "model.safetensors")

    _assert_zero_step_engine_boot(phi, tokens)
    _assert_megatrain_and_manifest_parity(
        phi, tokens=tokens, num_layers=num_layers, kv_heads=kv_heads, head_dim=head_dim
    )


def test_day0_deepseek_shared_expert_moe_yarn_and_llama4_3d_experts(
    tmp_path: Path,
) -> None:
    vocab, hidden, moe_inter, shared_inter = 160, 32, 24, 32
    heads, kv_heads, head_dim, num_layers, num_experts = 4, 2, 8, 2, 4
    tokens = [65, 66, 67, 68, 69]
    scale = 0.06

    # 3. DeepSeek-V3 / Qwen2.5-MoE style: routed MoE + shared_expert + sigmoid gate + YaRN.
    ds = tmp_path / "day0_deepseek_moe"
    ds.mkdir()
    _add_tokenizer(ds)
    (ds / "config.json").write_text(
        json.dumps(
            {
                "model_type": "day0_deepseek_moe",
                "vocab_size": vocab,
                "hidden_size": hidden,
                "intermediate_size": shared_inter,
                "moe_intermediate_size": moe_inter,
                "shared_expert_intermediate_size": shared_inter,
                "n_routed_experts": num_experts,
                "num_experts_per_tok": 2,
                "norm_topk_prob": True,
                "routed_scaling_factor": 2.5,
                "num_hidden_layers": num_layers,
                "num_attention_heads": heads,
                "num_key_value_heads": kv_heads,
                "head_dim": head_dim,
                "max_position_embeddings": 128,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "rope_scaling": {
                    "rope_type": "yarn",
                    "factor": 4.0,
                    "original_max_position_embeddings": 32,
                    "beta_fast": 32.0,
                    "beta_slow": 1.0,
                    "mscale": 1.0,
                },
                "tie_word_embeddings": False,
                "eos_token_id": 159,
            }
        ),
        encoding="utf-8",
    )
    tp.manual_seed(23)
    w_ds: dict[str, tp.Tensor] = {
        "model.embed_tokens.weight": tp.randn((vocab, hidden), dtype=tp.float32) * scale,
        "model.norm.weight": tp.ones((hidden,), dtype=tp.float32),
        "lm_head.weight": tp.randn((vocab, hidden), dtype=tp.float32) * scale,
    }
    for i in range(num_layers):
        p = f"model.layers.{i}"
        w_ds[f"{p}.input_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        w_ds[f"{p}.post_attention_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        w_ds[f"{p}.self_attn.q_proj.weight"] = tp.randn((hidden, hidden), dtype=tp.float32) * scale
        w_ds[f"{p}.self_attn.k_proj.weight"] = (
            tp.randn((kv_heads * head_dim, hidden), dtype=tp.float32) * scale
        )
        w_ds[f"{p}.self_attn.v_proj.weight"] = (
            tp.randn((kv_heads * head_dim, hidden), dtype=tp.float32) * scale
        )
        w_ds[f"{p}.self_attn.o_proj.weight"] = tp.randn((hidden, hidden), dtype=tp.float32) * scale
        w_ds[f"{p}.mlp.gate.weight"] = tp.randn((num_experts, hidden), dtype=tp.float32) * scale
        for e in range(num_experts):
            w_ds[f"{p}.mlp.experts.{e}.gate_proj.weight"] = (
                tp.randn((moe_inter, hidden), dtype=tp.float32) * scale
            )
            w_ds[f"{p}.mlp.experts.{e}.up_proj.weight"] = (
                tp.randn((moe_inter, hidden), dtype=tp.float32) * scale
            )
            w_ds[f"{p}.mlp.experts.{e}.down_proj.weight"] = (
                tp.randn((hidden, moe_inter), dtype=tp.float32) * scale
            )
        w_ds[f"{p}.mlp.shared_expert.gate_proj.weight"] = (
            tp.randn((shared_inter, hidden), dtype=tp.float32) * scale
        )
        w_ds[f"{p}.mlp.shared_expert.up_proj.weight"] = (
            tp.randn((shared_inter, hidden), dtype=tp.float32) * scale
        )
        w_ds[f"{p}.mlp.shared_expert.down_proj.weight"] = (
            tp.randn((hidden, shared_inter), dtype=tp.float32) * scale
        )
        w_ds[f"{p}.mlp.shared_expert_gate.weight"] = tp.randn((1, hidden), dtype=tp.float32) * scale
    save(w_ds, ds / "model.safetensors")

    _assert_zero_step_engine_boot(ds, tokens)
    _assert_megatrain_and_manifest_parity(
        ds, tokens=tokens, num_layers=num_layers, kv_heads=kv_heads, head_dim=head_dim
    )
    _assert_rust_verify(ds)

    # 4. Llama-4 / Qwen3.5 VLM style: nested text_config + language_model.model.* +
    #    3D TRANSPOSED pre-stacked experts + shared_experts + header-detected QK-Norm!
    l4 = tmp_path / "day0_llama4_vl"
    l4.mkdir()
    _add_tokenizer(l4)
    (l4 / "config.json").write_text(
        json.dumps(
            {
                "model_type": "day0_llama4_vl",
                "architectures": ["Day0Llama4ForConditionalGeneration"],
                "text_config": {
                    "model_type": "day0_llama4_text",
                    "vocab_size": vocab,
                    "hidden_size": hidden,
                    "intermediate_size": shared_inter,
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
                    "rms_norm_eps": 1e-6,
                    "rope_theta": 500000.0,
                    "tie_word_embeddings": False,
                },
                "eos_token_id": 159,
            }
        ),
        encoding="utf-8",
    )
    tp.manual_seed(29)
    pref = "language_model.model."
    w_l4: dict[str, tp.Tensor] = {
        f"{pref}embed_tokens.weight": tp.randn((vocab, hidden), dtype=tp.float32) * scale,
        f"{pref}norm.weight": tp.ones((hidden,), dtype=tp.float32),
        "language_model.lm_head.weight": tp.randn((vocab, hidden), dtype=tp.float32) * scale,
    }
    for i in range(num_layers):
        p = f"{pref}layers.{i}"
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
        # Header-detected QK-Norm (not declared in config.json!)
        w_l4[f"{p}.self_attn.q_norm.weight"] = tp.ones((head_dim,), dtype=tp.float32)
        w_l4[f"{p}.self_attn.k_norm.weight"] = tp.ones((head_dim,), dtype=tp.float32)
        w_l4[f"{p}.mlp.gate.weight"] = tp.randn((num_experts, hidden), dtype=tp.float32) * scale
        # 3D TRANSPOSED experts: [E, H, 2*I] and [E, I, H]
        w_l4[f"{p}.mlp.experts.gate_up_proj"] = (
            tp.randn((num_experts, hidden, 2 * moe_inter), dtype=tp.float32) * scale
        )
        w_l4[f"{p}.mlp.experts.down_proj"] = (
            tp.randn((num_experts, moe_inter, hidden), dtype=tp.float32) * scale
        )
        # Plural shared_experts namespace
        w_l4[f"{p}.mlp.shared_experts.gate_proj.weight"] = (
            tp.randn((moe_inter, hidden), dtype=tp.float32) * scale
        )
        w_l4[f"{p}.mlp.shared_experts.up_proj.weight"] = (
            tp.randn((moe_inter, hidden), dtype=tp.float32) * scale
        )
        w_l4[f"{p}.mlp.shared_experts.down_proj.weight"] = (
            tp.randn((hidden, moe_inter), dtype=tp.float32) * scale
        )
    save(w_l4, l4 / "model.safetensors")

    _assert_zero_step_engine_boot(l4, tokens)
    _assert_megatrain_and_manifest_parity(
        l4, tokens=tokens, num_layers=num_layers, kv_heads=kv_heads, head_dim=head_dim
    )
    _assert_rust_verify(l4)


def test_day0_gemma3_sandwich_geglu_softcap_and_glm4_biases(tmp_path: Path) -> None:
    vocab, hidden, inter = 160, 32, 64
    heads, kv_heads, head_dim, num_layers = 4, 2, 8, 2
    tokens = [65, 66, 67, 68, 69]
    scale = 0.05

    # 5. Gemma-3 style: nested text_config + GeGLU + Offset-RMSNorm + 4-norm sandwich + softcap.
    g3 = tmp_path / "day0_gemma3"
    g3.mkdir()
    _add_tokenizer(g3)
    (g3 / "config.json").write_text(
        json.dumps(
            {
                "model_type": "gemma3",
                "architectures": ["Gemma3ForConditionalGeneration"],
                "text_config": {
                    "model_type": "gemma3_text",
                    "vocab_size": vocab,
                    "hidden_size": hidden,
                    "intermediate_size": inter,
                    "num_hidden_layers": num_layers,
                    "num_attention_heads": heads,
                    "num_key_value_heads": kv_heads,
                    "head_dim": head_dim,
                    "max_position_embeddings": 128,
                    "rms_norm_eps": 1e-6,
                    "rope_parameters": {"full_attention": {"rope_theta": 1000000.0}},
                    "hidden_activation": "gelu_pytorch_tanh",
                    "query_pre_attn_scalar": 8,
                    "final_logit_softcapping": 30.0,
                    "tie_word_embeddings": True,
                },
                "eos_token_id": 159,
            }
        ),
        encoding="utf-8",
    )
    tp.manual_seed(37)
    pref = "language_model.model."
    w_g3: dict[str, tp.Tensor] = {
        f"{pref}embed_tokens.weight": tp.randn((vocab, hidden), dtype=tp.float32) * scale,
        f"{pref}norm.weight": tp.randn((hidden,), dtype=tp.float32) * 0.1,
    }
    for i in range(num_layers):
        p = f"{pref}layers.{i}"
        w_g3[f"{p}.input_layernorm.weight"] = tp.randn((hidden,), dtype=tp.float32) * 0.1
        w_g3[f"{p}.post_attention_layernorm.weight"] = tp.randn((hidden,), dtype=tp.float32) * 0.1
        w_g3[f"{p}.pre_feedforward_layernorm.weight"] = tp.randn((hidden,), dtype=tp.float32) * 0.1
        w_g3[f"{p}.post_feedforward_layernorm.weight"] = tp.randn((hidden,), dtype=tp.float32) * 0.1
        w_g3[f"{p}.self_attn.q_proj.weight"] = tp.randn((hidden, hidden), dtype=tp.float32) * scale
        w_g3[f"{p}.self_attn.k_proj.weight"] = (
            tp.randn((kv_heads * head_dim, hidden), dtype=tp.float32) * scale
        )
        w_g3[f"{p}.self_attn.v_proj.weight"] = (
            tp.randn((kv_heads * head_dim, hidden), dtype=tp.float32) * scale
        )
        w_g3[f"{p}.self_attn.o_proj.weight"] = tp.randn((hidden, hidden), dtype=tp.float32) * scale
        w_g3[f"{p}.self_attn.q_norm.weight"] = tp.randn((head_dim,), dtype=tp.float32) * 0.1
        w_g3[f"{p}.self_attn.k_norm.weight"] = tp.randn((head_dim,), dtype=tp.float32) * 0.1
        w_g3[f"{p}.mlp.gate_proj.weight"] = tp.randn((inter, hidden), dtype=tp.float32) * scale
        w_g3[f"{p}.mlp.up_proj.weight"] = tp.randn((inter, hidden), dtype=tp.float32) * scale
        w_g3[f"{p}.mlp.down_proj.weight"] = tp.randn((hidden, inter), dtype=tp.float32) * scale
    save(w_g3, g3 / "model.safetensors")

    _assert_zero_step_engine_boot(g3, tokens)
    _assert_megatrain_and_manifest_parity(
        g3, tokens=tokens, num_layers=num_layers, kv_heads=kv_heads, head_dim=head_dim
    )
    _assert_rust_verify(g3)

    # 6. GLM-4 style: header-detected QKV + o_proj bias + partial interleaved + linear RoPE.
    glm = tmp_path / "day0_glm4"
    glm.mkdir()
    _add_tokenizer(glm)
    (glm / "config.json").write_text(
        json.dumps(
            {
                "model_type": "day0_glm4",
                "vocab_size": vocab,
                "hidden_size": hidden,
                "intermediate_size": inter,
                "num_hidden_layers": num_layers,
                "num_attention_heads": heads,
                "num_key_value_heads": kv_heads,
                "head_dim": head_dim,
                "max_position_embeddings": 128,
                "rms_norm_eps": 1e-5,
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
                "rotary_style": "interleaved",
                "rope_scaling": {"rope_type": "linear", "factor": 2.0},
                "tie_word_embeddings": False,
                "eos_token_id": 159,
            }
        ),
        encoding="utf-8",
    )
    tp.manual_seed(43)
    w_glm: dict[str, tp.Tensor] = {
        "model.embed_tokens.weight": tp.randn((vocab, hidden), dtype=tp.float32) * scale,
        "model.norm.weight": tp.ones((hidden,), dtype=tp.float32),
        "lm_head.weight": tp.randn((vocab, hidden), dtype=tp.float32) * scale,
    }
    for i in range(num_layers):
        p = f"model.layers.{i}"
        w_glm[f"{p}.input_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        w_glm[f"{p}.post_attention_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        w_glm[f"{p}.self_attn.q_proj.weight"] = tp.randn((hidden, hidden), dtype=tp.float32) * scale
        w_glm[f"{p}.self_attn.k_proj.weight"] = (
            tp.randn((kv_heads * head_dim, hidden), dtype=tp.float32) * scale
        )
        w_glm[f"{p}.self_attn.v_proj.weight"] = (
            tp.randn((kv_heads * head_dim, hidden), dtype=tp.float32) * scale
        )
        w_glm[f"{p}.self_attn.o_proj.weight"] = tp.randn((hidden, hidden), dtype=tp.float32) * scale
        w_glm[f"{p}.self_attn.q_proj.bias"] = tp.randn((hidden,), dtype=tp.float32) * scale
        w_glm[f"{p}.self_attn.k_proj.bias"] = (
            tp.randn((kv_heads * head_dim,), dtype=tp.float32) * scale
        )
        w_glm[f"{p}.self_attn.v_proj.bias"] = (
            tp.randn((kv_heads * head_dim,), dtype=tp.float32) * scale
        )
        w_glm[f"{p}.self_attn.o_proj.bias"] = tp.randn((hidden,), dtype=tp.float32) * scale
        w_glm[f"{p}.mlp.gate_proj.weight"] = tp.randn((inter, hidden), dtype=tp.float32) * scale
        w_glm[f"{p}.mlp.up_proj.weight"] = tp.randn((inter, hidden), dtype=tp.float32) * scale
        w_glm[f"{p}.mlp.down_proj.weight"] = tp.randn((hidden, inter), dtype=tp.float32) * scale
    save(w_glm, glm / "model.safetensors")

    _assert_zero_step_engine_boot(glm, tokens)
    _assert_megatrain_and_manifest_parity(
        glm, tokens=tokens, num_layers=num_layers, kv_heads=kv_heads, head_dim=head_dim
    )


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA GPU not available")
def test_day0_gpu_triton_cuda_graph_shared_moe_zero_step_boot(tmp_path: Path) -> None:
    """Zero-step Day-0 boot of unseen Shared-Expert MoE + Llama-3 RoPE + QK-Norm on GPU."""

    vocab, hidden, moe_inter, shared_inter = 256, 128, 64, 128
    heads, kv_heads, head_dim, num_layers, num_experts = 4, 2, 32, 2, 4
    ckpt = tmp_path / "day0_gpu_moe"
    ckpt.mkdir()
    _add_tokenizer(ckpt)
    (ckpt / "config.json").write_text(
        json.dumps(
            {
                "model_type": "day0_gpu_super_moe",
                "vocab_size": vocab,
                "hidden_size": hidden,
                "intermediate_size": shared_inter,
                "moe_intermediate_size": moe_inter,
                "shared_expert_intermediate_size": shared_inter,
                "n_routed_experts": num_experts,
                "num_experts_per_tok": 2,
                "norm_topk_prob": True,
                "routed_scaling_factor": 1.5,
                "num_hidden_layers": num_layers,
                "num_attention_heads": heads,
                "num_key_value_heads": kv_heads,
                "head_dim": head_dim,
                "max_position_embeddings": 256,
                "rms_norm_eps": 1e-6,
                "rope_parameters": {
                    "rope_theta": 500000.0,
                    "rope_type": "llama3",
                    "factor": 8.0,
                    "low_freq_factor": 1.0,
                    "high_freq_factor": 4.0,
                    "original_max_position_embeddings": 128,
                },
                "tie_word_embeddings": False,
                "eos_token_id": 159,
            }
        ),
        encoding="utf-8",
    )
    tp.manual_seed(77)
    scale = 0.04
    w: dict[str, tp.Tensor] = {
        "model.embed_tokens.weight": tp.randn((vocab, hidden), dtype=tp.bfloat16) * scale,
        "model.norm.weight": tp.ones((hidden,), dtype=tp.bfloat16),
        "lm_head.weight": tp.randn((vocab, hidden), dtype=tp.bfloat16) * scale,
    }
    for i in range(num_layers):
        p = f"model.layers.{i}"
        w[f"{p}.input_layernorm.weight"] = tp.ones((hidden,), dtype=tp.bfloat16)
        w[f"{p}.post_attention_layernorm.weight"] = tp.ones((hidden,), dtype=tp.bfloat16)
        w[f"{p}.self_attn.q_proj.weight"] = tp.randn((hidden, hidden), dtype=tp.bfloat16) * scale
        w[f"{p}.self_attn.k_proj.weight"] = (
            tp.randn((kv_heads * head_dim, hidden), dtype=tp.bfloat16) * scale
        )
        w[f"{p}.self_attn.v_proj.weight"] = (
            tp.randn((kv_heads * head_dim, hidden), dtype=tp.bfloat16) * scale
        )
        w[f"{p}.self_attn.o_proj.weight"] = tp.randn((hidden, hidden), dtype=tp.bfloat16) * scale
        w[f"{p}.self_attn.q_norm.weight"] = tp.ones((head_dim,), dtype=tp.bfloat16)
        w[f"{p}.self_attn.k_norm.weight"] = tp.ones((head_dim,), dtype=tp.bfloat16)
        w[f"{p}.mlp.gate.weight"] = tp.randn((num_experts, hidden), dtype=tp.bfloat16) * scale
        for e in range(num_experts):
            w[f"{p}.mlp.experts.{e}.gate_proj.weight"] = (
                tp.randn((moe_inter, hidden), dtype=tp.bfloat16) * scale
            )
            w[f"{p}.mlp.experts.{e}.up_proj.weight"] = (
                tp.randn((moe_inter, hidden), dtype=tp.bfloat16) * scale
            )
            w[f"{p}.mlp.experts.{e}.down_proj.weight"] = (
                tp.randn((hidden, moe_inter), dtype=tp.bfloat16) * scale
            )
        w[f"{p}.mlp.shared_expert.gate_proj.weight"] = (
            tp.randn((shared_inter, hidden), dtype=tp.bfloat16) * scale
        )
        w[f"{p}.mlp.shared_expert.up_proj.weight"] = (
            tp.randn((shared_inter, hidden), dtype=tp.bfloat16) * scale
        )
        w[f"{p}.mlp.shared_expert.down_proj.weight"] = (
            tp.randn((hidden, shared_inter), dtype=tp.bfloat16) * scale
        )
        w[f"{p}.mlp.shared_expert_gate.weight"] = tp.randn((1, hidden), dtype=tp.bfloat16) * scale
    save(w, ckpt / "model.safetensors")

    assert not (ckpt / "manifest.json").exists()
    engine = Engine(
        EngineConfig(
            model_path=str(ckpt),
            device="cuda",
            dtype="bfloat16",
            use_triton=True,
            enable_cuda_graph=True,
            cuda_graph_batch_sizes=(1,),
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
            [65, 66, 67, 68, 69, 70],
            request_id="day0-gpu-1",
            max_new_tokens=6,
            sampling=SamplingParams(temperature=0.0),
        )
        (out,) = engine.run_until_complete((req,))
        assert len(out.token_ids) == 6
        assert engine.graph_runner is not None
        assert engine.graph_runner.metrics.replays >= 5
    finally:
        engine.close()


def test_day0_deepseek_v3_mla_sigmoid_moe_and_qwen35_gated_fp8(
    tmp_path: Path,
) -> None:
    """Frontier Day-0: DeepSeek-V3/R1 MLA + Sigmoid MoE + bias + first_k_dense_replace,
    and Qwen3.5 Attention Output Gate + Block-wise FP8 (weight_scale_inv)."""

    vocab, hidden, inter, moe_inter, shared_inter = 160, 32, 48, 24, 24
    heads, num_layers, num_experts = 4, 2, 4
    q_lora, kv_lora, qk_nope, qk_rope, v_hd = 24, 16, 8, 8, 12
    tokens = [65, 66, 67, 68, 69]
    scale = 0.05

    # 8. DeepSeek-V3 / R1 / Kimi-K2 MLA + first_k_dense_replace=1 + Sigmoid MoE + bias + YaRN.
    dsv3 = tmp_path / "day0_deepseek_v3_mla"
    dsv3.mkdir()
    _add_tokenizer(dsv3)
    (dsv3 / "config.json").write_text(
        json.dumps(
            {
                "model_type": "day0_deepseek_v3",
                "vocab_size": vocab,
                "hidden_size": hidden,
                "intermediate_size": inter,
                "moe_intermediate_size": moe_inter,
                "n_shared_experts": 1,
                "n_routed_experts": num_experts,
                "num_experts_per_tok": 2,
                "first_k_dense_replace": 1,
                "scoring_func": "sigmoid",
                "norm_topk_prob": True,
                "routed_scaling_factor": 2.5,
                "num_hidden_layers": num_layers,
                "num_attention_heads": heads,
                "num_key_value_heads": heads,
                "q_lora_rank": q_lora,
                "kv_lora_rank": kv_lora,
                "qk_nope_head_dim": qk_nope,
                "qk_rope_head_dim": qk_rope,
                "v_head_dim": v_hd,
                "max_position_embeddings": 128,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "rope_scaling": {
                    "rope_type": "yarn",
                    "factor": 4.0,
                    "original_max_position_embeddings": 32,
                    "beta_fast": 32.0,
                    "beta_slow": 1.0,
                    "mscale": 1.0,
                },
                "tie_word_embeddings": False,
                "eos_token_id": 159,
            }
        ),
        encoding="utf-8",
    )
    tp.manual_seed(101)
    w_v3: dict[str, tp.Tensor] = {
        "model.embed_tokens.weight": tp.randn((vocab, hidden), dtype=tp.float32) * scale,
        "model.norm.weight": tp.ones((hidden,), dtype=tp.float32),
        "lm_head.weight": tp.randn((vocab, hidden), dtype=tp.float32) * scale,
    }
    for i in range(num_layers):
        p = f"model.layers.{i}"
        w_v3[f"{p}.input_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        w_v3[f"{p}.post_attention_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        w_v3[f"{p}.self_attn.q_a_proj.weight"] = tp.randn((q_lora, hidden), dtype=tp.float32) * scale
        w_v3[f"{p}.self_attn.q_a_layernorm.weight"] = tp.ones((q_lora,), dtype=tp.float32)
        w_v3[f"{p}.self_attn.q_b_proj.weight"] = (
            tp.randn((heads * (qk_nope + qk_rope), q_lora), dtype=tp.float32) * scale
        )
        w_v3[f"{p}.self_attn.kv_a_proj_with_mqa.weight"] = (
            tp.randn((kv_lora + qk_rope, hidden), dtype=tp.float32) * scale
        )
        w_v3[f"{p}.self_attn.kv_a_layernorm.weight"] = tp.ones((kv_lora,), dtype=tp.float32)
        w_v3[f"{p}.self_attn.kv_b_proj.weight"] = (
            tp.randn((heads * (qk_nope + v_hd), kv_lora), dtype=tp.float32) * scale
        )
        w_v3[f"{p}.self_attn.o_proj.weight"] = (
            tp.randn((hidden, heads * v_hd), dtype=tp.float32) * scale
        )
        if i == 0:
            # Layer 0 is dense (first_k_dense_replace=1).
            w_v3[f"{p}.mlp.gate_proj.weight"] = tp.randn((inter, hidden), dtype=tp.float32) * scale
            w_v3[f"{p}.mlp.up_proj.weight"] = tp.randn((inter, hidden), dtype=tp.float32) * scale
            w_v3[f"{p}.mlp.down_proj.weight"] = tp.randn((hidden, inter), dtype=tp.float32) * scale
        else:
            # Layer 1 is Sigmoid MoE + e_score_correction_bias + shared_experts.
            w_v3[f"{p}.mlp.gate.weight"] = tp.randn((num_experts, hidden), dtype=tp.float32) * scale
            w_v3[f"{p}.mlp.gate.e_score_correction_bias"] = (
                tp.randn((num_experts,), dtype=tp.float32) * 0.2
            )
            for e in range(num_experts):
                w_v3[f"{p}.mlp.experts.{e}.gate_proj.weight"] = (
                    tp.randn((moe_inter, hidden), dtype=tp.float32) * scale
                )
                w_v3[f"{p}.mlp.experts.{e}.up_proj.weight"] = (
                    tp.randn((moe_inter, hidden), dtype=tp.float32) * scale
                )
                w_v3[f"{p}.mlp.experts.{e}.down_proj.weight"] = (
                    tp.randn((hidden, moe_inter), dtype=tp.float32) * scale
                )
            w_v3[f"{p}.mlp.shared_experts.gate_proj.weight"] = (
                tp.randn((shared_inter, hidden), dtype=tp.float32) * scale
            )
            w_v3[f"{p}.mlp.shared_experts.up_proj.weight"] = (
                tp.randn((shared_inter, hidden), dtype=tp.float32) * scale
            )
            w_v3[f"{p}.mlp.shared_experts.down_proj.weight"] = (
                tp.randn((hidden, shared_inter), dtype=tp.float32) * scale
            )
    save(w_v3, dsv3 / "model.safetensors")

    _assert_zero_step_engine_boot(dsv3, tokens)
    _assert_megatrain_and_manifest_parity(
        dsv3,
        tokens=tokens,
        num_layers=num_layers,
        kv_heads=heads,
        head_dim=max(qk_nope + qk_rope, v_hd),
    )
    _assert_rust_verify(dsv3)

    # 9. Qwen3.5 Attention Output Gate + Block-wise FP8 (float8_e4m3fn + weight_scale_inv)!
    q35 = tmp_path / "day0_qwen35_fp8"
    q35.mkdir()
    _add_tokenizer(q35)
    kv_heads, head_dim = 2, 8
    (q35 / "config.json").write_text(
        json.dumps(
            {
                "model_type": "day0_qwen35_fp8",
                "vocab_size": vocab,
                "hidden_size": hidden,
                "intermediate_size": inter,
                "num_hidden_layers": num_layers,
                "num_attention_heads": heads,
                "num_key_value_heads": kv_heads,
                "head_dim": head_dim,
                "max_position_embeddings": 128,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "tie_word_embeddings": False,
                "eos_token_id": 159,
            }
        ),
        encoding="utf-8",
    )

    def _quant_fp8(t: tp.Tensor, bs: int = 16) -> tuple[tp.Tensor, tp.Tensor]:
        rows, cols = int(t.shape[0]), int(t.shape[1])
        scale_inv = tp.full(((rows + bs - 1) // bs, (cols + bs - 1) // bs), 0.125, dtype=tp.float32)
        q = (t / 0.125).to(tp.float8_e4m3fn)
        return q, scale_inv

    tp.manual_seed(109)
    w_q35: dict[str, tp.Tensor] = {
        "model.embed_tokens.weight": tp.randn((vocab, hidden), dtype=tp.float32) * scale,
        "model.norm.weight": tp.ones((hidden,), dtype=tp.float32),
        "lm_head.weight": tp.randn((vocab, hidden), dtype=tp.float32) * scale,
    }
    for i in range(num_layers):
        p = f"model.layers.{i}"
        w_q35[f"{p}.input_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        w_q35[f"{p}.post_attention_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        w_q35[f"{p}.self_attn.q_norm.weight"] = tp.ones((head_dim,), dtype=tp.float32)
        w_q35[f"{p}.self_attn.k_norm.weight"] = tp.ones((head_dim,), dtype=tp.float32)
        # 2x q_proj triggers Qwen3.5 attention output gate; quantized to block-wise FP8!
        for key, shape in (
            (f"{p}.self_attn.q_proj.weight", (2 * hidden, hidden)),
            (f"{p}.self_attn.k_proj.weight", (kv_heads * head_dim, hidden)),
            (f"{p}.self_attn.v_proj.weight", (kv_heads * head_dim, hidden)),
            (f"{p}.self_attn.o_proj.weight", (hidden, hidden)),
            (f"{p}.mlp.gate_proj.weight", (inter, hidden)),
            (f"{p}.mlp.up_proj.weight", (inter, hidden)),
            (f"{p}.mlp.down_proj.weight", (hidden, inter)),
        ):
            qw, qs = _quant_fp8(tp.randn(shape, dtype=tp.float32) * scale)
            w_q35[key] = qw
            w_q35[f"{key}_scale_inv"] = qs
    save(w_q35, q35 / "model.safetensors")

    _assert_zero_step_engine_boot(q35, tokens)
    _assert_megatrain_and_manifest_parity(
        q35, tokens=tokens, num_layers=num_layers, kv_heads=kv_heads, head_dim=head_dim
    )
    _assert_rust_verify(q35)


def test_day0_starcoder2_layernorm_nongated_and_phi2_parallel_blocks(
    tmp_path: Path,
) -> None:
    """Broad-ecosystem Day-0: LayerNorm + bias + non-gated MLP (StarCoder2/OPT)
    and parallel Attn+MLP single-LayerNorm blocks (Phi-2/Falcon/GPT-NeoX)."""

    vocab, hidden, inter = 160, 32, 64
    heads, kv_heads, head_dim, num_layers = 4, 2, 8, 2
    tokens = [65, 66, 67, 68, 69]
    scale = 0.05

    # 10. StarCoder2 style: LayerNorm + bias + non-gated GELU c_fc/c_proj + biases.
    sc2 = tmp_path / "day0_starcoder2"
    sc2.mkdir()
    _add_tokenizer(sc2)
    (sc2 / "config.json").write_text(
        json.dumps(
            {
                "model_type": "day0_starcoder2",
                "vocab_size": vocab,
                "hidden_size": hidden,
                "intermediate_size": inter,
                "num_hidden_layers": num_layers,
                "num_attention_heads": heads,
                "num_key_value_heads": kv_heads,
                "head_dim": head_dim,
                "max_position_embeddings": 128,
                "norm_epsilon": 1e-5,
                "rope_theta": 100000.0,
                "hidden_act": "gelu_pytorch_tanh",
                "tie_word_embeddings": True,
                "eos_token_id": 159,
            }
        ),
        encoding="utf-8",
    )
    tp.manual_seed(113)
    w_sc2: dict[str, tp.Tensor] = {
        "model.embed_tokens.weight": tp.randn((vocab, hidden), dtype=tp.float32) * scale,
        "model.norm.weight": tp.ones((hidden,), dtype=tp.float32),
        "model.norm.bias": tp.randn((hidden,), dtype=tp.float32) * 0.05,
    }
    for i in range(num_layers):
        p = f"model.layers.{i}"
        w_sc2[f"{p}.input_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        w_sc2[f"{p}.input_layernorm.bias"] = tp.randn((hidden,), dtype=tp.float32) * 0.05
        w_sc2[f"{p}.post_attention_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        w_sc2[f"{p}.post_attention_layernorm.bias"] = tp.randn((hidden,), dtype=tp.float32) * 0.05
        w_sc2[f"{p}.self_attn.q_proj.weight"] = tp.randn((hidden, hidden), dtype=tp.float32) * scale
        w_sc2[f"{p}.self_attn.k_proj.weight"] = (
            tp.randn((kv_heads * head_dim, hidden), dtype=tp.float32) * scale
        )
        w_sc2[f"{p}.self_attn.v_proj.weight"] = (
            tp.randn((kv_heads * head_dim, hidden), dtype=tp.float32) * scale
        )
        w_sc2[f"{p}.self_attn.o_proj.weight"] = tp.randn((hidden, hidden), dtype=tp.float32) * scale
        w_sc2[f"{p}.self_attn.q_proj.bias"] = tp.randn((hidden,), dtype=tp.float32) * scale
        w_sc2[f"{p}.self_attn.k_proj.bias"] = (
            tp.randn((kv_heads * head_dim,), dtype=tp.float32) * scale
        )
        w_sc2[f"{p}.self_attn.v_proj.bias"] = (
            tp.randn((kv_heads * head_dim,), dtype=tp.float32) * scale
        )
        w_sc2[f"{p}.self_attn.o_proj.bias"] = tp.randn((hidden,), dtype=tp.float32) * scale
        w_sc2[f"{p}.mlp.c_fc.weight"] = tp.randn((inter, hidden), dtype=tp.float32) * scale
        w_sc2[f"{p}.mlp.c_fc.bias"] = tp.randn((inter,), dtype=tp.float32) * scale
        w_sc2[f"{p}.mlp.c_proj.weight"] = tp.randn((hidden, inter), dtype=tp.float32) * scale
        w_sc2[f"{p}.mlp.c_proj.bias"] = tp.randn((hidden,), dtype=tp.float32) * scale
    save(w_sc2, sc2 / "model.safetensors")

    _assert_zero_step_engine_boot(sc2, tokens)
    _assert_megatrain_and_manifest_parity(
        sc2, tokens=tokens, num_layers=num_layers, kv_heads=kv_heads, head_dim=head_dim
    )
    _assert_rust_verify(sc2)

    # 11. Phi-2 / Falcon / GPT-NeoX parallel Attn+MLP single-LayerNorm (transformer.h.{i}).
    par = tmp_path / "day0_phi2_parallel"
    par.mkdir()
    _add_tokenizer(par)
    (par / "config.json").write_text(
        json.dumps(
            {
                "model_type": "day0_phi2_parallel",
                "vocab_size": vocab,
                "hidden_size": hidden,
                "intermediate_size": inter,
                "num_hidden_layers": num_layers,
                "num_attention_heads": heads,
                "num_key_value_heads": kv_heads,
                "head_dim": head_dim,
                "max_position_embeddings": 128,
                "layer_norm_eps": 1e-5,
                "rope_theta": 10000.0,
                "hidden_act": "gelu_new",
                "tie_word_embeddings": False,
                "eos_token_id": 159,
            }
        ),
        encoding="utf-8",
    )
    tp.manual_seed(127)
    qkv_w = hidden + 2 * kv_heads * head_dim
    w_par: dict[str, tp.Tensor] = {
        "transformer.wte.weight": tp.randn((vocab, hidden), dtype=tp.float32) * scale,
        "transformer.ln_f.weight": tp.ones((hidden,), dtype=tp.float32),
        "transformer.ln_f.bias": tp.randn((hidden,), dtype=tp.float32) * 0.05,
        "lm_head.weight": tp.randn((vocab, hidden), dtype=tp.float32) * scale,
    }
    for i in range(num_layers):
        p = f"transformer.h.{i}"
        # Single LayerNorm (ln_1 only, no ln_2) -> parallel_attn_mlp auto-detected!
        w_par[f"{p}.ln_1.weight"] = tp.ones((hidden,), dtype=tp.float32)
        w_par[f"{p}.ln_1.bias"] = tp.randn((hidden,), dtype=tp.float32) * 0.05
        w_par[f"{p}.attn.c_attn.weight"] = tp.randn((qkv_w, hidden), dtype=tp.float32) * scale
        w_par[f"{p}.attn.c_attn.bias"] = tp.randn((qkv_w,), dtype=tp.float32) * scale
        w_par[f"{p}.attn.c_proj.weight"] = tp.randn((hidden, hidden), dtype=tp.float32) * scale
        w_par[f"{p}.attn.c_proj.bias"] = tp.randn((hidden,), dtype=tp.float32) * scale
        w_par[f"{p}.mlp.fc1.weight"] = tp.randn((inter, hidden), dtype=tp.float32) * scale
        w_par[f"{p}.mlp.fc1.bias"] = tp.randn((inter,), dtype=tp.float32) * scale
        w_par[f"{p}.mlp.fc2.weight"] = tp.randn((hidden, inter), dtype=tp.float32) * scale
        w_par[f"{p}.mlp.fc2.bias"] = tp.randn((hidden,), dtype=tp.float32) * scale
    save(w_par, par / "model.safetensors")

    _assert_zero_step_engine_boot(par, tokens)
    _assert_megatrain_and_manifest_parity(
        par, tokens=tokens, num_layers=num_layers, kv_heads=kv_heads, head_dim=head_dim
    )
    _assert_rust_verify(par)


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA GPU not available")
def test_day0_gpu_deepseek_v3_mla_sigmoid_moe_fp8_cuda_graph(tmp_path: Path) -> None:
    """Zero-step GPU Day-0 boot of DeepSeek-V3 MLA + Sigmoid MoE + FP8 + CUDA Graph!"""

    vocab, hidden, moe_inter, shared_inter = 256, 128, 64, 64
    heads, num_layers, num_experts = 4, 2, 4
    q_lora, kv_lora, qk_nope, qk_rope, v_hd = 64, 32, 16, 16, 24
    ckpt = tmp_path / "day0_gpu_dsv3_fp8"
    ckpt.mkdir()
    _add_tokenizer(ckpt)
    (ckpt / "config.json").write_text(
        json.dumps(
            {
                "model_type": "day0_gpu_deepseek_v3_fp8",
                "vocab_size": vocab,
                "hidden_size": hidden,
                "intermediate_size": shared_inter,
                "moe_intermediate_size": moe_inter,
                "n_shared_experts": 1,
                "n_routed_experts": num_experts,
                "num_experts_per_tok": 2,
                "scoring_func": "sigmoid",
                "norm_topk_prob": True,
                "routed_scaling_factor": 2.5,
                "num_hidden_layers": num_layers,
                "num_attention_heads": heads,
                "num_key_value_heads": heads,
                "q_lora_rank": q_lora,
                "kv_lora_rank": kv_lora,
                "qk_nope_head_dim": qk_nope,
                "qk_rope_head_dim": qk_rope,
                "v_head_dim": v_hd,
                "max_position_embeddings": 256,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "tie_word_embeddings": False,
                "eos_token_id": 159,
            }
        ),
        encoding="utf-8",
    )

    def _qfp8(shape: tuple[int, int]) -> tuple[tp.Tensor, tp.Tensor]:
        t = tp.randn(shape, dtype=tp.float32) * 0.04
        s = tp.full(((shape[0] + 31) // 32, (shape[1] + 31) // 32), 0.125, dtype=tp.float32)
        return (t / 0.125).to(tp.float8_e4m3fn), s

    tp.manual_seed(2026)
    w: dict[str, tp.Tensor] = {
        "model.embed_tokens.weight": tp.randn((vocab, hidden), dtype=tp.bfloat16) * 0.04,
        "model.norm.weight": tp.ones((hidden,), dtype=tp.bfloat16),
        "lm_head.weight": tp.randn((vocab, hidden), dtype=tp.bfloat16) * 0.04,
    }
    for i in range(num_layers):
        p = f"model.layers.{i}"
        w[f"{p}.input_layernorm.weight"] = tp.ones((hidden,), dtype=tp.bfloat16)
        w[f"{p}.post_attention_layernorm.weight"] = tp.ones((hidden,), dtype=tp.bfloat16)
        w[f"{p}.self_attn.q_a_layernorm.weight"] = tp.ones((q_lora,), dtype=tp.bfloat16)
        w[f"{p}.self_attn.kv_a_layernorm.weight"] = tp.ones((kv_lora,), dtype=tp.bfloat16)
        w[f"{p}.mlp.gate.weight"] = tp.randn((num_experts, hidden), dtype=tp.bfloat16) * 0.04
        w[f"{p}.mlp.gate.e_score_correction_bias"] = tp.zeros((num_experts,), dtype=tp.bfloat16)
        for key, shape in (
            (f"{p}.self_attn.q_a_proj.weight", (q_lora, hidden)),
            (f"{p}.self_attn.q_b_proj.weight", (heads * (qk_nope + qk_rope), q_lora)),
            (f"{p}.self_attn.kv_a_proj_with_mqa.weight", (kv_lora + qk_rope, hidden)),
            (f"{p}.self_attn.kv_b_proj.weight", (heads * (qk_nope + v_hd), kv_lora)),
            (f"{p}.self_attn.o_proj.weight", (hidden, heads * v_hd)),
            (f"{p}.mlp.shared_experts.gate_proj.weight", (shared_inter, hidden)),
            (f"{p}.mlp.shared_experts.up_proj.weight", (shared_inter, hidden)),
            (f"{p}.mlp.shared_experts.down_proj.weight", (hidden, shared_inter)),
        ):
            qw, qs = _qfp8(shape)
            w[key] = qw
            w[f"{key}_scale_inv"] = qs
        for e in range(num_experts):
            for key, shape in (
                (f"{p}.mlp.experts.{e}.gate_proj.weight", (moe_inter, hidden)),
                (f"{p}.mlp.experts.{e}.up_proj.weight", (moe_inter, hidden)),
                (f"{p}.mlp.experts.{e}.down_proj.weight", (hidden, moe_inter)),
            ):
                qw, qs = _qfp8(shape)
                w[key] = qw
                w[f"{key}_scale_inv"] = qs
    save(w, ckpt / "model.safetensors")

    assert not (ckpt / "manifest.json").exists()
    engine = Engine(
        EngineConfig(
            model_path=str(ckpt),
            device="cuda",
            dtype="bfloat16",
            use_triton=True,
            enable_cuda_graph=True,
            cuda_graph_batch_sizes=(1,),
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
            [65, 66, 67, 68, 69, 70],
            request_id="day0-dsv3-gpu-1",
            max_new_tokens=6,
            sampling=SamplingParams(temperature=0.0),
        )
        (out,) = engine.run_until_complete((req,))
        assert len(out.token_ids) == 6
        assert engine.graph_runner is not None
        assert engine.graph_runner.metrics.replays >= 5
    finally:
        engine.close()
