# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for universal Day-0 DSpark parallel block-diffusion speculative decoding.

Verifies:
1. Auto-detection & pure-TensorPlay loading of a DSpark ``mtp.safetensors`` sidecar
   on any unseen Day-0 ``ManifestModel`` (zero legacy model coupling, zero PyTorch).
2. Multi-layer feature tapping (``[T, K, H]``) + DFlare cross-context bidirectional
   block attention + folded Markov RNN head proposing ``M`` tokens in one parallel pass.
3. Exact greedy output parity (``speculative_mode="mtp"`` vs ``"off"``) on both CPU
   and RTX 3090 GPU with CUDA Graph!
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import pytest
import tensorplay as tp
from tensorplay.serialization import save

from megainfer.manifest.dspark import DSparkBlockPredictor
from megainfer.runtime.engine import Engine, EngineConfig


def _write_day0_ckpt_with_dspark(root: Path) -> Path:
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers

    root.mkdir(parents=True, exist_ok=True)
    vocab = {"<eos>": 0, **{chr(code): code - 31 for code in range(32, 127)}}
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<eos>"))
    tokenizer.add_special_tokens(["<eos>"])
    tokenizer.pre_tokenizer = pre_tokenizers.Split(
        pattern=Regex("(.)"), behavior="isolated"
    )
    tokenizer.decoder = decoders.Fuse()
    tokenizer.save(str(root / "tokenizer.json"))
    (root / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<eos>", "pad_token": None}), encoding="utf-8"
    )
    (root / "chat_template.jinja").write_text(
        "{% for message in messages %}{{ message['content'] }}{% endfor %}",
        encoding="utf-8",
    )

    vocab_size, hidden, inter, heads, kv_heads, hd = 128, 64, 128, 4, 2, 16
    num_layers = 4
    (root / "config.json").write_text(
        json.dumps(
            {
                "model_type": "dspark_day0_demo",
                "architectures": ["DSparkDemoForCausalLM"],
                "vocab_size": vocab_size,
                "hidden_size": hidden,
                "intermediate_size": inter,
                "num_hidden_layers": num_layers,
                "num_attention_heads": heads,
                "num_key_value_heads": kv_heads,
                "head_dim": hd,
                "max_position_embeddings": 128,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "tie_word_embeddings": False,
            }
        ),
        encoding="utf-8",
    )

    tp.manual_seed(2026)
    s = 0.05
    weights: dict[str, tp.Tensor] = {
        "model.embed_tokens.weight": tp.randn((vocab_size, hidden), dtype=tp.float32) * s,
        "model.norm.weight": tp.ones((hidden,), dtype=tp.float32),
        "lm_head.weight": tp.randn((vocab_size, hidden), dtype=tp.float32) * s,
    }
    weights["lm_head.weight"][0].zero_()
    for i in range(num_layers):
        p = f"model.layers.{i}"
        weights[f"{p}.input_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        weights[f"{p}.post_attention_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        weights[f"{p}.self_attn.q_proj.weight"] = tp.randn((heads * hd, hidden), dtype=tp.float32) * s
        weights[f"{p}.self_attn.k_proj.weight"] = tp.randn((kv_heads * hd, hidden), dtype=tp.float32) * s
        weights[f"{p}.self_attn.v_proj.weight"] = tp.randn((kv_heads * hd, hidden), dtype=tp.float32) * s
        weights[f"{p}.self_attn.o_proj.weight"] = tp.randn((hidden, heads * hd), dtype=tp.float32) * s
        weights[f"{p}.mlp.gate_proj.weight"] = tp.randn((inter, hidden), dtype=tp.float32) * s
        weights[f"{p}.mlp.up_proj.weight"] = tp.randn((inter, hidden), dtype=tp.float32) * s
        weights[f"{p}.mlp.down_proj.weight"] = tp.randn((hidden, inter), dtype=tp.float32) * s
    save(weights, str(root / "model.safetensors"))

    # Write universal DSpark parallel block-diffusion sidecar (mtp.safetensors)
    dspark_layers = 2
    num_taps = 4
    rank = 16
    dspark: dict[str, tp.Tensor] = {
        "fuse_weight": tp.randn((dspark_layers + 1, num_taps), dtype=tp.float32) * 0.1,
        "mask_embed": tp.randn((hidden,), dtype=tp.float32) * s,
        "norm.weight": tp.ones((hidden,), dtype=tp.float32),
        "markov_head.dflare_norm.weight": tp.ones((hidden,), dtype=tp.float32),
        "markov_head.markov_w1.weight": tp.randn((vocab_size, rank), dtype=tp.float32) * s,
        "markov_head.rnn_proj.weight": tp.randn((3 * rank, 2 * rank + 2 * hidden), dtype=tp.float32) * s,
        "markov_head.rnn_proj.bias": tp.zeros((3 * rank,), dtype=tp.float32),
        "markov_head.hidden_out.weight": tp.randn((hidden, rank), dtype=tp.float32) * s,
        "markov_head.hidden_out.bias": tp.zeros((hidden,), dtype=tp.float32),
    }
    for i in range(dspark_layers):
        p = f"layers.{i}"
        dspark[f"{p}.input_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        dspark[f"{p}.post_attention_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        dspark[f"{p}.dflare_norm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        dspark[f"{p}.self_attn.q_proj.weight"] = tp.randn((heads * hd, hidden), dtype=tp.float32) * s
        dspark[f"{p}.self_attn.k_proj.weight"] = tp.randn((kv_heads * hd, hidden), dtype=tp.float32) * s
        dspark[f"{p}.self_attn.v_proj.weight"] = tp.randn((kv_heads * hd, hidden), dtype=tp.float32) * s
        dspark[f"{p}.self_attn.k_proj_ctx.weight"] = tp.randn((kv_heads * hd, hidden), dtype=tp.float32) * s
        dspark[f"{p}.self_attn.v_proj_ctx.weight"] = tp.randn((kv_heads * hd, hidden), dtype=tp.float32) * s
        dspark[f"{p}.self_attn.o_proj.weight"] = tp.randn((hidden, heads * hd), dtype=tp.float32) * s
        dspark[f"{p}.self_attn.q_norm.weight"] = tp.ones((hd,), dtype=tp.float32)
        dspark[f"{p}.self_attn.k_norm.weight"] = tp.ones((hd,), dtype=tp.float32)
        dspark[f"{p}.self_attn.k_norm_ctx.weight"] = tp.ones((hd,), dtype=tp.float32)
        dspark[f"{p}.mlp.gate_proj.weight"] = tp.randn((inter, hidden), dtype=tp.float32) * s
        dspark[f"{p}.mlp.up_proj.weight"] = tp.randn((inter, hidden), dtype=tp.float32) * s
        dspark[f"{p}.mlp.down_proj.weight"] = tp.randn((hidden, inter), dtype=tp.float32) * s
    save(dspark, str(root / "mtp.safetensors"))
    return root


def test_day0_dspark_parallel_block_draft_matches_greedy_cpu(tmp_path: Path) -> None:
    """CPU E2E: Day-0 ManifestModel auto-loads DSparkBlockPredictor and matches greedy off."""

    ckpt = _write_day0_ckpt_with_dspark(tmp_path / "dspark_cpu")
    base = Engine(
        EngineConfig(
            model_path=ckpt,
            device="cpu",
            dtype="bfloat16",
            page_size=16,
            max_cache_tokens=128,
            max_model_len=128,
            max_num_sequences=2,
            max_num_batched_tokens=64,
            prefill_chunk_size=64,
            enable_cuda_graph=False,
            use_triton=False,
            speculative_mode="off",
        )
    )
    base_tokens = base.generate_chat(["hello dspark"], max_new_tokens=8)[0].token_ids

    dspark_engine = Engine(
        EngineConfig(
            model_path=ckpt,
            device="cpu",
            dtype="bfloat16",
            page_size=16,
            max_cache_tokens=128,
            max_model_len=128,
            max_num_sequences=2,
            max_num_batched_tokens=64,
            prefill_chunk_size=64,
            enable_cuda_graph=False,
            use_triton=False,
            speculative_mode="mtp",
            num_speculative_tokens=4,
        )
    )
    assert isinstance(dspark_engine.model.mtp, DSparkBlockPredictor)
    assert dspark_engine.model.mtp.num_feature_taps == 4
    spec_tokens = dspark_engine.generate_chat(["hello dspark"], max_new_tokens=8)[0].token_ids
    assert spec_tokens == base_tokens
    metrics = dspark_engine.metrics.snapshot()
    assert metrics["speculative_draft_attempts"] > 0


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA GPU not available")
def test_day0_dspark_parallel_block_draft_matches_greedy_gpu_cuda_graph(
    tmp_path: Path,
) -> None:
    """RTX 3090 GPU E2E: Day-0 ManifestModel + CUDA Graph + DSpark block drafting matches greedy."""

    ckpt = _write_day0_ckpt_with_dspark(tmp_path / "dspark_gpu")
    common = dict(
        model_path=ckpt,
        device="cuda",
        dtype="bfloat16",
        page_size=16,
        max_cache_tokens=128,
        max_model_len=128,
        max_num_sequences=2,
        max_num_batched_tokens=64,
        prefill_chunk_size=64,
        enable_cuda_graph=True,
        cuda_graph_batch_sizes=(1, 2),
        gpu_memory_utilization=0.2,
        min_runtime_memory_bytes=64 * 1024**2,
    )
    base = Engine(EngineConfig(**common, speculative_mode="off"))
    base_tokens = base.generate_chat(["hello dspark gpu"], max_new_tokens=8)[0].token_ids
    del base
    gc.collect()
    tp.cuda.empty_cache()

    dspark_engine = Engine(
        EngineConfig(**common, speculative_mode="mtp", num_speculative_tokens=4)
    )
    try:
        assert isinstance(dspark_engine.model.mtp, DSparkBlockPredictor)
        spec_tokens = dspark_engine.generate_chat(["hello dspark gpu"], max_new_tokens=8)[
            0
        ].token_ids
        assert spec_tokens == base_tokens
        assert dspark_engine.metrics.snapshot()["speculative_draft_attempts"] > 0
    finally:
        del dspark_engine
        gc.collect()
        tp.cuda.empty_cache()
