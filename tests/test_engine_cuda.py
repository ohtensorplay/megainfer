# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end CUDA Engine tests on a fast synthetic declarative ManifestModel checkpoint.

Covers chunked prefill, CUDA Graph capture/replay parity with eager, prefix
cache hits, OOM admission guard, and ngram / suffix / dflash speculative decoding.
"""

from __future__ import annotations

import gc
import json
from dataclasses import replace
from pathlib import Path

import pytest
import tensorplay
from tensorplay.serialization import save

from megainfer.contracts.request import FinishReason
from megainfer.runtime.engine import Engine, EngineConfig, EngineError

pytestmark = pytest.mark.skipif(
    not tensorplay.cuda.is_available(),
    reason="CUDA engine integration tests require CUDA",
)


def _write_synthetic_manifest_ckpt(root: Path) -> Path:
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers

    root.mkdir(parents=True, exist_ok=True)
    vocab = {"<eos>": 0, **{chr(code): code - 31 for code in range(32, 127)}}
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<eos>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split(
        pattern=Regex("(.)"), behavior="isolated"
    )
    tokenizer.save(str(root / "tokenizer.json"))
    (root / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<eos>", "pad_token": None}), encoding="utf-8"
    )
    (root / "chat_template.jinja").write_text(
        "{% for message in messages %}{{ message['content'] }}{% endfor %}",
        encoding="utf-8",
    )

    vocab_size, hidden, inter, heads, kv_heads, hd = 128, 64, 128, 4, 2, 16
    (root / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "architectures": ["LlamaForCausalLM"],
                "vocab_size": vocab_size,
                "hidden_size": hidden,
                "intermediate_size": inter,
                "num_hidden_layers": 2,
                "num_attention_heads": heads,
                "num_key_value_heads": kv_heads,
                "head_dim": hd,
                "max_position_embeddings": 256,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "tie_word_embeddings": False,
            }
        ),
        encoding="utf-8",
    )
    tensorplay.manual_seed(77)
    scale = 0.05
    tensors: dict[str, tensorplay.Tensor] = {
        "model.embed_tokens.weight": tensorplay.randn((vocab_size, hidden), dtype=tensorplay.float32) * scale,
        "model.norm.weight": tensorplay.ones((hidden,), dtype=tensorplay.float32),
        "lm_head.weight": tensorplay.randn((vocab_size, hidden), dtype=tensorplay.float32) * scale,
    }
    # Keep EOS token 0 unlikely so greedy generation hits exact max_new_tokens.
    tensors["lm_head.weight"][0].zero_()
    for i in range(2):
        p = f"model.layers.{i}"
        tensors[f"{p}.input_layernorm.weight"] = tensorplay.ones((hidden,), dtype=tensorplay.float32)
        tensors[f"{p}.post_attention_layernorm.weight"] = tensorplay.ones((hidden,), dtype=tensorplay.float32)
        tensors[f"{p}.self_attn.q_proj.weight"] = tensorplay.randn((heads * hd, hidden), dtype=tensorplay.float32) * scale
        tensors[f"{p}.self_attn.k_proj.weight"] = tensorplay.randn((kv_heads * hd, hidden), dtype=tensorplay.float32) * scale
        tensors[f"{p}.self_attn.v_proj.weight"] = tensorplay.randn((kv_heads * hd, hidden), dtype=tensorplay.float32) * scale
        tensors[f"{p}.self_attn.o_proj.weight"] = tensorplay.randn((hidden, heads * hd), dtype=tensorplay.float32) * scale
        tensors[f"{p}.mlp.gate_proj.weight"] = tensorplay.randn((inter, hidden), dtype=tensorplay.float32) * scale
        tensors[f"{p}.mlp.up_proj.weight"] = tensorplay.randn((inter, hidden), dtype=tensorplay.float32) * scale
        tensors[f"{p}.mlp.down_proj.weight"] = tensorplay.randn((hidden, inter), dtype=tensorplay.float32) * scale
    save(tensors, str(root / "model.safetensors"))
    return root


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _write_synthetic_manifest_ckpt(tmp_path_factory.mktemp("cuda_engine_manifest"))


def _config(model_path: Path, *, graph: bool, chunk: int) -> EngineConfig:
    return EngineConfig(
        model_path=model_path,
        device="cuda",
        dtype="bfloat16",
        page_size=16,
        max_cache_tokens=256,
        max_model_len=256,
        max_num_sequences=4,
        max_num_batched_tokens=64,
        prefill_chunk_size=chunk,
        enable_cuda_graph=graph,
        cuda_graph_batch_sizes=(1, 2, 4),
        gpu_memory_utilization=0.2,
        min_runtime_memory_bytes=64 * 1024**2,
    )


def test_chunked_prefill_and_graph_relay_match_eager_tokens(ckpt: Path) -> None:
    prompts = ("hello world from tensorplay", "1 + 1 = 2")
    eager = Engine(_config(ckpt, graph=False, chunk=8))
    eager_results = eager.generate_chat(prompts, max_new_tokens=6)
    eager_tokens = tuple(result.token_ids for result in eager_results)
    assert all(len(t) == 6 for t in eager_tokens)
    assert eager.cache_manager.available_pages == eager.cache_manager.total_pages
    assert eager.scheduler.active_request_count == 0
    repeated = eager.generate_chat((prompts[0],), max_new_tokens=6)
    assert repeated[0].token_ids == eager_results[0].token_ids
    del eager
    gc.collect()
    tensorplay.cuda.empty_cache()

    graph = Engine(_config(ckpt, graph=True, chunk=64))
    graph_results = graph.generate_chat(prompts, max_new_tokens=6)
    assert tuple(result.token_ids for result in graph_results) == eager_tokens
    assert all(result.finish_reason is FinishReason.LENGTH for result in graph_results)
    assert graph.graph_runner is not None
    assert graph.graph_runner.metrics.captures >= 1
    del graph
    gc.collect()
    tensorplay.cuda.empty_cache()


def test_engine_rejects_context_that_cannot_finish_without_oom(ckpt: Path) -> None:
    cfg = replace(_config(ckpt, graph=False, chunk=16), max_cache_tokens=32, max_model_len=32)
    engine = Engine(cfg)
    try:
        with pytest.raises(EngineError):
            engine.generate_chat(("a" * 40,), max_new_tokens=4)
    finally:
        del engine
        gc.collect()
        tensorplay.cuda.empty_cache()


@pytest.mark.parametrize("method", ["ngram", "suffix", "dflash"])
def test_speculative_decode_matches_greedy_and_commits_cache(ckpt: Path, method: str) -> None:
    prompt = "abcd abcd abcd abcd abcd abcd"
    base = Engine(_config(ckpt, graph=False, chunk=64))
    ref_tokens = base.generate_chat((prompt,), max_new_tokens=6)[0].token_ids
    del base
    gc.collect()
    tensorplay.cuda.empty_cache()

    spec_cfg = replace(
        _config(ckpt, graph=False, chunk=64),
        speculative_mode=method,
        num_speculative_tokens=3,
    )
    spec = Engine(spec_cfg)
    try:
        spec_tokens = spec.generate_chat((prompt,), max_new_tokens=6)[0].token_ids
        assert spec_tokens == ref_tokens
        assert spec.cache_manager.available_pages == spec.cache_manager.total_pages
    finally:
        del spec
        gc.collect()
        tensorplay.cuda.empty_cache()
