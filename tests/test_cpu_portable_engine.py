"""End-to-end portable CPU Engine serving tests (G5 multi-backend execution)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import tensorplay
from tensorplay.serialization import save

from megainfer.contracts.request import SamplingParams
from megainfer.runtime.engine import Engine, EngineConfig, EngineError
from synthetic_fixtures import write_tiny_tokenizer


def _write_tiny_llama_checkpoint(root: Path, *, seed: int = 7) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    vocab_size = 160
    hidden = 32
    intermediate = 64
    num_heads = 2
    num_kv_heads = 2
    head_dim = hidden // num_heads
    num_layers = 2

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
    config = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "vocab_size": vocab_size,
        "hidden_size": hidden,
        "intermediate_size": intermediate,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10_000.0,
        "tie_word_embeddings": False,
        "eos_token_id": 159,
    }
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")

    tensorplay.manual_seed(seed)
    scale = 0.05
    weights: dict[str, tensorplay.Tensor] = {
        "model.embed_tokens.weight": (
            tensorplay.randn((vocab_size, hidden), dtype=tensorplay.float32) * scale
        ).to(tensorplay.bfloat16),
        "model.norm.weight": tensorplay.ones((hidden,), dtype=tensorplay.bfloat16),
        "lm_head.weight": (
            tensorplay.randn((vocab_size, hidden), dtype=tensorplay.float32) * scale
        ).to(tensorplay.bfloat16),
    }
    for i in range(num_layers):
        p = f"model.layers.{i}"
        weights[f"{p}.input_layernorm.weight"] = tensorplay.ones(
            (hidden,), dtype=tensorplay.bfloat16
        )
        weights[f"{p}.post_attention_layernorm.weight"] = tensorplay.ones(
            (hidden,), dtype=tensorplay.bfloat16
        )
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            weights[f"{p}.self_attn.{proj}.weight"] = (
                tensorplay.randn((hidden, hidden), dtype=tensorplay.float32) * scale
            ).to(tensorplay.bfloat16)
        weights[f"{p}.mlp.gate_proj.weight"] = (
            tensorplay.randn((intermediate, hidden), dtype=tensorplay.float32) * scale
        ).to(tensorplay.bfloat16)
        weights[f"{p}.mlp.up_proj.weight"] = (
            tensorplay.randn((intermediate, hidden), dtype=tensorplay.float32) * scale
        ).to(tensorplay.bfloat16)
        weights[f"{p}.mlp.down_proj.weight"] = (
            tensorplay.randn((hidden, intermediate), dtype=tensorplay.float32) * scale
        ).to(tensorplay.bfloat16)
    save(weights, root / "model.safetensors")
    return root


def test_portable_config_rejects_cuda_only_flags() -> None:
    with pytest.raises(EngineError, match="Triton"):
        EngineConfig(
            model_path="unused",
            device="cpu",
            use_triton=True,
            enable_cuda_graph=False,
        )
    with pytest.raises(EngineError, match="CUDA Graphs"):
        EngineConfig(
            model_path="unused",
            device="cpu",
            use_triton=False,
            enable_cuda_graph=True,
        )
    with pytest.raises(EngineError, match="VMM"):
        EngineConfig(
            model_path="unused",
            device="cpu",
            use_triton=False,
            enable_cuda_graph=False,
            kv_vmm=True,
        )


def test_cpu_engine_end_to_end_generation_and_sealed_evidence(tmp_path: Path) -> None:
    ckpt = _write_tiny_llama_checkpoint(tmp_path / "llama")
    engine = Engine(
        EngineConfig(
            model_path=str(ckpt),
            device="cpu",
            dtype="bfloat16",
            use_triton=False,
            enable_cuda_graph=False,
            max_model_len=64,
            max_cache_tokens=64,
            max_num_sequences=4,
            max_num_batched_tokens=32,
            prefill_chunk_size=16,
            mixed_prefill_chunk_size=16,
            page_size=4,
            min_runtime_memory_bytes=1024,
        )
    )
    try:
        assert engine.device.type == "cpu"
        assert engine.provider_evidence.provider == "cpu"
        assert (
            engine.execution_plan.hardware.evidence_digest
            == engine.provider_evidence.digest
        )
        engine.execution_plan.verify_digest()

        prompt_ids = [65, 66, 67, 68, 69]
        req1 = engine.add_request(
            prompt_ids,
            request_id="req-1",
            max_new_tokens=4,
            sampling=SamplingParams(temperature=0.0),
        )
        (res1,) = engine.run_until_complete((req1,))
        assert len(res1.token_ids) == 4

        # Second request with identical prompt exercises prefix cache + determinism.
        req2 = engine.add_request(
            prompt_ids,
            request_id="req-2",
            max_new_tokens=4,
            sampling=SamplingParams(temperature=0.0),
        )
        (res2,) = engine.run_until_complete((req2,))
        assert res2.token_ids == res1.token_ids

        # End-to-end chat helper also works on portable CPU backend.
        (chat_res,) = engine.generate_chat(
            ["hello"],
            max_new_tokens=3,
            sampling=SamplingParams(temperature=0.0),
        )
        assert len(chat_res.token_ids) == 3
    finally:
        engine.close()
