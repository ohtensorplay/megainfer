# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end CUDA engine tests for xgrammar structured JSON/Schema decoding on ManifestModel."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import pytest
import tensorplay
from tensorplay.serialization import save

from megainfer.contracts.request import (
    OutputModality,
    SamplingParams,
    StructuredOutput,
)
from megainfer.runtime.engine import Engine, EngineConfig, EngineError

pytestmark = pytest.mark.skipif(
    not tensorplay.cuda.is_available(),
    reason="first-party engine integration requires CUDA",
)

_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
    },
    "required": ["name", "age"],
    "additionalProperties": False,
}


def _write_json_friendly_manifest_ckpt(root: Path) -> Path:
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
    (root / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "architectures": ["LlamaForCausalLM"],
                "vocab_size": vocab_size,
                "hidden_size": hidden,
                "intermediate_size": inter,
                "num_hidden_layers": 1,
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
    tensorplay.manual_seed(11)
    # Zero residual projections + unit norm => constant normalized hidden state;
    # prefer closing delimiters ('}', '"', '<eos>', '0', 'a') so grammar closes rapidly.
    lm_head = tensorplay.zeros((vocab_size, hidden), dtype=tensorplay.float32)
    embed = tensorplay.ones((vocab_size, hidden), dtype=tensorplay.float32) * 0.25
    priorities = [
        ("<eos>", 12.0),
        ('"', 11.5),
        ("}", 10.5),
        ("{", 9.5),
        (":", 8.0),
        ("0", 7.0),
        (",", 6.5),
        ("a", 6.0),
    ]
    for ch, boost in priorities:
        lm_head[vocab[ch]].fill_(boost)

    tensors: dict[str, tensorplay.Tensor] = {
        "model.embed_tokens.weight": embed,
        "model.norm.weight": tensorplay.ones((hidden,), dtype=tensorplay.float32),
        "lm_head.weight": lm_head,
        "model.layers.0.input_layernorm.weight": tensorplay.ones((hidden,), dtype=tensorplay.float32),
        "model.layers.0.post_attention_layernorm.weight": tensorplay.ones((hidden,), dtype=tensorplay.float32),
        "model.layers.0.self_attn.q_proj.weight": tensorplay.zeros((heads * hd, hidden), dtype=tensorplay.float32),
        "model.layers.0.self_attn.k_proj.weight": tensorplay.zeros((kv_heads * hd, hidden), dtype=tensorplay.float32),
        "model.layers.0.self_attn.v_proj.weight": tensorplay.zeros((kv_heads * hd, hidden), dtype=tensorplay.float32),
        "model.layers.0.self_attn.o_proj.weight": tensorplay.zeros((hidden, heads * hd), dtype=tensorplay.float32),
        "model.layers.0.mlp.gate_proj.weight": tensorplay.zeros((inter, hidden), dtype=tensorplay.float32),
        "model.layers.0.mlp.up_proj.weight": tensorplay.zeros((inter, hidden), dtype=tensorplay.float32),
        "model.layers.0.mlp.down_proj.weight": tensorplay.zeros((hidden, inter), dtype=tensorplay.float32),
    }
    save(tensors, str(root / "model.safetensors"))
    return root


@pytest.fixture(scope="module")
def engine(tmp_path_factory: pytest.TempPathFactory):
    ckpt = _write_json_friendly_manifest_ckpt(
        tmp_path_factory.mktemp("structured_manifest")
    )
    config = EngineConfig(
        model_path=ckpt,
        device="cuda",
        dtype="bfloat16",
        page_size=16,
        max_cache_tokens=256,
        max_model_len=256,
        max_num_sequences=2,
        max_num_batched_tokens=64,
        prefill_chunk_size=16,
        enable_cuda_graph=True,
        cuda_graph_batch_sizes=(1, 2),
        gpu_memory_utilization=0.2,
        min_runtime_memory_bytes=64 * 1024**2,
    )
    instance = Engine(config)
    yield instance
    del instance
    gc.collect()
    tensorplay.cuda.empty_cache()


def test_constrained_generation_yields_valid_json_object(engine) -> None:
    assert engine._grammar.available
    results = engine.generate_chat(
        ["json"],
        max_new_tokens=48,
        sampling=SamplingParams(structured_output=StructuredOutput("json_object")),
    )
    text = engine.tokenizer.decode(
        results[0].token_ids, skip_special_tokens=True
    ).strip()
    value = json.loads(text)
    assert isinstance(value, dict)


def test_constrained_generation_respects_json_schema(engine) -> None:
    results = engine.generate_chat(
        ["schema"],
        max_new_tokens=64,
        sampling=SamplingParams(
            structured_output=StructuredOutput("json_schema", json.dumps(_SCHEMA))
        ),
    )
    text = engine.tokenizer.decode(
        results[0].token_ids, skip_special_tokens=True
    ).strip()
    value = json.loads(text)
    assert set(_SCHEMA["required"]).issubset(value)
    assert isinstance(value["name"], str)
    assert isinstance(value["age"], int)


def test_rejected_admission_does_not_leak_grammar_state(engine) -> None:
    sampling = SamplingParams(structured_output=StructuredOutput("json_object"))
    with pytest.raises(EngineError):
        engine.add_request(
            engine.tokenizer.encode_chat([{"role": "user", "content": "hi"}]),
            max_new_tokens=4,
            sampling=sampling,
            request_id="reject-audio",
            output_modalities=(OutputModality.AUDIO,),
        )
    assert engine._grammar.get("reject-audio") is None


def test_parallel_choices_have_independent_matchers(engine) -> None:
    token_ids = engine.tokenizer.encode_chat([{"role": "user", "content": "json"}])
    sampling = SamplingParams(structured_output=StructuredOutput("json_object"))
    ids = []
    for index in range(2):
        request_id = f"choice-{index}"
        ids.append(request_id)
        engine.add_request(
            token_ids,
            max_new_tokens=48,
            sampling=sampling,
            request_id=request_id,
        )
        assert engine._grammar.get(request_id) is not None
    results = engine.run_until_complete(ids)
    for result in results:
        text = engine.tokenizer.decode(
            result.token_ids, skip_special_tokens=True
        ).strip()
        assert isinstance(json.loads(text), dict)
    for request_id in ids:
        assert engine._grammar.get(request_id) is None


def test_logprobs_and_structured_output_are_compatible(engine) -> None:
    results = engine.generate_chat(
        ["json"],
        max_new_tokens=48,
        sampling=SamplingParams(
            structured_output=StructuredOutput("json_object"),
            logprobs=True,
        ),
    )
    text = engine.tokenizer.decode(
        results[0].token_ids, skip_special_tokens=True
    ).strip()
    assert isinstance(json.loads(text), dict)


def test_structured_metrics_are_recorded(engine) -> None:
    before = engine.metrics.snapshot()
    engine.generate_chat(
        ["json"],
        max_new_tokens=16,
        sampling=SamplingParams(structured_output=StructuredOutput("json_object")),
    )
    after = engine.metrics.snapshot()
    assert after["structured_requests"] == before["structured_requests"] + 1
    assert after["structured_mask_steps"] > before["structured_mask_steps"]
    assert after["structured_masked_rows"] > before["structured_masked_rows"]
