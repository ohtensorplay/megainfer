import json
from pathlib import Path

import pytest

from megainfer.models.qwen4.config import Qwen4ConfigError, Qwen4TextConfig


def _payload() -> dict:
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": 248320,
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 10,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "max_position_embeddings": 1048576,
            "rms_norm_eps": 1e-06,
            "hidden_act": "silu",
            "attention_bias": False,
            "tie_word_embeddings": False,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "router_aux_loss_coef": 0.001,
            "output_gate_type": "sigmoid",
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "mamba_ssm_dtype": "float32",
            "full_attention_interval": 4,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "rope_parameters": {
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
                "rope_type": "default",
            },
            "hc_count": 4,
            "hc_lowrank": 256,
            "ple_layer_ids": [2],
            "ple_embed_dim": 2048,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "ngram_vocab_size_base": 10000000,
            "bos_token_id": 248044,
            "eos_token_id": 248044,
        },
    }


def test_parses_the_published_geometry() -> None:
    config = Qwen4TextConfig.from_dict(_payload())

    assert config.hidden_size == 2048
    assert config.num_hidden_layers == 40
    assert config.rotary_dim == 64
    assert config.block_topk == 512
    assert config.has_moe
    assert config.hc_count == 4
    assert config.is_linear(0) and config.has_indexer(3)
    assert config.is_linear(4) and config.has_indexer(7)
    assert config.has_lexical_embedding(1)
    assert not config.has_lexical_embedding(0)


def test_reads_a_checkpoint_file(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(_payload()), encoding="utf-8")

    config = Qwen4TextConfig.from_path(path)
    assert config.vocab_size == 248320
    assert config.rope_theta == 10000000


def test_rejects_mismatched_layer_types() -> None:
    payload = _payload()
    payload["text_config"]["layer_types"] = payload["text_config"]["layer_types"][:-1]

    with pytest.raises(Qwen4ConfigError, match="layer_types"):
        Qwen4TextConfig.from_dict(payload)


def test_rejects_top_k_above_expert_count() -> None:
    payload = _payload()
    payload["text_config"]["num_experts_per_tok"] = 300

    with pytest.raises(Qwen4ConfigError, match="num_experts_per_tok"):
        Qwen4TextConfig.from_dict(payload)


def test_rejects_non_text_decoder() -> None:
    payload = _payload()
    payload["text_config"]["model_type"] = "qwen3_moe_text"

    with pytest.raises(Qwen4ConfigError, match="model_type"):
        Qwen4TextConfig.from_dict(payload)