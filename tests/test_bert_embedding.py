"""Tests for the pure Manifest-First EmbeddingEngine (zero legacy BERT model)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import tensorplay
from tensorplay.serialization import save

from megainfer.runtime.embedding_engine import (
    EmbeddingEngine,
    EmbeddingEngineConfig,
    EmbeddingEngineError,
    PoolingMode,
    resolve_pooling_config,
)


def _write_day0_encoder_checkpoint(
    root: Path,
    *,
    is_causal: bool = False,
    pooling: str | None = None,
    hidden: int = 32,
    inter: int = 64,
    vocab: int = 64,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "acme_embed_v1",
        "architectures": ["AcmeEmbeddingModel"],
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": hidden // 4,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
        "is_causal": is_causal,
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    if pooling is not None:
        (root / "modules.json").write_text(
            json.dumps(
                [
                    {"idx": 0, "path": "", "type": "sentence_transformers.models.Transformer"},
                    {"idx": 1, "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
                    {"idx": 2, "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"},
                ]
            ),
            encoding="utf-8",
        )
        pooling_dir = root / "1_Pooling"
        pooling_dir.mkdir(exist_ok=True)
        (pooling_dir / "config.json").write_text(
            json.dumps(
                {
                    "pooling_mode_cls_token": pooling == "cls",
                    "pooling_mode_mean_tokens": pooling == "mean",
                    "pooling_mode_last_tokens": pooling == "last",
                }
            ),
            encoding="utf-8",
        )

    tensorplay.manual_seed(2026)
    s = 0.08
    dtype = tensorplay.float32
    kv_dim = (hidden // 4) * 2
    weights = {
        "model.embed_tokens.weight": tensorplay.randn((vocab, hidden), dtype=dtype) * s,
        "model.norm.weight": tensorplay.ones((hidden,), dtype=dtype),
        "model.layers.0.input_layernorm.weight": tensorplay.ones((hidden,), dtype=dtype),
        "model.layers.0.post_attention_layernorm.weight": tensorplay.ones((hidden,), dtype=dtype),
        "model.layers.0.self_attn.q_proj.weight": tensorplay.randn((hidden, hidden), dtype=dtype) * s,
        "model.layers.0.self_attn.k_proj.weight": tensorplay.randn((kv_dim, hidden), dtype=dtype) * s,
        "model.layers.0.self_attn.v_proj.weight": tensorplay.randn((kv_dim, hidden), dtype=dtype) * s,
        "model.layers.0.self_attn.o_proj.weight": tensorplay.randn((hidden, hidden), dtype=dtype) * s,
        "model.layers.0.mlp.gate_proj.weight": tensorplay.randn((inter, hidden), dtype=dtype) * s,
        "model.layers.0.mlp.up_proj.weight": tensorplay.randn((inter, hidden), dtype=dtype) * s,
        "model.layers.0.mlp.down_proj.weight": tensorplay.randn((hidden, inter), dtype=dtype) * s,
    }
    save(weights, root / "model.safetensors")
    return root


def test_manifest_embedding_engine_packed_batch_and_pooling(tmp_path: Path) -> None:
    ckpt = _write_day0_encoder_checkpoint(tmp_path / "mean_enc", is_causal=False, pooling="mean")
    engine = EmbeddingEngine(
        EmbeddingEngineConfig(model_path=str(ckpt), device="cpu", dtype="float32")
    )
    assert engine.model.manifest.states == ()
    assert engine.descriptor()["pooling"] == "mean"

    # Packed variable-length batch must match single-sequence outputs exactly!
    batch_vecs = engine.encode([[1, 2, 3, 4], [5, 6]])
    single_0 = engine.encode([[1, 2, 3, 4]])[0]
    single_1 = engine.encode([[5, 6]])[0]
    assert len(batch_vecs) == 2 and len(batch_vecs[0]) == 32
    assert math.isclose(math.sqrt(sum(v * v for v in batch_vecs[0])), 1.0, abs_tol=1e-5)
    assert max(abs(a - b) for a, b in zip(batch_vecs[0], single_0, strict=True)) < 1e-5
    assert max(abs(a - b) for a, b in zip(batch_vecs[1], single_1, strict=True)) < 1e-5

    # Matryoshka truncation re-normalizes cleanly.
    trunc = engine.encode([[1, 2, 3, 4]], dimensions=12, normalize=True)[0]
    assert len(trunc) == 12
    assert math.isclose(math.sqrt(sum(v * v for v in trunc)), 1.0, abs_tol=1e-5)


def test_resolve_sentence_transformers_pooling_config(tmp_path: Path) -> None:
    ckpt = _write_day0_encoder_checkpoint(tmp_path / "cls_enc", pooling="cls")
    mode, normalize = resolve_pooling_config(ckpt)
    assert mode is PoolingMode.CLS
    assert normalize is True


def test_embedding_engine_config_validation() -> None:
    with pytest.raises(EmbeddingEngineError):
        EmbeddingEngineConfig(model_path="unused", max_batch_size=0)
    with pytest.raises(EmbeddingEngineError):
        EmbeddingEngineConfig(model_path="unused", dtype="float64")
    with pytest.raises(EmbeddingEngineError):
        EmbeddingEngineConfig(model_path="unused", max_sequence_length=0)
