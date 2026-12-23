# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tensor-parallel geometry and collective-call tests on declarative ManifestModel."""

from __future__ import annotations

import json
from pathlib import Path

import tensorplay

from megainfer.kernels.bindings import bind_kernel_plan
from megainfer.kernels.ops import KernelPolicy
from megainfer.manifest.compiler import try_compile_day0_manifest
from megainfer.manifest.runtime import ManifestModel
from megainfer.runtime.batch import BatchPhase, ExecutionBatch
from megainfer.runtime.cache import PagedKVCache
from megainfer.runtime.collectives import RecordingCollectiveGroup


def _write_llama_ckpt(root: Path, *, tied: bool = False) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    vocab, hidden, inter, heads, kv_heads, hd = 64, 32, 64, 4, 2, 8
    cfg = {
        "model_type": "llama",
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": 1,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": hd,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": tied,
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tensors: dict[str, tensorplay.Tensor] = {
        "model.embed_tokens.weight": tensorplay.zeros((vocab, hidden), dtype=tensorplay.float32),
        "model.norm.weight": tensorplay.ones((hidden,), dtype=tensorplay.float32),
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
    if not tied:
        tensors["lm_head.weight"] = tensorplay.zeros((vocab, hidden), dtype=tensorplay.float32)
    tensorplay.save(tensors, str(root / "model.safetensors"))
    return root


def _load(ckpt: Path, *, tp_size: int = 1, tp_rank: int = 0, collective=None) -> ManifestModel:
    policy = KernelPolicy(use_triton=False)
    bindings = bind_kernel_plan(policy, device="cpu", dtype=tensorplay.float32)
    manifest = try_compile_day0_manifest(ckpt, dtype="float32")
    assert manifest is not None
    model, _ = ManifestModel.from_manifest(
        manifest,
        ckpt,
        device="cpu",
        dtype=tensorplay.float32,
        kernel_policy=policy,
        kernel_bindings=bindings,
        tp_size=tp_size,
        tp_rank=tp_rank,
        collective=collective,
        _already_verified=True,
    )
    return model


def test_tp1_model_keeps_full_geometry(tmp_path: Path) -> None:
    model = _load(_write_llama_ckpt(tmp_path / "tp1"))
    assert model._weight_map["layers.0.self_attn.qkv.weight"].shape == (64, 32)
    assert model._weight_map["layers.0.self_attn.o_proj.weight"].shape == (32, 32)
    assert model._weight_map["layers.0.mlp.gate_up.weight"].shape == (128, 32)
    assert model._weight_map["layers.0.mlp.down_proj.weight"].shape == (32, 64)
    assert model._weight_map["lm_head.weight"].shape == (64, 32)
    assert model.tp_size == 1


def test_tp2_model_builds_rank_local_geometry(tmp_path: Path) -> None:
    fake = RecordingCollectiveGroup(rank=1, world_size=2)
    model = _load(_write_llama_ckpt(tmp_path / "tp2"), tp_size=2, tp_rank=1, collective=fake)
    assert model.config.num_attention_heads == 2
    assert model.config.num_key_value_heads == 1
    assert model._weight_map["layers.0.self_attn.qkv.weight"].shape == (32, 32)
    assert model._weight_map["layers.0.self_attn.o_proj.weight"].shape == (32, 16)
    assert model._weight_map["layers.0.mlp.gate_up.weight"].shape == (64, 32)
    assert model._weight_map["layers.0.mlp.down_proj.weight"].shape == (32, 32)
    assert model._all_reduce == fake.all_reduce


def test_tied_head_shares_embedding_parameter(tmp_path: Path) -> None:
    model = _load(_write_llama_ckpt(tmp_path / "tied", tied=True), tp_size=2, tp_rank=0)
    assert model._weight_map["lm_head.weight"] is model._weight_map["embed_tokens.weight"]


def test_tp2_forward_invokes_all_reduce_on_row_parallel_sites(tmp_path: Path) -> None:
    fake = RecordingCollectiveGroup(rank=0, world_size=2)
    model = _load(_write_llama_ckpt(tmp_path / "reduce"), tp_size=2, tp_rank=0, collective=fake)
    cache = PagedKVCache(
        num_layers=1,
        num_pages=2,
        page_size=16,
        num_kv_heads=model.config.num_key_value_heads,
        head_dim=model.config.head_dim,
        dtype=tensorplay.float32,
        device="cpu",
    )
    batch = ExecutionBatch(
        input_ids=tensorplay.tensor([1, 2, 3], dtype=tensorplay.int64),
        positions=tensorplay.arange(3, dtype=tensorplay.int64),
        slot_mapping=tensorplay.arange(3, dtype=tensorplay.int64),
        block_tables=tensorplay.tensor([[0]], dtype=tensorplay.int32),
        sequence_lengths=tensorplay.tensor([3], dtype=tensorplay.int32),
        token_active=tensorplay.ones((3,), dtype=tensorplay.bool),
        query_start_loc=(0, 3),
        query_lengths=(3,),
        context_lengths=(0,),
        phases=(BatchPhase.PREFILL,),
        sample_indices=tensorplay.tensor([2], dtype=tensorplay.int64),
        page_size=16,
    )
    with tensorplay.inference_mode():
        model(batch, cache)
    # 1 layer: o_proj + down_proj = 2 all-reduce calls
    assert len(fake.all_reduce_calls) == 2
