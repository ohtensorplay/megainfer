# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Day-0 next-gen (zero-wrapper) openPangu family compilation, inference & training tests.

Covers all openPangu variants purely through CausalLMGeometry (SSOT) +
ManifestModel (megaInfer) + GenericCausalLMForTraining (megaTrain) with zero
per-model wrapper classes:
  1. openPangu-Embedded (dense GQA + QKV bias)
  2. openPangu-Pro-MoE (MoGE num_groups + num_routed_experts + num_shared_experts + 4-norm sandwich)
  3. openPangu-Ultra-MoE / openPangu-2.0 (MLA attention_kv_lora_dim/attention_qk_dim + num_dense_layers + pre/post_mlp_layernorm sandwich + MoGE)
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
import tensorplay as tp
from mega_spec.geometry import CausalLMGeometry
from megainfer.kernels.ops import KernelPolicy
from megainfer.manifest.compiler import try_compile_day0_manifest
from megainfer.manifest.runtime import ManifestModel
from megainfer.runtime.batch import BatchPhase, ExecutionBatch
from megainfer.runtime.cache import PagedKVCache
from megatrain.models.generic_causal_lm import (
    ManifestCausalLMForTraining,
    _hf_name_to_param,
)

DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


def _write_safetensors(path: Path, tensors: dict[str, tp.Tensor]) -> None:
    header: dict[str, object] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, t in tensors.items():
        cpu_t = t.detach().to("cpu").contiguous()
        raw = cpu_t.numpy().tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(cpu_t.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for blob in blobs:
            fh.write(blob)


def _run_manifest_prefill(model: ManifestModel, tokens: list[int], device: str) -> tp.Tensor:
    meta = model.manifest.metadata
    cache = PagedKVCache(
        num_layers=meta.num_layers,
        num_pages=4,
        page_size=4,
        num_kv_heads=meta.num_key_value_heads,
        head_dim=meta.head_dim,
        dtype=tp.float32,
        device=device,
    )
    pos = tp.arange(len(tokens), dtype=tp.int64, device=device)
    batch = ExecutionBatch(
        input_ids=tp.tensor(tokens, dtype=tp.int64, device=device),
        positions=pos,
        slot_mapping=pos,
        block_tables=tp.tensor([[0, 1]], dtype=tp.int32, device=device),
        sequence_lengths=tp.tensor([len(tokens)], dtype=tp.int32, device=device),
        token_active=tp.ones(len(tokens), dtype=tp.bool, device=device),
        query_start_loc=(0, len(tokens)),
        query_lengths=(len(tokens),),
        context_lengths=(0,),
        phases=(BatchPhase.PREFILL,),
        page_size=4,
        sample_indices=tp.tensor([len(tokens) - 1], dtype=tp.int64, device=device),
    )
    return model(batch, cache)


def _build_openpangu_pro_moe_checkpoint(root: Path) -> None:
    """Build a synthetic openPangu-Pro-MoE checkpoint (MoGE + 4-norm sandwich + shared experts)."""
    tp.manual_seed(123)
    vocab, h, n_layers, n_heads, n_kv, hd = 64, 32, 2, 4, 2, 8
    n_experts, top_k, n_groups, moe_inter, n_shared = 8, 4, 4, 24, 1
    cfg = {
        "architectures": ["PanguProMoEForCausalLM"],
        "model_type": "pangu_pro_moe",
        "vocab_size": vocab,
        "hidden_size": h,
        "intermediate_size": 48,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv,
        "head_dim": hd,
        "max_position_embeddings": 256,
        "num_routed_experts": n_experts,
        "num_experts_per_tok": top_k,
        "num_groups": n_groups,
        "moe_intermediate_size": moe_inter,
        "num_shared_experts": n_shared,
        "norm_topk_prob": True,
        "sandwich_norm": True,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    tensors: dict[str, tp.Tensor] = {
        "model.embed_tokens.weight": tp.randn((vocab, h)) * 0.02,
        "model.norm.weight": tp.ones((h,)),
        "lm_head.weight": tp.randn((vocab, h)) * 0.02,
    }
    for i in range(n_layers):
        p = f"model.layers.{i}"
        tensors[f"{p}.input_layernorm.weight"] = tp.ones((h,))
        tensors[f"{p}.post_attention_layernorm.weight"] = tp.ones((h,))
        tensors[f"{p}.pre_mlp_layernorm.weight"] = tp.ones((h,))
        tensors[f"{p}.post_mlp_layernorm.weight"] = tp.ones((h,))
        tensors[f"{p}.self_attn.q_proj.weight"] = tp.randn((n_heads * hd, h)) * 0.02
        tensors[f"{p}.self_attn.k_proj.weight"] = tp.randn((n_kv * hd, h)) * 0.02
        tensors[f"{p}.self_attn.v_proj.weight"] = tp.randn((n_kv * hd, h)) * 0.02
        tensors[f"{p}.self_attn.o_proj.weight"] = tp.randn((h, n_heads * hd)) * 0.02
        tensors[f"{p}.mlp.gate.weight"] = tp.randn((n_experts, h)) * 0.05
        for e in range(n_experts):
            tensors[f"{p}.mlp.experts.{e}.gate_proj.weight"] = tp.randn((moe_inter, h)) * 0.02
            tensors[f"{p}.mlp.experts.{e}.up_proj.weight"] = tp.randn((moe_inter, h)) * 0.02
            tensors[f"{p}.mlp.experts.{e}.down_proj.weight"] = tp.randn((h, moe_inter)) * 0.02
        tensors[f"{p}.mlp.shared_experts.gate_proj.weight"] = tp.randn((moe_inter * n_shared, h)) * 0.02
        tensors[f"{p}.mlp.shared_experts.up_proj.weight"] = tp.randn((moe_inter * n_shared, h)) * 0.02
        tensors[f"{p}.mlp.shared_experts.down_proj.weight"] = tp.randn((h, moe_inter * n_shared)) * 0.02

    _write_safetensors(root / "model.safetensors", tensors)


def _build_openpangu_ultra_mla_checkpoint(root: Path) -> None:
    """Build a synthetic openPangu-Ultra-MoE / openPangu-2.0 checkpoint (MLA + num_dense_layers + MoGE + 4-norm sandwich)."""
    tp.manual_seed(456)
    vocab, h, n_layers, n_heads = 64, 32, 2, 4
    q_lora, kv_lora, qk_nope, qk_rope, v_hd = 16, 12, 8, 4, 8
    n_experts, top_k, n_groups, dense_inter, moe_inter = 8, 4, 4, 48, 24
    cfg = {
        "architectures": ["PanguUltraMoEForCausalLM"],
        "model_type": "pangu_ultra_moe",
        "vocab_size": vocab,
        "hidden_size": h,
        "intermediate_size": dense_inter,
        "num_hidden_layers": n_layers,
        "num_dense_layers": 1,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_heads,
        "attention_q_lora_rank": q_lora,
        "attention_kv_lora_dim": kv_lora,
        "attention_qk_dim": qk_nope,
        "attention_qk_rope_dim": qk_rope,
        "attention_v_head_dim": v_hd,
        "max_position_embeddings": 256,
        "num_routed_experts": n_experts,
        "num_experts_per_tok": top_k,
        "num_groups": n_groups,
        "moe_intermediate_size": moe_inter,
        "num_shared_experts": 1,
        "norm_topk_prob": True,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    tensors: dict[str, tp.Tensor] = {
        "model.embed_tokens.weight": tp.randn((vocab, h)) * 0.02,
        "model.norm.weight": tp.ones((h,)),
        "lm_head.weight": tp.randn((vocab, h)) * 0.02,
    }
    for i in range(n_layers):
        p = f"model.layers.{i}"
        tensors[f"{p}.input_layernorm.weight"] = tp.ones((h,))
        tensors[f"{p}.post_attention_layernorm.weight"] = tp.ones((h,))
        tensors[f"{p}.pre_mlp_layernorm.weight"] = tp.ones((h,))
        tensors[f"{p}.post_mlp_layernorm.weight"] = tp.ones((h,))
        tensors[f"{p}.self_attn.q_a_proj.weight"] = tp.randn((q_lora, h)) * 0.02
        tensors[f"{p}.self_attn.q_a_layernorm.weight"] = tp.ones((q_lora,))
        tensors[f"{p}.self_attn.q_b_proj.weight"] = tp.randn((n_heads * (qk_nope + qk_rope), q_lora)) * 0.02
        tensors[f"{p}.self_attn.kv_a_proj_with_mqa.weight"] = tp.randn((kv_lora + qk_rope, h)) * 0.02
        tensors[f"{p}.self_attn.kv_a_layernorm.weight"] = tp.ones((kv_lora,))
        tensors[f"{p}.self_attn.kv_b_proj.weight"] = tp.randn((n_heads * (qk_nope + v_hd), kv_lora)) * 0.02
        tensors[f"{p}.self_attn.o_proj.weight"] = tp.randn((h, n_heads * v_hd)) * 0.02
        if i < 1:
            tensors[f"{p}.mlp.gate_proj.weight"] = tp.randn((dense_inter, h)) * 0.02
            tensors[f"{p}.mlp.up_proj.weight"] = tp.randn((dense_inter, h)) * 0.02
            tensors[f"{p}.mlp.down_proj.weight"] = tp.randn((h, dense_inter)) * 0.02
        else:
            tensors[f"{p}.mlp.gate.weight"] = tp.randn((n_experts, h)) * 0.05
            for e in range(n_experts):
                tensors[f"{p}.mlp.experts.{e}.gate_proj.weight"] = tp.randn((moe_inter, h)) * 0.02
                tensors[f"{p}.mlp.experts.{e}.up_proj.weight"] = tp.randn((moe_inter, h)) * 0.02
                tensors[f"{p}.mlp.experts.{e}.down_proj.weight"] = tp.randn((h, moe_inter)) * 0.02
            tensors[f"{p}.mlp.shared_experts.gate_proj.weight"] = tp.randn((moe_inter, h)) * 0.02
            tensors[f"{p}.mlp.shared_experts.up_proj.weight"] = tp.randn((moe_inter, h)) * 0.02
            tensors[f"{p}.mlp.shared_experts.down_proj.weight"] = tp.randn((h, moe_inter)) * 0.02

    _write_safetensors(root / "model.safetensors", tensors)


def test_openpangu_geometry_parses_all_variants(tmp_path: Path) -> None:
    emb_geom = CausalLMGeometry.from_hf_config(
        {
            "architectures": ["PanguEmbeddedForCausalLM"],
            "model_type": "PanguEmbedded",
            "vocab_size": 153376,
            "hidden_size": 4096,
            "intermediate_size": 12800,
            "num_hidden_layers": 34,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "attention_bias": True,
            "max_position_embeddings": 32768,
            "rms_norm_eps": 1e-5,
            "rope_theta": 4000000.0,
        }
    )
    assert emb_geom.qkv_bias is True
    assert emb_geom.num_experts == 0

    pro_dir = tmp_path / "pro_moe"
    pro_dir.mkdir()
    _build_openpangu_pro_moe_checkpoint(pro_dir)
    pro_geom = CausalLMGeometry.from_path(pro_dir)
    assert pro_geom.num_experts == 8
    assert pro_geom.experts_per_token == 4
    assert pro_geom.num_expert_groups == 4
    assert pro_geom.shared_expert_intermediate_size == 24
    assert pro_geom.post_norm_sandwich is True

    ultra_dir = tmp_path / "ultra_moe"
    ultra_dir.mkdir()
    _build_openpangu_ultra_mla_checkpoint(ultra_dir)
    ultra_geom = CausalLMGeometry.from_path(ultra_dir)
    assert ultra_geom.is_mla is True
    assert ultra_geom.q_lora_rank == 16
    assert ultra_geom.kv_lora_rank == 12
    assert ultra_geom.qk_nope_head_dim == 8
    assert ultra_geom.qk_rope_head_dim == 4
    assert ultra_geom.v_head_dim == 8
    assert ultra_geom.first_k_dense_replace == 1
    assert ultra_geom.num_experts == 8
    assert ultra_geom.num_expert_groups == 4
    assert ultra_geom.post_norm_sandwich is True

    assert _hf_name_to_param("model.layers.0.pre_mlp_layernorm.weight", mlp_gated=True) == "layers.0.pre_feedforward_layernorm.weight"
    assert _hf_name_to_param("model.layers.0.post_mlp_layernorm.weight", mlp_gated=True) == "layers.0.post_feedforward_layernorm.weight"


@pytest.mark.parametrize("device", DEVICES)
def test_openpangu_pro_moe_day0_infer_matches_trainer(tmp_path: Path, device: str) -> None:
    ckpt = tmp_path / "openpangu_pro_moe"
    ckpt.mkdir()
    _build_openpangu_pro_moe_checkpoint(ckpt)

    manifest = try_compile_day0_manifest(ckpt, dtype="float32")
    assert manifest is not None
    assert manifest.metadata.num_expert_groups == 4
    assert manifest.metadata.post_norm_sandwich is True
    moe_calls = [c for c in manifest.program("prefill").calls if c.op == "moe_ffn"]
    assert len(moe_calls) == 2
    assert dict(moe_calls[0].attrs)["num_expert_groups"] == 4

    infer_model, report = ManifestModel.from_manifest(
        manifest,
        ckpt,
        device=device,
        dtype=tp.float32,
        kernel_policy=KernelPolicy(use_triton=False),
    )
    assert isinstance(infer_model, ManifestModel)
    assert report is not None

    train_model, train_report = ManifestCausalLMForTraining.from_pretrained(
        ckpt, device=device, dtype=tp.float32
    )
    assert train_report["unexpected"] == 0
    train_model.eval()

    tokens = [1, 5, 12, 7, 3]
    ids = tp.tensor([tokens], dtype=tp.int64, device=device)
    with tp.no_grad():
        train_logits = train_model(ids)[0]
        infer_last = _run_manifest_prefill(infer_model, tokens, device)[-1]

    assert tp.allclose(train_logits[-1], infer_last, atol=1e-4, rtol=1e-4)

    # Verify MoGE hard group balance + autograd backward in trainer!
    train_model.train()
    train_model.layers[0].mlp.record_routing = True
    out = train_model(ids)
    out.pow(2).mean().backward()
    routed = train_model.layers[0].mlp.last_routed_experts.reshape(-1, 4)
    group_ids = routed // 2  # 8 experts / 4 groups = 2 experts per group
    for g in range(4):
        assert bool(((group_ids == g).sum(dim=-1) == 1).all().item())


@pytest.mark.parametrize("device", DEVICES)
def test_openpangu_ultra_mla_day0_infer_matches_trainer(tmp_path: Path, device: str) -> None:
    ckpt = tmp_path / "openpangu_ultra_moe"
    ckpt.mkdir()
    _build_openpangu_ultra_mla_checkpoint(ckpt)

    manifest = try_compile_day0_manifest(ckpt, dtype="float32")
    assert manifest is not None
    assert manifest.metadata.kv_lora_rank == 12
    assert manifest.metadata.first_k_dense_replace == 1
    assert manifest.metadata.num_expert_groups == 4
    assert manifest.metadata.post_norm_sandwich is True

    infer_model, report = ManifestModel.from_manifest(
        manifest,
        ckpt,
        device=device,
        dtype=tp.float32,
        kernel_policy=KernelPolicy(use_triton=False),
    )
    assert report is not None

    train_model, train_report = ManifestCausalLMForTraining.from_pretrained(
        ckpt, device=device, dtype=tp.float32
    )
    assert train_report["unexpected"] == 0
    tokens = [2, 9, 14, 4]
    ids = tp.tensor([tokens], dtype=tp.int64, device=device)
    logits_train = train_model(ids)[0]
    logits_train.pow(2).mean().backward()
    assert bool(tp.isfinite(logits_train).all().item())

    with tp.no_grad():
        infer_last = _run_manifest_prefill(infer_model, tokens, device)[-1]
    assert tp.allclose(logits_train.detach()[-1], infer_last, atol=1e-4, rtol=1e-4)
