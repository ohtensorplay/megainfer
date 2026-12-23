# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Day-0 W4A16 (compressed-tensors / Marlin / grouped INT4 MoE) ManifestModel tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import tensorplay

from megainfer.contracts.request import SamplingParams
from megainfer.kernels.bindings import bind_kernel_plan
from megainfer.kernels.ops import KernelPolicy
from megainfer.manifest import (
    ManifestModel,
    compile_checkpoint_to_manifest,
    verify_manifest_package,
)
from megainfer.runtime.batch import BatchPhase, ExecutionBatch
from megainfer.runtime.cache import PagedKVCache
from megainfer.runtime.engine import Engine, EngineConfig


def _quantize_compressed_int4(
    weight: tensorplay.Tensor, group_size: int = 32
) -> tuple[tensorplay.Tensor, tensorplay.Tensor, tensorplay.Tensor]:
    """Pack a 2-D float weight into ``compressed-tensors`` symmetric W4A16 format.

    Returns ``(weight_packed [N, K//8] int32, weight_scale [N, K//g] float32, dequant [N, K] float32)``.
    """
    w = weight.detach().to("cpu", dtype=tensorplay.float32).contiguous()
    n, k = int(w.shape[0]), int(w.shape[1])
    assert k % group_size == 0 and k % 8 == 0
    groups = k // group_size
    wg = w.reshape(n, groups, group_size)
    max_abs = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scale = (max_abs / 7.0).squeeze(-1)  # [N, K//g]
    q_signed = tensorplay.round(wg / scale.unsqueeze(-1)).clamp(-7, 7)
    codes = (q_signed + 8).to(tensorplay.int32).reshape(n, k)  # [0..15]
    dequant = ((codes.float() - 8.0).reshape(n, groups, group_size) * scale.unsqueeze(-1)).reshape(
        n, k
    )
    # Pack 8 codes per int32 word, low nibble = even k.
    c8 = codes.reshape(n, k // 8, 8)
    packed = tensorplay.zeros((n, k // 8), dtype=tensorplay.int32)
    for shift_idx in range(8):
        packed = packed | (c8[:, :, shift_idx] << (4 * shift_idx))
    return packed.contiguous(), scale.contiguous(), dequant.contiguous()


def _write_quantized_pair(
    ckpt_dir: Path,
    ref_dir: Path,
    *,
    num_experts: int = 0,
    hidden: int = 64,
    inter: int = 64,
    group_size: int = 32,
) -> tuple[Path, Path]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)
    vocab = 64
    heads, kv_heads = 2, 2
    head_dim = hidden // heads
    cfg: dict = {
        "model_type": "mixtral" if num_experts > 0 else "llama",
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": 1,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10_000.0,
        "tie_word_embeddings": False,
    }
    if num_experts > 0:
        cfg["num_local_experts"] = num_experts
        cfg["num_experts_per_tok"] = 2
        cfg["moe_intermediate_size"] = inter
    quant_cfg = dict(cfg)
    quant_cfg["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "config_groups": {
            "group_0": {
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                    "symmetric": True,
                    "group_size": group_size,
                }
            }
        },
    }
    (ckpt_dir / "config.json").write_text(json.dumps(quant_cfg), encoding="utf-8")
    (ref_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    tensorplay.manual_seed(123)
    scale = 0.08
    q_tensors: dict[str, tensorplay.Tensor] = {}
    ref_tensors: dict[str, tensorplay.Tensor] = {}

    def _add_dense(name: str, tensor: tensorplay.Tensor) -> None:
        q_tensors[name] = tensor
        ref_tensors[name] = tensor.clone()

    def _add_quant(name: str, tensor: tensorplay.Tensor) -> None:
        packed, sc, deq = _quantize_compressed_int4(tensor, group_size=group_size)
        q_tensors[f"{name}_packed"] = packed
        q_tensors[f"{name}_scale"] = sc
        q_tensors[f"{name}_shape"] = tensorplay.tensor(
            list(tensor.shape), dtype=tensorplay.int64
        )
        ref_tensors[name] = deq

    _add_dense("model.embed_tokens.weight", tensorplay.randn((vocab, hidden)) * scale)
    _add_dense("model.norm.weight", tensorplay.ones((hidden,)))
    _add_dense("lm_head.weight", tensorplay.randn((vocab, hidden)) * scale)

    p = "model.layers.0"
    _add_dense(f"{p}.input_layernorm.weight", tensorplay.ones((hidden,)))
    _add_dense(f"{p}.post_attention_layernorm.weight", tensorplay.ones((hidden,)))
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        _add_quant(f"{p}.self_attn.{proj}.weight", tensorplay.randn((hidden, hidden)) * scale)

    if num_experts > 0:
        _add_dense(
            f"{p}.block_sparse_moe.gate.weight",
            tensorplay.randn((num_experts, hidden)) * scale,
        )
        for e in range(num_experts):
            _add_quant(
                f"{p}.block_sparse_moe.experts.{e}.w1.weight",
                tensorplay.randn((inter, hidden)) * scale,
            )
            _add_quant(
                f"{p}.block_sparse_moe.experts.{e}.w3.weight",
                tensorplay.randn((inter, hidden)) * scale,
            )
            _add_quant(
                f"{p}.block_sparse_moe.experts.{e}.w2.weight",
                tensorplay.randn((hidden, inter)) * scale,
            )
    else:
        _add_quant(f"{p}.mlp.gate_proj.weight", tensorplay.randn((inter, hidden)) * scale)
        _add_quant(f"{p}.mlp.up_proj.weight", tensorplay.randn((inter, hidden)) * scale)
        _add_quant(f"{p}.mlp.down_proj.weight", tensorplay.randn((hidden, inter)) * scale)

    tensorplay.save(q_tensors, ckpt_dir / "model.safetensors")
    tensorplay.save(ref_tensors, ref_dir / "model.safetensors")

    from tokenizers import Tokenizer, models

    vocab_map = {f"tok{i}": i for i in range(vocab)}
    tok = Tokenizer(models.WordLevel(vocab=vocab_map, unk_token="tok0"))
    for target_dir in (ckpt_dir, ref_dir):
        tok.save(str(target_dir / "tokenizer.json"))
        (target_dir / "tokenizer_config.json").write_text(
            json.dumps(
                {
                    "eos_token": f"tok{vocab - 1}",
                    "pad_token": None,
                    "chat_template": "{% for m in messages %}{{ m['content'] }}{% endfor %}",
                }
            ),
            encoding="utf-8",
        )
    return ckpt_dir, ref_dir


def _run_prefill(model: ManifestModel, ids: list[int], *, device: str, dtype) -> tensorplay.Tensor:
    n = len(ids)
    cache = PagedKVCache(
        num_layers=model.config.num_hidden_layers,
        num_kv_heads=model.config.num_key_value_heads,
        head_dim=model.config.head_dim,
        num_pages=4,
        page_size=4,
        device=device,
        dtype=dtype,
    )
    batch = ExecutionBatch(
        input_ids=tensorplay.tensor(ids, dtype=tensorplay.long, device=device),
        positions=tensorplay.arange(n, dtype=tensorplay.long, device=device),
        slot_mapping=tensorplay.arange(n, dtype=tensorplay.long, device=device),
        block_tables=tensorplay.tensor([[0, 1, 2, 3]], dtype=tensorplay.int32, device=device),
        sequence_lengths=tensorplay.tensor([n], dtype=tensorplay.int32, device=device),
        token_active=tensorplay.ones((n,), dtype=tensorplay.bool, device=device),
        context_lengths=(0,),
        query_lengths=(n,),
        query_start_loc=(0, n),
        phases=(BatchPhase.PREFILL,),
        page_size=4,
        sample_indices=tensorplay.tensor([n - 1], dtype=tensorplay.long, device=device),
    )
    return model(batch, cache)


def test_manifest_dense_int4_day0_parity_and_engine(tmp_path: Path) -> None:
    ckpt, ref = _write_quantized_pair(tmp_path / "dense_int4", tmp_path / "dense_ref")
    manifest = compile_checkpoint_to_manifest(ckpt, write=True)
    _, report = verify_manifest_package(ckpt, check_weights=True)
    assert report.ok

    compile_checkpoint_to_manifest(ref, write=True)
    q_model, _ = ManifestModel.from_pretrained(ckpt, device="cpu", dtype=tensorplay.float32)
    r_model, _ = ManifestModel.from_pretrained(ref, device="cpu", dtype=tensorplay.float32)

    # Quantized projections live in Int4GroupLinear with 0-byte dense placeholders.
    assert q_model._int4_linear_for("layers.0.self_attn.qkv.weight") is not None
    assert q_model._int4_linear_for("layers.0.self_attn.o_proj.weight") is not None
    assert q_model._int4_linear_for("layers.0.mlp.gate_up.weight") is not None
    assert q_model._int4_linear_for("layers.0.mlp.down_proj.weight") is not None
    assert q_model._weight_map["layers.0.self_attn.qkv.weight"].numel() == 0
    assert q_model.lora_target_geometry(max_rank=8) is not None

    q_logits = _run_prefill(q_model, [1, 2, 3, 4], device="cpu", dtype=tensorplay.float32)
    r_logits = _run_prefill(r_model, [1, 2, 3, 4], device="cpu", dtype=tensorplay.float32)
    max_diff = float((q_logits - r_logits).abs().max().item())
    assert max_diff < 1e-4, f"dense INT4 logit mismatch: {max_diff}"

    # Verify full Engine generation directly on the W4A16 checkpoint.
    engine = Engine(
        EngineConfig(
            model_path=ckpt,
            device="cpu",
            dtype="bfloat16",
            use_triton=False,
            enable_cuda_graph=False,
            max_model_len=32,
            max_cache_tokens=32,
            max_num_sequences=2,
            max_num_batched_tokens=16,
            prefill_chunk_size=8,
            mixed_prefill_chunk_size=8,
            page_size=4,
            min_runtime_memory_bytes=1024,
        )
    )
    try:
        req = engine.add_request([1, 2, 3], max_new_tokens=3, sampling=SamplingParams(temperature=0.0))
        (res,) = engine.run_until_complete((req,))
        assert len(res.token_ids) == 3
    finally:
        engine.close()


def test_manifest_moe_int4_day0_parity(tmp_path: Path) -> None:
    ckpt, ref = _write_quantized_pair(
        tmp_path / "moe_int4", tmp_path / "moe_ref", num_experts=4
    )
    compile_checkpoint_to_manifest(ckpt, write=True)
    _, report = verify_manifest_package(ckpt, check_weights=True)
    assert report.ok

    compile_checkpoint_to_manifest(ref, write=True)
    q_model, _ = ManifestModel.from_pretrained(ckpt, device="cpu", dtype=tensorplay.float32)
    r_model, _ = ManifestModel.from_pretrained(ref, device="cpu", dtype=tensorplay.float32)

    assert "layers.0.mlp.experts.gate_up.weight" in q_model._int4_moe_weights
    assert "layers.0.mlp.experts.down.weight" in q_model._int4_moe_weights
    assert q_model._weight_map["layers.0.mlp.experts.gate_up.weight"].numel() == 0

    q_logits = _run_prefill(q_model, [2, 5, 7, 9], device="cpu", dtype=tensorplay.float32)
    r_logits = _run_prefill(r_model, [2, 5, 7, 9], device="cpu", dtype=tensorplay.float32)
    max_diff = float((q_logits - r_logits).abs().max().item())
    assert max_diff < 1e-4, f"MoE INT4 logit mismatch: {max_diff}"


@pytest.mark.skipif(not tensorplay.cuda.is_available(), reason="CUDA required")
def test_manifest_int4_cuda_triton_and_marlin_moe_parity(tmp_path: Path) -> None:
    # Use 128-aligned dims + group_size=32 so CUDA Triton INT4 + Grouped Marlin MoE activate.
    ckpt, ref = _write_quantized_pair(
        tmp_path / "cuda_moe_int4",
        tmp_path / "cuda_moe_ref",
        num_experts=4,
        hidden=128,
        inter=128,
        group_size=32,
    )
    compile_checkpoint_to_manifest(ckpt, write=True)
    compile_checkpoint_to_manifest(ref, write=True)
    q_model, _ = ManifestModel.from_pretrained(
        ckpt, device="cuda", dtype=tensorplay.bfloat16
    )
    r_model, _ = ManifestModel.from_pretrained(
        ref, device="cuda", dtype=tensorplay.bfloat16
    )

    gu = q_model._int4_moe_weights["layers.0.mlp.experts.gate_up.weight"]
    dn = q_model._int4_moe_weights["layers.0.mlp.experts.down.weight"]
    assert gu.marlin_q is not None and dn.marlin_q is not None

    q_logits = _run_prefill(q_model, [1, 3, 5, 7], device="cuda", dtype=tensorplay.bfloat16)
    r_logits = _run_prefill(r_model, [1, 3, 5, 7], device="cuda", dtype=tensorplay.bfloat16)
    max_diff = float((q_logits.float() - r_logits.float()).abs().max().item())
    assert max_diff < 5e-2, f"CUDA Marlin MoE + Triton INT4 logit mismatch: {max_diff}"
