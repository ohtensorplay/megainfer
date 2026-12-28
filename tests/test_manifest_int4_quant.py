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


def _write_hybrid_gdn_bf16_checkpoint(
    ckpt_dir: Path,
    *,
    hidden: int = 128,
    inter: int = 128,
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    vocab = 64
    num_heads, num_kv_heads, head_dim = 4, 2, 32
    lin_k_heads, lin_v_heads, lin_k_dim, lin_v_dim = 2, 4, 32, 32
    k_w = lin_k_heads * lin_k_dim
    v_w = lin_v_heads * lin_v_dim
    conv_w = 2 * k_w + v_w
    cfg = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "vocab_size": vocab,
            "hidden_size": hidden,
            "intermediate_size": inter,
            "num_hidden_layers": 2,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": head_dim,
            "attn_output_gate": True,
            "max_position_embeddings": 128,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1_000_000.0,
            "partial_rotary_factor": 0.25,
            "tie_word_embeddings": False,
            "eos_token_id": vocab - 1,
            "layer_types": ["linear_attention", "full_attention"],
            "linear_num_key_heads": lin_k_heads,
            "linear_num_value_heads": lin_v_heads,
            "linear_key_head_dim": lin_k_dim,
            "linear_value_head_dim": lin_v_dim,
            "linear_conv_kernel_dim": 4,
        },
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    tensorplay.manual_seed(42)
    dtype = tensorplay.bfloat16
    s = 0.05
    w: dict[str, tensorplay.Tensor] = {
        "model.language_model.embed_tokens.weight": (tensorplay.randn((vocab, hidden)) * s).to(dtype),
        "model.language_model.norm.weight": tensorplay.zeros((hidden,), dtype=dtype),
        "lm_head.weight": (tensorplay.randn((vocab, hidden)) * s).to(dtype),
    }
    for i, ltype in enumerate(("linear_attention", "full_attention")):
        hp = f"model.language_model.layers.{i}"
        w[f"{hp}.input_layernorm.weight"] = tensorplay.zeros((hidden,), dtype=dtype)
        w[f"{hp}.post_attention_layernorm.weight"] = tensorplay.zeros((hidden,), dtype=dtype)
        if ltype == "linear_attention":
            w[f"{hp}.linear_attn.in_proj_qkv.weight"] = (tensorplay.randn((conv_w, hidden)) * s).to(dtype)
            w[f"{hp}.linear_attn.in_proj_z.weight"] = (tensorplay.randn((v_w, hidden)) * s).to(dtype)
            w[f"{hp}.linear_attn.in_proj_b.weight"] = (tensorplay.randn((lin_v_heads, hidden)) * s).to(dtype)
            w[f"{hp}.linear_attn.in_proj_a.weight"] = (tensorplay.randn((lin_v_heads, hidden)) * s).to(dtype)
            w[f"{hp}.linear_attn.conv1d.weight"] = (tensorplay.randn((conv_w, 1, 4)) * s).to(dtype)
            w[f"{hp}.linear_attn.A_log"] = tensorplay.randn((lin_v_heads,), dtype=tensorplay.float32) * 0.1 - 1.0
            w[f"{hp}.linear_attn.dt_bias"] = tensorplay.randn((lin_v_heads,), dtype=tensorplay.float32) * 0.1
            w[f"{hp}.linear_attn.norm.weight"] = tensorplay.ones((lin_v_dim,), dtype=tensorplay.float32)
            w[f"{hp}.linear_attn.out_proj.weight"] = (tensorplay.randn((hidden, v_w)) * s).to(dtype)
        else:
            w[f"{hp}.self_attn.q_proj.weight"] = (tensorplay.randn((2 * num_heads * head_dim, hidden)) * s).to(dtype)
            w[f"{hp}.self_attn.k_proj.weight"] = (tensorplay.randn((num_kv_heads * head_dim, hidden)) * s).to(dtype)
            w[f"{hp}.self_attn.v_proj.weight"] = (tensorplay.randn((num_kv_heads * head_dim, hidden)) * s).to(dtype)
            w[f"{hp}.self_attn.o_proj.weight"] = (tensorplay.randn((hidden, num_heads * head_dim)) * s).to(dtype)
            w[f"{hp}.self_attn.q_norm.weight"] = tensorplay.zeros((head_dim,), dtype=dtype)
            w[f"{hp}.self_attn.k_norm.weight"] = tensorplay.zeros((head_dim,), dtype=dtype)
        w[f"{hp}.mlp.gate_proj.weight"] = (tensorplay.randn((inter, hidden)) * s).to(dtype)
        w[f"{hp}.mlp.up_proj.weight"] = (tensorplay.randn((inter, hidden)) * s).to(dtype)
        w[f"{hp}.mlp.down_proj.weight"] = (tensorplay.randn((hidden, inter)) * s).to(dtype)

    tensorplay.save(w, ckpt_dir / "model.safetensors")

    from tokenizers import Tokenizer, models

    vocab_map = {f"tok{i}": i for i in range(vocab)}
    tok = Tokenizer(models.WordLevel(vocab=vocab_map, unk_token="tok0"))
    tok.save(str(ckpt_dir / "tokenizer.json"))
    (ckpt_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "eos_token": f"tok{vocab - 1}",
                "pad_token": None,
                "chat_template": "{% for m in messages %}{{ m['content'] }}{% endfor %}",
            }
        ),
        encoding="utf-8",
    )
    return ckpt_dir


@pytest.mark.parametrize(
    ("device", "use_triton"),
    [
        ("cpu", False),
        pytest.param(
            "cuda",
            True,
            marks=pytest.mark.skipif(
                not tensorplay.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
def test_manifest_hybrid_gdn_online_w4a16_engine(
    tmp_path: Path, device: str, use_triton: bool
) -> None:
    ckpt = _write_hybrid_gdn_bf16_checkpoint(tmp_path / f"qwen35_{device}")
    engine = Engine(
        EngineConfig(
            model_path=ckpt,
            device=device,
            dtype="bfloat16",
            use_triton=use_triton,
            enable_cuda_graph=use_triton,
            cuda_graph_batch_sizes=(1, 2),
            weight_quant="w4a16",
            weight_quant_group_size=32,
            language_model_only=True,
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
        model = engine.model
        assert isinstance(model, ManifestModel)
        # GDN + FullAttn (with output gate) + MLP projections are quantized to INT4 with 0-byte dense placeholders.
        for target in (
            "layers.0.linear_attn.in_proj_qkvz.weight",
            "layers.0.linear_attn.out_proj.weight",
            "layers.0.mlp.gate_up.weight",
            "layers.0.mlp.down_proj.weight",
            "layers.1.self_attn.q_gate_proj.weight",
            "layers.1.self_attn.kv.weight",
            "layers.1.self_attn.o_proj.weight",
            "layers.1.mlp.gate_up.weight",
            "layers.1.mlp.down_proj.weight",
        ):
            assert model._int4_linear_for(target) is not None, f"missing INT4 for {target}"
            assert model._weight_map[target].numel() == 0, f"dense placeholder not freed for {target}"
        # Embeddings, LM head, and tiny GDN BA projections remain full precision.
        assert model._int4_linear_for("layers.0.linear_attn.in_proj_ba.weight") is None
        assert model._weight_map["layers.0.linear_attn.in_proj_ba.weight"].numel() > 0
        assert model._weight_map["embed_tokens.weight"].numel() > 0
        assert model._weight_map["lm_head.weight"].numel() > 0

        req = engine.add_request(
            [1, 2, 3, 4], max_new_tokens=4, sampling=SamplingParams(temperature=0.0)
        )
        (res,) = engine.run_until_complete((req,))
        assert len(res.token_ids) == 4
    finally:
        engine.close()
