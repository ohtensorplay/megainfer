"""CUDA + Triton + CUDA Graph gold tests for Kern-style ManifestModel on GPU."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import tensorplay
from tensorplay.serialization import save

from megainfer.contracts.request import SamplingParams
from megainfer.manifest import (
    ManifestModel,
    compile_checkpoint_to_manifest,
    verify_manifest_package,
)
from megainfer.runtime.engine import Engine, EngineConfig
from synthetic_fixtures import write_tiny_tokenizer

pytestmark = pytest.mark.skipif(
    not tensorplay.cuda.is_available(),
    reason="CUDA GPU required for Triton + CUDA Graph manifest parity test",
)


def _write_gpu_llama_checkpoint(
    root: Path,
    *,
    num_layers: int = 4,
    hidden: int = 256,
    intermediate: int = 512,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    vocab: int = 256,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    head_dim = hidden // num_heads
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
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": intermediate,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": 256,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "eos_token_id": 255,
    }
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")

    tensorplay.manual_seed(123)
    scale = 0.04
    kv_width = num_kv_heads * head_dim
    weights: dict[str, tensorplay.Tensor] = {
        "model.embed_tokens.weight": (
            tensorplay.randn((vocab, hidden), dtype=tensorplay.float32) * scale
        ).to(tensorplay.bfloat16),
        "model.norm.weight": tensorplay.ones((hidden,), dtype=tensorplay.bfloat16),
        "lm_head.weight": (
            tensorplay.randn((vocab, hidden), dtype=tensorplay.float32) * scale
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
        weights[f"{p}.self_attn.q_proj.weight"] = (
            tensorplay.randn((hidden, hidden), dtype=tensorplay.float32) * scale
        ).to(tensorplay.bfloat16)
        weights[f"{p}.self_attn.k_proj.weight"] = (
            tensorplay.randn((kv_width, hidden), dtype=tensorplay.float32) * scale
        ).to(tensorplay.bfloat16)
        weights[f"{p}.self_attn.v_proj.weight"] = (
            tensorplay.randn((kv_width, hidden), dtype=tensorplay.float32) * scale
        ).to(tensorplay.bfloat16)
        weights[f"{p}.self_attn.o_proj.weight"] = (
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


def test_manifest_cuda_triton_and_cuda_graph_matches_native_engine(
    tmp_path: Path,
) -> None:
    native_dir = _write_gpu_llama_checkpoint(tmp_path / "native_llama")
    manifest_dir = tmp_path / "manifest_llama"
    shutil.copytree(native_dir, manifest_dir)

    manifest, _ = compile_checkpoint_to_manifest(manifest_dir, dtype="bfloat16")
    # Confirm peephole pass fused residual_add + rms_norm into fused_add_rms_norm.
    decode_ops = [c.op for c in manifest.program("decode").calls]
    assert "fused_add_rms_norm" in decode_ops
    assert decode_ops.count("fused_add_rms_norm") == 8  # 2 per layer * 4 layers
    _m, report = verify_manifest_package(manifest_dir, check_weights=True)
    assert report.ok

    common_cfg = dict(
        device="cuda",
        dtype="bfloat16",
        use_triton=True,
        enable_cuda_graph=True,
        cuda_graph_batch_sizes=(1, 2),
        max_model_len=128,
        max_cache_tokens=256,
        max_num_sequences=4,
        max_num_batched_tokens=64,
        prefill_chunk_size=32,
        mixed_prefill_chunk_size=32,
        page_size=16,
        gpu_memory_utilization=0.3,
    )

    prompt_ids = [65, 66, 67, 68, 69, 70, 71, 72]

    native_engine = Engine(EngineConfig(model_path=str(native_dir), **common_cfg))
    try:
        req_n = native_engine.add_request(
            prompt_ids,
            request_id="native-gpu",
            max_new_tokens=8,
            sampling=SamplingParams(temperature=0.0),
        )
        (native_out,) = native_engine.run_until_complete((req_n,))
        assert native_engine.graph_runner is not None
        assert native_engine.graph_runner.metrics.replays > 0
    finally:
        native_engine.close()

    manifest_engine = Engine(EngineConfig(model_path=str(manifest_dir), **common_cfg))
    try:
        assert isinstance(manifest_engine.model, ManifestModel)
        req_m = manifest_engine.add_request(
            prompt_ids,
            request_id="manifest-gpu",
            max_new_tokens=8,
            sampling=SamplingParams(temperature=0.0),
        )
        (manifest_out,) = manifest_engine.run_until_complete((req_m,))
        assert manifest_engine.graph_runner is not None
        assert manifest_engine.graph_runner.metrics.captures > 0
        assert manifest_engine.graph_runner.metrics.replays > 0
        assert manifest_out.token_ids == native_out.token_ids
    finally:
        manifest_engine.close()


def test_manifest_qwen3_moe_triton_cuda_graph_matches_native_qwen3(
    tmp_path: Path,
) -> None:
    """Sparse MoE (qwen3_moe) runs Triton + GroupedMoEWorkspace + CUDA Graph via manifest.json."""

    native_dir = tmp_path / "native_qwen3_moe"
    native_dir.mkdir(parents=True, exist_ok=True)
    vocab, hidden, moe_inter = 256, 256, 256
    heads, kv_heads, head_dim = 4, 2, 64
    num_layers, num_experts, top_k = 2, 4, 2
    write_tiny_tokenizer(native_dir)
    (native_dir / "tokenizer_config.json").write_text(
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
        "model_type": "qwen3_moe",
        "architectures": ["Qwen3MoeForCausalLM"],
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": moe_inter,
        "moe_intermediate_size": moe_inter,
        "num_hidden_layers": num_layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": 256,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "num_experts": num_experts,
        "num_experts_per_tok": top_k,
        "norm_topk_prob": True,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "eos_token_id": 255,
    }
    (native_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")

    tensorplay.manual_seed(77)
    scale = 0.04
    kv_width = kv_heads * head_dim
    weights: dict[str, tensorplay.Tensor] = {
        "model.embed_tokens.weight": (
            tensorplay.randn((vocab, hidden), dtype=tensorplay.float32) * scale
        ).to(tensorplay.bfloat16),
        "model.norm.weight": tensorplay.ones((hidden,), dtype=tensorplay.bfloat16),
        "lm_head.weight": (
            tensorplay.randn((vocab, hidden), dtype=tensorplay.float32) * scale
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
        weights[f"{p}.self_attn.q_proj.weight"] = (
            tensorplay.randn((hidden, hidden), dtype=tensorplay.float32) * scale
        ).to(tensorplay.bfloat16)
        weights[f"{p}.self_attn.k_proj.weight"] = (
            tensorplay.randn((kv_width, hidden), dtype=tensorplay.float32) * scale
        ).to(tensorplay.bfloat16)
        weights[f"{p}.self_attn.v_proj.weight"] = (
            tensorplay.randn((kv_width, hidden), dtype=tensorplay.float32) * scale
        ).to(tensorplay.bfloat16)
        weights[f"{p}.self_attn.o_proj.weight"] = (
            tensorplay.randn((hidden, hidden), dtype=tensorplay.float32) * scale
        ).to(tensorplay.bfloat16)
        weights[f"{p}.self_attn.q_norm.weight"] = tensorplay.ones(
            (head_dim,), dtype=tensorplay.bfloat16
        )
        weights[f"{p}.self_attn.k_norm.weight"] = tensorplay.ones(
            (head_dim,), dtype=tensorplay.bfloat16
        )
        weights[f"{p}.mlp.gate.weight"] = (
            tensorplay.randn((num_experts, hidden), dtype=tensorplay.float32) * scale
        ).to(tensorplay.bfloat16)
        for e in range(num_experts):
            weights[f"{p}.mlp.experts.{e}.gate_proj.weight"] = (
                tensorplay.randn((moe_inter, hidden), dtype=tensorplay.float32) * scale
            ).to(tensorplay.bfloat16)
            weights[f"{p}.mlp.experts.{e}.up_proj.weight"] = (
                tensorplay.randn((moe_inter, hidden), dtype=tensorplay.float32) * scale
            ).to(tensorplay.bfloat16)
            weights[f"{p}.mlp.experts.{e}.down_proj.weight"] = (
                tensorplay.randn((hidden, moe_inter), dtype=tensorplay.float32) * scale
            ).to(tensorplay.bfloat16)
    save(weights, native_dir / "model.safetensors")

    manifest_dir = tmp_path / "manifest_qwen3_moe"
    shutil.copytree(native_dir, manifest_dir)
    compile_checkpoint_to_manifest(manifest_dir, dtype="bfloat16")
    _m, report = verify_manifest_package(manifest_dir, check_weights=True)
    assert report.ok

    common_cfg = dict(
        device="cuda",
        dtype="bfloat16",
        use_triton=True,
        enable_cuda_graph=True,
        cuda_graph_batch_sizes=(1, 2),
        max_model_len=128,
        max_cache_tokens=256,
        max_num_sequences=4,
        max_num_batched_tokens=64,
        prefill_chunk_size=32,
        mixed_prefill_chunk_size=32,
        page_size=16,
        gpu_memory_utilization=0.3,
    )
    prompt_ids = [65, 66, 67, 68, 69, 70]

    native_engine = Engine(EngineConfig(model_path=str(native_dir), **common_cfg))
    try:
        r_n = native_engine.add_request(
            prompt_ids,
            request_id="moe-native",
            max_new_tokens=6,
            sampling=SamplingParams(temperature=0.0),
        )
        (native_out,) = native_engine.run_until_complete((r_n,))
    finally:
        native_engine.close()

    manifest_engine = Engine(EngineConfig(model_path=str(manifest_dir), **common_cfg))
    try:
        assert isinstance(manifest_engine.model, ManifestModel)
        assert manifest_engine.model._moe_workspace is not None
        r_m = manifest_engine.add_request(
            prompt_ids,
            request_id="moe-manifest",
            max_new_tokens=6,
            sampling=SamplingParams(temperature=0.0),
        )
        (manifest_out,) = manifest_engine.run_until_complete((r_m,))
        assert manifest_engine.graph_runner is not None
        assert manifest_engine.graph_runner.metrics.captures > 0
        assert manifest_engine.graph_runner.metrics.replays > 0
        assert manifest_out.token_ids == native_out.token_ids
    finally:
        manifest_engine.close()


def test_manifest_multi_lora_hot_load_and_parity_on_gpu(tmp_path: Path) -> None:
    """Dense ManifestModel supports hot-loaded PEFT LoRA (including partial q_proj/v_proj) on GPU."""

    from megainfer.contracts.lora import LoRARequest

    native_dir = _write_gpu_llama_checkpoint(
        tmp_path / "native_lora_base", num_layers=2, hidden=128, intermediate=256
    )
    manifest_dir = tmp_path / "manifest_lora_base"
    shutil.copytree(native_dir, manifest_dir)
    compile_checkpoint_to_manifest(manifest_dir, dtype="bfloat16")

    # Build a PEFT partial-target LoRA adapter (standard q_proj + v_proj + gate_proj).
    lora_dir = tmp_path / "peft_adapter"
    lora_dir.mkdir()
    rank = 4
    (lora_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": rank,
                "lora_alpha": 16,
                "lora_dropout": 0.0,
                "bias": "none",
                "task_type": "CAUSAL_LM",
                "target_modules": ["q_proj", "v_proj", "gate_proj"],
            }
        ),
        encoding="utf-8",
    )
    tensorplay.manual_seed(555)
    adapter_tensors: dict[str, tensorplay.Tensor] = {}
    for i in range(2):
        p = f"model.layers.{i}"
        adapter_tensors[f"{p}.self_attn.q_proj.lora_A.default.weight"] = (
            tensorplay.randn((rank, 128), dtype=tensorplay.float32) * 0.2
        ).to(tensorplay.bfloat16)
        adapter_tensors[f"{p}.self_attn.q_proj.lora_B.default.weight"] = (
            tensorplay.randn((128, rank), dtype=tensorplay.float32) * 0.2
        ).to(tensorplay.bfloat16)
        adapter_tensors[f"{p}.self_attn.v_proj.lora_A.default.weight"] = (
            tensorplay.randn((rank, 128), dtype=tensorplay.float32) * 0.2
        ).to(tensorplay.bfloat16)
        adapter_tensors[f"{p}.self_attn.v_proj.lora_B.default.weight"] = (
            tensorplay.randn((64, rank), dtype=tensorplay.float32) * 0.2
        ).to(tensorplay.bfloat16)
        adapter_tensors[f"{p}.mlp.gate_proj.lora_A.default.weight"] = (
            tensorplay.randn((rank, 128), dtype=tensorplay.float32) * 0.2
        ).to(tensorplay.bfloat16)
        adapter_tensors[f"{p}.mlp.gate_proj.lora_B.default.weight"] = (
            tensorplay.randn((256, rank), dtype=tensorplay.float32) * 0.2
        ).to(tensorplay.bfloat16)
    save(adapter_tensors, lora_dir / "adapter_model.safetensors")

    cfg = dict(
        device="cuda",
        dtype="bfloat16",
        use_triton=True,
        enable_cuda_graph=True,
        cuda_graph_batch_sizes=(1, 2),
        max_model_len=128,
        max_cache_tokens=256,
        max_num_sequences=4,
        max_num_batched_tokens=64,
        prefill_chunk_size=32,
        mixed_prefill_chunk_size=32,
        page_size=16,
        gpu_memory_utilization=0.3,
        enable_lora=True,
        lora_paths=(str(lora_dir),),
        max_loras=2,
        max_lora_rank=8,
    )
    prompt_ids = [65, 66, 67, 68, 69]
    lora_req = LoRARequest(lora_name="peft_adapter", lora_int_id=1)

    native_eng = Engine(EngineConfig(model_path=str(native_dir), **cfg))
    try:
        r_nl = native_eng.add_request(
            prompt_ids,
            request_id="nl",
            max_new_tokens=6,
            sampling=SamplingParams(temperature=0.0),
            lora_request=lora_req,
        )
        (native_lora_out,) = native_eng.run_until_complete((r_nl,))
    finally:
        native_eng.close()

    manifest_eng = Engine(EngineConfig(model_path=str(manifest_dir), **cfg))
    try:
        assert isinstance(manifest_eng.model, ManifestModel)
        r_base = manifest_eng.add_request(
            prompt_ids,
            request_id="mb",
            max_new_tokens=6,
            sampling=SamplingParams(temperature=0.0),
        )
        (manifest_base_out,) = manifest_eng.run_until_complete((r_base,))
        r_ml = manifest_eng.add_request(
            prompt_ids,
            request_id="ml",
            max_new_tokens=6,
            sampling=SamplingParams(temperature=0.0),
            lora_request=lora_req,
        )
        (manifest_lora_out,) = manifest_eng.run_until_complete((r_ml,))
        assert manifest_lora_out.token_ids == native_lora_out.token_ids
        assert manifest_lora_out.token_ids != manifest_base_out.token_ids
    finally:
        manifest_eng.close()
