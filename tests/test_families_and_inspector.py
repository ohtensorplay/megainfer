from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

from megainfer.adapters.inspector import format_inspection_report, inspect_checkpoint
from megainfer.contracts.families import (
    GENERIC_ADAPTER_MODEL_TYPES,
    GENERIC_CONFIG_MODEL_TYPES,
    GENERIC_FAMILIES,
    GENERIC_LORA_SUPPORTED_MODEL_TYPES,
    GENERIC_MOE_MODEL_TYPES,
    GENERIC_QKV_BIAS_MODEL_TYPES,
    GENERIC_TP_DENSE_MODEL_TYPES,
    infer_generic_model_type,
)
from megainfer.contracts.lora import GENERIC_LORA_MODEL_TYPES
from megainfer.inspect import main as inspect_cli_main


def _write_dummy_safetensors(path: Path, specs: dict[str, tuple[str, list[int]]]) -> None:
    dtype_bytes = {"BF16": 2, "F16": 2, "F32": 4}
    header: dict[str, object] = {}
    offset = 0
    for name, (dtype, shape) in specs.items():
        numel = 1
        for dim in shape:
            numel *= dim
        size = numel * dtype_bytes[dtype]
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + size],
        }
        offset += size
    header_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        handle.write(b"\x00" * offset)


def _dense_llama_weight_specs(
    *,
    vocab_size: int = 32,
    hidden_size: int = 16,
    intermediate_size: int = 32,
    num_layers: int = 1,
    qkv_bias: bool = False,
    qk_norm: bool = False,
    tied: bool = False,
) -> dict[str, tuple[str, list[int]]]:
    specs: dict[str, tuple[str, list[int]]] = {
        "model.embed_tokens.weight": ("BF16", [vocab_size, hidden_size]),
        "model.norm.weight": ("BF16", [hidden_size]),
    }
    if not tied:
        specs["lm_head.weight"] = ("BF16", [vocab_size, hidden_size])
    for i in range(num_layers):
        p = f"model.layers.{i}"
        specs[f"{p}.input_layernorm.weight"] = ("BF16", [hidden_size])
        specs[f"{p}.post_attention_layernorm.weight"] = ("BF16", [hidden_size])
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            specs[f"{p}.self_attn.{proj}.weight"] = ("BF16", [hidden_size, hidden_size])
        if qkv_bias:
            for proj in ("q_proj", "k_proj", "v_proj"):
                specs[f"{p}.self_attn.{proj}.bias"] = ("BF16", [hidden_size])
        if qk_norm:
            specs[f"{p}.self_attn.q_norm.weight"] = ("BF16", [hidden_size // 2])
            specs[f"{p}.self_attn.k_norm.weight"] = ("BF16", [hidden_size // 2])
        specs[f"{p}.mlp.gate_proj.weight"] = ("BF16", [intermediate_size, hidden_size])
        specs[f"{p}.mlp.up_proj.weight"] = ("BF16", [intermediate_size, hidden_size])
        specs[f"{p}.mlp.down_proj.weight"] = ("BF16", [hidden_size, intermediate_size])
    return specs


def test_generic_family_registry_is_consistent_ssot() -> None:
    assert "llama" in GENERIC_ADAPTER_MODEL_TYPES
    assert "nanbeige" in GENERIC_CONFIG_MODEL_TYPES
    assert "nanbeige" not in GENERIC_ADAPTER_MODEL_TYPES
    assert GENERIC_MOE_MODEL_TYPES == frozenset({"qwen2_moe", "mixtral"})
    assert GENERIC_QKV_BIAS_MODEL_TYPES == frozenset({"qwen2", "qwen2_moe", "seed_oss"})
    assert GENERIC_LORA_MODEL_TYPES == GENERIC_LORA_SUPPORTED_MODEL_TYPES
    assert not (GENERIC_LORA_SUPPORTED_MODEL_TYPES & GENERIC_MOE_MODEL_TYPES)
    assert "nanbeige" in GENERIC_TP_DENSE_MODEL_TYPES
    assert infer_generic_model_type({"architectures": ["MiniCPMForCausalLM"]}) == "minicpm"
    assert GENERIC_FAMILIES["seed_oss"].default_rope_theta == 1_000_000.0


def test_inspector_audits_supported_generic_checkpoint(tmp_path: Path) -> None:
    config = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "max_position_embeddings": 128,
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    _write_dummy_safetensors(
        tmp_path / "model.safetensors",
        _dense_llama_weight_specs(),
    )

    result = inspect_checkpoint(tmp_path)
    assert result.status == "supported"
    assert result.model_type == "llama"
    assert result.supports_lora is True
    assert result.supports_training_generic is True
    assert result.kv_bytes_per_token_bf16 == 2 * 2 * 8 * 2
    assert result.weights is not None
    assert result.weights.shard_count == 1
    assert result.weight_audit is not None
    assert result.weight_audit.complete is True
    assert "Status:     supported" in format_inspection_report(result)


def test_inspector_classifies_generic_candidate_with_onboarding_hint(tmp_path: Path) -> None:
    config = {
        "model_type": "future_dense_lm",
        "architectures": ["FutureDenseForCausalLM"],
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "max_position_embeddings": 128,
    }
    # 1. Complete unseen checkpoint -> auto-supported on Day-0 via manifest compiler!
    full_dir = tmp_path / "complete_day0"
    full_dir.mkdir()
    (full_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    _write_dummy_safetensors(
        full_dir / "model.safetensors",
        _dense_llama_weight_specs(qkv_bias=True),
    )
    full_result = inspect_checkpoint(full_dir)
    assert full_result.status == "supported"
    assert "qkv_bias" in full_result.detected_features
    assert full_result.supports_lora is True
    assert full_result.supports_training_generic is True
    assert full_result.weight_audit is not None
    assert full_result.weight_audit.complete is True

    # 1b. Unseen Day-0 checkpoint with implicit QK-Norm & tied embeddings
    # (config omits qk_norm; detected purely from safetensors headers).
    qknorm_dir = tmp_path / "day0_qknorm_tied"
    qknorm_dir.mkdir()
    qknorm_cfg = {
        **config,
        "model_type": "future_qknorm_lm",
        "architectures": ["FutureQKNormForCausalLM"],
        "tie_word_embeddings": True,
    }
    (qknorm_dir / "config.json").write_text(json.dumps(qknorm_cfg), encoding="utf-8")
    _write_dummy_safetensors(
        qknorm_dir / "model.safetensors",
        _dense_llama_weight_specs(qk_norm=True, tied=True),
    )
    qknorm_result = inspect_checkpoint(qknorm_dir)
    assert qknorm_result.status == "supported"
    assert "qk_norm" in qknorm_result.detected_features
    assert "tied_embeddings" in qknorm_result.detected_features
    assert qknorm_result.supports_lora is True
    assert qknorm_result.supports_training_generic is True
    assert qknorm_result.weight_audit is not None
    assert qknorm_result.weight_audit.complete is True

    # 2. Config-only / incomplete unseen checkpoint -> classified as generic_candidate.
    cfg_only = tmp_path / "config_only"
    cfg_only.mkdir()
    (cfg_only / "config.json").write_text(json.dumps(config), encoding="utf-8")
    result = inspect_checkpoint(cfg_only)
    assert result.status == "generic_candidate"
    assert result.onboarding_hint is not None
    assert (
        "GenericFamilySpec('future_dense_lm', 'FutureDenseForCausalLM')"
        in result.onboarding_hint
    )


def test_inspector_classifies_custom_architecture_as_needs_adapter(tmp_path: Path) -> None:
    config = {
        "model_type": "future_vlm",
        "architectures": ["FutureVLMForConditionalGeneration"],
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "max_position_embeddings": 128,
        "vision_config": {"hidden_size": 16},
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")

    result = inspect_checkpoint(tmp_path)
    assert result.status == "needs_adapter"
    assert "vision" in result.detected_features


def test_inspector_cli_and_zero_tensorplay_import(tmp_path: Path, capsys) -> None:
    config = {
        "model_type": "olmo2",
        "architectures": ["OLMo2ForCausalLM"],
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "max_position_embeddings": 128,
        "qk_norm": True,
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    _write_dummy_safetensors(
        tmp_path / "model.safetensors",
        _dense_llama_weight_specs(qk_norm=True),
    )

    rc = inspect_cli_main([str(tmp_path), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "supported"
    assert payload["weight_audit"]["complete"] is True

    # Ensure cold inspection never imports tensorplay.
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from megainfer.adapters.inspector import inspect_checkpoint; "
                f"r = inspect_checkpoint({str(tmp_path)!r}); "
                "assert r.status == 'supported'; "
                "assert 'tensorplay' not in sys.modules"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
