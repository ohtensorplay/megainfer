"""Gold tests for the Kern-inspired model-agnostic manifest package runtime."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import tensorplay
from tensorplay.serialization import save

from megainfer.adapters.inspector import inspect_checkpoint
from megainfer.contracts.request import SamplingParams
from megainfer.kernels.ops import KernelPolicy
from megainfer.manifest import (
    KernelArtifactDecl,
    ManifestError,
    ManifestModel,
    ManifestRuntime,
    compile_checkpoint_to_manifest,
    hash_file_sha256,
    verify_manifest_package,
)
from megainfer.models import load_native_model
from megainfer.pack import main as pack_cli_main
from megainfer.runtime.batch import BatchPhase, ExecutionBatch
from megainfer.runtime.cache import PagedKVCache
from megainfer.runtime.engine import Engine, EngineConfig
from synthetic_fixtures import write_tiny_tokenizer


def _write_hf_checkpoint(
    root: Path,
    *,
    model_type: str = "llama",
    qkv_bias: bool = False,
    qk_norm: bool = False,
    tied: bool = False,
    with_tokenizer: bool = False,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    vocab, hidden, inter = 160, 32, 64
    heads, kv_heads = 2, 2
    head_dim = hidden // heads
    num_layers = 2
    config = {
        "model_type": model_type,
        "architectures": [f"{model_type.title()}ForCausalLM"],
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": num_layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10_000.0,
        "tie_word_embeddings": tied,
        "qk_norm": qk_norm,
        "attention_bias": qkv_bias,
        "eos_token_id": 159,
    }
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")

    if with_tokenizer:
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

    tensorplay.manual_seed(17)
    scale = 0.06
    weights: dict[str, tensorplay.Tensor] = {
        "model.embed_tokens.weight": tensorplay.randn((vocab, hidden), dtype=tensorplay.float32)
        * scale,
        "model.norm.weight": tensorplay.ones((hidden,), dtype=tensorplay.float32),
    }
    if not tied:
        weights["lm_head.weight"] = (
            tensorplay.randn((vocab, hidden), dtype=tensorplay.float32) * scale
        )
    for i in range(num_layers):
        p = f"model.layers.{i}"
        weights[f"{p}.input_layernorm.weight"] = tensorplay.ones(
            (hidden,), dtype=tensorplay.float32
        )
        weights[f"{p}.post_attention_layernorm.weight"] = tensorplay.ones(
            (hidden,), dtype=tensorplay.float32
        )
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            weights[f"{p}.self_attn.{proj}.weight"] = (
                tensorplay.randn((hidden, hidden), dtype=tensorplay.float32) * scale
            )
        if qkv_bias:
            for proj in ("q_proj", "k_proj", "v_proj"):
                weights[f"{p}.self_attn.{proj}.bias"] = (
                    tensorplay.randn((hidden,), dtype=tensorplay.float32) * scale
                )
        if qk_norm:
            weights[f"{p}.self_attn.q_norm.weight"] = tensorplay.ones(
                (head_dim,), dtype=tensorplay.float32
            )
            weights[f"{p}.self_attn.k_norm.weight"] = tensorplay.ones(
                (head_dim,), dtype=tensorplay.float32
            )
        weights[f"{p}.mlp.gate_proj.weight"] = (
            tensorplay.randn((inter, hidden), dtype=tensorplay.float32) * scale
        )
        weights[f"{p}.mlp.up_proj.weight"] = (
            tensorplay.randn((inter, hidden), dtype=tensorplay.float32) * scale
        )
        weights[f"{p}.mlp.down_proj.weight"] = (
            tensorplay.randn((hidden, inter), dtype=tensorplay.float32) * scale
        )
    save(weights, root / "model.safetensors")
    return root


@pytest.mark.parametrize(
    ("model_type", "qkv_bias", "qk_norm", "tied"),
    [
        ("llama", False, False, False),
        ("olmo2", False, True, False),
        ("qwen2", True, False, True),
    ],
)
def test_manifest_runtime_matches_native_generic_causal_lm_logits(
    tmp_path: Path,
    model_type: str,
    qkv_bias: bool,
    qk_norm: bool,
    tied: bool,
) -> None:
    ckpt = _write_hf_checkpoint(
        tmp_path / model_type,
        model_type=model_type,
        qkv_bias=qkv_bias,
        qk_norm=qk_norm,
        tied=tied,
    )
    compile_checkpoint_to_manifest(ckpt, dtype="float32")
    _manifest, report = verify_manifest_package(ckpt, check_weights=True)
    assert report.ok and report.safetensors_checked

    from megainfer.kernels.bindings import bind_kernel_plan

    policy = KernelPolicy(use_triton=False)
    bindings = bind_kernel_plan(policy, device="cpu", dtype=tensorplay.float32)
    native_model, _ = load_native_model(
        ckpt,
        device="cpu",
        dtype=tensorplay.float32,
        kernel_policy=policy,
        kernel_bindings=bindings,
    )
    manifest_rt = ManifestRuntime.load(
        ckpt,
        device="cpu",
        dtype="float32",
        page_size=4,
        max_pages=4,
    )

    tokens = [5, 19, 42, 7, 11]
    positions = tensorplay.arange(len(tokens), dtype=tensorplay.int64)
    batch = ExecutionBatch(
        input_ids=tensorplay.tensor(tokens, dtype=tensorplay.int64),
        positions=positions,
        slot_mapping=positions,
        block_tables=tensorplay.tensor([[0, 1]], dtype=tensorplay.int32),
        sequence_lengths=tensorplay.tensor([len(tokens)], dtype=tensorplay.int32),
        token_active=tensorplay.ones(len(tokens), dtype=tensorplay.bool),
        query_start_loc=(0, len(tokens)),
        query_lengths=(len(tokens),),
        context_lengths=(0,),
        phases=(BatchPhase.PREFILL,),
        page_size=4,
        sample_indices=tensorplay.tensor([len(tokens) - 1], dtype=tensorplay.int64),
    )
    native_cache = PagedKVCache(
        num_layers=2,
        num_pages=4,
        page_size=4,
        num_kv_heads=2,
        head_dim=16,
        dtype=tensorplay.float32,
        device="cpu",
    )
    native_logits = native_model(batch, native_cache)
    manifest_logits = manifest_rt.forward(batch)
    diff = float((native_logits - manifest_logits).abs().max().item())
    assert diff < 1e-4, f"{model_type} prefill parity diff={diff}"

    # Verify decode step parity on the populated KV caches.
    decode_batch = ExecutionBatch(
        input_ids=tensorplay.tensor([23], dtype=tensorplay.int64),
        positions=tensorplay.tensor([len(tokens)], dtype=tensorplay.int64),
        slot_mapping=tensorplay.tensor([len(tokens)], dtype=tensorplay.int64),
        block_tables=tensorplay.tensor([[0, 1]], dtype=tensorplay.int32),
        sequence_lengths=tensorplay.tensor([len(tokens) + 1], dtype=tensorplay.int32),
        token_active=tensorplay.ones(1, dtype=tensorplay.bool),
        query_start_loc=(0, 1),
        query_lengths=(1,),
        context_lengths=(len(tokens),),
        phases=(BatchPhase.DECODE,),
        page_size=4,
        sample_indices=tensorplay.tensor([0], dtype=tensorplay.int64),
    )
    native_dec = native_model(decode_batch, native_cache)
    manifest_dec = manifest_rt.forward(decode_batch)
    dec_diff = float((native_dec - manifest_dec).abs().max().item())
    assert dec_diff < 1e-4, f"{model_type} decode parity diff={dec_diff}"


def test_brand_new_unregistered_model_runs_in_engine_via_manifest_and_pinned_kernel(
    tmp_path: Path,
) -> None:
    """A model_type never hardcoded anywhere in MegaInfer runs end-to-end via manifest.json."""

    pkg = _write_hf_checkpoint(
        tmp_path / "acme_kern_v1",
        model_type="acme_kern_v1",
        with_tokenizer=True,
    )
    kernels_dir = pkg / "kernels"
    kernels_dir.mkdir()
    kernel_file = kernels_dir / "post_norm_scale.py"
    kernel_file.write_text(
        "def run(x):\n    return x * 1.0\n",
        encoding="utf-8",
    )
    kernel_decl = KernelArtifactDecl(
        name="post_norm_scale",
        path="kernels/post_norm_scale.py",
        sha256=hash_file_sha256(kernel_file),
        target="portable",
        entrypoint="run",
    )
    manifest, _ = compile_checkpoint_to_manifest(
        pkg,
        dtype="bfloat16",
        kernels=(kernel_decl,),
        post_norm_kernel="post_norm_scale",
    )
    assert manifest.metadata.model_type == "acme_kern_v1"

    inspection = inspect_checkpoint(pkg)
    assert inspection.status == "supported"
    assert "manifest_package" in inspection.detected_features

    engine = Engine(
        EngineConfig(
            model_path=str(pkg),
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
        assert isinstance(engine.model, ManifestModel)
        req1 = engine.add_request(
            [65, 66, 67, 68, 69],
            request_id="kern-1",
            max_new_tokens=4,
            sampling=SamplingParams(temperature=0.0),
        )
        (res1,) = engine.run_until_complete((req1,))
        assert len(res1.token_ids) == 4

        req2 = engine.add_request(
            [65, 66, 67, 68, 69],
            request_id="kern-2",
            max_new_tokens=4,
            sampling=SamplingParams(temperature=0.0),
        )
        (res2,) = engine.run_until_complete((req2,))
        assert res2.token_ids == res1.token_ids
    finally:
        engine.close()

    # Tampering 1 byte of a pinned kernel file must be rejected before execution.
    kernel_file.write_text("def run(x):\n    return x * 2.0\n", encoding="utf-8")
    with pytest.raises(ManifestError, match="kernel hash mismatch"):
        verify_manifest_package(pkg, check_weights=True)


def test_pack_cli_and_cold_verification_zero_tensorplay_import(
    tmp_path: Path, capsys
) -> None:
    pkg = _write_hf_checkpoint(tmp_path / "cli_pkg", model_type="llama")
    assert pack_cli_main(["build", str(pkg), "--dtype", "bfloat16"]) == 0
    assert "Wrote" in capsys.readouterr().out
    assert pack_cli_main(["verify", str(pkg), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["safetensors_checked"] is True

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from megainfer.manifest import verify_manifest_package; "
                f"_, r = verify_manifest_package({str(pkg)!r}); "
                "assert r.ok; "
                "assert 'tensorplay' not in sys.modules"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


def test_qwen3_moe_manifest_matches_native_qwen3_and_verifies_in_rust(
    tmp_path: Path,
) -> None:
    """Sparse MoE (qwen3_moe) compiles to manifest.json, executes via ManifestRuntime, and verifies in Rust."""

    from megainfer.kernels.bindings import bind_kernel_plan

    root = tmp_path / "qwen3_moe"
    root.mkdir(parents=True, exist_ok=True)
    vocab, hidden, moe_inter = 64, 32, 48
    heads, kv_heads, head_dim = 2, 2, 16
    num_layers, num_experts, top_k = 2, 4, 2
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
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "num_experts": num_experts,
        "num_experts_per_tok": top_k,
        "norm_topk_prob": True,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
    }
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")

    tensorplay.manual_seed(99)
    scale = 0.05
    weights: dict[str, tensorplay.Tensor] = {
        "model.embed_tokens.weight": tensorplay.randn((vocab, hidden), dtype=tensorplay.float32)
        * scale,
        "model.norm.weight": tensorplay.ones((hidden,), dtype=tensorplay.float32),
        "lm_head.weight": tensorplay.randn((vocab, hidden), dtype=tensorplay.float32) * scale,
    }
    for i in range(num_layers):
        p = f"model.layers.{i}"
        weights[f"{p}.input_layernorm.weight"] = tensorplay.ones(
            (hidden,), dtype=tensorplay.float32
        )
        weights[f"{p}.post_attention_layernorm.weight"] = tensorplay.ones(
            (hidden,), dtype=tensorplay.float32
        )
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            weights[f"{p}.self_attn.{proj}.weight"] = (
                tensorplay.randn((hidden, hidden), dtype=tensorplay.float32) * scale
            )
        weights[f"{p}.self_attn.q_norm.weight"] = tensorplay.ones(
            (head_dim,), dtype=tensorplay.float32
        )
        weights[f"{p}.self_attn.k_norm.weight"] = tensorplay.ones(
            (head_dim,), dtype=tensorplay.float32
        )
        weights[f"{p}.mlp.gate.weight"] = (
            tensorplay.randn((num_experts, hidden), dtype=tensorplay.float32) * scale
        )
        for e in range(num_experts):
            weights[f"{p}.mlp.experts.{e}.gate_proj.weight"] = (
                tensorplay.randn((moe_inter, hidden), dtype=tensorplay.float32) * scale
            )
            weights[f"{p}.mlp.experts.{e}.up_proj.weight"] = (
                tensorplay.randn((moe_inter, hidden), dtype=tensorplay.float32) * scale
            )
            weights[f"{p}.mlp.experts.{e}.down_proj.weight"] = (
                tensorplay.randn((hidden, moe_inter), dtype=tensorplay.float32) * scale
            )
    save(weights, root / "model.safetensors")

    manifest, _ = compile_checkpoint_to_manifest(root, dtype="float32")
    _m, report = verify_manifest_package(root, check_weights=True)
    assert report.ok and report.safetensors_checked

    policy = KernelPolicy(use_triton=False)
    bindings = bind_kernel_plan(policy, device="cpu", dtype=tensorplay.float32)
    native_model, _ = load_native_model(
        root,
        device="cpu",
        dtype=tensorplay.float32,
        kernel_policy=policy,
        kernel_bindings=bindings,
    )
    manifest_rt = ManifestRuntime.load(
        root,
        device="cpu",
        dtype="float32",
        page_size=4,
        max_pages=4,
    )
    tokens = [3, 9, 15, 22, 31]
    positions = tensorplay.arange(len(tokens), dtype=tensorplay.int64)
    batch = ExecutionBatch(
        input_ids=tensorplay.tensor(tokens, dtype=tensorplay.int64),
        positions=positions,
        slot_mapping=positions,
        block_tables=tensorplay.tensor([[0, 1]], dtype=tensorplay.int32),
        sequence_lengths=tensorplay.tensor([len(tokens)], dtype=tensorplay.int32),
        token_active=tensorplay.ones(len(tokens), dtype=tensorplay.bool),
        query_start_loc=(0, len(tokens)),
        query_lengths=(len(tokens),),
        context_lengths=(0,),
        phases=(BatchPhase.PREFILL,),
        page_size=4,
        sample_indices=tensorplay.tensor([len(tokens) - 1], dtype=tensorplay.int64),
    )
    native_cache = PagedKVCache(
        num_layers=num_layers,
        num_pages=4,
        page_size=4,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        dtype=tensorplay.float32,
        device="cpu",
    )
    native_logits = native_model(batch, native_cache)
    manifest_logits = manifest_rt.forward(batch)
    diff = float((native_logits - manifest_logits).abs().max().item())
    assert diff < 1e-4, f"qwen3_moe prefill parity diff={diff}"

    # Cross-language verification: if the Rust verifier binary is built, assert
    # bit-identical canonical digest agreement between Python and Rust.
    rust_bin = (
        Path(__file__).resolve().parents[1]
        / "rust"
        / "target"
        / "debug"
        / "megainfer-manifest-verify"
    )
    if rust_bin.is_file():
        res = subprocess.run(
            [str(rust_bin), str(root)],
            check=True,
            capture_output=True,
            text=True,
        )
        assert f"digest={manifest.manifest_digest}" in res.stdout
        assert "safetensors_checked=true" in res.stdout


def test_nanbeige_looped_manifest_matches_native_and_runs_in_engine(
    tmp_path: Path,
) -> None:
    """Looped transformer (num_loops=2) unrolls into manifest with shared weights and per-loop KV."""

    from megainfer.kernels.bindings import bind_kernel_plan

    root = tmp_path / "nanbeige"
    root.mkdir(parents=True, exist_ok=True)
    vocab, hidden, inter = 160, 32, 64
    heads, kv_heads, head_dim = 2, 2, 16
    num_layers, num_loops = 2, 2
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
        "model_type": "nanbeige",
        "architectures": ["NanbeigeForCausalLM"],
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": num_layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "num_loops": num_loops,
        "skip_loop_final_norm": False,
        "eos_token_id": 159,
    }
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")

    tensorplay.manual_seed(31)
    scale = 0.05
    weights: dict[str, tensorplay.Tensor] = {
        "model.embed_tokens.weight": tensorplay.randn((vocab, hidden), dtype=tensorplay.float32)
        * scale,
        "model.norm.weight": tensorplay.ones((hidden,), dtype=tensorplay.float32),
        "lm_head.weight": tensorplay.randn((vocab, hidden), dtype=tensorplay.float32) * scale,
    }
    for i in range(num_layers):
        p = f"model.layers.{i}"
        weights[f"{p}.input_layernorm.weight"] = tensorplay.ones(
            (hidden,), dtype=tensorplay.float32
        )
        weights[f"{p}.post_attention_layernorm.weight"] = tensorplay.ones(
            (hidden,), dtype=tensorplay.float32
        )
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            weights[f"{p}.self_attn.{proj}.weight"] = (
                tensorplay.randn((hidden, hidden), dtype=tensorplay.float32) * scale
            )
        weights[f"{p}.mlp.gate_proj.weight"] = (
            tensorplay.randn((inter, hidden), dtype=tensorplay.float32) * scale
        )
        weights[f"{p}.mlp.up_proj.weight"] = (
            tensorplay.randn((inter, hidden), dtype=tensorplay.float32) * scale
        )
        weights[f"{p}.mlp.down_proj.weight"] = (
            tensorplay.randn((hidden, inter), dtype=tensorplay.float32) * scale
        )
    save(weights, root / "model.safetensors")

    manifest, _ = compile_checkpoint_to_manifest(root, dtype="float32")
    assert manifest.metadata.num_loops == 2
    assert manifest.states[0].num_layers == num_layers * num_loops
    _m, report = verify_manifest_package(root, check_weights=True)
    assert report.ok

    policy = KernelPolicy(use_triton=False)
    bindings = bind_kernel_plan(policy, device="cpu", dtype=tensorplay.float32)
    native_model, _ = load_native_model(
        root,
        device="cpu",
        dtype=tensorplay.float32,
        kernel_policy=policy,
        kernel_bindings=bindings,
    )
    manifest_rt = ManifestRuntime.load(
        root,
        device="cpu",
        dtype="float32",
        page_size=4,
        max_pages=4,
    )
    assert manifest_rt.model.num_kv_cache_layers == 4

    tokens = [65, 66, 67, 68, 69]
    positions = tensorplay.arange(len(tokens), dtype=tensorplay.int64)
    batch = ExecutionBatch(
        input_ids=tensorplay.tensor(tokens, dtype=tensorplay.int64),
        positions=positions,
        slot_mapping=positions,
        block_tables=tensorplay.tensor([[0, 1]], dtype=tensorplay.int32),
        sequence_lengths=tensorplay.tensor([len(tokens)], dtype=tensorplay.int32),
        token_active=tensorplay.ones(len(tokens), dtype=tensorplay.bool),
        query_start_loc=(0, len(tokens)),
        query_lengths=(len(tokens),),
        context_lengths=(0,),
        phases=(BatchPhase.PREFILL,),
        page_size=4,
        sample_indices=tensorplay.tensor([len(tokens) - 1], dtype=tensorplay.int64),
    )
    native_cache = PagedKVCache(
        num_layers=num_layers * num_loops,
        num_pages=4,
        page_size=4,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        dtype=tensorplay.float32,
        device="cpu",
    )
    native_logits = native_model(batch, native_cache)
    manifest_logits = manifest_rt.forward(batch)
    diff = float((native_logits - manifest_logits).abs().max().item())
    assert diff < 1e-4, f"nanbeige prefill parity diff={diff}"

    # Decode step parity across both loops.
    decode_batch = ExecutionBatch(
        input_ids=tensorplay.tensor([70], dtype=tensorplay.int64),
        positions=tensorplay.tensor([len(tokens)], dtype=tensorplay.int64),
        slot_mapping=tensorplay.tensor([len(tokens)], dtype=tensorplay.int64),
        block_tables=tensorplay.tensor([[0, 1]], dtype=tensorplay.int32),
        sequence_lengths=tensorplay.tensor([len(tokens) + 1], dtype=tensorplay.int32),
        token_active=tensorplay.ones(1, dtype=tensorplay.bool),
        query_start_loc=(0, 1),
        query_lengths=(1,),
        context_lengths=(len(tokens),),
        phases=(BatchPhase.DECODE,),
        page_size=4,
        sample_indices=tensorplay.tensor([0], dtype=tensorplay.int64),
    )
    native_dec = native_model(decode_batch, native_cache)
    manifest_dec = manifest_rt.forward(decode_batch)
    dec_diff = float((native_dec - manifest_dec).abs().max().item())
    assert dec_diff < 1e-4, f"nanbeige decode parity diff={dec_diff}"

    # Verify in Rust binary AND run end-to-end inside Engine on CPU.
    rust_bin = (
        Path(__file__).resolve().parents[1]
        / "rust"
        / "target"
        / "debug"
        / "megainfer-manifest-verify"
    )
    if rust_bin.is_file():
        res = subprocess.run(
            [str(rust_bin), str(root)],
            check=True,
            capture_output=True,
            text=True,
        )
        assert f"digest={manifest.manifest_digest}" in res.stdout

    # Re-compile manifest as bfloat16 for Engine execution.
    compile_checkpoint_to_manifest(root, dtype="bfloat16")
    engine = Engine(
        EngineConfig(
            model_path=str(root),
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
        assert isinstance(engine.model, ManifestModel)
        assert engine.model.num_kv_cache_layers == 4
        req = engine.add_request(
            tokens,
            request_id="nb-1",
            max_new_tokens=3,
            sampling=SamplingParams(temperature=0.0),
        )
        (out,) = engine.run_until_complete((req,))
        assert len(out.token_ids) == 3
    finally:
        engine.close()


def test_portable_recurrent_ops_and_rust_server_preflight_rejection(
    tmp_path: Path,
) -> None:
    """Recurrent manifest ops execute portably; megainfer-server rejects tampered packages in Rust."""

    from megainfer.manifest.runtime import (
        _portable_gated_delta_net,
        _portable_short_conv1d,
    )

    x = tensorplay.randn((5, 8), dtype=tensorplay.float32)
    w = tensorplay.randn((8, 1, 3), dtype=tensorplay.float32)
    y_conv = _portable_short_conv1d(x, w, None, activation="silu")
    assert tuple(y_conv.shape) == (5, 8)

    q = tensorplay.randn((4, 2, 4), dtype=tensorplay.float32)
    k = tensorplay.randn((4, 2, 4), dtype=tensorplay.float32)
    v = tensorplay.randn((4, 2, 6), dtype=tensorplay.float32)
    gate = -tensorplay.ones((4, 2), dtype=tensorplay.float32) * 0.5
    beta = tensorplay.ones((4, 2), dtype=tensorplay.float32) * 0.1
    y_gdn = _portable_gated_delta_net(q, k, v, gate, beta)
    assert tuple(y_gdn.shape) == (4, 2, 6)

    server_bin = (
        Path(__file__).resolve().parents[1]
        / "rust"
        / "target"
        / "debug"
        / "megainfer-server"
    )
    if server_bin.is_file():
        pkg = _write_hf_checkpoint(
            tmp_path / "tampered_srv",
            model_type="acme_tampered",
            with_tokenizer=True,
        )
        kdir = pkg / "kernels"
        kdir.mkdir()
        kfile = kdir / "k.py"
        kfile.write_text("def run(x):\n    return x\n", encoding="utf-8")
        decl = KernelArtifactDecl(
            name="k",
            path="kernels/k.py",
            sha256=hash_file_sha256(kfile),
        )
        compile_checkpoint_to_manifest(pkg, kernels=(decl,), post_norm_kernel="k")
        # Tamper kernel after packing -> Rust server must reject before spawning Python.
        kfile.write_text("def run(x):\n    return x * 9\n", encoding="utf-8")
        res = subprocess.run(
            [
                str(server_bin),
                "--model",
                str(pkg),
                "--device",
                "cpu",
                "--python",
                "/nonexistent-python-should-never-be-called",
            ],
            capture_output=True,
            text=True,
        )
        assert res.returncode != 0
        combined = res.stdout + res.stderr
        assert "manifest pre-flight verification failed" in combined
        assert "kernel hash mismatch" in combined


def test_manifest_in_memory_full_and_partial_weight_updates(
    tmp_path: Path,
) -> None:
    """ManifestModel supports pointer-stable full & partial in-memory tensor updates."""

    # 1. Dense manifest package inside live Engine (verifying partial qkv / gate_up).
    pkg = _write_hf_checkpoint(
        tmp_path / "dense_update",
        model_type="acme_mem_sync",
        with_tokenizer=True,
    )
    compile_checkpoint_to_manifest(pkg, dtype="bfloat16")
    engine = Engine(
        EngineConfig(
            model_path=str(pkg),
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
        assert isinstance(engine.model, ManifestModel)
        qkv_param = engine.model._weight_map["layers.0.self_attn.qkv.weight"]
        qkv_ptr_before = qkv_param.data_ptr()
        k_slice_before = qkv_param[32:64].clone()
        digest_before = engine.weight_digest

        # Partial update of ONLY q_proj inside packed qkv (must leave k/v untouched).
        new_q = tensorplay.full((32, 32), 0.25, dtype=tensorplay.float32)
        res = engine.update_weights_from_tensors(
            {"model.layers.0.self_attn.q_proj.weight": new_q},
            partial=True,
        )
        assert res["partial"] is True
        assert res["source_tensors"] == 1
        assert engine.weight_digest != digest_before
        assert qkv_param.data_ptr() == qkv_ptr_before
        assert float((qkv_param[:32].float() - 0.25).abs().max().item()) < 1e-2
        assert float((qkv_param[32:64].float() - k_slice_before.float()).abs().max().item()) == 0.0
    finally:
        engine.close()

    # 2. Sparse MoE manifest partial single-expert slice update (stack_experts + gate_up).
    moe_root = tmp_path / "moe_partial"
    moe_root.mkdir(parents=True, exist_ok=True)
    vocab, hidden, moe_inter, num_experts = 64, 16, 24, 2
    config = {
        "model_type": "qwen3_moe",
        "architectures": ["Qwen3MoeForCausalLM"],
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": moe_inter,
        "moe_intermediate_size": moe_inter,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "max_position_embeddings": 32,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10_000.0,
        "tie_word_embeddings": False,
        "qk_norm": True,
        "num_experts": num_experts,
        "num_experts_per_tok": 1,
        "norm_topk_prob": True,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
    }
    (moe_root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    weights: dict[str, tensorplay.Tensor] = {
        "model.embed_tokens.weight": tensorplay.zeros((vocab, hidden), dtype=tensorplay.float32),
        "model.norm.weight": tensorplay.ones((hidden,), dtype=tensorplay.float32),
        "lm_head.weight": tensorplay.zeros((vocab, hidden), dtype=tensorplay.float32),
        "model.layers.0.input_layernorm.weight": tensorplay.ones((hidden,), dtype=tensorplay.float32),
        "model.layers.0.post_attention_layernorm.weight": tensorplay.ones((hidden,), dtype=tensorplay.float32),
        "model.layers.0.self_attn.q_norm.weight": tensorplay.ones((8,), dtype=tensorplay.float32),
        "model.layers.0.self_attn.k_norm.weight": tensorplay.ones((8,), dtype=tensorplay.float32),
        "model.layers.0.mlp.gate.weight": tensorplay.zeros((num_experts, hidden), dtype=tensorplay.float32),
    }
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        weights[f"model.layers.0.self_attn.{proj}.weight"] = tensorplay.zeros(
            (hidden, hidden), dtype=tensorplay.float32
        )
    for e in range(num_experts):
        weights[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] = tensorplay.zeros(
            (moe_inter, hidden), dtype=tensorplay.float32
        )
        weights[f"model.layers.0.mlp.experts.{e}.up_proj.weight"] = tensorplay.zeros(
            (moe_inter, hidden), dtype=tensorplay.float32
        )
        weights[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] = tensorplay.zeros(
            (hidden, moe_inter), dtype=tensorplay.float32
        )
    save(weights, moe_root / "model.safetensors")
    compile_checkpoint_to_manifest(moe_root, dtype="float32")
    moe_model, _ = ManifestModel.from_pretrained(
        moe_root,
        device="cpu",
        dtype=tensorplay.float32,
        kernel_policy=KernelPolicy(use_triton=False),
    )
    gu_param = moe_model._weight_map["layers.0.mlp.experts.gate_up.weight"]
    dn_param = moe_model._weight_map["layers.0.mlp.experts.down.weight"]
    gu_ptr, dn_ptr = gu_param.data_ptr(), dn_param.data_ptr()

    moe_model.load_weight_tensors(
        {
            "model.layers.0.mlp.experts.1.up_proj.weight": tensorplay.full(
                (moe_inter, hidden), 0.75, dtype=tensorplay.float32
            ),
            "model.layers.0.mlp.experts.0.down_proj.weight": tensorplay.full(
                (hidden, moe_inter), -0.5, dtype=tensorplay.float32
            ),
        },
        partial=True,
    )
    assert gu_param.data_ptr() == gu_ptr
    assert dn_param.data_ptr() == dn_ptr
    assert float(gu_param[0].abs().max().item()) == 0.0
    assert float(gu_param[1, :moe_inter].abs().max().item()) == 0.0
    assert float((gu_param[1, moe_inter:] - 0.75).abs().max().item()) < 1e-6
    assert float((dn_param[0] + 0.5).abs().max().item()) < 1e-6
    assert float(dn_param[1].abs().max().item()) == 0.0
