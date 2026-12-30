#!/usr/bin/env python3
"""End-to-end MegaInfer LLM inference benchmark and showcase on Apple Silicon MPS.

Exercises the full Mega ecosystem stack on Apple Silicon (Metal 4 / MPS):
  - ``megainfer.runtime.engine.Engine`` + ``ContinuousBatchScheduler``
  - ``megainfer.manifest.runtime.ManifestModel`` + ``PagedKVCache``
  - Layer 0 ``tensorplay.ops.mega`` native Metal primitives (RMSNorm, RoPE,
    SwiGLU, PagedAttention, FlashAttention)
  - ``megainfer.runtime.graphs.DecodeGraphRunner`` backed by Metal 4
    ``tensorplay.accelerator.Graph()`` capture and replay

Supports two modes:
  1. Real checkpoint mode (``--model <local_path_or_hf_repo_id>``): runs real
     prompts and prints generated text plus exact greedy token equivalence
     between Eager and Metal 4 Graph execution.
  2. Zero-download synthetic preset mode (``--synthetic-config qwen3-0.6b |
     qwen2.5-1.5b | llama-3b | tiny``): builds a valid safetensors checkpoint
     with exact production dimensions and benchmarks prefill TTFT and decode
     throughput (tok/s) for Eager vs Metal 4 Graph, with optional MLX comparison.

Examples:
    PYTHONPATH=src:../tensorplay-main:../megaTrain/packages/mega-model/src \\
      python3 scripts/bench_mac_inference.py --synthetic-config qwen3-0.6b --device mps

    PYTHONPATH=src:../tensorplay-main:../megaTrain/packages/mega-model/src \\
      python3 scripts/bench_mac_inference.py --model Qwen/Qwen3-0.6B --device mps --compare-mlx
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import platform
import statistics
import tempfile
import time
from typing import Any

import tensorplay as tp
from tensorplay.ops import mega as mega_ops
from tensorplay.serialization import save as save_safetensors

from megainfer.contracts.request import SamplingParams
from megainfer.runtime.engine import Engine, EngineConfig
from megainfer.runtime.radix_cache import PyRadixPrefixCache


@dataclass(frozen=True, slots=True)
class SyntheticPreset:
    name: str
    model_type: str
    architecture: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float
    qk_norm: bool = False
    attention_bias: bool = False
    tie_word_embeddings: bool = True


SYNTHETIC_PRESETS: dict[str, SyntheticPreset] = {
    "qwen3-0.6b": SyntheticPreset(
        name="qwen3-0.6b",
        model_type="qwen3",
        architecture="Qwen3ForCausalLM",
        vocab_size=151_936,
        hidden_size=1024,
        intermediate_size=3072,
        num_hidden_layers=28,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=4096,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        qk_norm=True,
        attention_bias=False,
        tie_word_embeddings=True,
    ),
    "qwen2.5-1.5b": SyntheticPreset(
        name="qwen2.5-1.5b",
        model_type="qwen2",
        architecture="Qwen2ForCausalLM",
        vocab_size=151_936,
        hidden_size=1536,
        intermediate_size=8960,
        num_hidden_layers=28,
        num_attention_heads=12,
        num_key_value_heads=2,
        head_dim=128,
        max_position_embeddings=4096,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        qk_norm=False,
        attention_bias=True,
        tie_word_embeddings=True,
    ),
    "llama-3b": SyntheticPreset(
        name="llama-3b",
        model_type="llama",
        architecture="LlamaForCausalLM",
        vocab_size=128_256,
        hidden_size=3072,
        intermediate_size=8192,
        num_hidden_layers=28,
        num_attention_heads=24,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=4096,
        rms_norm_eps=1e-5,
        rope_theta=500_000.0,
        qk_norm=False,
        attention_bias=False,
        tie_word_embeddings=True,
    ),
    "tiny": SyntheticPreset(
        name="tiny",
        model_type="qwen3",
        architecture="Qwen3ForCausalLM",
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=512,
        rms_norm_eps=1e-6,
        rope_theta=10_000.0,
        qk_norm=True,
        attention_bias=False,
        tie_word_embeddings=False,
    ),
}


@dataclass(slots=True)
class RunMetrics:
    mode: str
    device: str
    dtype: str
    prompt_tokens: int
    decode_tokens: int
    startup_ms: float
    ttft_ms: float
    decode_total_ms: float
    tpot_ms: float
    decode_tok_per_s: float
    e2e_tok_per_s: float
    graph_enabled: bool
    graph_replays: int
    uses_metal4_replay: bool
    peak_memory_mb: float
    token_ids: list[int]
    generated_text: str


def _sync_device(device: str) -> None:
    prefix = device.split(":", 1)[0].strip().lower()
    if prefix == "cpu":
        return
    if prefix == "mps" and hasattr(tp, "mps") and tp.mps.is_available():
        tp.mps.synchronize()
        return
    if prefix == "cuda" and tp.cuda.is_available():
        tp.cuda.synchronize(device)
        return
    if hasattr(tp, "accelerator") and tp.accelerator.is_available():
        tp.accelerator.synchronize(device)


def _peak_memory_mb(device: str) -> float:
    prefix = device.split(":", 1)[0].strip().lower()
    try:
        if prefix == "mps" and hasattr(tp, "mps") and tp.mps.is_available():
            return float(tp.mps.max_memory_allocated()) / (1024.0 * 1024.0)
        if prefix == "cuda" and tp.cuda.is_available():
            return float(tp.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    except Exception:  # noqa: BLE001
        pass
    return 0.0


def _reset_peak_memory(device: str) -> None:
    prefix = device.split(":", 1)[0].strip().lower()
    try:
        if prefix == "mps" and hasattr(tp, "mps") and tp.mps.is_available():
            tp.mps.reset_peak_memory_stats()
        elif prefix == "cuda" and tp.cuda.is_available():
            tp.cuda.reset_peak_memory_stats(device)
    except Exception:  # noqa: BLE001
        pass


def _write_byte_tokenizer(root: Path, vocab_size: int) -> None:
    """Write a minimal valid HuggingFace ``tokenizers`` byte-level JSON."""
    eos_id = min(vocab_size - 1, 255)
    vocab: dict[str, int] = {}
    for idx in range(eos_id):
        if 32 <= idx < 127:
            token = chr(idx)
        else:
            token = f"<0x{idx:02x}>"
        if token in vocab:
            token = f"<tok_{idx}>"
        vocab[token] = idx
    eos_tok = "<|endoftext|>"
    vocab[eos_tok] = eos_id
    tokenizer_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": eos_id,
                "content": eos_tok,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        ],
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {"Regex": "."},
            "behavior": "Isolated",
            "invert": False,
        },
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": eos_tok,
        },
    }
    (root / "tokenizer.json").write_text(
        json.dumps(tokenizer_json), encoding="utf-8"
    )
    (root / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "eos_token": eos_tok,
                "pad_token": eos_tok,
                "chat_template": "{% for m in messages %}{{ m['content'] }}{% endfor %}",
            }
        ),
        encoding="utf-8",
    )


def build_synthetic_checkpoint(
    preset: SyntheticPreset,
    root: Path,
    *,
    dtype_str: str = "float16",
    num_layers_override: int | None = None,
    seed: int = 42,
) -> Path:
    """Materialize a valid safetensors checkpoint with exact preset geometry."""
    root.mkdir(parents=True, exist_ok=True)
    num_layers = (
        int(num_layers_override)
        if num_layers_override is not None and num_layers_override > 0
        else preset.num_hidden_layers
    )
    tp_dtype = getattr(tp, dtype_str)
    q_dim = preset.num_attention_heads * preset.head_dim
    kv_dim = preset.num_key_value_heads * preset.head_dim
    eos_id = min(preset.vocab_size - 1, 255)

    config: dict[str, Any] = {
        "model_type": preset.model_type,
        "architectures": [preset.architecture],
        "vocab_size": preset.vocab_size,
        "hidden_size": preset.hidden_size,
        "intermediate_size": preset.intermediate_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": preset.num_attention_heads,
        "num_key_value_heads": preset.num_key_value_heads,
        "head_dim": preset.head_dim,
        "max_position_embeddings": preset.max_position_embeddings,
        "rms_norm_eps": preset.rms_norm_eps,
        "rope_theta": preset.rope_theta,
        "tie_word_embeddings": preset.tie_word_embeddings,
        "eos_token_id": eos_id,
    }
    if preset.attention_bias:
        config["attention_bias"] = True
    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    _write_byte_tokenizer(root, preset.vocab_size)

    tp.manual_seed(seed)
    scale = 0.02

    def _w(shape: tuple[int, ...]) -> tp.Tensor:
        return (tp.randn(shape, dtype=tp.float32) * scale).to(tp_dtype)

    weights: dict[str, tp.Tensor] = {
        "model.embed_tokens.weight": _w((preset.vocab_size, preset.hidden_size)),
        "model.norm.weight": tp.ones((preset.hidden_size,), dtype=tp_dtype),
    }
    if not preset.tie_word_embeddings:
        weights["lm_head.weight"] = _w((preset.vocab_size, preset.hidden_size))

    for idx in range(num_layers):
        p = f"model.layers.{idx}"
        weights[f"{p}.input_layernorm.weight"] = tp.ones(
            (preset.hidden_size,), dtype=tp_dtype
        )
        weights[f"{p}.post_attention_layernorm.weight"] = tp.ones(
            (preset.hidden_size,), dtype=tp_dtype
        )
        weights[f"{p}.self_attn.q_proj.weight"] = _w((q_dim, preset.hidden_size))
        weights[f"{p}.self_attn.k_proj.weight"] = _w((kv_dim, preset.hidden_size))
        weights[f"{p}.self_attn.v_proj.weight"] = _w((kv_dim, preset.hidden_size))
        weights[f"{p}.self_attn.o_proj.weight"] = _w((preset.hidden_size, q_dim))
        if preset.attention_bias:
            weights[f"{p}.self_attn.q_proj.bias"] = tp.zeros((q_dim,), dtype=tp_dtype)
            weights[f"{p}.self_attn.k_proj.bias"] = tp.zeros((kv_dim,), dtype=tp_dtype)
            weights[f"{p}.self_attn.v_proj.bias"] = tp.zeros((kv_dim,), dtype=tp_dtype)
        if preset.qk_norm:
            weights[f"{p}.self_attn.q_norm.weight"] = tp.ones(
                (preset.head_dim,), dtype=tp_dtype
            )
            weights[f"{p}.self_attn.k_norm.weight"] = tp.ones(
                (preset.head_dim,), dtype=tp_dtype
            )
        weights[f"{p}.mlp.gate_proj.weight"] = _w(
            (preset.intermediate_size, preset.hidden_size)
        )
        weights[f"{p}.mlp.up_proj.weight"] = _w(
            (preset.intermediate_size, preset.hidden_size)
        )
        weights[f"{p}.mlp.down_proj.weight"] = _w(
            (preset.hidden_size, preset.intermediate_size)
        )

    save_safetensors(weights, root / "model.safetensors")
    return root


def _resolve_model_path(model_arg: str) -> Path:
    local = Path(model_arg).expanduser()
    if local.exists():
        return local.resolve()
    from huggingface_hub import snapshot_download

    downloaded = snapshot_download(repo_id=model_arg)
    return Path(downloaded)


def _inspect_metal4_replay(engine: Engine) -> bool:
    runner = getattr(engine, "graph_runner", None)
    if runner is None:
        return False
    buckets = getattr(runner, "_buckets", None)
    if not buckets:
        return False
    first = next(iter(buckets.values()))
    for attr in ("greedy_graph", "model_graph"):
        g = getattr(first, attr, None)
        fn = getattr(g, "uses_metal4_replay", None)
        if callable(fn):
            try:
                if bool(fn()):
                    return True
            except Exception:  # noqa: BLE001
                pass
    return False


def benchmark_megainfer_engine(
    model_path: Path,
    *,
    device: str,
    dtype: str,
    enable_graph: bool,
    prompt_text: str | None,
    prompt_ids: list[int] | None,
    decode_tokens: int,
    warmup_runs: int = 1,
    bench_runs: int = 3,
    max_model_len: int = 2048,
    max_cache_tokens: int = 2048,
    page_size: int = 16,
    decode_chunk_steps: int = 1,
    mode_label: str = "megainfer",
) -> RunMetrics:
    """Instantiate MegaInfer Engine and measure real prefill TTFT + decode tok/s."""
    dev_prefix = device.split(":", 1)[0].strip().lower()
    is_cuda = dev_prefix == "cuda"
    _reset_peak_memory(device)

    t0 = time.perf_counter()
    engine = Engine(
        EngineConfig(
            model_path=model_path,
            device=device,
            dtype=dtype,
            use_triton=is_cuda,
            enable_cuda_graph=enable_graph,
            cuda_graph_batch_sizes=(1,),
            strict_cuda_graph=True,
            decode_chunk_steps=decode_chunk_steps,
            enable_prefix_cache=(PyRadixPrefixCache is not None) and False,
            max_model_len=max_model_len,
            max_cache_tokens=max_cache_tokens,
            max_num_sequences=4,
            max_num_batched_tokens=max(512, max_model_len),
            prefill_chunk_size=max(512, max_model_len),
            mixed_prefill_chunk_size=512,
            page_size=page_size,
            min_runtime_memory_bytes=64 * 1024**2 if dev_prefix != "cpu" else 1024,
        )
    )
    _sync_device(device)
    startup_ms = (time.perf_counter() - t0) * 1000.0

    try:
        if prompt_ids is None:
            assert prompt_text is not None
            encoded = engine.tokenizer.encode_chat(prompt_text)
            if not encoded:
                encoded = [65, 66, 67, 68]
            input_ids = list(encoded)
        else:
            input_ids = list(prompt_ids)

        uses_m4 = _inspect_metal4_replay(engine)
        sampling = SamplingParams(temperature=0.0, ignore_eos=(prompt_text is None))

        def _run_once(req_tag: str) -> tuple[float, float, list[int], str]:
            req_id = engine.add_request(
                input_ids,
                request_id=req_tag,
                max_new_tokens=decode_tokens,
                sampling=sampling,
            )
            _sync_device(device)
            t_start = time.perf_counter()
            t_first: float | None = None
            out_tokens: list[int] = []
            while True:
                events = engine.step()
                done = False
                for ev in events:
                    if ev.request_id == req_id:
                        if ev.token_ids:
                            out_tokens.extend(int(t) for t in ev.token_ids)
                            if t_first is None:
                                _sync_device(device)
                                t_first = time.perf_counter()
                        if ev.finish_reason is not None:
                            done = True
                if done or engine.scheduler.is_idle:
                    break
            _sync_device(device)
            t_end = time.perf_counter()
            if t_first is None:
                t_first = t_end
            ttft_s = t_first - t_start
            decode_s = max(1e-9, t_end - t_first)
            text = (
                engine.tokenizer.decode(out_tokens)
                if prompt_text is not None
                else ""
            )
            return ttft_s * 1000.0, decode_s * 1000.0, out_tokens, text

        for w in range(warmup_runs):
            _run_once(f"warmup-{w}")

        replays_before = (
            0 if engine.graph_runner is None else engine.graph_runner.metrics.replays
        )
        ttft_samples: list[float] = []
        decode_samples: list[float] = []
        final_tokens: list[int] = []
        final_text = ""
        for r in range(bench_runs):
            ttft_ms, dec_ms, toks, txt = _run_once(f"bench-{r}")
            ttft_samples.append(ttft_ms)
            decode_samples.append(dec_ms)
            final_tokens = toks
            final_text = txt
        replays_after = (
            0 if engine.graph_runner is None else engine.graph_runner.metrics.replays
        )

        med_ttft = statistics.median(ttft_samples)
        med_dec = statistics.median(decode_samples)
        n_gen = max(1, len(final_tokens))
        decode_steps = max(1, n_gen - 1)
        tpot_ms = med_dec / decode_steps
        decode_tps = (decode_steps * 1000.0) / med_dec
        e2e_tps = (n_gen * 1000.0) / max(1e-9, med_ttft + med_dec)

        return RunMetrics(
            mode=mode_label,
            device=device,
            dtype=dtype,
            prompt_tokens=len(input_ids),
            decode_tokens=n_gen,
            startup_ms=startup_ms,
            ttft_ms=med_ttft,
            decode_total_ms=med_dec,
            tpot_ms=tpot_ms,
            decode_tok_per_s=decode_tps,
            e2e_tok_per_s=e2e_tps,
            graph_enabled=engine.graph_runner is not None,
            graph_replays=replays_after - replays_before,
            uses_metal4_replay=uses_m4,
            peak_memory_mb=_peak_memory_mb(device),
            token_ids=final_tokens,
            generated_text=final_text,
        )
    finally:
        engine.close()


def benchmark_mlx_baseline(
    model_path: Path,
    *,
    dtype: str,
    prompt_tokens: int,
    decode_tokens: int,
    warmup_runs: int = 1,
    bench_runs: int = 3,
) -> dict[str, Any] | None:
    """Optional head-to-head MLX baseline matching the exact checkpoint geometry."""
    try:
        import mlx.core as mx
        import mlx.nn as mx_nn
    except ImportError:
        return None

    cfg = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    if "text_config" in cfg and isinstance(cfg["text_config"], dict):
        cfg = cfg["text_config"]
    hidden = int(cfg["hidden_size"])
    inter = int(cfg["intermediate_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv = int(cfg.get("num_key_value_heads", n_heads))
    head_dim = int(cfg.get("head_dim", hidden // n_heads))
    vocab = int(cfg["vocab_size"])
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    theta = float(cfg.get("rope_theta", 10_000.0))
    mx_dtype = mx.bfloat16 if dtype == "bfloat16" else mx.float16
    scale = head_dim**-0.5

    class _MLXBlock(mx_nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n1 = mx.ones((hidden,), dtype=mx_dtype)
            self.n2 = mx.ones((hidden,), dtype=mx_dtype)
            self.wq = (mx.random.normal((hidden, n_heads * head_dim)) * 0.02).astype(mx_dtype)
            self.wk = (mx.random.normal((hidden, n_kv * head_dim)) * 0.02).astype(mx_dtype)
            self.wv = (mx.random.normal((hidden, n_kv * head_dim)) * 0.02).astype(mx_dtype)
            self.wo = (mx.random.normal((n_heads * head_dim, hidden)) * 0.02).astype(mx_dtype)
            self.wgate = (mx.random.normal((hidden, inter)) * 0.02).astype(mx_dtype)
            self.wup = (mx.random.normal((hidden, inter)) * 0.02).astype(mx_dtype)
            self.wdown = (mx.random.normal((inter, hidden)) * 0.02).astype(mx_dtype)

        def __call__(self, x, k_cache, v_cache, offset: int):
            B, L, _ = x.shape
            h = mx.fast.rms_norm(x, self.n1, eps)
            q = (h @ self.wq).reshape(B, L, n_heads, head_dim).transpose(0, 2, 1, 3)
            k = (h @ self.wk).reshape(B, L, n_kv, head_dim).transpose(0, 2, 1, 3)
            v = (h @ self.wv).reshape(B, L, n_kv, head_dim).transpose(0, 2, 1, 3)
            q = mx.fast.rope(q, head_dim, traditional=False, base=theta, scale=1.0, offset=offset)
            k = mx.fast.rope(k, head_dim, traditional=False, base=theta, scale=1.0, offset=offset)
            k_cache[:, :, offset : offset + L, :] = k
            v_cache[:, :, offset : offset + L, :] = v
            k_used = k_cache[:, :, : offset + L, :]
            v_used = v_cache[:, :, : offset + L, :]
            mask = "causal" if L > 1 else None
            attn = mx.fast.scaled_dot_product_attention(
                q, k_used, v_used, scale=scale, mask=mask
            )
            attn = attn.transpose(0, 2, 1, 3).reshape(B, L, n_heads * head_dim)
            x = x + (attn @ self.wo)
            h2 = mx.fast.rms_norm(x, self.n2, eps)
            ff = (mx_nn.silu(h2 @ self.wgate) * (h2 @ self.wup)) @ self.wdown
            return x + ff

    embed = (mx.random.normal((vocab, hidden)) * 0.02).astype(mx_dtype)
    norm_w = mx.ones((hidden,), dtype=mx_dtype)
    lm_head = (mx.random.normal((hidden, vocab)) * 0.02).astype(mx_dtype)
    layers = [_MLXBlock() for _ in range(n_layers)]
    max_seq = prompt_tokens + decode_tokens + 16
    mx.eval(embed, norm_w, lm_head, *[p for lyr in layers for p in lyr.parameters().values()])

    def _run_once() -> tuple[float, float]:
        k_caches = [mx.zeros((1, n_kv, max_seq, head_dim), dtype=mx_dtype) for _ in range(n_layers)]
        v_caches = [mx.zeros((1, n_kv, max_seq, head_dim), dtype=mx_dtype) for _ in range(n_layers)]
        mx.eval(*k_caches, *v_caches)

        ids = mx.array([[(i % 100) + 1 for i in range(prompt_tokens)]], dtype=mx.int32)
        t0 = time.perf_counter()
        x = embed[ids]
        for i, lyr in enumerate(layers):
            x = lyr(x, k_caches[i], v_caches[i], 0)
        logits = mx.fast.rms_norm(x[:, -1:, :], norm_w, eps) @ lm_head
        tok = mx.argmax(logits, axis=-1)
        mx.eval(tok)
        t1 = time.perf_counter()

        offset = prompt_tokens
        for _ in range(decode_tokens - 1):
            x = embed[tok]
            for i, lyr in enumerate(layers):
                x = lyr(x, k_caches[i], v_caches[i], offset)
            logits = mx.fast.rms_norm(x, norm_w, eps) @ lm_head
            tok = mx.argmax(logits, axis=-1)
            mx.eval(tok)
            offset += 1
        t2 = time.perf_counter()
        return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0

    for _ in range(warmup_runs):
        _run_once()
    ttfts, decs = [], []
    for _ in range(bench_runs):
        tt, dc = _run_once()
        ttfts.append(tt)
        decs.append(dc)
    med_ttft = statistics.median(ttfts)
    med_dec = statistics.median(decs)
    decode_steps = max(1, decode_tokens - 1)
    return {
        "mode": "mlx_baseline",
        "dtype": dtype,
        "prompt_tokens": prompt_tokens,
        "decode_tokens": decode_tokens,
        "ttft_ms": med_ttft,
        "decode_total_ms": med_dec,
        "tpot_ms": med_dec / decode_steps,
        "decode_tok_per_s": (decode_steps * 1000.0) / max(1e-9, med_dec),
        "e2e_tok_per_s": (decode_tokens * 1000.0) / max(1e-9, med_ttft + med_dec),
    }


def collect_hardware_info(device: str) -> dict[str, Any]:
    dev_prefix = device.split(":", 1)[0].strip().lower()
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "tensorplay_version": getattr(tp, "__version__", "unknown"),
        "device": device,
        "graph_supported": bool(tp.accelerator.is_graph_supported(dev_prefix)),
        "mega_ops_registered": sorted(
            op
            for op, backends in mega_ops.list_mega_ops(dev_prefix).items()
            if dev_prefix in backends
        ),
        "rust_radix_available": PyRadixPrefixCache is not None,
    }
    if dev_prefix == "mps" and hasattr(tp, "mps") and tp.mps.is_available():
        try:
            info["mps_properties"] = tp.mps.get_device_properties()
        except Exception:  # noqa: BLE001
            pass
    elif dev_prefix == "cuda" and tp.cuda.is_available():
        try:
            props = tp.cuda.get_device_properties(device)
            info["cuda_device"] = props.name
        except Exception:  # noqa: BLE001
            pass
    return info


def main() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-end MegaInfer inference benchmark on Apple Silicon MPS."
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--model",
        default=None,
        help="Local checkpoint directory or HuggingFace repo id (e.g. Qwen/Qwen3-0.6B)",
    )
    source.add_argument(
        "--synthetic-config",
        choices=tuple(SYNTHETIC_PRESETS.keys()),
        default="qwen3-0.6b",
        help="Zero-download synthetic checkpoint with exact production dimensions",
    )
    parser.add_argument(
        "--device",
        default="mps" if (hasattr(tp, "mps") and tp.mps.is_available()) else "cpu",
        help="Target TensorPlay device (mps, cuda, cpu)",
    )
    parser.add_argument(
        "--dtype",
        choices=("float16", "bfloat16", "fp16", "bf16"),
        default="float16",
    )
    parser.add_argument(
        "--prompt",
        default="Explain in two concise sentences why Apple Silicon unified memory accelerates LLM inference.",
        help="Prompt string for --model mode",
    )
    parser.add_argument(
        "--prompt-len",
        type=int,
        default=128,
        help="Prompt token length for --synthetic-config mode",
    )
    parser.add_argument(
        "--decode-tokens",
        "--decode-steps",
        "--max-new-tokens",
        dest="decode_tokens",
        type=int,
        default=64,
        help="Number of autoregressive tokens to generate",
    )
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--bench-runs", type=int, default=3)
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--skip-eager", action="store_true")
    parser.add_argument("--skip-graph", action="store_true")
    parser.add_argument("--compare-mlx", action="store_true")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()
    args.dtype = {"fp16": "float16", "bf16": "bfloat16"}.get(args.dtype, args.dtype)

    hw = collect_hardware_info(args.device)
    print("=== MegaInfer Apple Silicon / MPS Real Inference Benchmark ===")
    print(json.dumps(hw, indent=2, ensure_ascii=False))

    temp_ctx = None
    try:
        if args.model:
            model_path = _resolve_model_path(args.model)
            model_label = args.model
            prompt_text = args.prompt
            prompt_ids = None
        else:
            preset = SYNTHETIC_PRESETS[args.synthetic_config]
            temp_ctx = tempfile.TemporaryDirectory(prefix="megainfer_mac_synth_")
            model_path = build_synthetic_checkpoint(
                preset,
                Path(temp_ctx.name) / preset.name,
                dtype_str=args.dtype,
                num_layers_override=args.num_layers,
            )
            model_label = f"synthetic:{preset.name}"
            prompt_text = None
            prompt_ids = [((i * 17 + 33) % 90) + 33 for i in range(args.prompt_len)]

        dev_prefix = args.device.split(":", 1)[0].strip().lower()
        graph_capable = bool(tp.accelerator.is_graph_supported(dev_prefix))
        max_len = max(512, (args.prompt_len if prompt_ids else 512) + args.decode_tokens + 64)
        max_cache = ((max_len + 15) // 16) * 16 * 2

        results: list[RunMetrics] = []
        eager_metrics: RunMetrics | None = None
        graph_metrics: RunMetrics | None = None

        if not args.skip_eager:
            eager_metrics = benchmark_megainfer_engine(
                model_path,
                device=args.device,
                dtype=args.dtype,
                enable_graph=False,
                prompt_text=prompt_text,
                prompt_ids=prompt_ids,
                decode_tokens=args.decode_tokens,
                warmup_runs=args.warmup_runs,
                bench_runs=args.bench_runs,
                max_model_len=max_len,
                max_cache_tokens=max_cache,
                mode_label="megainfer_eager",
            )
            results.append(eager_metrics)

        if not args.skip_graph and graph_capable:
            graph_metrics = benchmark_megainfer_engine(
                model_path,
                device=args.device,
                dtype=args.dtype,
                enable_graph=True,
                prompt_text=prompt_text,
                prompt_ids=prompt_ids,
                decode_tokens=args.decode_tokens,
                warmup_runs=args.warmup_runs,
                bench_runs=args.bench_runs,
                max_model_len=max_len,
                max_cache_tokens=max_cache,
                mode_label="megainfer_metal4_graph"
                if dev_prefix == "mps"
                else "megainfer_graph",
            )
            results.append(graph_metrics)

        mlx_result = None
        if args.compare_mlx:
            prompt_n = (
                eager_metrics.prompt_tokens
                if eager_metrics is not None
                else (
                    graph_metrics.prompt_tokens
                    if graph_metrics is not None
                    else args.prompt_len
                )
            )
            mlx_result = benchmark_mlx_baseline(
                model_path,
                dtype=args.dtype,
                prompt_tokens=prompt_n,
                decode_tokens=args.decode_tokens,
                warmup_runs=args.warmup_runs,
                bench_runs=args.bench_runs,
            )

        exact_token_match: bool | None = None
        graph_speedup: float | None = None
        if eager_metrics is not None and graph_metrics is not None:
            exact_token_match = eager_metrics.token_ids == graph_metrics.token_ids
            graph_speedup = graph_metrics.decode_tok_per_s / max(
                1e-9, eager_metrics.decode_tok_per_s
            )

        print(f"\nModel: {model_label} | Device: {args.device} | Dtype: {args.dtype}")
        print(
            "| Mode | Prompt | Gen | TTFT (ms) | Decode (tok/s) | TPOT (ms) | Metal4 Graph | Replays | Peak MB |"
        )
        print(
            "|------|--------|-----|-----------|----------------|-----------|--------------|---------|---------|"
        )
        for m in results:
            print(
                f"| {m.mode} | {m.prompt_tokens} | {m.decode_tokens} | "
                f"{m.ttft_ms:.2f} | {m.decode_tok_per_s:.2f} | {m.tpot_ms:.2f} | "
                f"{m.uses_metal4_replay} | {m.graph_replays} | {m.peak_memory_mb:.1f} |"
            )
        if mlx_result is not None:
            print(
                f"| {mlx_result['mode']} | {mlx_result['prompt_tokens']} | "
                f"{mlx_result['decode_tokens']} | {mlx_result['ttft_ms']:.2f} | "
                f"{mlx_result['decode_tok_per_s']:.2f} | {mlx_result['tpot_ms']:.2f} | "
                f"n/a | n/a | n/a |"
            )
        if exact_token_match is not None:
            print(
                f"\nEager vs Graph exact token match: {exact_token_match} | "
                f"Graph decode speedup: {graph_speedup:.2f}x"
            )
        if prompt_text is not None and results:
            sample_text = (graph_metrics or results[0]).generated_text
            print(f"\nPrompt: {prompt_text}")
            print(f"Generated:\n{sample_text}")

        payload = {
            "model": model_label,
            "hardware": hw,
            "runs": [asdict(m) for m in results],
            "mlx_baseline": mlx_result,
            "exact_token_match": exact_token_match,
            "graph_decode_speedup": graph_speedup,
        }
        if args.json_out:
            out_path = Path(args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(f"\nSaved benchmark report to {out_path}")
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


if __name__ == "__main__":
    main()
