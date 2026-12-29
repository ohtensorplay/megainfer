# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Chunked-prefill sentinel sample_indices safety and CPU Engine serving tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import tensorplay
from tensorplay.serialization import save
from tokenizers import Regex, Tokenizer, decoders, models as tok_models, pre_tokenizers

from megainfer.contracts.request import SamplingParams
from megainfer.kernels import fallback
from megainfer.manifest import ManifestModel, compile_checkpoint_to_manifest
from megainfer.runtime.batch import BatchPhase, ExecutionBatch
from megainfer.runtime.engine import Engine, EngineConfig


def _write_tiny_llama(root: Path, *, vocab_size: int = 64, hidden: int = 64) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    vocab = {"<eos>": 0, **{f"t{i}": i for i in range(1, vocab_size)}}
    tok = Tokenizer(tok_models.WordLevel(vocab=vocab, unk_token="<eos>"))
    tok.add_special_tokens(["<eos>"])
    tok.pre_tokenizer = pre_tokenizers.Split(pattern=Regex(r"\s+"), behavior="removed")
    tok.decoder = decoders.Fuse()
    tok.save(str(root / "tokenizer.json"))
    (root / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<eos>", "pad_token": None}),
        encoding="utf-8",
    )
    (root / "chat_template.jinja").write_text(
        "{% for m in messages %}{{ m['content'] }}{% endfor %}",
        encoding="utf-8",
    )
    cfg = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "vocab_size": vocab_size,
        "hidden_size": hidden,
        "intermediate_size": hidden * 2,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": hidden // 4,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "eos_token_id": 0,
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    tensorplay.manual_seed(42)
    tensors: dict[str, tensorplay.Tensor] = {
        "model.embed_tokens.weight": tensorplay.randn((vocab_size, hidden)) * 0.05,
        "model.norm.weight": tensorplay.ones((hidden,)),
        "lm_head.weight": tensorplay.randn((vocab_size, hidden)) * 0.05,
    }
    # Keep EOS logit low so tiny decode finishes cleanly at max_new_tokens.
    tensors["lm_head.weight"][0].zero_()
    for li in range(2):
        p = f"model.layers.{li}"
        tensors[f"{p}.input_layernorm.weight"] = tensorplay.ones((hidden,))
        tensors[f"{p}.post_attention_layernorm.weight"] = tensorplay.ones((hidden,))
        tensors[f"{p}.self_attn.q_proj.weight"] = tensorplay.randn((hidden, hidden)) * 0.05
        tensors[f"{p}.self_attn.k_proj.weight"] = tensorplay.randn((hidden // 2, hidden)) * 0.05
        tensors[f"{p}.self_attn.v_proj.weight"] = tensorplay.randn((hidden // 2, hidden)) * 0.05
        tensors[f"{p}.self_attn.o_proj.weight"] = tensorplay.randn((hidden, hidden)) * 0.05
        tensors[f"{p}.mlp.gate_proj.weight"] = tensorplay.randn((hidden * 2, hidden)) * 0.05
        tensors[f"{p}.mlp.up_proj.weight"] = tensorplay.randn((hidden * 2, hidden)) * 0.05
        tensors[f"{p}.mlp.down_proj.weight"] = tensorplay.randn((hidden, hidden * 2)) * 0.05
    save(tensors, str(root / "model.safetensors"))
    return root


def _make_two_seq_batch(
    sample_indices: list[int],
    *,
    device: str = "cpu",
    page_size: int = 8,
) -> ExecutionBatch:
    dev = tensorplay.device(device)
    tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    positions = [0, 1, 2, 3, 4, 5, 0, 1, 2, 3]
    slots = [0, 1, 2, 3, 4, 5, 8, 9, 10, 11]
    return ExecutionBatch(
        input_ids=tensorplay.tensor(tokens, dtype=tensorplay.int64, device=dev),
        positions=tensorplay.tensor(positions, dtype=tensorplay.int64, device=dev),
        slot_mapping=tensorplay.tensor(slots, dtype=tensorplay.int64, device=dev),
        block_tables=tensorplay.tensor([[0], [1]], dtype=tensorplay.int32, device=dev),
        sequence_lengths=tensorplay.tensor([6, 4], dtype=tensorplay.int32, device=dev),
        token_active=tensorplay.ones(len(tokens), dtype=tensorplay.bool, device=dev),
        query_start_loc=(0, 6, 10),
        query_lengths=(6, 4),
        context_lengths=(0, 0),
        phases=(BatchPhase.PREFILL, BatchPhase.PREFILL),
        sample_indices=tensorplay.tensor(sample_indices, dtype=tensorplay.int64, device=dev),
        page_size=page_size,
    )


@pytest.mark.parametrize(
    "device",
    ["cpu"] + (["cuda"] if tensorplay.cuda.is_available() else []),
)
def test_manifest_sample_gather_handles_negative_sentinels(
    tmp_path: Path, device: str
) -> None:
    ckpt = _write_tiny_llama(tmp_path / "llama")
    compile_checkpoint_to_manifest(ckpt, write=True)
    dtype = tensorplay.bfloat16 if device == "cuda" else tensorplay.float32
    model, _ = ManifestModel.from_pretrained(ckpt, device=device, dtype=dtype)

    batch_all_neg = _make_two_seq_batch([-1, -1], device=device)
    batch_mixed = _make_two_seq_batch([-1, 9], device=device)
    batch_valid = _make_two_seq_batch([5, 9], device=device)

    with tensorplay.inference_mode():
        logits_all_neg = model(batch_all_neg)
        logits_mixed = model(batch_mixed)
        logits_valid = model(batch_valid)

    assert tuple(logits_all_neg.shape) == (2, 64)
    assert tuple(logits_mixed.shape) == (2, 64)
    assert float((logits_mixed[1] - logits_valid[1]).abs().max().item()) < 1e-4


def test_cpu_engine_chunked_prefill_and_thread_respect(tmp_path: Path) -> None:
    ckpt = _write_tiny_llama(tmp_path / "llama_serve")
    expected_threads = tensorplay.get_num_threads()
    cfg = EngineConfig(
        model_path=ckpt,
        device="cpu",
        dtype="bfloat16",
        page_size=8,
        max_cache_tokens=128,
        max_model_len=128,
        max_num_sequences=4,
        max_num_batched_tokens=32,
        prefill_chunk_size=8,
        mixed_prefill_chunk_size=8,
        enable_prefix_cache=True,
        use_triton=False,
        enable_cuda_graph=False,
        min_runtime_memory_bytes=1024,
    )
    engine = Engine(cfg)
    try:
        assert engine.cpu_intraop_threads == expected_threads
        prompt = list(range(1, 21))
        r0 = engine.add_request(
            prompt,
            request_id="r0",
            max_new_tokens=4,
            sampling=SamplingParams(temperature=0.0),
        )
        # First step only prefills 8 tokens -> sample_indices=[-1].
        engine.step()
        r1 = engine.add_request(
            prompt[:16] + [25, 26, 27],
            request_id="r1",
            max_new_tokens=4,
            sampling=SamplingParams(temperature=0.0),
        )
        results = engine.run_until_complete([r0, r1])
        assert [len(res.token_ids) for res in results] == [4, 4]
    finally:
        engine.close()


def test_cpu_paged_decode_attention_matches_reference() -> None:
    tensorplay.manual_seed(7)
    b, h_q, h_kv, d = 3, 8, 4, 16
    page_size, pages_total = 8, 12
    q = tensorplay.randn((b, h_q, d), dtype=tensorplay.bfloat16)
    kc = tensorplay.randn((pages_total, page_size, h_kv, d), dtype=tensorplay.bfloat16)
    vc = tensorplay.randn((pages_total, page_size, h_kv, d), dtype=tensorplay.bfloat16)
    bt = tensorplay.tensor(
        [[0, 1, 2, -1], [3, 4, -1, -1], [5, 6, 7, 8]], dtype=tensorplay.int32
    )
    sl = tensorplay.tensor([19, 11, 28], dtype=tensorplay.int32)

    out = fallback.paged_decode_attention(q, kc, vc, bt, sl, page_size)
    assert tuple(out.shape) == (b, h_q, d)
    # Compare per-sequence against exact FP32 reference.
    rep = h_q // h_kv
    for bi in range(b):
        seq_len = int(sl[bi].item())
        n_pages = (seq_len + page_size - 1) // page_size
        pids = bt[bi, :n_pages].long()
        k_ref = kc.index_select(0, pids).reshape(-1, h_kv, d)[:seq_len].float()
        v_ref = vc.index_select(0, pids).reshape(-1, h_kv, d)[:seq_len].float()
        q_ref = q[bi].reshape(h_kv, rep, d).float()
        scores = tensorplay.matmul(q_ref, k_ref.transpose(0, 1).transpose(-2, -1)) * (d**-0.5)
        probs = tensorplay.softmax(scores, dim=-1)
        expected = tensorplay.matmul(probs, v_ref.transpose(0, 1)).to(q.dtype).reshape(h_q, d)
        assert float((out[bi] - expected).abs().max().item()) < 2e-2
