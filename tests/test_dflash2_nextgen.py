# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for Day-0 DFlash-1 & DFlash-2 (DF2) parallel block-diffusion drafters.

Verifies:
1. ``GroupedDynamicCausalConv`` strict causality and dynamic 2-tap modulation.
2. ``CandidatePathSelector`` low-rank bilinear transition scoring (Viterbi & greedy)
   eliminating independent-argmax stuttering.
3. Full Day-0 ``ManifestModel`` + external ``DFlash2DraftModel`` (``mtp_model_path``)
   exact greedy parity on CPU and RTX 3090 GPU with CUDA Graph!
4. Unified ``DFlash-1`` (no conv / no selector) compatibility under the same class.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import pytest
import tensorplay as tp
from tensorplay.serialization import save

from megainfer.manifest.dflash2 import (
    CandidatePathSelector,
    DFlash2BlockPredictor,
    GroupedDynamicCausalConv,
)
from megainfer.runtime.engine import Engine, EngineConfig


def test_grouped_dynamic_causal_conv_is_strictly_causal() -> None:
    """Modifying future position t+1 must never change output at position t."""

    tp.manual_seed(7)
    conv = GroupedDynamicCausalConv(
        hidden_size=32, kernel_size=2, group_size=16, device="cpu", dtype=tp.float32
    )
    x1 = tp.randn((6, 32), dtype=tp.float32)
    x2 = x1.clone()
    x2[3:] = x2[3:] + 5.0

    y1 = conv(x1)
    y2 = conv(x2)
    assert float((y1[:3] - y2[:3]).abs().max().item()) < 1e-6
    assert float((y1[3:] - y2[3:]).abs().max().item()) > 1e-2


def test_candidate_path_selector_resolves_coherent_transition_over_unary_stutter() -> None:
    """Low-rank bilinear transition score overrides independent unary argmax stuttering."""

    vocab, hidden, rank = 16, 8, 4
    selector = CandidatePathSelector(
        vocab_size=vocab,
        hidden_size=hidden,
        rank=rank,
        top_k=4,
        device="cpu",
        dtype=tp.float32,
    )
    with tp.no_grad():
        selector.hidden_projection.copy_(tp.ones((rank, hidden), dtype=tp.float32))
        # Reward transition: anchor(1) -> 5 -> 9
        selector.predecessor_codebook[1] = tp.tensor([2.0, 0.0, 0.0, 0.0])
        selector.successor_codebook[5] = tp.tensor([2.0, 0.0, 0.0, 0.0])
        selector.predecessor_codebook[5] = tp.tensor([0.0, 2.0, 0.0, 0.0])
        selector.successor_codebook[9] = tp.tensor([0.0, 2.0, 0.0, 0.0])

    # Unary logits slightly favor stuttering token 2 at both slots (+1.0 vs +0.5)
    base_logits = tp.zeros((2, vocab), dtype=tp.float32)
    base_logits[:, 2] = 1.0
    base_logits[0, 5] = 0.5
    base_logits[1, 9] = 0.5
    h = tp.ones((2, hidden), dtype=tp.float32)

    viterbi_path = selector.select_path(
        anchor_id=1, base_logits=base_logits, hidden_states=h, mode="viterbi"
    )
    greedy_path = selector.select_path(
        anchor_id=1, base_logits=base_logits, hidden_states=h, mode="greedy"
    )
    assert viterbi_path == (5, 9)
    assert greedy_path == (5, 9)


def _write_target_and_df2_draft(
    root: Path, *, with_df2_upgrades: bool = True
) -> tuple[Path, Path]:
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers

    target_dir = root / "target"
    draft_dir = root / "df2_draft"
    target_dir.mkdir(parents=True, exist_ok=True)
    draft_dir.mkdir(parents=True, exist_ok=True)

    vocab = {"<eos>": 0, **{chr(code): code - 31 for code in range(32, 127)}}
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<eos>"))
    tokenizer.add_special_tokens(["<eos>"])
    tokenizer.pre_tokenizer = pre_tokenizers.Split(
        pattern=Regex("(.)"), behavior="isolated"
    )
    tokenizer.decoder = decoders.Fuse()
    tokenizer.save(str(target_dir / "tokenizer.json"))
    (target_dir / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<eos>", "pad_token": None}), encoding="utf-8"
    )
    (target_dir / "chat_template.jinja").write_text(
        "{% for message in messages %}{{ message['content'] }}{% endfor %}",
        encoding="utf-8",
    )

    vocab_size, hidden, inter, heads, kv_heads, hd = 128, 64, 128, 4, 2, 16
    num_layers = 4
    (target_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "df2_target_demo",
                "architectures": ["DF2TargetDemoForCausalLM"],
                "vocab_size": vocab_size,
                "hidden_size": hidden,
                "intermediate_size": inter,
                "num_hidden_layers": num_layers,
                "num_attention_heads": heads,
                "num_key_value_heads": kv_heads,
                "head_dim": hd,
                "max_position_embeddings": 128,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "tie_word_embeddings": False,
            }
        ),
        encoding="utf-8",
    )

    tp.manual_seed(99)
    s = 0.05
    t_weights: dict[str, tp.Tensor] = {
        "model.embed_tokens.weight": tp.randn((vocab_size, hidden), dtype=tp.float32) * s,
        "model.norm.weight": tp.ones((hidden,), dtype=tp.float32),
        "lm_head.weight": tp.randn((vocab_size, hidden), dtype=tp.float32) * s,
    }
    t_weights["lm_head.weight"][0].zero_()
    for i in range(num_layers):
        p = f"model.layers.{i}"
        t_weights[f"{p}.input_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        t_weights[f"{p}.post_attention_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        t_weights[f"{p}.self_attn.q_proj.weight"] = tp.randn((heads * hd, hidden), dtype=tp.float32) * s
        t_weights[f"{p}.self_attn.k_proj.weight"] = tp.randn((kv_heads * hd, hidden), dtype=tp.float32) * s
        t_weights[f"{p}.self_attn.v_proj.weight"] = tp.randn((kv_heads * hd, hidden), dtype=tp.float32) * s
        t_weights[f"{p}.self_attn.o_proj.weight"] = tp.randn((hidden, heads * hd), dtype=tp.float32) * s
        t_weights[f"{p}.mlp.gate_proj.weight"] = tp.randn((inter, hidden), dtype=tp.float32) * s
        t_weights[f"{p}.mlp.up_proj.weight"] = tp.randn((inter, hidden), dtype=tp.float32) * s
        t_weights[f"{p}.mlp.down_proj.weight"] = tp.randn((hidden, inter), dtype=tp.float32) * s
    save(t_weights, str(target_dir / "model.safetensors"))

    # Write official HF-layout DFlash2DraftModel (or DFlashDraftModel) external draft checkpoint
    target_layer_ids = [0, 1, 3]
    conv_groups = 4  # hidden(64) / group_size(16)
    rank = 16
    draft_cfg = {
        "architectures": [
            "DFlash2DraftModel" if with_df2_upgrades else "DFlashDraftModel"
        ],
        "dflash_config": {
            "block_size": 8,
            "target_layer_ids": target_layer_ids,
            "mask_token_id": 1,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": rank if with_df2_upgrades else 0,
            "selector_top_k": 8,
        },
    }
    (draft_dir / "config.json").write_text(json.dumps(draft_cfg), encoding="utf-8")

    d_weights: dict[str, tp.Tensor] = {
        "fc.weight": tp.randn((hidden, len(target_layer_ids) * hidden), dtype=tp.float32) * s,
        "hidden_norm.weight": tp.ones((hidden,), dtype=tp.float32),
        "norm.weight": tp.ones((hidden,), dtype=tp.float32),
    }
    for i in range(2):
        p = f"layers.{i}"
        d_weights[f"{p}.input_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        d_weights[f"{p}.post_attention_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        d_weights[f"{p}.self_attn.q_proj.weight"] = tp.randn((heads * hd, hidden), dtype=tp.float32) * s
        d_weights[f"{p}.self_attn.k_proj.weight"] = tp.randn((kv_heads * hd, hidden), dtype=tp.float32) * s
        d_weights[f"{p}.self_attn.v_proj.weight"] = tp.randn((kv_heads * hd, hidden), dtype=tp.float32) * s
        d_weights[f"{p}.self_attn.o_proj.weight"] = tp.randn((hidden, heads * hd), dtype=tp.float32) * s
        d_weights[f"{p}.self_attn.q_norm.weight"] = tp.ones((hd,), dtype=tp.float32)
        d_weights[f"{p}.self_attn.k_norm.weight"] = tp.ones((hd,), dtype=tp.float32)
        d_weights[f"{p}.mlp.gate_proj.weight"] = tp.randn((inter, hidden), dtype=tp.float32) * s
        d_weights[f"{p}.mlp.up_proj.weight"] = tp.randn((inter, hidden), dtype=tp.float32) * s
        d_weights[f"{p}.mlp.down_proj.weight"] = tp.randn((hidden, inter), dtype=tp.float32) * s
        if with_df2_upgrades:
            base_k = tp.zeros((conv_groups, 2), dtype=tp.float32)
            base_k[:, 0] = 1.0
            d_weights[f"{p}.self_attn.attention_conv.base_kernel"] = base_k.clone()
            d_weights[f"{p}.self_attn.attention_conv.kernel_projection.weight"] = (
                tp.randn((conv_groups * 2, hidden), dtype=tp.float32) * s
            )
            d_weights[f"{p}.self_attn.attention_conv.kernel_projection.bias"] = (
                tp.zeros((conv_groups * 2,), dtype=tp.float32)
            )
            d_weights[f"{p}.mlp.mlp_conv.base_kernel"] = base_k.clone()
            d_weights[f"{p}.mlp.mlp_conv.kernel_projection.weight"] = (
                tp.randn((conv_groups * 2, hidden), dtype=tp.float32) * s
            )
            d_weights[f"{p}.mlp.mlp_conv.kernel_projection.bias"] = (
                tp.zeros((conv_groups * 2,), dtype=tp.float32)
            )

    if with_df2_upgrades:
        d_weights["candidate_selector.predecessor_codebook"] = (
            tp.randn((vocab_size, rank), dtype=tp.float32) * s
        )
        d_weights["candidate_selector.successor_codebook"] = (
            tp.randn((vocab_size, rank), dtype=tp.float32) * s
        )
        d_weights["candidate_selector.hidden_projection"] = (
            tp.randn((rank, hidden), dtype=tp.float32) * s
        )

    save(d_weights, str(draft_dir / "model.safetensors"))
    return target_dir, draft_dir


@pytest.mark.parametrize("with_df2_upgrades", [True, False])
def test_day0_df2_and_df1_match_greedy_cpu(
    tmp_path: Path, with_df2_upgrades: bool
) -> None:
    """CPU E2E: Day-0 ManifestModel loads both DFlash-2 (DF2) and DFlash-1 and matches greedy."""

    target_dir, draft_dir = _write_target_and_df2_draft(
        tmp_path / ("df2" if with_df2_upgrades else "df1"),
        with_df2_upgrades=with_df2_upgrades,
    )
    common = dict(
        model_path=target_dir,
        device="cpu",
        dtype="bfloat16",
        page_size=16,
        max_cache_tokens=128,
        max_model_len=128,
        max_num_sequences=2,
        max_num_batched_tokens=64,
        prefill_chunk_size=64,
        enable_cuda_graph=False,
        use_triton=False,
    )
    base_tokens = Engine(
        EngineConfig(**common, speculative_mode="off")
    ).generate_chat(["hello df2"], max_new_tokens=8)[0].token_ids

    df2_engine = Engine(
        EngineConfig(
            **common,
            speculative_mode="mtp",
            speculative_model_path=draft_dir,
            num_speculative_tokens=5,
        )
    )
    assert isinstance(df2_engine.model.mtp, DFlash2BlockPredictor)
    assert df2_engine.model.mtp.has_dynamic_conv is with_df2_upgrades
    assert (df2_engine.model.mtp.candidate_selector is not None) is with_df2_upgrades
    assert df2_engine.model.mtp.aux_layer_indices == (0, 1, 3)

    spec_tokens = df2_engine.generate_chat(["hello df2"], max_new_tokens=8)[0].token_ids
    assert spec_tokens == base_tokens
    assert df2_engine.metrics.snapshot()["speculative_draft_attempts"] > 0


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA GPU not available")
def test_day0_df2_gpu_cuda_graph_matches_greedy(tmp_path: Path) -> None:
    """RTX 3090 GPU E2E: Day-0 ManifestModel + CUDA Graph + DFlash-2 (DF2) matches greedy."""

    target_dir, draft_dir = _write_target_and_df2_draft(
        tmp_path / "df2_gpu", with_df2_upgrades=True
    )
    common = dict(
        model_path=target_dir,
        device="cuda",
        dtype="bfloat16",
        page_size=16,
        max_cache_tokens=128,
        max_model_len=128,
        max_num_sequences=2,
        max_num_batched_tokens=64,
        prefill_chunk_size=64,
        enable_cuda_graph=True,
        cuda_graph_batch_sizes=(1, 2),
        gpu_memory_utilization=0.2,
        min_runtime_memory_bytes=64 * 1024**2,
    )
    base = Engine(EngineConfig(**common, speculative_mode="off"))
    base_tokens = base.generate_chat(["hello df2 gpu"], max_new_tokens=8)[0].token_ids
    del base
    gc.collect()
    tp.cuda.empty_cache()

    df2_engine = Engine(
        EngineConfig(
            **common,
            speculative_mode="mtp",
            speculative_model_path=draft_dir,
            num_speculative_tokens=5,
        )
    )
    try:
        assert isinstance(df2_engine.model.mtp, DFlash2BlockPredictor)
        spec_tokens = df2_engine.generate_chat(["hello df2 gpu"], max_new_tokens=8)[
            0
        ].token_ids
        assert spec_tokens == base_tokens
        assert df2_engine.metrics.snapshot()["speculative_draft_attempts"] > 0
    finally:
        del df2_engine
        gc.collect()
        tp.cuda.empty_cache()
