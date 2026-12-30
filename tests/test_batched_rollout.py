# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Unit and live RTX 3090 tests for megainfer.runtime.batch_rollout."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from mega_models.llm import RotaryCache
import pytest
import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F

from megainfer.runtime.batch_rollout import (
    BatchRolloutConfig,
    BatchRolloutStats,
    StageGraphDecodeRunner,
    append_jsonl_chunk,
    load_resumed_jsonl,
    run_batched_rollout,
)


# ---------------------------------------------------------------------------
# Minimal Pure-TensorPlay Hybrid GQA + GDN CausalLM Test Fixture
# ---------------------------------------------------------------------------


@dataclass
class _TinyConfig:
    vocab_size: int = 32
    hidden_size: int = 64
    intermediate_size: int = 128
    num_heads: int = 4
    num_kv_heads: int = 2
    head_dim: int = 16
    num_key_heads: int = 2
    num_value_heads: int = 4
    key_head_dim: int = 16
    value_head_dim: int = 16
    conv_kernel_dim: int = 4
    num_loops: int = 1
    embedding_multiplier: float = 1.0
    max_position_embeddings: int = 256
    rope_theta: float = 10000.0


@dataclass
class _TwoStagePlacement:
    num_stages: int
    boundaries: tuple[int, ...]
    input_device: str
    output_device: str


class _TinyGQAAttention(nn.Module):
    def __init__(self, cfg: _TinyConfig, *, device: str, dtype: Any) -> None:
        super().__init__()
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.use_rope = True
        self.attn_output_gate = False
        self.sinks = None
        self.sliding_window = 0
        self.q_proj = nn.Linear(
            cfg.hidden_size, cfg.num_heads * cfg.head_dim, bias=False, device=device, dtype=dtype
        )
        self.k_proj = nn.Linear(
            cfg.hidden_size,
            cfg.num_kv_heads * cfg.head_dim,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.v_proj = nn.Linear(
            cfg.hidden_size,
            cfg.num_kv_heads * cfg.head_dim,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.o_proj = nn.Linear(
            cfg.num_heads * cfg.head_dim, cfg.hidden_size, bias=False, device=device, dtype=dtype
        )
        self.q_norm = nn.RMSNorm(cfg.head_dim, eps=1e-6, device=device, dtype=dtype)
        self.k_norm = nn.RMSNorm(cfg.head_dim, eps=1e-6, device=device, dtype=dtype)

    def forward(
        self,
        hidden: tp.Tensor,
        rot: RotaryCache,
        position_ids: tp.Tensor,
        attention_mask: tp.Tensor,
        past_key_value: tuple[tp.Tensor, tp.Tensor] | None = None,
        use_cache: bool = True,
    ) -> tuple[tp.Tensor, tuple[tp.Tensor, tp.Tensor] | None]:
        bsz, seq_len, _ = hidden.shape
        q = self.q_norm(self.q_proj(hidden).reshape(bsz, seq_len, self.num_heads, self.head_dim))
        k = self.k_norm(
            self.k_proj(hidden).reshape(bsz, seq_len, self.num_kv_heads, self.head_dim)
        )
        v = self.v_proj(hidden).reshape(bsz, seq_len, self.num_kv_heads, self.head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q = rot.apply(q, position_ids)
        k = rot.apply(k, position_ids)

        if past_key_value is not None:
            k = tp.cat((past_key_value[0], k), dim=2)
            v = tp.cat((past_key_value[1], v), dim=2)

        kv_len = int(k.shape[2])
        key_valid = attention_mask[:, :kv_len].to(q.dtype).reshape(bsz, 1, 1, kv_len)
        mask = (1.0 - key_valid) * -1e4
        if seq_len > 1:
            q_idx = tp.arange(seq_len, device=hidden.device).reshape(1, 1, seq_len, 1)
            k_idx = tp.arange(kv_len, device=hidden.device).reshape(1, 1, 1, kv_len)
            past_len = kv_len - seq_len
            causal_disallowed = (k_idx > (past_len + q_idx)).to(q.dtype) * -1e4
            mask = mask + causal_disallowed

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=False, enable_gqa=True
        )
        out = self.o_proj(out.transpose(1, 2).reshape(bsz, seq_len, -1))
        return out, ((k, v) if use_cache else None)


class _TinyGDNLinearAttn(nn.Module):
    def __init__(self, cfg: _TinyConfig, *, device: str, dtype: Any) -> None:
        super().__init__()
        self.num_key_heads = cfg.num_key_heads
        self.num_value_heads = cfg.num_value_heads
        self.key_head_dim = cfg.key_head_dim
        self.value_head_dim = cfg.value_head_dim
        self.key_width = cfg.num_key_heads * cfg.key_head_dim
        self.value_width = cfg.num_value_heads * cfg.value_head_dim
        self.conv_dim = self.key_width * 2 + self.value_width
        self.conv_kernel_dim = cfg.conv_kernel_dim
        self.scale = float(cfg.key_head_dim**-0.5)
        self.eps = 1e-6
        self.output_gate_type = "silu"

        self.in_proj_qkv = nn.Linear(
            cfg.hidden_size, self.conv_dim, bias=False, device=device, dtype=dtype
        )
        self.in_proj_z = nn.Linear(
            cfg.hidden_size, self.value_width, bias=False, device=device, dtype=dtype
        )
        self.in_proj_b = nn.Linear(
            cfg.hidden_size, cfg.num_value_heads, bias=False, device=device, dtype=dtype
        )
        self.in_proj_a = nn.Linear(
            cfg.hidden_size, cfg.num_value_heads, bias=False, device=device, dtype=dtype
        )
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            kernel_size=cfg.conv_kernel_dim,
            groups=self.conv_dim,
            bias=True,
            device=device,
            dtype=dtype,
        )
        self.A_log = nn.Parameter(tp.zeros((cfg.num_value_heads,), device=device, dtype=dtype))
        self.dt_bias = nn.Parameter(tp.ones((cfg.num_value_heads,), device=device, dtype=dtype))
        self.norm = nn.RMSNorm(cfg.value_head_dim, eps=1e-6, device=device, dtype=dtype)
        self.out_proj = nn.Linear(
            self.value_width, cfg.hidden_size, bias=False, device=device, dtype=dtype
        )

    def forward(
        self,
        hidden: tp.Tensor,
        attention_mask: tp.Tensor,
        past_key_value: tuple[tp.Tensor, tp.Tensor] | None = None,
        use_cache: bool = True,
    ) -> tuple[tp.Tensor, tuple[tp.Tensor, tp.Tensor] | None]:
        bsz, seq_len, _ = hidden.shape
        if past_key_value is None:
            conv_state = tp.zeros(
                (bsz, self.conv_dim, self.conv_kernel_dim - 1),
                dtype=hidden.dtype,
                device=hidden.device,
            )
            rec_state = tp.zeros(
                (bsz, self.num_value_heads, self.key_head_dim, self.value_head_dim),
                dtype=tp.float32,
                device=hidden.device,
            )
        else:
            conv_state = past_key_value[0].clone()
            rec_state = past_key_value[1].to(tp.float32).clone()

        mask_tail = attention_mask[:, -seq_len:]
        outputs: list[tp.Tensor] = []
        for t in range(seq_len):
            h_t = hidden[:, t : t + 1, :]
            m_t = mask_tail[:, t : t + 1]
            mixed_qkv = self.in_proj_qkv(h_t)
            z = self.in_proj_z(h_t)
            b = self.in_proj_b(h_t)
            a = self.in_proj_a(h_t)
            conv_out = F.gdn_conv1d_silu_step(
                conv_state, mixed_qkv, self.conv1d.weight, self.conv1d.bias, m_t
            )
            q, k, v = conv_out.squeeze(1).split(
                (self.key_width, self.key_width, self.value_width), dim=-1
            )
            gated = F.gdn_decode_step(
                q.reshape(bsz, self.num_key_heads, self.key_head_dim),
                k.reshape(bsz, self.num_key_heads, self.key_head_dim),
                v.reshape(bsz, self.num_value_heads, self.value_head_dim),
                a.reshape(bsz, self.num_value_heads),
                b.reshape(bsz, self.num_value_heads),
                self.A_log,
                self.dt_bias,
                rec_state,
                self.norm.weight,
                z.reshape(bsz, self.num_value_heads, self.value_head_dim),
                m_t,
                scale=self.scale,
                eps=self.eps,
                output_gate_sigmoid=False,
            )
            outputs.append(self.out_proj(gated.reshape(bsz, 1, self.value_width)))

        out = tp.cat(outputs, dim=1) if len(outputs) > 1 else outputs[0]
        return out, ((conv_state, rec_state) if use_cache else None)


class _TinyMLP(nn.Module):
    def __init__(self, cfg: _TinyConfig, *, device: str, dtype: Any) -> None:
        super().__init__()
        self.up = nn.Linear(
            cfg.hidden_size, cfg.intermediate_size, bias=False, device=device, dtype=dtype
        )
        self.down = nn.Linear(
            cfg.intermediate_size, cfg.hidden_size, bias=False, device=device, dtype=dtype
        )

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        return self.down(F.silu(self.up(x)))


class _TinyHybridLayer(nn.Module):
    def __init__(self, cfg: _TinyConfig, *, is_gdn: bool, device: str, dtype: Any) -> None:
        super().__init__()
        self.is_gdn = bool(is_gdn)
        self.residual_multiplier = 1.0
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=1e-6, device=device, dtype=dtype)
        self.post_attention_layernorm = nn.RMSNorm(
            cfg.hidden_size, eps=1e-6, device=device, dtype=dtype
        )
        if self.is_gdn:
            self.linear_attn = _TinyGDNLinearAttn(cfg, device=device, dtype=dtype)
            self.self_attn = None
        else:
            self.self_attn = _TinyGQAAttention(cfg, device=device, dtype=dtype)
            self.linear_attn = None
        self.mlp = _TinyMLP(cfg, device=device, dtype=dtype)

    def forward(
        self,
        hidden: tp.Tensor,
        rot: RotaryCache,
        position_ids: tp.Tensor,
        attention_mask: tp.Tensor,
        past_key_value: tuple[tp.Tensor, tp.Tensor] | None = None,
        use_cache: bool = True,
    ) -> tuple[tp.Tensor, tuple[tp.Tensor, tp.Tensor] | None]:
        residual = hidden
        normed = self.input_layernorm(hidden)
        if self.is_gdn:
            assert self.linear_attn is not None
            attn_out, present = self.linear_attn(
                normed, attention_mask, past_key_value=past_key_value, use_cache=use_cache
            )
        else:
            assert self.self_attn is not None
            attn_out, present = self.self_attn(
                normed,
                rot,
                position_ids,
                attention_mask,
                past_key_value=past_key_value,
                use_cache=use_cache,
            )
        hidden = residual + attn_out
        residual = hidden
        hidden = self.mlp(self.post_attention_layernorm(hidden))
        return residual + hidden, present


class _TinyHybridCausalLM(nn.Module):
    def __init__(
        self,
        cfg: _TinyConfig,
        *,
        layer_types: tuple[bool, ...] = (True, False, True, False),
        device: str = "cpu",
        dtype: Any = tp.float32,
        two_stage_split: int | None = None,
    ) -> None:
        super().__init__()
        self.config = cfg
        self.dtype = dtype
        self.cp_group = None
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, device=device, dtype=dtype)
        self.layers = nn.ModuleList(
            [_TinyHybridLayer(cfg, is_gdn=gdn, device=device, dtype=dtype) for gdn in layer_types]
        )
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=1e-6, device=device, dtype=dtype)
        self.lm_head = nn.Linear(
            cfg.hidden_size, cfg.vocab_size, bias=False, device=device, dtype=dtype
        )
        self.rotary = RotaryCache(cfg, device=device)
        if two_stage_split is not None:
            self.stage_placement = _TwoStagePlacement(
                num_stages=2,
                boundaries=(int(two_stage_split),),
                input_device=device,
                output_device=device,
            )
            self._rotary_by_device = {str(device): self.rotary}
        else:
            self.stage_placement = None

    def _project_logits(self, hidden: tp.Tensor) -> tp.Tensor:
        return self.lm_head(hidden)

    def forward(
        self,
        input_ids: tp.Tensor,
        *,
        attention_mask: tp.Tensor,
        position_ids: tp.Tensor,
        past_key_values: list[Any] | None = None,
        use_cache: bool = True,
    ) -> tuple[tp.Tensor, list[Any]]:
        hidden = self.embed_tokens(input_ids)
        next_pkv: list[Any] = []
        for idx, layer in enumerate(self.layers):
            past = past_key_values[idx] if past_key_values is not None else None
            hidden, present = layer(
                hidden,
                self.rotary,
                position_ids,
                attention_mask,
                past_key_value=past,
                use_cache=use_cache,
            )
            next_pkv.append(present)
        logits = self._project_logits(self.norm(hidden))
        return logits, next_pkv


def _eager_greedy_reference(
    model: _TinyHybridCausalLM,
    prompt_ids: list[int],
    *,
    device: str,
    eos_ids: frozenset[int],
    max_new_tokens: int,
) -> tuple[list[int], list[float], int]:
    """Exact single-sequence eager greedy autoregressive reference."""
    model.eval()
    with tp.no_grad():
        inp = tp.tensor([prompt_ids], dtype=tp.long, device=device)
        amask = tp.ones((1, len(prompt_ids)), dtype=tp.long, device=device)
        pos = tp.arange(len(prompt_ids), dtype=tp.long, device=device).unsqueeze(0)
        pkv = None
        gens: list[int] = []
        lps: list[float] = []
        reason = 1
        cur_p = len(prompt_ids)
        for step in range(max_new_tokens):
            logits, pkv = model(
                inp,
                attention_mask=amask,
                position_ids=(pos if step == 0 else tp.tensor([[cur_p]], dtype=tp.long, device=device)),
                past_key_values=pkv,
                use_cache=True,
            )
            last_f = logits[:, -1, :].to(tp.float32)
            lse = tp.logsumexp(last_f, dim=-1)
            tok = int(tp.argmax(last_f, dim=-1).item())
            lp = float((last_f[0, tok] - lse[0]).item())
            if tok in eos_ids:
                reason = 0
                break
            gens.append(tok)
            lps.append(lp)
            if len(gens) >= max_new_tokens:
                reason = 1
                break
            inp = tp.tensor([[tok]], dtype=tp.long, device=device)
            amask = tp.cat((amask, tp.ones((1, 1), dtype=tp.long, device=device)), dim=1)
            if step > 0:
                cur_p += 1
        return gens, lps, reason


class _FixedLogitsModel(nn.Module):
    """Generic non-static-KV model for testing eager fallback & EOS guard logic."""

    def __init__(self, script_tokens: list[int], vocab_size: int = 16, device: str = "cpu") -> None:
        super().__init__()
        self.script_tokens = list(script_tokens)
        self.vocab_size = int(vocab_size)
        self.device = device
        self.step_by_prompt = 0

    def forward(
        self,
        input_ids: tp.Tensor,
        *,
        attention_mask: tp.Tensor,
        position_ids: tp.Tensor,
        past_key_values: Any = None,
        use_cache: bool = True,
    ) -> tuple[tp.Tensor, list[Any]]:
        del attention_mask, position_ids, use_cache
        bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        step = 0 if past_key_values is None else int(past_key_values[0])
        logits = tp.full((bsz, seq_len, self.vocab_size), -2.0, dtype=tp.float32, device=self.device)
        target = self.script_tokens[min(step, len(self.script_tokens) - 1)]
        logits[:, -1, target] = 10.0
        # Secondary fallback token if EOS is masked out by the think guard
        fallback = (target + 1) % self.vocab_size
        logits[:, -1, fallback] = 5.0
        return logits, [step + 1]


# ---------------------------------------------------------------------------
# Unit Tests (CPU)
# ---------------------------------------------------------------------------


def test_batch_rollout_config_validation_and_architecture_hygiene() -> None:
    cfg = BatchRolloutConfig(
        device=tp.device("cpu"),  # type: ignore[arg-type]
        eos_ids=[1, 2],  # type: ignore[arg-type]
        think_close_ids=[3],  # type: ignore[arg-type]
        eos_strs=["<|im_end|>"],  # type: ignore[arg-type]
        resume_jsonl_path="tmp/resume.jsonl",
    )
    assert cfg.device == "cpu"
    assert cfg.eos_ids == frozenset({1, 2})
    assert cfg.think_close_ids == frozenset({3})
    assert cfg.eos_strs == ("<|im_end|>",)
    assert isinstance(cfg.resume_jsonl_path, Path)

    with pytest.raises(ValueError, match="batch_size"):
        BatchRolloutConfig(batch_size=0)
    with pytest.raises(ValueError, match="top_p"):
        BatchRolloutConfig(top_p=1.5)
    with pytest.raises(ValueError, match="eos_check_stride"):
        BatchRolloutConfig(eos_check_stride=0)

    # Architecture hygiene: zero forbidden imports or hardcoded CUDA graph calls.
    src_path = (
        Path(__file__).resolve().parents[1] / "src" / "megainfer" / "runtime" / "batch_rollout.py"
    )
    text = src_path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(src_path))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".", 1)[0])
    forbidden = {"megatrain", "megarl", "megainfer_recipes", "triton", "torch"}
    assert not (imports & forbidden), f"Forbidden imports in batch_rollout.py: {imports & forbidden}"
    assert "CUDA" + "Graph" not in text


def test_static_kv_gqa_gdn_exact_match_cpu_and_continuous_refill() -> None:
    tp.manual_seed(101)
    cfg = _TinyConfig()
    model = _TinyHybridCausalLM(cfg, layer_types=(True, False, True, False), device="cpu")
    eos_ids = frozenset({0})

    items = [
        {
            "prompt_id": f"p_{i:02d}",
            "prompt_token_ids": [((i * 3 + j) % (cfg.vocab_size - 1)) + 1 for j in range(2 + (i % 6))],
            "max_new_tokens": 5 + (i % 4),
            "meta_tag": f"tag_{i}",
        }
        for i in range(10)
    ]

    r_cfg = BatchRolloutConfig(
        device="cpu",
        eos_ids=eos_ids,
        pad_id=0,
        max_new_tokens=9,
        temperature=0.0,
        batch_size=4,
        eos_check_stride=3,
        refill_threshold=1,
        use_accel_graph=False,
        verbose=False,
    )
    records, stats = run_batched_rollout(model, items, r_cfg)

    assert isinstance(stats, BatchRolloutStats)
    assert stats.used_static_kv is True
    assert stats.total_items == 10
    assert stats.generated_items == 10
    assert stats.continuous_refills >= 3
    assert [r["prompt_id"] for r in records] == [it["prompt_id"] for it in items]

    for it, rec in zip(items, records, strict=True):
        ref_toks, ref_lps, ref_reason = _eager_greedy_reference(
            model,
            it["prompt_token_ids"],
            device="cpu",
            eos_ids=eos_ids,
            max_new_tokens=it["max_new_tokens"],
        )
        assert rec["token_ids"] == ref_toks, f"token mismatch on {it['prompt_id']}"
        assert rec["finish_reason"] == ref_reason
        assert rec["meta_tag"] == it["meta_tag"]
        assert len(rec["old_logprobs"]) == len(ref_lps)
        for got_lp, exp_lp in zip(rec["old_logprobs"], ref_lps, strict=True):
            assert abs(got_lp - exp_lp) < 1e-3


def test_two_stage_dual_microbatch_ping_pong_exact_match() -> None:
    tp.manual_seed(202)
    cfg = _TinyConfig()
    model = _TinyHybridCausalLM(
        cfg,
        layer_types=(True, False, True, False),
        device="cpu",
        two_stage_split=2,
    )
    eos_ids = frozenset({0})
    items = [
        {
            "prompt_id": f"dual_{i:02d}",
            "prompt_token_ids": [((i * 5 + j) % (cfg.vocab_size - 1)) + 1 for j in range(3 + (i % 5))],
            "max_new_tokens": 6 + (i % 3),
        }
        for i in range(12)
    ]

    r_cfg = BatchRolloutConfig(
        device="cpu",
        eos_ids=eos_ids,
        pad_id=0,
        max_new_tokens=9,
        temperature=0.0,
        batch_size=6,
        eos_check_stride=3,
        dual_microbatch=True,
        refill_threshold=1,
        use_accel_graph=False,
        verbose=False,
    )
    records, stats = run_batched_rollout(model, items, r_cfg)

    assert stats.used_static_kv is True
    assert stats.dual_mb_steps > 0
    assert stats.continuous_refills >= 3
    assert [r["prompt_id"] for r in records] == [it["prompt_id"] for it in items]

    for it, rec in zip(items, records, strict=True):
        ref_toks, ref_lps, ref_reason = _eager_greedy_reference(
            model,
            it["prompt_token_ids"],
            device="cpu",
            eos_ids=eos_ids,
            max_new_tokens=it["max_new_tokens"],
        )
        assert rec["token_ids"] == ref_toks
        assert rec["finish_reason"] == ref_reason
        for got_lp, exp_lp in zip(rec["old_logprobs"], ref_lps, strict=True):
            assert abs(got_lp - exp_lp) < 1e-3


@pytest.mark.parametrize(
    ("dual_microbatch", "b_total"),
    [
        (False, 1),
        (False, 2),
        (False, 4),
        (True, 1),
        (True, 2),
    ],
)
def test_two_stage_split_always_uses_stage_runners_without_dual_mb(
    monkeypatch: pytest.MonkeyPatch,
    dual_microbatch: bool,
    b_total: int,
) -> None:
    """2-stage split models must ALWAYS use (r0, r1) even if dual_microbatch=False or b_total<4."""
    tp.manual_seed(209 + b_total)
    cfg = _TinyConfig()
    model = _TinyHybridCausalLM(
        cfg,
        layer_types=(True, False, True, False),
        device="cpu",
        two_stage_split=2,
    )
    eos_ids = frozenset({0})
    items = [
        {
            "prompt_id": f"split_{b_total}_{i:02d}",
            "prompt_token_ids": [((i * 3 + j) % (cfg.vocab_size - 1)) + 1 for j in range(3 + i)],
            "max_new_tokens": 5 + (i % 3),
        }
        for i in range(b_total)
    ]

    seen_runners: list[tuple[int, int, bool, bool]] = []
    orig_init = StageGraphDecodeRunner.__init__

    def _recording_init(self: Any, *args: Any, **kwargs: Any) -> None:
        seen_runners.append(
            (
                int(kwargs["start_layer"]),
                int(kwargs["end_layer"]),
                bool(kwargs["run_embed"]),
                bool(kwargs["run_head"]),
            )
        )
        orig_init(self, *args, **kwargs)

    monkeypatch.setattr(StageGraphDecodeRunner, "__init__", _recording_init)

    r_cfg = BatchRolloutConfig(
        device="cpu",
        eos_ids=eos_ids,
        pad_id=0,
        max_new_tokens=8,
        temperature=0.0,
        batch_size=b_total,
        eos_check_stride=3,
        dual_microbatch=dual_microbatch,
        use_accel_graph=False,
        verbose=False,
    )
    records, stats = run_batched_rollout(model, items, r_cfg)

    assert stats.used_static_kv is True
    assert stats.dual_mb_steps == 0
    # Strictly (stage0 [0..2], stage1 [2..4]) — NEVER full single-device runner (0..4, True, True)!
    assert seen_runners == [(0, 2, True, False), (2, 4, False, True)]
    assert [r["prompt_id"] for r in records] == [it["prompt_id"] for it in items]

    for it, rec in zip(items, records, strict=True):
        ref_toks, ref_lps, ref_reason = _eager_greedy_reference(
            model,
            it["prompt_token_ids"],
            device="cpu",
            eos_ids=eos_ids,
            max_new_tokens=it["max_new_tokens"],
        )
        assert rec["token_ids"] == ref_toks
        assert rec["finish_reason"] == ref_reason
        for got_lp, exp_lp in zip(rec["old_logprobs"], ref_lps, strict=True):
            assert abs(got_lp - exp_lp) < 1e-3


def test_resumable_jsonl_fsync_and_crash_recovery(tmp_path: Path) -> None:
    tp.manual_seed(303)
    cfg = _TinyConfig()
    model = _TinyHybridCausalLM(cfg, layer_types=(False, False), device="cpu")
    resume_file = tmp_path / "rollout_resume.jsonl"

    items = [
        {"prompt_id": f"res_{i:02d}", "prompt_token_ids": [1, 2 + (i % 7), 3]}
        for i in range(8)
    ]

    # Pre-populate 4 completed rows plus a simulated torn crash line.
    pre_rows = [
        {
            "prompt_id": f"res_{i:02d}",
            "prompt_token_ids": items[i]["prompt_token_ids"],
            "token_ids": [11, 12],
            "old_logprobs": [-0.5, -0.4],
            "finish_reason": 0,
            "opened_think": False,
            "text": "cached",
        }
        for i in (0, 2, 5, 7)
    ]
    append_jsonl_chunk(resume_file, pre_rows)
    with open(resume_file, "a", encoding="utf-8") as fh:
        fh.write('{"prompt_id": "corrupt_partial"\n')

    loaded_pre = load_resumed_jsonl(resume_file)
    assert set(loaded_pre) == {"res_00", "res_02", "res_05", "res_07"}

    r_cfg = BatchRolloutConfig(
        device="cpu",
        eos_ids=frozenset({0}),
        pad_id=0,
        max_new_tokens=5,
        temperature=0.0,
        batch_size=4,
        eos_check_stride=2,
        resume_jsonl_path=resume_file,
        use_accel_graph=False,
        verbose=False,
    )
    records, stats = run_batched_rollout(model, items, r_cfg)
    assert stats.total_items == 8
    assert stats.resumed_count == 4
    assert stats.generated_items == 4
    assert [r["prompt_id"] for r in records] == [it["prompt_id"] for it in items]
    for idx in (0, 2, 5, 7):
        assert records[idx]["text"] == "cached"
    for idx in (1, 3, 4, 6):
        assert len(records[idx]["token_ids"]) > 0

    # Re-running with the populated resume file skips all 8 items immediately.
    records2, stats2 = run_batched_rollout(model, items, r_cfg)
    assert stats2.resumed_count == 8
    assert stats2.generated_items == 0
    assert [r["token_ids"] for r in records2] == [r["token_ids"] for r in records]


def test_eos_guard_until_think_close_and_visible_tokens() -> None:
    # Model tries to emit EOS (2) at steps 0, 1, then </think> (3) at step 2,
    # then EOS (2) at steps 3, 4, 5. The guard must suppress EOS until </think> + 2 visible tokens!
    model = _FixedLogitsModel([2, 2, 3, 2, 2, 2], vocab_size=12, device="cpu")
    items = [
        {"prompt_id": "guard_0", "prompt_token_ids": [1, 4], "opened_think": True},
        {"prompt_id": "noguard_1", "prompt_token_ids": [1, 4], "opened_think": False},
    ]
    r_cfg = BatchRolloutConfig(
        device="cpu",
        eos_ids=frozenset({2}),
        pad_id=0,
        think_close_ids=frozenset({3}),
        max_new_tokens=8,
        temperature=0.0,
        batch_size=2,
        min_visible_tokens_after_think=2,
        verbose=False,
    )
    records, stats = run_batched_rollout(model, items, r_cfg)
    assert stats.used_static_kv is False
    # Prompt 1 (opened_think=False) immediately hits EOS (2) at step 0 -> empty completion, finish_reason=0
    assert records[1]["token_ids"] == []
    assert records[1]["finish_reason"] == 0
    # Prompt 0 (opened_think=True) blocks EOS at steps 0,1 -> emits fallback 3 (</think>) at step 0,
    # then blocks EOS at steps 1,2 -> emits 2 visible tokens, then permits EOS at step 3!
    assert 3 in records[0]["token_ids"]
    tc_idx = records[0]["token_ids"].index(3)
    assert len(records[0]["token_ids"]) - (tc_idx + 1) >= 2
    assert records[0]["finish_reason"] == 0


def test_oom_batch_ladder_fallback_and_callbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    tp.manual_seed(404)
    cfg = _TinyConfig()
    model = _TinyHybridCausalLM(cfg, layer_types=(False, False), device="cpu")

    orig_init = StageGraphDecodeRunner.__init__
    oom_state = {"tripped": False}

    def _flaky_init(self: Any, *args: Any, **kwargs: Any) -> None:
        if not oom_state["tripped"] and int(kwargs.get("bsz", 0)) >= 8:
            oom_state["tripped"] = True
            raise RuntimeError("CUDA out of memory while allocating static KV buffers")
        orig_init(self, *args, **kwargs)

    monkeypatch.setattr(StageGraphDecodeRunner, "__init__", _flaky_init)

    waves: list[int] = []
    wd_events: list[tuple[int, int]] = []

    class _MockDecision:
        def check_or_raise(self) -> None:
            return None

    class _MockWatchdog:
        def __init__(self) -> None:
            self.forecast_emitted = False

        def emit_forecast(self) -> None:
            self.forecast_emitted = True

        def record_batch(self, **kwargs: Any) -> _MockDecision:
            wd_events.append((int(kwargs["batch_idx"]), int(kwargs["batch_samples"])))
            return _MockDecision()

    wd = _MockWatchdog()
    items = [{"prompt_id": f"oom_{i}", "prompt_token_ids": [1, 2 + (i % 5)]} for i in range(8)]
    r_cfg = BatchRolloutConfig(
        device="cpu",
        eos_ids=frozenset({0}),
        pad_id=0,
        max_new_tokens=4,
        temperature=0.0,
        batch_size=8,
        eos_check_stride=2,
        callback_chunk_size=4,
        refill_threshold=2,
        use_accel_graph=False,
        verbose=False,
    )
    records, stats = run_batched_rollout(
        model,
        items,
        r_cfg,
        on_wave_done=lambda **kw: waves.append(len(kw["wave_rows"])),
        watchdog=wd,
    )
    assert stats.oom_fallbacks == 1
    assert stats.final_batch_size == 4
    assert len(records) == 8
    assert sum(waves) == 8
    assert wd.forecast_emitted is True
    assert sum(n for _, n in wd_events) == 8


# ---------------------------------------------------------------------------
# Live RTX 3090 CUDA Accelerator Graph Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required for live graph rollout tests")
@pytest.mark.parametrize("dtype", [tp.float32, tp.bfloat16])
def test_live_cuda_accelerator_graph_equivalence_refill_and_zero_recapture(
    tmp_path: Path, dtype: Any
) -> None:
    tp.manual_seed(505)
    cfg = _TinyConfig()
    model = _TinyHybridCausalLM(
        cfg,
        layer_types=(True, False, True, False),
        device="cuda:0",
        dtype=dtype,
    )
    eos_ids = frozenset({0})
    resume_path = tmp_path / f"live_cuda_{dtype}.jsonl"

    items = [
        {
            "prompt_id": f"gpu_{i:02d}",
            "prompt_token_ids": [
                ((i * 7 + j) % (cfg.vocab_size - 1)) + 1 for j in range(3 + (i % 8))
            ],
            "max_new_tokens": 6 + (i % 5),
        }
        for i in range(12)
    ]

    r_cfg = BatchRolloutConfig(
        device="cuda:0",
        eos_ids=eos_ids,
        pad_id=0,
        max_new_tokens=11,
        temperature=0.0,
        batch_size=4,
        eos_check_stride=4,
        refill_threshold=1,
        use_accel_graph=True,
        resume_jsonl_path=resume_path,
        verbose=False,
    )
    records, stats = run_batched_rollout(model, items, r_cfg)

    assert stats.used_static_kv is True
    # Captured ONCE at startup; ZERO graph re-capture across all continuous slot refills!
    assert stats.graph_captures == 1
    assert stats.graph_replays > 0
    assert stats.continuous_refills >= 3
    assert stats.rollout_eff_tps > 0.0
    assert [r["prompt_id"] for r in records] == [it["prompt_id"] for it in items]

    lp_tol = 2e-2 if dtype == tp.bfloat16 else 1e-3
    for it, rec in zip(items, records, strict=True):
        ref_toks, ref_lps, ref_reason = _eager_greedy_reference(
            model,
            it["prompt_token_ids"],
            device="cuda:0",
            eos_ids=eos_ids,
            max_new_tokens=it["max_new_tokens"],
        )
        assert rec["token_ids"] == ref_toks, f"CUDA token mismatch on {it['prompt_id']} ({dtype})"
        assert rec["finish_reason"] == ref_reason
        for got_lp, exp_lp in zip(rec["old_logprobs"], ref_lps, strict=True):
            assert abs(got_lp - exp_lp) < lp_tol

    # Atomic JSONL persistence + zero-work resume check.
    persisted = [json.loads(ln) for ln in resume_path.read_text(encoding="utf-8").splitlines() if ln]
    assert len(persisted) == 12
    records2, stats2 = run_batched_rollout(model, items, r_cfg)
    assert stats2.resumed_count == 12
    assert stats2.generated_items == 0
    assert stats2.graph_captures == 0
    assert [r["token_ids"] for r in records2] == [r["token_ids"] for r in records]


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required for 2-stage live graph test")
def test_live_cuda_two_stage_dual_microbatch_graph_zero_recapture() -> None:
    tp.manual_seed(606)
    cfg = _TinyConfig()
    model = _TinyHybridCausalLM(
        cfg,
        layer_types=(True, False, True, False),
        device="cuda:0",
        dtype=tp.bfloat16,
        two_stage_split=2,
    )
    eos_ids = frozenset({0})
    items = [
        {
            "prompt_id": f"dual_gpu_{i:02d}",
            "prompt_token_ids": [
                ((i * 5 + j) % (cfg.vocab_size - 1)) + 1 for j in range(3 + (i % 6))
            ],
            "max_new_tokens": 5 + (i % 4),
        }
        for i in range(16)
    ]

    r_cfg = BatchRolloutConfig(
        device="cuda:0",
        eos_ids=eos_ids,
        pad_id=0,
        max_new_tokens=9,
        temperature=0.0,
        batch_size=8,
        eos_check_stride=4,
        dual_microbatch=True,
        refill_threshold=1,
        use_accel_graph=True,
        verbose=False,
    )
    records, stats = run_batched_rollout(model, items, r_cfg)

    assert stats.used_static_kv is True
    # 2 stages x 2 microbatches captured ONCE -> exactly 4 graph captures, zero re-captures!
    assert stats.graph_captures == 4
    assert stats.graph_replays > 0
    assert stats.dual_mb_steps > 0
    assert stats.continuous_refills >= 3
    assert [r["prompt_id"] for r in records] == [it["prompt_id"] for it in items]

    for it, rec in zip(items, records, strict=True):
        ref_toks, _, ref_reason = _eager_greedy_reference(
            model,
            it["prompt_token_ids"],
            device="cuda:0",
            eos_ids=eos_ids,
            max_new_tokens=it["max_new_tokens"],
        )
        assert rec["token_ids"] == ref_toks
        assert rec["finish_reason"] == ref_reason


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required for 2-stage live graph test")
@pytest.mark.parametrize("b_total", [1, 2, 4])
def test_live_cuda_two_stage_split_single_mb_graph_and_refill(b_total: int) -> None:
    """Live RTX 3090 BF16 check: 2-stage split with dual_microbatch=False (canary/probe path)."""
    tp.manual_seed(707 + b_total)
    cfg = _TinyConfig()
    model = _TinyHybridCausalLM(
        cfg,
        layer_types=(True, False, True, False),
        device="cuda:0",
        dtype=tp.bfloat16,
        two_stage_split=2,
    )
    eos_ids = frozenset({0})
    n_prompts = b_total * 2
    items = [
        {
            "prompt_id": f"split_gpu_{b_total}_{i:02d}",
            "prompt_token_ids": [
                ((i * 5 + j) % (cfg.vocab_size - 1)) + 1 for j in range(3 + (i % 5))
            ],
            "max_new_tokens": 5 + (i % 3),
        }
        for i in range(n_prompts)
    ]

    r_cfg = BatchRolloutConfig(
        device="cuda:0",
        eos_ids=eos_ids,
        pad_id=0,
        max_new_tokens=8,
        temperature=0.0,
        batch_size=b_total,
        eos_check_stride=3,
        dual_microbatch=False,
        refill_threshold=1,
        use_accel_graph=True,
        verbose=False,
    )
    records, stats = run_batched_rollout(model, items, r_cfg)

    assert stats.used_static_kv is True
    # 2 stages x 1 microbatch captured ONCE -> exactly 2 graph captures, zero re-captures!
    assert stats.graph_captures == 2
    assert stats.graph_replays > 0
    assert stats.dual_mb_steps == 0
    assert stats.continuous_refills >= 2
    assert [r["prompt_id"] for r in records] == [it["prompt_id"] for it in items]

    for it, rec in zip(items, records, strict=True):
        ref_toks, _, ref_reason = _eager_greedy_reference(
            model,
            it["prompt_token_ids"],
            device="cuda:0",
            eos_ids=eos_ids,
            max_new_tokens=it["max_new_tokens"],
        )
        assert rec["token_ids"] == ref_toks
        assert rec["finish_reason"] == ref_reason
