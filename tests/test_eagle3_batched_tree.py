"""Tests for batched B=1..16 EAGLE-3 tree-attention speculative verification on CPU & CUDA."""

from __future__ import annotations

import gc
import statistics

import pytest
import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F

from megainfer.kernels.bindings import bind_kernel_plan
from megainfer.kernels.ops import KernelPolicy
from megainfer.manifest.mtp import (
    ManifestMultiTokenPredictor,
    SpeculativeTreeSpec,
    batched_tree_attention,
    commit_tree_kv_to_paged_cache,
    verify_draft_tree_batched,
)
from megainfer.manifest.schema import ManifestMetadata
from megainfer.runtime.cache import PagedKVCache
from megainfer.runtime.graphs import BatchedTreeVerifyGraphRunner
from mega_models.llm.rotary import RotaryCache


class _TinyTreeTargetLM(nn.Module):
    """Compact causal Transformer supporting both autoregressive and tree-masked verification."""

    def __init__(
        self,
        *,
        vocab_size: int = 128,
        hidden_size: int = 64,
        num_heads: int = 4,
        num_kv_heads: int = 2,
        device: str = "cpu",
        dtype: tp.dtype = tp.float32,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim**-0.5
        self.device = tp.device(device)
        self.dtype = dtype

        tp.manual_seed(2026)
        self.embed = nn.Parameter(
            tp.randn((vocab_size, hidden_size), dtype=dtype, device=self.device) * 0.1
        )
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False).to(
            device=self.device, dtype=dtype
        )
        self.k_proj = nn.Linear(
            hidden_size, num_kv_heads * self.head_dim, bias=False
        ).to(device=self.device, dtype=dtype)
        self.v_proj = nn.Linear(
            hidden_size, num_kv_heads * self.head_dim, bias=False
        ).to(device=self.device, dtype=dtype)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False).to(
            device=self.device, dtype=dtype
        )
        self.fc1 = nn.Linear(hidden_size, hidden_size * 2, bias=False).to(
            device=self.device, dtype=dtype
        )
        self.fc2 = nn.Linear(hidden_size * 2, hidden_size, bias=False).to(
            device=self.device, dtype=dtype
        )
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False).to(
            device=self.device, dtype=dtype
        )

    def forward_tree(
        self,
        tree_tokens: tp.Tensor,
        position_offsets: tp.Tensor,
        tree_mask: tp.Tensor,
        context_lengths: tp.Tensor,
        block_tables: tp.Tensor,
        *,
        key_cache: tp.Tensor | None = None,
        value_cache: tp.Tensor | None = None,
        page_size: int = 16,
    ) -> tuple[tp.Tensor, tp.Tensor, tp.Tensor, tp.Tensor]:
        b, t = tree_tokens.shape
        x = F.embedding(tree_tokens, self.embed)
        # Inject deterministic position signal so tree positions match sequential decoding.
        abs_pos = context_lengths.to(dtype=tp.int64, device=self.device).unsqueeze(
            1
        ) + position_offsets.to(dtype=tp.int64, device=self.device).unsqueeze(0)
        pos_enc = tp.sin(
            abs_pos.float().unsqueeze(-1)
            * tp.linspace(0.05, 0.5, self.hidden_size, device=self.device)[None, None, :]
        ).to(self.dtype)
        x = x + 0.05 * pos_enc

        q = self.q_proj(x).view(b, t, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(b, t, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(b, t, self.num_kv_heads, self.head_dim)
        attn = batched_tree_attention(
            q,
            k,
            v,
            tree_mask=tree_mask,
            scale=self.scale,
            key_cache=key_cache,
            value_cache=value_cache,
            block_tables=block_tables,
            context_lengths=context_lengths,
            page_size=page_size,
        )
        h1 = x + self.o_proj(attn.reshape(b, t, self.hidden_size))
        h2 = h1 + self.fc2(F.silu(self.fc1(h1)))
        logits = self.lm_head(h2)
        return logits, h2, k, v


def _make_eagle3_predictor(
    *,
    vocab_size: int = 128,
    hidden_size: int = 64,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    num_taps: int = 3,
    device: str = "cpu",
    dtype: tp.dtype = tp.float32,
) -> tuple[ManifestMultiTokenPredictor, tp.Tensor]:
    dev = tp.device(device)
    meta = ManifestMetadata(
        architecture="LlamaForCausalLM",
        model_type="llama",
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_layers=6,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=hidden_size // num_heads,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
    )
    tp.manual_seed(7)
    embed_w = nn.Parameter(
        tp.randn((vocab_size, hidden_size), dtype=dtype, device=dev) * 0.1
    )
    lm_head_w = tp.randn((vocab_size, hidden_size), dtype=dtype, device=dev) * 0.1
    rotary = RotaryCache(meta, device=dev)
    policy = KernelPolicy(use_triton=False)
    bindings = bind_kernel_plan(policy, device=dev, dtype=dtype)
    predictor = ManifestMultiTokenPredictor(
        meta,
        embed_weight=embed_w,
        rotary=rotary,
        device=dev,
        dtype=dtype,
        kernel_policy=policy,
        kernel_bindings=bindings,
        intermediate_size=hidden_size * 2,
        eagle3=True,
        aux_layer_indices=tuple(range(num_taps)),
        has_pre_fc_norms=False,
        has_hidden_norm=True,
    )
    with tp.no_grad():
        for p in predictor.parameters():
            if p.ndim >= 2:
                p.copy_(tp.randn(p.shape, dtype=dtype, device=dev) * 0.05)
            else:
                p.fill_(1.0)
    return predictor, lm_head_w


def test_tree_spec_topology_and_mask() -> None:
    spec = SpeculativeTreeSpec.eagle3_default(width=2, depth=3)
    # Level 0: [0], Level 1: [1, 2], Level 2: [3, 4, 5, 6], Level 3: [7, 8, 9, 10]
    assert spec.size == 11
    assert spec.max_depth == 3
    mask = spec.tree_mask_tensor()
    assert mask.shape == (11, 11)
    # Root sees only itself.
    assert mask[0].tolist() == [True] + [False] * 10
    # Node 3's ancestors are (0, 1, 3) — cannot see sibling 2 or 4.
    assert mask[3, 0].item() is True
    assert mask[3, 1].item() is True
    assert mask[3, 3].item() is True
    assert mask[3, 2].item() is False
    assert mask[3, 4].item() is False


@pytest.mark.parametrize("batch_size", [1, 4, 8, 16])
def test_batched_eagle3_tree_exact_match_vs_autoregressive(batch_size: int) -> None:
    device = "cuda" if tp.cuda.is_available() else "cpu"
    dtype = tp.bfloat16 if device == "cuda" else tp.float32
    spec = SpeculativeTreeSpec.eagle3_default(width=2, depth=3)
    target_lm = _TinyTreeTargetLM(device=device, dtype=dtype)
    predictor, lm_head_w = _make_eagle3_predictor(device=device, dtype=dtype)

    page_size = 8
    max_blocks = 4
    cache = PagedKVCache(
        num_layers=1,
        num_pages=batch_size * max_blocks + 4,
        page_size=page_size,
        num_kv_heads=target_lm.num_kv_heads,
        head_dim=target_lm.head_dim,
        dtype=dtype,
        device=device,
    )
    k_cache, v_cache = cache.layer(0)
    block_tables = tp.arange(
        batch_size * max_blocks, dtype=tp.int32, device=device
    ).reshape(batch_size, max_blocks)
    # Pre-populate varying prefix lengths [2..5] per sequence.
    ctx_lens_list = [2 + (b % 4) for b in range(batch_size)]
    ctx_lens = tp.tensor(ctx_lens_list, dtype=tp.int32, device=device)
    tp.manual_seed(99)
    for b in range(batch_size):
        for pos in range(ctx_lens_list[b]):
            pg = int(block_tables[b, pos // page_size].item())
            k_cache[pg, pos % page_size].copy_(
                tp.randn((target_lm.num_kv_heads, target_lm.head_dim), dtype=dtype, device=device)
                * 0.1
            )
            v_cache[pg, pos % page_size].copy_(
                tp.randn((target_lm.num_kv_heads, target_lm.head_dim), dtype=dtype, device=device)
                * 0.1
            )

    root_tokens = tp.tensor(
        [(b * 7 + 3) % target_lm.vocab_size for b in range(batch_size)],
        dtype=tp.int64,
        device=device,
    )
    # Multi-layer EAGLE-3 taps [B, 3, H]
    multi_taps = tp.randn((batch_size, 3, 64), dtype=dtype, device=device) * 0.1

    tree_tokens, draft_probs, _ = predictor.rollout_draft_tree_batched(
        root_tokens=root_tokens,
        initial_hidden=multi_taps,
        tree_spec=spec,
        lm_head_weight=lm_head_w,
    )
    assert tree_tokens.shape == (batch_size, spec.size)
    assert draft_probs.shape == (batch_size, spec.size)

    # Plant exact target greedy continuations on one random branch for half the batch
    # so we exercise BOTH multi-step acceptance (depth 2-3) AND depth-0 fallback!
    ar_truth: list[list[int]] = []
    for b in range(batch_size):
        seq_ctx = ctx_lens_list[b]
        # Autoregressive rollout of 4 tokens starting from root_tokens[b]
        seq_tokens = [int(root_tokens[b].item())]
        cur_k = k_cache.clone()
        cur_v = v_cache.clone()
        bt_b = block_tables[b : b + 1]
        truth_b: list[int] = []
        for step in range(4):
            tok_t = tp.tensor([[seq_tokens[-1]]], dtype=tp.int64, device=device)
            pos_off = tp.tensor([0], dtype=tp.int64, device=device)
            m1 = tp.ones((1, 1), dtype=tp.bool, device=device)
            c_len = tp.tensor([seq_ctx + step], dtype=tp.int32, device=device)
            logits_1, _, k1, v1 = target_lm.forward_tree(
                tok_t,
                pos_off,
                m1,
                c_len,
                bt_b,
                key_cache=cur_k,
                value_cache=cur_v,
                page_size=page_size,
            )
            pos_w = seq_ctx + step
            pg_w = int(bt_b[0, pos_w // page_size].item())
            cur_k[pg_w, pos_w % page_size].copy_(k1[0, 0])
            cur_v[pg_w, pos_w % page_size].copy_(v1[0, 0])
            nxt = int(tp.argmax(logits_1[0, 0], dim=-1).item())
            truth_b.append(nxt)
            seq_tokens.append(nxt)
        ar_truth.append(truth_b)
        # Plant matching draft path on even sequences: path (0 -> 2 -> 5 -> 9)
        if b % 2 == 0:
            tree_tokens[b, 2] = truth_b[0]
            tree_tokens[b, 5] = truth_b[1]
            tree_tokens[b, 9] = truth_b[2]

    # Single parallel batched tree-attention verification pass!
    tree_mask = spec.tree_mask_tensor(device=device)
    pos_offsets = spec.position_offsets_tensor(device=device)
    target_logits, target_hidden, tree_k, tree_v = target_lm.forward_tree(
        tree_tokens,
        pos_offsets,
        tree_mask,
        ctx_lens,
        block_tables,
        key_cache=k_cache,
        value_cache=v_cache,
        page_size=page_size,
    )
    result = verify_draft_tree_batched(
        tree_tokens=tree_tokens,
        target_logits=target_logits,
        tree_spec=spec,
        target_hidden=target_hidden,
    )
    assert result.committed_hidden is not None
    assert result.committed_hidden.shape == (batch_size, 64)

    for b in range(batch_size):
        emitted = list(result.accepted_tokens[b])
        # Every emitted token MUST exactly match greedy autoregressive decoding!
        assert emitted == ar_truth[b][: len(emitted)], (
            f"seq {b} mismatch: got {emitted}, truth {ar_truth[b]}"
        )
        if b % 2 == 0:
            # Planted depth-3 branch must accept all 3 drafts + 1 bonus = 4 tokens!
            assert int(result.accepted_lengths[b].item()) == 3
            assert result.accepted_node_paths[b] == (0, 2, 5, 9)
            assert len(emitted) == 4

    # Commit ONLY accepted path KV states into paged cache and verify lengths.
    new_lens = commit_tree_kv_to_paged_cache(
        tree_k=tree_k,
        tree_v=tree_v,
        accepted_node_paths=result.accepted_node_paths,
        context_lengths=ctx_lens_list,
        block_tables=block_tables,
        key_cache=k_cache,
        value_cache=v_cache,
        page_size=page_size,
    )
    for b in range(batch_size):
        assert new_lens[b] == ctx_lens_list[b] + len(result.accepted_node_paths[b])

    del cache, target_lm, predictor
    gc.collect()
    if tp.cuda.is_available():
        tp.cuda.empty_cache()


def test_batched_tree_rejection_sampling_mode() -> None:
    spec = SpeculativeTreeSpec.eagle3_default(width=2, depth=2)
    b, t, v = 4, spec.size, 16
    tree_tokens = tp.zeros((b, t), dtype=tp.int64)
    tree_tokens[:, 1] = 3
    tree_tokens[:, 3] = 5
    # Make target strongly prefer token 3 at root (node 0) and token 5 at node 1.
    logits = tp.full((b, t, v), -10.0, dtype=tp.float32)
    logits[:, 0, 3] = 10.0
    logits[:, 1, 5] = 10.0
    logits[:, 3, 7] = 10.0
    draft_probs = tp.full((b, t), 0.5, dtype=tp.float32)
    uniforms = tp.full((b, t), 0.1, dtype=tp.float32)

    res = verify_draft_tree_batched(
        tree_tokens=tree_tokens,
        target_logits=logits,
        tree_spec=spec,
        temperature=1.0,
        draft_probs=draft_probs,
        uniform_samples=uniforms,
    )
    for i in range(b):
        assert res.accepted_node_paths[i] == (0, 1, 3)
        assert res.accepted_tokens[i] == (3, 5, 7)


@pytest.mark.skipif(not tp.cuda.is_available(), reason="requires CUDA")
def test_batched_tree_verify_accelerator_graph_capture_and_replay() -> None:
    device = "cuda"
    dtype = tp.bfloat16
    spec = SpeculativeTreeSpec.eagle3_default(width=2, depth=3)
    target_lm = _TinyTreeTargetLM(device=device, dtype=dtype)
    page_size = 16
    max_blocks = 4
    max_b = 16
    cache = PagedKVCache(
        num_layers=1,
        num_pages=max_b * max_blocks + 4,
        page_size=page_size,
        num_kv_heads=target_lm.num_kv_heads,
        head_dim=target_lm.head_dim,
        dtype=dtype,
        device=device,
    )
    k_cache, v_cache = cache.layer(0)

    def _tree_fwd(tree_tokens, pos_offsets, tree_mask, ctx_lens, bt, _lm=target_lm):
        logits, hidden, _, _ = _lm.forward_tree(
            tree_tokens,
            pos_offsets,
            tree_mask,
            ctx_lens,
            bt,
            key_cache=k_cache,
            value_cache=v_cache,
            page_size=page_size,
        )
        return logits, hidden

    runner = BatchedTreeVerifyGraphRunner(
        _tree_fwd,
        tree_mask=spec.tree_mask_tensor(device=device),
        position_offsets=spec.position_offsets_tensor(device=device),
        batch_sizes=(1, 4, 8, 16),
        max_blocks_per_sequence=max_blocks,
        device=device,
    )
    assert runner.batch_sizes == (1, 4, 8, 16)

    for b in (1, 3, 8, 16):
        tokens = tp.randint(0, target_lm.vocab_size, (b, spec.size), dtype=tp.int64, device=device)
        ctx_lens = tp.full((b,), 8, dtype=tp.int32, device=device)
        bt = tp.arange(b * max_blocks, dtype=tp.int32, device=device).reshape(b, max_blocks)
        g_logits, g_argmax, g_hidden = runner.run(tokens, ctx_lens, bt)
        e_logits, e_hidden = _tree_fwd(
            tokens,
            spec.position_offsets_tensor(device=device),
            spec.tree_mask_tensor(device=device),
            ctx_lens,
            bt,
        )
        tp.cuda.synchronize()
        assert g_logits.shape == (b, spec.size, target_lm.vocab_size)
        assert g_argmax.shape == (b, spec.size)
        assert g_hidden is not None and e_hidden is not None
        assert float((g_logits.float() - e_logits.float()).abs().max().item()) <= 1e-3
        assert (g_argmax == tp.argmax(e_logits, dim=-1)).all().item()

    assert runner.replays == 4
    del runner, cache, target_lm
    gc.collect()
    tp.cuda.empty_cache()
