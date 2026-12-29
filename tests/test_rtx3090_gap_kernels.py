"""Regression tests for the 3 RTX 3090 kernel optimizations:

1. Large Prefill (`paged_prefill_attention`, FA2 page_size>=16 + widened Triton tile).
2. Mid-batch B=2..8 MoE (`routed_moe_decode` + coalesced compact `routed_moe_grouped_tensorcore`).
3. Long-context S=2048 Split-KV Paged Decode (`paged_decode_attention` GQA & MHA + Graph safety).
"""

from __future__ import annotations

import gc
import os

import pytest
import tensorplay as tp
import tensorplay.nn.functional as F

pytest.importorskip("triton")

from megainfer.kernels.moe_decode import routed_moe_decode
from megainfer.kernels.moe_grouped import routed_moe_grouped_tensorcore
from megainfer.kernels.paged_decode import paged_decode_attention
from megainfer.kernels.paged_prefill import paged_prefill_attention


def _dense_causal_prefill_ref(
    q: tp.Tensor,
    k_cache: tp.Tensor,
    v_cache: tp.Tensor,
    block_tables: tp.Tensor,
    query_lengths: tuple[int, ...],
    context_lengths: tuple[int, ...],
    page_size: int,
    sliding_window: int = 0,
) -> tp.Tensor:
    qh = q.shape[1]
    kvh = k_cache.shape[2]
    d = q.shape[2]
    qpkv = qh // kvh
    scale = d**-0.5
    outs = []
    offset = 0
    for b, (ql, cl) in enumerate(zip(query_lengths, context_lengths)):
        total = ql + cl
        n_pages = (total + page_size - 1) // page_size
        pages = block_tables[b, :n_pages].long()
        k = k_cache[pages].reshape(-1, kvh, d)[:total].float()
        v = v_cache[pages].reshape(-1, kvh, d)[:total].float()
        k = k.repeat_interleave(qpkv, dim=1)
        v = v.repeat_interleave(qpkv, dim=1)
        qb = q[offset : offset + ql].float()
        offset += ql
        scores = tp.einsum("qhd,khd->hqk", qb, k) * scale
        q_pos = tp.arange(cl, cl + ql, device=q.device)[:, None]
        k_pos = tp.arange(0, total, device=q.device)[None, :]
        mask = k_pos <= q_pos
        if sliding_window > 0:
            mask = mask & (k_pos > q_pos - sliding_window)
        scores = scores.masked_fill(~mask[None, :, :], float("-inf"))
        probs = tp.softmax(scores, dim=-1)
        out_b = tp.einsum("hqk,khd->qhd", probs, v).to(q.dtype)
        outs.append(out_b)
    return tp.cat(outs, dim=0)


def _moe_ref(
    hidden: tp.Tensor,
    gate_up: tp.Tensor,
    down: tp.Tensor,
    expert_ids: tp.Tensor,
    route_weights: tp.Tensor,
) -> tp.Tensor:
    b, h = hidden.shape
    k = expert_ids.shape[1]
    inter = gate_up.shape[1] // 2
    out = tp.zeros((b, h), dtype=tp.float32, device=hidden.device)
    for t in range(b):
        x = hidden[t].float()
        for s in range(k):
            e = int(expert_ids[t, s].item())
            w = float(route_weights[t, s].item())
            gu = gate_up[e].float()
            g = F.linear(x, gu[:inter])
            u = F.linear(x, gu[inter:])
            act = F.silu(g) * u
            out[t] += w * F.linear(act, down[e].float())
    return out.to(hidden.dtype)


def _decode_ref(
    q: tp.Tensor,
    k_cache: tp.Tensor,
    v_cache: tp.Tensor,
    block_tables: tp.Tensor,
    seq_lens: tp.Tensor,
    page_size: int,
) -> tp.Tensor:
    b, qh, d = q.shape
    kvh = k_cache.shape[2]
    qpkv = qh // kvh
    scale = d**-0.5
    out = tp.empty_like(q)
    for i in range(b):
        s = int(seq_lens[i].item())
        npages = (s + page_size - 1) // page_size
        pages = block_tables[i, :npages].long()
        k = k_cache[pages].reshape(-1, kvh, d)[:s].float().repeat_interleave(qpkv, dim=1)
        v = v_cache[pages].reshape(-1, kvh, d)[:s].float().repeat_interleave(qpkv, dim=1)
        scores = tp.einsum("hd,shd->hs", q[i].float(), k) * scale
        probs = tp.softmax(scores, dim=-1)
        out[i] = tp.einsum("hs,shd->hd", probs, v).to(q.dtype)
    return out


@pytest.mark.skipif(not tp.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("force_triton", ["0", "1"])
@pytest.mark.parametrize("sliding_window", [0, 64])
def test_paged_prefill_large_page16_matches_reference(
    force_triton: str,
    sliding_window: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEGAINFER_FLASH_PAGED_PREFILL", "0" if force_triton == "1" else "1")
    tp.manual_seed(123)
    ql = (128, 192)
    cl = (64, 0)
    ps = 16
    qh, kvh, d = 16, 4, 128
    max_seq = max(a + b for a, b in zip(ql, cl))
    pages_per_seq = (max_seq + ps - 1) // ps
    q = tp.randn((sum(ql), qh, d), dtype=tp.bfloat16, device="cuda") * 0.1
    kc = tp.randn((len(ql) * pages_per_seq + 2, ps, kvh, d), dtype=tp.bfloat16, device="cuda") * 0.1
    vc = tp.randn_like(kc) * 0.1
    bt = tp.arange(len(ql) * pages_per_seq, dtype=tp.int32, device="cuda").reshape(
        len(ql), pages_per_seq
    )
    cu = tp.tensor([0, ql[0], sum(ql)], dtype=tp.int32, device="cuda")
    pos = tp.tensor(
        list(range(cl[0], cl[0] + ql[0])) + list(range(cl[1], cl[1] + ql[1])),
        dtype=tp.int64,
        device="cuda",
    )
    got = paged_prefill_attention(
        q,
        kc,
        vc,
        bt,
        cu,
        pos,
        query_lengths=ql,
        context_lengths=cl,
        page_size=ps,
        sliding_window=sliding_window,
    )
    ref = _dense_causal_prefill_ref(q, kc, vc, bt, ql, cl, ps, sliding_window=sliding_window)
    assert float((got.float() - ref.float()).abs().max().item()) <= 4e-3
    del q, kc, vc, bt, cu, pos, got, ref
    gc.collect()
    tp.cuda.empty_cache()


@pytest.mark.skipif(not tp.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("batch,num_experts,top_k", [(4, 32, 4), (8, 64, 8), (8, 16, 2)])
def test_mid_batch_moe_coalesced_compact_matches_reference(
    batch: int, num_experts: int, top_k: int
) -> None:
    tp.manual_seed(42)
    h, inter = 512, 384
    hidden = tp.randn((batch, h), dtype=tp.bfloat16, device="cuda") * 0.1
    gate_up = tp.randn((num_experts, 2 * inter, h), dtype=tp.bfloat16, device="cuda") * 0.05
    down = tp.randn((num_experts, h, inter), dtype=tp.bfloat16, device="cuda") * 0.05
    eids = tp.tensor(
        [[(t * 7 + s * 5) % num_experts for s in range(top_k)] for t in range(batch)],
        dtype=tp.int32,
        device="cuda",
    )
    rw = tp.full((batch, top_k), 1.0 / top_k, dtype=tp.bfloat16, device="cuda")

    got_grouped = routed_moe_grouped_tensorcore(hidden, gate_up, down, eids, rw)
    got_decode = routed_moe_decode(hidden, gate_up, down, eids, rw)
    ref = _moe_ref(hidden, gate_up, down, eids, rw)

    assert float((got_grouped.float() - ref.float()).abs().max().item()) <= 2e-2
    assert float((got_decode.float() - ref.float()).abs().max().item()) <= 2e-2
    del hidden, gate_up, down, eids, rw, got_grouped, got_decode, ref
    gc.collect()
    tp.cuda.empty_cache()


@pytest.mark.skipif(not tp.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("qh,kvh", [(16, 2), (32, 8), (16, 16)])
def test_long_context_s2048_split_kv_decode_matches_reference(
    qh: int, kvh: int
) -> None:
    tp.manual_seed(99)
    s, d, ps = 2048, 128, 16
    pages = s // ps
    q = tp.randn((1, qh, d), dtype=tp.bfloat16, device="cuda") * 0.1
    kc = tp.randn((pages + 2, ps, kvh, d), dtype=tp.bfloat16, device="cuda") * 0.1
    vc = tp.randn_like(kc) * 0.1
    bt = tp.arange(pages, dtype=tp.int32, device="cuda").reshape(1, pages)
    sl = tp.tensor([s], dtype=tp.int32, device="cuda")
    out = tp.empty_like(q)

    paged_decode_attention(q, kc, vc, bt, sl, ps, output=out)
    ref = _decode_ref(q, kc, vc, bt, sl, ps)
    assert float((out.float() - ref.float()).abs().max().item()) <= 4e-3

    # Also verify accelerator.Graph capture & replay on the long-context split-KV path.
    for _ in range(2):
        paged_decode_attention(q, kc, vc, bt, sl, ps, output=out)
    tp.cuda.synchronize()
    graph = tp.accelerator.Graph(device=q.device)
    with tp.accelerator.graph(graph):
        paged_decode_attention(q, kc, vc, bt, sl, ps, output=out)
    out.zero_()
    graph.replay()
    tp.cuda.synchronize()
    assert float((out.float() - ref.float()).abs().max().item()) <= 4e-3

    del q, kc, vc, bt, sl, out, ref, graph
    gc.collect()
    tp.cuda.empty_cache()
