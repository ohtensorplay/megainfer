# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for Pangu-Infra Grouped SFA and MoGE routing in megaInfer."""

from __future__ import annotations

import pytest
import tensorplay as tp
from megainfer.kernels.attention.sparse import (
    SparseAttention,
    SparseIndexCache,
    attach_index_cache,
)
from megainfer.manifest.runtime import _portable_moe_ffn

DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_sparse_attention_decode_grouped_sfa_matches_single_row(device: str) -> None:
    tp.manual_seed(31)
    batch, num_heads, num_kv_heads, head_dim = 5, 8, 2, 32
    num_pages, page_size, page_count = 16, 8, 6

    q = tp.randn((batch, num_heads, head_dim), device=device, dtype=tp.float32)
    k_cache = tp.randn((num_pages, page_size, num_kv_heads, head_dim), device=device, dtype=tp.float32)
    v_cache = tp.randn((num_pages, page_size, num_kv_heads, head_dim), device=device, dtype=tp.float32)
    idx_cache = SparseIndexCache(tp.randn((num_pages, page_size, head_dim), device=device, dtype=tp.float32))
    attach_index_cache(k_cache, idx_cache)

    # Shared prefix pages (0, 1) + distinct suffix pages across rows
    block_tables = tp.tensor(
        [
            [0, 1, 2, 3, 4, 5],
            [0, 1, 2, 6, 7, -1],
            [0, 1, 8, 9, 10, 11],
            [0, 1, 12, -1, -1, -1],
            [0, 1, 13, 14, 15, 2],
        ],
        dtype=tp.int32,
        device=device,
    )
    seq_lens = tp.tensor([45, 36, 48, 20, 42], dtype=tp.int32, device=device)

    attn = SparseAttention(top_k=2, block_size=page_size, group_size=4)
    got_batched = attn.decode(q, k_cache, v_cache, block_tables, seq_lens, page_size)

    # Compare against row-by-row batch=1 execution (which uses the single-row path).
    refs = []
    for row in range(batch):
        r_out = attn.decode(
            q[row : row + 1],
            k_cache,
            v_cache,
            block_tables[row : row + 1],
            seq_lens[row : row + 1],
            page_size,
        )
        refs.append(r_out)
    ref = tp.cat(refs, dim=0)
    assert tp.allclose(got_batched, ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_portable_moe_ffn_moge_grouped_routing(device: str) -> None:
    tp.manual_seed(37)
    tokens, hidden, inter, num_experts, top_k = 8, 32, 48, 12, 4
    x = tp.randn((tokens, hidden), device=device, dtype=tp.float32)
    gate_w = tp.randn((num_experts, hidden), device=device, dtype=tp.float32)
    gu_w = tp.randn((num_experts, 2 * inter, hidden), device=device, dtype=tp.float32)
    dn_w = tp.randn((num_experts, hidden, inter), device=device, dtype=tp.float32)

    out_moge = _portable_moe_ffn(
        x,
        gate_w,
        gu_w,
        dn_w,
        top_k=top_k,
        norm_topk_prob=True,
        num_expert_groups=4,
    )
    assert out_moge.shape == x.shape
    assert bool(tp.isfinite(out_moge).all().item())
