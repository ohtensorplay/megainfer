import math

import tensorplay

from megainfer.kernels.fallback import (
    moe_topk_softmax,
    paged_decode_attention,
    routed_moe_decode,
)


def _reference_paged_decode(
    query,
    key_cache,
    value_cache,
    block_tables,
    sequence_lengths,
    page_size,
):
    batch_size, num_query_heads, head_dim = query.shape
    num_kv_heads = key_cache.shape[-2]
    query_per_kv = num_query_heads // num_kv_heads
    output = tensorplay.empty_like(query)
    scale = head_dim**-0.5
    for batch_index in range(batch_size):
        sequence_length = int(sequence_lengths[batch_index].item())
        page_ids = block_tables[batch_index, : math.ceil(sequence_length / page_size)].long()
        keys = (
            key_cache.index_select(0, page_ids)
            .reshape(-1, num_kv_heads, head_dim)[:sequence_length]
            .repeat_interleave(query_per_kv, dim=1)
        )
        values = (
            value_cache.index_select(0, page_ids)
            .reshape(-1, num_kv_heads, head_dim)[:sequence_length]
            .repeat_interleave(query_per_kv, dim=1)
        )
        scores = tensorplay.einsum(
            "hd,lhd->hl",
            query[batch_index].float(),
            keys.float(),
        )
        probabilities = tensorplay.softmax(scores * scale, dim=-1).to(values.dtype)
        output[batch_index] = tensorplay.einsum(
            "hl,lhd->hd",
            probabilities,
            values,
        )
    return output


def test_vectorized_paged_decode_matches_reference() -> None:
    tensorplay.manual_seed(7)
    query = tensorplay.randn(3, 4, 8)
    key_cache = tensorplay.randn(6, 3, 2, 8)
    value_cache = tensorplay.randn(6, 3, 2, 8)
    block_tables = tensorplay.tensor(
        [
            [0, 1, 2],
            [3, 4, 5],
            [2, 0, 1],
        ],
        dtype=tensorplay.long,
    )
    sequence_lengths = tensorplay.tensor((7, 4, 9), dtype=tensorplay.long)

    actual = paged_decode_attention(
        query,
        key_cache,
        value_cache,
        block_tables,
        sequence_lengths,
        page_size=3,
    )
    expected = _reference_paged_decode(
        query,
        key_cache,
        value_cache,
        block_tables,
        sequence_lengths,
        page_size=3,
    )

    assert tensorplay.allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_routed_moe_decode_handles_empty_expert_routes() -> None:
    hidden_states = tensorplay.randn(4, 8)
    gate_up_weight = tensorplay.randn(4, 16, 8)
    down_weight = tensorplay.randn(4, 8, 8)
    topk_ids = tensorplay.tensor(
        ((0, 1), (0, 1), (3, 3), (2, 3)),
        dtype=tensorplay.long,
    )
    topk_weights = tensorplay.full((4, 2), 0.5)

    output = routed_moe_decode(
        hidden_states,
        gate_up_weight,
        down_weight,
        topk_ids,
        topk_weights,
    )

    assert tuple(output.shape) == (4, 8)
    assert bool(tensorplay.isfinite(output).all().item())


def test_moe_topk_softmax_matches_manual_chains() -> None:
    logits = tensorplay.tensor(
        (
            (1.0, 3.0, 2.0, 0.0),
            (-1.0, 0.0, 4.0, 2.0),
        ),
        dtype=tensorplay.float32,
    )
    expected_ids = tensorplay.tensor(((1, 2), (2, 3)))

    normalized, ids = moe_topk_softmax(logits, 2, normalize=True)
    assert tensorplay.equal(ids, expected_ids)
    selected = tensorplay.gather(logits, 1, expected_ids)
    expected = tensorplay.softmax(selected, dim=-1)
    assert tensorplay.allclose(normalized, expected, atol=1e-6, rtol=1e-6)

    full_probabilities, ids = moe_topk_softmax(logits, 2, normalize=False)
    assert tensorplay.equal(ids, expected_ids)
    expected = tensorplay.gather(
        tensorplay.softmax(logits, dim=-1), 1, expected_ids
    )
    assert tensorplay.allclose(full_probabilities, expected, atol=1e-6, rtol=1e-6)

    sigmoid_scores = tensorplay.sigmoid(logits)
    _, ids = moe_topk_softmax(
        logits, 2, normalize=True, gating="sigmoid"
    )
    assert tensorplay.equal(ids, expected_ids)
    selected = tensorplay.gather(sigmoid_scores, 1, expected_ids)
    expected = selected / selected.sum(dim=-1, keepdim=True)
    weights, _ = moe_topk_softmax(
        logits, 2, normalize=True, gating="sigmoid"
    )
    assert tensorplay.allclose(weights, expected, atol=1e-6, rtol=1e-6)


def test_static_fp8_paged_decode_matches_dequantized_reference() -> None:
    from megainfer.runtime.cache import PagedKVCache
    from megainfer.runtime.kv_quant import KVQuantConfig, KVQuantMode, quantize_tensor

    tensorplay.manual_seed(19)
    query = tensorplay.randn(3, 4, 8, dtype=tensorplay.float32)
    k_raw = tensorplay.randn(6, 4, 2, 8, dtype=tensorplay.float32)
    v_raw = tensorplay.randn(6, 4, 2, 8, dtype=tensorplay.float32)
    block_tables = tensorplay.tensor([[0, 1], [2, 3], [4, 5]], dtype=tensorplay.int32)
    seq_lens = tensorplay.tensor([6, 8, 5], dtype=tensorplay.int32)

    for mode, scales in (
        (KVQuantMode.FP8_PER_TENSOR, (1.0, 1.0)),
        (KVQuantMode.FP8_PER_HEAD, ((0.5, 1.5), (0.75, 1.25))),
    ):
        qcfg = KVQuantConfig(
            dtype=tensorplay.float8_e5m2,
            mode=mode,
            key_scale=scales[0],
            value_scale=scales[1],
            num_kv_heads=2 if mode == KVQuantMode.FP8_PER_HEAD else 0,
        )
        cache = PagedKVCache(
            num_layers=1,
            num_pages=6,
            page_size=4,
            num_kv_heads=2,
            head_dim=8,
            dtype=tensorplay.float32,
            device="cpu",
            quant=qcfg,
            compute_dtype=tensorplay.float32,
        )
        fk, fv = cache.layer(0)
        fk.copy_(quantize_tensor(k_raw, qcfg, "key"))
        fv.copy_(quantize_tensor(v_raw, qcfg, "value"))
        actual = paged_decode_attention(query, fk, fv, block_tables, seq_lens, page_size=4)
        k_dq = fk.to(tensorplay.float32)
        v_dq = fv.to(tensorplay.float32)
        if mode == KVQuantMode.FP8_PER_HEAD:
            k_dq = k_dq * tensorplay.tensor(scales[0]).view(1, 1, 2, 1)
            v_dq = v_dq * tensorplay.tensor(scales[1]).view(1, 1, 2, 1)
        expected = _reference_paged_decode(query, k_dq, v_dq, block_tables, seq_lens, page_size=4)
        assert tensorplay.allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_cpu_grouped_moe_sparse_dispatch_matches_dense_tensorcore() -> None:
    from megainfer.kernels import ops as kops

    tensorplay.manual_seed(23)
    hidden = tensorplay.randn(12, 16, dtype=tensorplay.float32)
    gate_up = tensorplay.randn(6, 32, 16, dtype=tensorplay.float32)
    down = tensorplay.randn(6, 16, 16, dtype=tensorplay.float32)
    router = tensorplay.randn(12, 6, dtype=tensorplay.float32)
    tw, ti = moe_topk_softmax(router, 2, normalize=True, gating="softmax")
    policy = kops.KernelPolicy(use_triton=False)

    sparse_out = kops.routed_moe_grouped_tensorcore(
        hidden, gate_up, down, ti, tw, policy=policy
    )
    dense_out = kops.routed_moe_tensorcore(hidden, gate_up, down, ti, tw)
    assert tensorplay.allclose(sparse_out, dense_out, atol=1e-5, rtol=1e-5)
