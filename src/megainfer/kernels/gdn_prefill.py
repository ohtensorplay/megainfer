from __future__ import annotations

import tensorplay
import triton
import triton.language as tl


@triton.jit
def _causal_conv_prefill_kernel(
    x_ptr,
    state_ptr,
    weight_ptr,
    query_starts_ptr,
    positions_ptr,
    state_indices_ptr,
    output_ptr,
    x_row_stride: tl.constexpr,
    channels: tl.constexpr,
    history: tl.constexpr,
    BLOCK: tl.constexpr,
):
    sequence = tl.program_id(0)
    channel_block = tl.program_id(1)
    channels_offset = channel_block * BLOCK + tl.arange(0, BLOCK)
    channel_mask = channels_offset < channels
    start = tl.load(query_starts_ptr + sequence)
    end = tl.load(query_starts_ptr + sequence + 1)
    state_index = tl.load(state_indices_ptr + sequence * 2).to(tl.int64)
    state_base = (
        state_ptr
        + state_index * channels * history
        + channels_offset * history
    )
    reset = tl.load(positions_ptr + start) == 0
    for index in range(history):
        prior = tl.load(
            state_base + index,
            mask=channel_mask,
            other=0.0,
        )
        tl.store(
            state_base + index,
            tl.where(reset, 0.0, prior),
            mask=channel_mask,
        )

    weight_base = weight_ptr + channels_offset * (history + 1)
    token = start
    while token < end:
        x = tl.load(
            x_ptr + token * x_row_stride + channels_offset,
            mask=channel_mask,
            other=0.0,
        ).to(tl.float32)
        accumulator = x * tl.load(
            weight_base + history,
            mask=channel_mask,
            other=0.0,
        ).to(tl.float32)
        for index in range(history):
            prior = tl.load(
                state_base + index,
                mask=channel_mask,
                other=0.0,
            ).to(tl.float32)
            coefficient = tl.load(
                weight_base + index,
                mask=channel_mask,
                other=0.0,
            ).to(tl.float32)
            accumulator += prior * coefficient
            if index + 1 < history:
                shifted = tl.load(
                    state_base + index + 1,
                    mask=channel_mask,
                    other=0.0,
                )
                tl.store(
                    state_base + index,
                    shifted,
                    mask=channel_mask,
                )
        tl.store(
            state_base + history - 1,
            x,
            mask=channel_mask,
        )
        activated = accumulator * tl.sigmoid(accumulator)
        tl.store(
            output_ptr + token * channels + channels_offset,
            activated,
            mask=channel_mask,
        )
        token += 1


def causal_conv_prefill(
    mixed_qkv: tensorplay.Tensor,
    state: tensorplay.Tensor,
    weight: tensorplay.Tensor,
    query_starts: tensorplay.Tensor,
    positions: tensorplay.Tensor,
    state_indices: tensorplay.Tensor,
    *,
    max_query_tokens: int,
) -> tensorplay.Tensor:
    if mixed_qkv.ndim != 2 or state.ndim != 3 or weight.ndim != 3:
        raise ValueError("GDN prefill convolution geometry is invalid")
    if mixed_qkv.stride(1) != 1:
        mixed_qkv = mixed_qkv.contiguous()
    tokens, channels = mixed_qkv.shape
    sequences = query_starts.numel() - 1
    if (
        state.shape[1] != channels
        or weight.shape != (channels, 1, state.shape[2] + 1)
        or positions.shape != (tokens,)
        or state_indices.shape != (sequences, 2)
        or max_query_tokens <= 0
    ):
        raise ValueError("GDN prefill convolution metadata differs")
    output = tensorplay.empty_like(mixed_qkv)
    block = 256
    _causal_conv_prefill_kernel[
        (sequences, triton.cdiv(channels, block))
    ](
        mixed_qkv,
        state,
        weight,
        query_starts,
        positions,
        state_indices,
        output,
        x_row_stride=mixed_qkv.stride(0),
        channels=channels,
        history=state.shape[2],
        BLOCK=block,
        num_warps=4,
    )
    return output


@triton.jit
def _wy_tril_inv_kernel(
    A_ptr,
    T_ptr,
    C: tl.constexpr,
):
    """Exact unit lower-triangular inverse ``T = (I + A)^{-1}`` for ``[N, C, C]``."""
    pid = tl.program_id(0)
    offs = tl.arange(0, C)
    base = pid.to(tl.int64) * (C * C)
    tl.store(T_ptr + base + offs, tl.where(offs == 0, 1.0, 0.0))
    for i in range(1, C):
        acc = tl.where(offs == i, 1.0, 0.0)
        a_base = A_ptr + base + i * C
        for m in range(i):
            a_im = tl.load(a_base + m)
            t_m = tl.load(T_ptr + base + m * C + offs)
            acc -= a_im * t_m
        tl.store(T_ptr + base + i * C + offs, acc)


@triton.jit
def _chunk_gdn_state_and_out_kernel(
    u_ptr,
    w_ptr,
    q_dec_ptr,
    k_end_dec_ptr,
    M_ptr,
    g_last_exp_ptr,
    state_ptr,
    state_indices_ptr,
    positions_ptr,
    query_starts_ptr,
    out_ptr,
    num_chunks: tl.constexpr,
    value_heads: tl.constexpr,
    key_dim: tl.constexpr,
    value_dim: tl.constexpr,
    C: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    """Inter-chunk TensorCore GDN scan keeping recurrent state ``S`` in registers."""
    v_block = tl.program_id(0)
    seq_head = tl.program_id(1)
    seq = seq_head // value_heads
    v_head = seq_head % value_heads

    start = tl.load(query_starts_ptr + seq)
    end = tl.load(query_starts_ptr + seq + 1)
    q_len = end - start
    state_index = tl.load(state_indices_ptr + seq * 2 + 1).to(tl.int64)
    reset = tl.load(positions_ptr + start) == 0

    k_offs = tl.arange(0, BK)
    v_offs = v_block * BV + tl.arange(0, BV)
    k_mask = k_offs < key_dim
    v_mask = v_offs < value_dim
    s_mask = k_mask[:, None] & v_mask[None, :]
    state_offsets = (
        state_index * value_heads * key_dim * value_dim
        + v_head * key_dim * value_dim
        + k_offs[:, None] * value_dim
        + v_offs[None, :]
    )
    S = tl.load(state_ptr + state_offsets, mask=s_mask, other=0.0).to(tl.float32)
    S = tl.where(reset, 0.0, S)

    c_offs = tl.arange(0, C)
    sh64 = seq_head.to(tl.int64)
    for c in range(num_chunks):
        chunk_id = sh64 * num_chunks + c
        w_c = tl.load(
            w_ptr + chunk_id * (C * key_dim) + c_offs[:, None] * key_dim + k_offs[None, :],
            mask=k_mask[None, :],
            other=0.0,
        )
        u_c = tl.load(
            u_ptr + chunk_id * (C * value_dim) + c_offs[:, None] * value_dim + v_offs[None, :],
            mask=v_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        S_lo = S.to(w_c.dtype)
        v_new = u_c - tl.dot(w_c, S_lo)
        v_new_lo = v_new.to(w_c.dtype)

        q_c = tl.load(
            q_dec_ptr + chunk_id * (C * key_dim) + c_offs[:, None] * key_dim + k_offs[None, :],
            mask=k_mask[None, :],
            other=0.0,
        )
        M_c = tl.load(
            M_ptr + chunk_id * (C * C) + c_offs[:, None] * C + c_offs[None, :],
        )
        out_c = tl.dot(q_c, S_lo) + tl.dot(M_c, v_new_lo)

        tok_in_seq = c * C + c_offs
        tok_valid = tok_in_seq < q_len
        global_tok = start + tok_in_seq
        out_offsets = (
            (global_tok[:, None] * value_heads + v_head) * value_dim
            + v_offs[None, :]
        )
        tl.store(
            out_ptr + out_offsets,
            out_c.to(out_ptr.dtype.element_ty),
            mask=tok_valid[:, None] & v_mask[None, :],
        )

        k_end_c = tl.load(
            k_end_dec_ptr + chunk_id * (C * key_dim) + c_offs[:, None] * key_dim + k_offs[None, :],
            mask=k_mask[None, :],
            other=0.0,
        )
        g_exp = tl.load(g_last_exp_ptr + chunk_id).to(tl.float32)
        S = S * g_exp + tl.dot(tl.trans(k_end_c), v_new_lo)

    tl.store(state_ptr + state_offsets, S, mask=s_mask)


def _packed_chunk_prefill(
    mixed_qkv: tensorplay.Tensor,
    a: tensorplay.Tensor,
    b: tensorplay.Tensor,
    A_log: tensorplay.Tensor,
    dt_bias: tensorplay.Tensor,
    state: tensorplay.Tensor,
    query_starts: tensorplay.Tensor,
    positions: tensorplay.Tensor,
    state_indices: tensorplay.Tensor,
    *,
    num_key_heads: int,
    scale: float,
    max_query_tokens: int,
    chunk_size: int = 64,
) -> tensorplay.Tensor:
    """Chunked WY-transform TensorCore GDN prefill for equal-length or padded batches."""
    import tensorplay.nn.functional as F

    tokens = int(mixed_qkv.shape[0])
    sequences = int(query_starts.numel()) - 1
    value_heads, key_dim, value_dim = (int(v) for v in state.shape[1:])
    key_width = num_key_heads * key_dim
    repeats = value_heads // num_key_heads
    C = chunk_size
    num_chunks = (max_query_tokens + C - 1) // C
    L_pad = num_chunks * C
    device = mixed_qkv.device

    lo_dt = mixed_qkv.dtype
    # Fast zero-copy path when all sequences have identical length L = tokens // sequences.
    uniform = (sequences * max_query_tokens == tokens)
    q_raw, k_raw, v_raw = mixed_qkv.split(
        (key_width, key_width, value_heads * value_dim), dim=-1
    )
    if uniform:
        q_s = q_raw.view(sequences, max_query_tokens, num_key_heads, key_dim)
        k_s = k_raw.view(sequences, max_query_tokens, num_key_heads, key_dim)
        v_s = v_raw.view(sequences, max_query_tokens, value_heads, value_dim)
        a_s = a.view(sequences, max_query_tokens, value_heads).float()
        b_s = b.view(sequences, max_query_tokens, value_heads).float()
        pad_tail = L_pad - max_query_tokens
        if pad_tail > 0:
            q_s = tensorplay.cat((q_s, tensorplay.zeros((sequences, pad_tail, num_key_heads, key_dim), dtype=lo_dt, device=device)), dim=1)
            k_s = tensorplay.cat((k_s, tensorplay.zeros((sequences, pad_tail, num_key_heads, key_dim), dtype=lo_dt, device=device)), dim=1)
            v_s = tensorplay.cat((v_s, tensorplay.zeros((sequences, pad_tail, value_heads, value_dim), dtype=lo_dt, device=device)), dim=1)
            a_s = tensorplay.cat((a_s, tensorplay.zeros((sequences, pad_tail, value_heads), dtype=tensorplay.float32, device=device)), dim=1)
            b_s = tensorplay.cat((b_s, tensorplay.zeros((sequences, pad_tail, value_heads), dtype=tensorplay.float32, device=device)), dim=1)
            valid_tok = tensorplay.arange(L_pad, device=device).unsqueeze(0) < max_query_tokens
        else:
            valid_tok = None
    else:
        qs_cpu = query_starts.to(device="cpu").tolist()
        q_s = tensorplay.zeros((sequences, L_pad, num_key_heads, key_dim), dtype=lo_dt, device=device)
        k_s = tensorplay.zeros((sequences, L_pad, num_key_heads, key_dim), dtype=lo_dt, device=device)
        v_s = tensorplay.zeros((sequences, L_pad, value_heads, value_dim), dtype=lo_dt, device=device)
        a_s = tensorplay.zeros((sequences, L_pad, value_heads), dtype=tensorplay.float32, device=device)
        b_s = tensorplay.zeros((sequences, L_pad, value_heads), dtype=tensorplay.float32, device=device)
        valid_tok = tensorplay.zeros((sequences, L_pad), dtype=tensorplay.bool, device=device)
        for s_i in range(sequences):
            s0, s1 = int(qs_cpu[s_i]), int(qs_cpu[s_i + 1])
            ql = s1 - s0
            q_s[s_i, :ql].copy_(q_raw[s0:s1].view(ql, num_key_heads, key_dim))
            k_s[s_i, :ql].copy_(k_raw[s0:s1].view(ql, num_key_heads, key_dim))
            v_s[s_i, :ql].copy_(v_raw[s0:s1].view(ql, value_heads, value_dim))
            a_s[s_i, :ql].copy_(a[s0:s1].float())
            b_s[s_i, :ql].copy_(b[s0:s1].float())
            valid_tok[s_i, :ql] = True

    # L2-normalize on the smaller num_key_heads before any repeat!
    q_s = (q_s.float() * tensorplay.rsqrt(q_s.float().square().sum(dim=-1, keepdim=True) + 1e-6) * scale).to(lo_dt)
    k_s = (k_s.float() * tensorplay.rsqrt(k_s.float().square().sum(dim=-1, keepdim=True) + 1e-6)).to(lo_dt)

    # Compute kk and qk in BF16 TensorCores on ONLY num_key_heads (4x fewer matmuls when repeats=4)!
    q_hk = q_s.transpose(1, 2).reshape(sequences * num_key_heads * num_chunks, C, key_dim)
    k_hk = k_s.transpose(1, 2).reshape(sequences * num_key_heads * num_chunks, C, key_dim)
    if valid_tok is not None:
        vm_hk = valid_tok.unsqueeze(1).expand(sequences, num_key_heads, L_pad).reshape(-1, C, 1).to(lo_dt)
        k_hk = k_hk * vm_hk
    kk_hk = tensorplay.matmul(k_hk, k_hk.transpose(-1, -2)).view(sequences, num_key_heads, num_chunks, C, C)
    qk_hk = tensorplay.matmul(q_hk, k_hk.transpose(-1, -2)).view(sequences, num_key_heads, num_chunks, C, C)
    if repeats > 1:
        kk = kk_hk.unsqueeze(2).expand(sequences, num_key_heads, repeats, num_chunks, C, C).reshape(sequences * value_heads * num_chunks, C, C)
        qk = qk_hk.unsqueeze(2).expand(sequences, num_key_heads, repeats, num_chunks, C, C).reshape(sequences * value_heads * num_chunks, C, C)
        q_c = q_hk.view(sequences, num_key_heads, 1, num_chunks, C, key_dim).expand(sequences, num_key_heads, repeats, num_chunks, C, key_dim).reshape(sequences * value_heads * num_chunks, C, key_dim)
        k_c = k_hk.view(sequences, num_key_heads, 1, num_chunks, C, key_dim).expand(sequences, num_key_heads, repeats, num_chunks, C, key_dim).reshape(sequences * value_heads * num_chunks, C, key_dim)
    else:
        kk = kk_hk.reshape(sequences * value_heads * num_chunks, C, C)
        qk = qk_hk.reshape(sequences * value_heads * num_chunks, C, C)
        q_c = q_hk
        k_c = k_hk

    v_c = v_s.transpose(1, 2).reshape(sequences * value_heads * num_chunks, C, value_dim)
    g_raw = -tensorplay.exp(A_log.float()).view(1, 1, value_heads) * F.softplus(
        a_s + dt_bias.float().view(1, 1, value_heads)
    )
    beta_raw = tensorplay.sigmoid(b_s)
    if valid_tok is not None:
        vm = valid_tok.unsqueeze(-1).float()
        g_raw = g_raw * vm
        beta_raw = beta_raw * vm
        v_c = v_c * valid_tok.unsqueeze(1).expand(sequences, value_heads, L_pad).reshape(-1, C, 1).to(lo_dt)

    g_c = g_raw.transpose(1, 2).reshape(sequences * value_heads * num_chunks, C)
    beta_c = beta_raw.transpose(1, 2).reshape(sequences * value_heads * num_chunks, C)
    G_c = g_c.cumsum(dim=-1)  # [N_all, C]

    idx = tensorplay.arange(C, device=device)
    strict_tril = (idx.unsqueeze(1) > idx.unsqueeze(0)).unsqueeze(0).float()
    tril_mask = (idx.unsqueeze(1) >= idx.unsqueeze(0)).unsqueeze(0).to(lo_dt)

    G_diff = (G_c.unsqueeze(-1) - G_c.unsqueeze(-2)).clamp(min=-80.0, max=0.0)
    exp_G_diff = tensorplay.exp(G_diff)
    A = (kk.float() * exp_G_diff * beta_c.unsqueeze(-1)) * strict_tril
    A = A.contiguous()

    n_all = int(A.shape[0])
    T_inv = tensorplay.empty_like(A)
    _wy_tril_inv_kernel[(n_all,)](A, T_inv, C=C, num_warps=2)
    T_inv_lo = T_inv.to(lo_dt)

    exp_G = tensorplay.exp(G_c.clamp(min=-80.0, max=0.0))
    u = tensorplay.matmul(T_inv_lo, beta_c.to(lo_dt).unsqueeze(-1) * v_c).contiguous()
    w = tensorplay.matmul(T_inv_lo, (beta_c * exp_G).to(lo_dt).unsqueeze(-1) * k_c).contiguous()
    M = (qk * exp_G_diff.to(lo_dt) * tril_mask).contiguous()
    q_dec = (q_c * exp_G.to(lo_dt).unsqueeze(-1)).contiguous()
    g_last = G_c[:, -1:]
    k_end_dec = (k_c * tensorplay.exp((g_last - G_c).clamp(min=-80.0, max=0.0)).to(lo_dt).unsqueeze(-1)).contiguous()
    g_last_exp = tensorplay.exp(g_last.squeeze(-1).clamp(min=-80.0, max=0.0)).contiguous()

    output = tensorplay.empty(
        (tokens, value_heads, value_dim),
        dtype=mixed_qkv.dtype,
        device=device,
    )
    block_k = triton.next_power_of_2(key_dim)
    block_v = 32 if value_dim >= 32 else triton.next_power_of_2(value_dim)
    _chunk_gdn_state_and_out_kernel[
        (triton.cdiv(value_dim, block_v), sequences * value_heads)
    ](
        u,
        w,
        q_dec,
        k_end_dec,
        M,
        g_last_exp,
        state,
        state_indices,
        positions,
        query_starts,
        output,
        num_chunks=num_chunks,
        value_heads=value_heads,
        key_dim=key_dim,
        value_dim=value_dim,
        C=C,
        BK=block_k,
        BV=block_v,
        num_warps=4,
        num_stages=1,
    )
    return output


@triton.jit
def _packed_recurrent_prefill_kernel(
    mixed_qkv_ptr,
    a_ptr,
    b_ptr,
    A_log_ptr,
    dt_bias_ptr,
    state_ptr,
    query_starts_ptr,
    positions_ptr,
    state_indices_ptr,
    output_ptr,
    mixed_row_stride: tl.constexpr,
    a_row_stride: tl.constexpr,
    b_row_stride: tl.constexpr,
    key_heads: tl.constexpr,
    value_heads: tl.constexpr,
    key_dim: tl.constexpr,
    value_dim: tl.constexpr,
    key_width: tl.constexpr,
    conv_width: tl.constexpr,
    scale: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    value_block = tl.program_id(0)
    sequence_head = tl.program_id(1)
    sequence = sequence_head // value_heads
    value_head = sequence_head % value_heads
    key_head = value_head // (value_heads // key_heads)
    start = tl.load(query_starts_ptr + sequence)
    end = tl.load(query_starts_ptr + sequence + 1)
    state_index = tl.load(
        state_indices_ptr + sequence * 2 + 1
    ).to(tl.int64)
    reset = tl.load(positions_ptr + start) == 0

    key_offsets = tl.arange(0, BK)
    value_offsets = value_block * BV + tl.arange(0, BV)
    key_mask = key_offsets < key_dim
    value_mask = value_offsets < value_dim
    state_mask = key_mask[:, None] & value_mask[None, :]
    state_offsets = (
        state_index * value_heads * key_dim * value_dim
        + value_head * key_dim * value_dim
        + key_offsets[:, None] * value_dim
        + value_offsets[None, :]
    )
    recurrent = tl.load(
        state_ptr + state_offsets,
        mask=state_mask,
        other=0.0,
    ).to(tl.float32)
    recurrent = tl.where(reset, 0.0, recurrent)
    A_log = tl.load(A_log_ptr + value_head).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + value_head).to(tl.float32)

    for step in range(MAX_TOKENS):
        token = start + step
        token_active = token < end
        packed = mixed_qkv_ptr + token * mixed_row_stride
        query = tl.load(
            packed + key_head * key_dim + key_offsets,
            mask=key_mask & token_active,
            other=0.0,
        ).to(tl.float32)
        key = tl.load(
            packed + key_width + key_head * key_dim + key_offsets,
            mask=key_mask & token_active,
            other=0.0,
        ).to(tl.float32)
        value = tl.load(
            packed
            + 2 * key_width
            + value_head * value_dim
            + value_offsets,
            mask=value_mask & token_active,
            other=0.0,
        ).to(tl.float32)
        query *= tl.rsqrt(
            tl.sum(query * query, axis=0) + 1e-6
        ) * scale
        key *= tl.rsqrt(tl.sum(key * key, axis=0) + 1e-6)
        a_value = tl.load(
            a_ptr + token * a_row_stride + value_head,
            mask=token_active,
            other=0.0,
        ).to(tl.float32)
        b_value = tl.load(
            b_ptr + token * b_row_stride + value_head,
            mask=token_active,
            other=0.0,
        ).to(tl.float32)
        softplus_input = a_value + dt_bias
        softplus = tl.where(
            softplus_input <= 20.0,
            tl.log(1.0 + tl.exp(softplus_input)),
            softplus_input,
        )
        decay = tl.exp(-tl.exp(A_log) * softplus)
        beta = tl.sigmoid(b_value)
        updated = recurrent * decay
        memory = tl.sum(updated * key[:, None], axis=0)
        delta = (value - memory) * beta
        updated += key[:, None] * delta[None, :]
        recurrent = tl.where(token_active, updated, recurrent)
        result = tl.sum(recurrent * query[:, None], axis=0)
        output_offsets = (
            (token * value_heads + value_head) * value_dim
            + value_offsets
        )
        tl.store(
            output_ptr + output_offsets,
            result,
            mask=value_mask & token_active,
        )
    tl.store(
        state_ptr + state_offsets,
        recurrent,
        mask=state_mask,
    )


def packed_recurrent_prefill(
    mixed_qkv: tensorplay.Tensor,
    a: tensorplay.Tensor,
    b: tensorplay.Tensor,
    A_log: tensorplay.Tensor,
    dt_bias: tensorplay.Tensor,
    state: tensorplay.Tensor,
    query_starts: tensorplay.Tensor,
    positions: tensorplay.Tensor,
    state_indices: tensorplay.Tensor,
    *,
    num_key_heads: int,
    scale: float,
    max_query_tokens: int,
) -> tensorplay.Tensor:
    tokens = mixed_qkv.shape[0]
    sequences = query_starts.numel() - 1
    if (
        mixed_qkv.ndim != 2
        or state.ndim != 4
        or a.shape != b.shape
        or a.shape[0] != tokens
        or positions.shape != (tokens,)
        or state_indices.shape != (sequences, 2)
        or max_query_tokens <= 0
    ):
        raise ValueError("packed GDN prefill metadata differs")
    if mixed_qkv.stride(1) != 1:
        mixed_qkv = mixed_qkv.contiguous()
    if a.stride(1) != 1:
        a = a.contiguous()
    if b.stride(1) != 1:
        b = b.contiguous()
    value_heads, key_dim, value_dim = state.shape[1:]
    key_width = num_key_heads * key_dim
    conv_width = 2 * key_width + value_heads * value_dim
    if (
        mixed_qkv.shape[1] != conv_width
        or a.shape[1] != value_heads
        or A_log.shape != (value_heads,)
        or dt_bias.shape != (value_heads,)
        or value_heads % num_key_heads
    ):
        raise ValueError("packed GDN prefill head geometry differs")
    if max_query_tokens >= 64 and key_dim <= 128 and value_dim <= 128:
        return _packed_chunk_prefill(
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            state,
            query_starts,
            positions,
            state_indices,
            num_key_heads=num_key_heads,
            scale=scale,
            max_query_tokens=max_query_tokens,
        )
    output = tensorplay.empty(
        (tokens, value_heads, value_dim),
        dtype=mixed_qkv.dtype,
        device=mixed_qkv.device,
    )
    block_k = triton.next_power_of_2(key_dim)
    block_v = 32 if value_dim >= 32 else triton.next_power_of_2(value_dim)
    max_tokens = triton.next_power_of_2(max_query_tokens)
    _packed_recurrent_prefill_kernel[
        (triton.cdiv(value_dim, block_v), sequences * value_heads)
    ](
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        state,
        query_starts,
        positions,
        state_indices,
        output,
        mixed_row_stride=mixed_qkv.stride(0),
        a_row_stride=a.stride(0),
        b_row_stride=b.stride(0),
        key_heads=num_key_heads,
        value_heads=value_heads,
        key_dim=key_dim,
        value_dim=value_dim,
        key_width=key_width,
        conv_width=conv_width,
        scale=scale,
        MAX_TOKENS=max_tokens,
        BK=block_k,
        BV=block_v,
        num_warps=4,
        num_stages=1,
    )
    return output


__all__ = ["causal_conv_prefill", "packed_recurrent_prefill"]
