from __future__ import annotations

import tensorplay
import tensorplay.nn.functional as F

from megainfer.runtime.kv_quant import (
    KVQuantMode,
    dequantize_tensor,
    kv_quant_of,
    kv_scale_of,
    quantize_tensor,
)

_RHT_CACHE: dict[tuple[int, str], tuple[tensorplay.Tensor, tensorplay.Tensor]] = {}


def get_rht_matrices(
    head_dim: int,
    device: tensorplay.device | str,
) -> tuple[tensorplay.Tensor, tensorplay.Tensor]:
    """Return ``(H, signs)`` for the randomized Hadamard transform."""
    if head_dim <= 0 or head_dim & (head_dim - 1):
        raise ValueError(f"RHT requires a power-of-two head_dim, got {head_dim}")
    key = (head_dim, str(device))
    cached = _RHT_CACHE.get(key)
    if cached is not None:
        return cached
    hadamard = tensorplay.ones((1, 1), dtype=tensorplay.float32, device=device)
    while hadamard.shape[0] < head_dim:
        hadamard = tensorplay.cat(
            [
                tensorplay.cat([hadamard, hadamard], dim=1),
                tensorplay.cat([hadamard, -hadamard], dim=1),
            ],
            dim=0,
        )
    generator = tensorplay.Generator(seed=0x9E3779B9)
    signs = (
        2.0
        * tensorplay.bernoulli(
            tensorplay.full((head_dim,), 0.5, device="cpu"),
            generator=generator,
        )
        - 1.0
    ).to(device)
    result = (hadamard.contiguous(), signs.contiguous())
    _RHT_CACHE[key] = result
    return result


def rht_enabled(quant) -> bool:
    """Whether INT4 Hadamard rotation is active for ``quant``."""
    return bool(
        quant is not None
        and quant.mode == KVQuantMode.INT4_PER_TOKEN_HEAD
        and quant.int4_use_rht
    )


def _rht_forward(values, quant, head_dim: int):
    if not rht_enabled(quant):
        return values
    matrix, signs = get_rht_matrices(head_dim, values.device)
    # Forward RHT is H @ (signs * x); in row form (x * signs) @ H.
    return (values.float() * signs) @ matrix


def _rht_inverse(values, quant, head_dim: int):
    if not rht_enabled(quant):
        return values
    matrix, signs = get_rht_matrices(head_dim, values.device)
    return ((values.float() @ matrix) * signs) / head_dim

# ---------------------------------------------------------------------------
# Generic (Triton-free) quantized KV cache helpers
#
# These operate on the raw cache tensor produced by ``PagedKVCache.layer``:
# shape ``(pages, page_size, heads, content_dim)`` with quantization metadata
# (and, for the dynamic modes, an inline fp32 scale view) attached.  The
# helpers restore the logical ``head_dim`` for entire caches or selected rows.
# ---------------------------------------------------------------------------

_E2M1_CODES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _cache_head_dim(quant, content_dim: int) -> int:
    """Recover the logical head_dim from a packed cache row width."""
    if quant.mode == KVQuantMode.INT4_PER_TOKEN_HEAD:
        return (content_dim - 4) * 2
    if quant.mode == KVQuantMode.NVFP4:
        return content_dim * 16 // 9
    if quant.mode == KVQuantMode.FP8_PER_TOKEN_HEAD:
        return content_dim - 4
    return content_dim


def _unpack_nibbles(packed):
    """Expand packed uint8 bytes into interleaved low/high 4-bit codes."""
    values = packed.to(tensorplay.int32)
    lo = values & 0xF
    hi = (values >> 4) & 0xF
    return tensorplay.stack((lo, hi), dim=-1).reshape(
        *packed.shape[:-1], packed.shape[-1] * 2
    )


def _pack_nibbles(codes) -> tensorplay.Tensor:
    """Pack two consecutive 4-bit codes into one uint8 byte."""
    lo = codes[..., 0::2].to(tensorplay.int32)
    hi = codes[..., 1::2].to(tensorplay.int32)
    return ((lo & 0xF) | ((hi & 0xF) << 4)).to(tensorplay.uint8)


def _decode_e2m1(codes):
    table = tensorplay.tensor(
        _E2M1_CODES, dtype=tensorplay.float32, device=codes.device
    )
    return table[codes.long()]


def _encode_e2m1(values):
    v = values.to(tensorplay.float32)
    magnitudes = tensorplay.tensor(
        (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0),
        dtype=tensorplay.float32,
        device=v.device,
    ).reshape((1,) * (v.ndim - 1) + (8,))
    distance = tensorplay.abs(magnitudes - tensorplay.abs(v).unsqueeze(-1))
    best = tensorplay.argmin(distance, dim=-1)
    return best + (v < 0).to(tensorplay.int32) * 8


def _decode_e4m3(byte_tensor):
    bits = byte_tensor.to(tensorplay.int32)
    sign = 1.0 - 2.0 * (((bits >> 7) & 1).to(tensorplay.float32))
    exponent = (bits >> 3) & 0xF
    mantissa_f = (bits & 0x7).to(tensorplay.float32) / 8.0
    subnormal = mantissa_f / 64.0  # 2^-6 * mant / 8
    normal = tensorplay.exp2(exponent.to(tensorplay.float32) - 7.0) * (
        1.0 + mantissa_f
    )
    special = tensorplay.where(
        (bits & 0x7) == 0,
        tensorplay.full_like(normal, float("inf")),
        tensorplay.full_like(normal, float("nan")),
    )
    magnitude = tensorplay.where(
        exponent == 0,
        subnormal,
        tensorplay.where(exponent == 15, special, normal),
    )
    return sign * magnitude


def _encode_e4m3(values):
    v = values.to(tensorplay.float32)
    magnitude = tensorplay.abs(v)
    exponent = tensorplay.floor(
        tensorplay.log2(tensorplay.clamp(magnitude, min=1e-12))
    ).to(tensorplay.int32)
    exponent = tensorplay.clamp(exponent + 7, 1, 14)
    mantissa_f = magnitude / tensorplay.exp2((exponent - 7).to(tensorplay.float32))
    mantissa = tensorplay.floor((mantissa_f - 1.0) * 8.0 + 0.5).to(tensorplay.int32)
    mantissa = tensorplay.clamp(mantissa, 0, 7)
    bits = (exponent << 3) | mantissa
    bits = bits | ((v < 0).to(tensorplay.int32) << 7)
    return bits.to(tensorplay.uint8)


def dequantize_cache_to_dtype(
    cache_tensor: tensorplay.Tensor,
    quant,
    which: str,
    output_dtype: tensorplay.dtype,
    scale: tensorplay.Tensor | None = None,
) -> tensorplay.Tensor:
    """Decode a whole quantized KV cache (or a gathered tile) to ``output_dtype``.

    The returned tensor has the same leading dimensions as ``cache_tensor`` and
    the logical ``head_dim`` as its last dimension.  ``scale`` is the optional
    inline scale for dynamic modes; when omitted it is read from
    ``kv_scale_of(cache_tensor)``.
    """
    if quant is None:
        return cache_tensor.to(output_dtype)
    mode = quant.mode
    content_dim = cache_tensor.shape[-1]
    head_dim = _cache_head_dim(quant, content_dim)
    data = cache_tensor[..., :head_dim]
    if mode in (KVQuantMode.FP8_PER_TENSOR, KVQuantMode.FP8_PER_HEAD):
        return dequantize_tensor(data, quant, which, output_dtype)
    if mode == KVQuantMode.FP8_PER_TOKEN_HEAD:
        inline = kv_scale_of(cache_tensor) if scale is None else scale
        if inline is None:
            raise RuntimeError("fp8_per_token_head cache has no inline scale view")
        # Removing the inline scale bytes leaves strided fp8 rows. Compact
        # them as bytes because the CUDA copy kernel cannot copy this fp8 view.
        data = data.view(tensorplay.uint8).contiguous().view(data.dtype)
        return tensorplay.dequantize_affine_float8(
            data, inline[..., None], output_dtype
        )
    if mode == KVQuantMode.INT4_PER_TOKEN_HEAD:
        codes = _unpack_nibbles(
            cache_tensor[..., : head_dim // 2]
        ).to(tensorplay.float32)
        inline = kv_scale_of(cache_tensor) if scale is None else scale
        if inline is None:
            raise RuntimeError("int4_per_token_head cache has no inline scale view")
        bits = inline.view(tensorplay.int32)
        zero_point = (bits & 0xF).to(tensorplay.float32)
        values = (bits & -16).view(tensorplay.float32)
        decoded = (codes - zero_point[..., None]) * values[..., None]
        # The Triton INT4 write kernel stores RHT-rotated values; undo the
        # rotation so Python gather/SDPA paths see the original K/V space.
        return _rht_inverse(decoded, quant, head_dim).to(output_dtype)
    if mode == KVQuantMode.NVFP4:
        codes = _unpack_nibbles(cache_tensor[..., : head_dim // 2])
        scale_bytes = cache_tensor[
            ..., head_dim // 2 : head_dim // 2 + head_dim // 16
        ]
        block_scale = _decode_e4m3(scale_bytes).repeat_interleave(16, dim=-1)
        values = (
            _decode_e2m1(codes)
            * block_scale
            * float(quant.nvfp4_global_scale)
        )
        return values.to(output_dtype)
    raise RuntimeError(f"unsupported KV quantization mode: {quant.mode}")


def gather_cache_to_dtype(
    cache: tensorplay.Tensor,
    slots: tensorplay.Tensor,
    quant,
    which: str,
    output_dtype: tensorplay.dtype,
) -> tensorplay.Tensor:
    """Gather the packed KV rows and decode only the selected slots."""
    heads, content_dim = cache.shape[-2:]
    flat = cache.reshape(-1, heads, content_dim)
    if quant is not None and quant.mode.is_fp8:
        # CUDA index_select supports byte rows even when it cannot gather fp8.
        packed = flat.view(tensorplay.uint8).index_select(0, slots).view(cache.dtype)
    else:
        packed = flat.index_select(0, slots)
    scale = kv_scale_of(cache)
    if scale is not None:
        scale = scale.flatten(0, 1).index_select(0, slots)
    return dequantize_cache_to_dtype(packed, quant, which, output_dtype, scale)


def _write_inline_scale(cache_tensor, slots, values, page_size: int) -> None:
    view = kv_scale_of(cache_tensor)
    if view is None:
        raise RuntimeError("dynamic KV cache has no inline scale view")
    view[slots // page_size, slots % page_size] = values.to(view.dtype)


def quantize_cache_rows(
    values: tensorplay.Tensor,
    cache_tensor: tensorplay.Tensor,
    quant,
    which: str,
    slots: tensorplay.Tensor,
    *,
    page_size: int,
) -> None:
    """Quantize ``[tokens, heads, head_dim]`` values into cache rows at ``slots``.

    The Python implementation covers every mode (including the dynamic ones)
    without requiring Triton, and writes the inline scale where applicable.
    """
    heads = cache_tensor.shape[-2]
    content_dim = cache_tensor.shape[-1]
    head_dim = values.shape[-1]
    flat = cache_tensor.view(-1, heads, content_dim)
    if quant is None:
        src = values if values.dtype == cache_tensor.dtype else values.to(cache_tensor.dtype)
        flat.index_copy_(0, slots, src)
        return
    mode = quant.mode
    if mode == KVQuantMode.FP8_PER_TOKEN_HEAD:
        v = values.float()
        scale = tensorplay.clamp(v.abs().amax(dim=-1) / quant.quant_max, min=1e-6)
        # Cast through the native fp8 op: a plain ``to(fp8)`` is not supported
        # on every device (e.g. CUDA in this build).
        q = tensorplay.quantize_affine_float8(
            v, scale[..., None], cache_tensor.dtype
        )
        flat[slots, :, :head_dim] = q
        _write_inline_scale(cache_tensor, slots, scale, page_size)
        return
    if mode == KVQuantMode.INT4_PER_TOKEN_HEAD:
        # vLLM rotates before INT4 quantization to gaussianize the data.
        v = _rht_forward(values.float(), quant, head_dim)
        lo = v.amin(dim=-1)
        hi = v.amax(dim=-1)
        scale = tensorplay.clamp((hi - lo) / 15.0, min=1e-6)
        negative = -lo < 0
        zero_point = tensorplay.where(
            negative,
            tensorplay.floor(-lo / scale - 0.5),
            tensorplay.floor(-lo / scale + 0.5),
        )
        zero_point = tensorplay.clamp(zero_point, 0, 15).to(tensorplay.int32)
        codes = v / scale[..., None] + zero_point[..., None].to(tensorplay.float32)
        codes = tensorplay.where(
            codes >= 0,
            tensorplay.floor(codes + 0.5),
            tensorplay.floor(codes - 0.5),
        )
        codes = tensorplay.clamp(codes, 0, 15).to(tensorplay.int32)
        flat[slots, :, : head_dim // 2] = _pack_nibbles(codes)
        bits = scale.view(tensorplay.int32)
        packed_scale = ((bits & -16) | (zero_point & 0xF)).view(tensorplay.float32)
        _write_inline_scale(cache_tensor, slots, packed_scale, page_size)
        return
    if mode == KVQuantMode.NVFP4:
        v = values.float() / float(quant.nvfp4_global_scale)
        blocks = v.reshape(*v.shape[:-1], head_dim // 16, 16)
        block_scale = tensorplay.clamp(blocks.abs().amax(dim=-1) / 6.0, min=1e-6)
        scale_bytes = _encode_e4m3(block_scale)
        decoded = _decode_e4m3(scale_bytes).repeat_interleave(16, dim=-1)
        codes = _encode_e2m1(v / decoded)
        flat[slots, :, : head_dim // 2] = _pack_nibbles(codes)
        flat[slots, :, head_dim // 2 : head_dim // 2 + head_dim // 16] = scale_bytes
        return
    stored = quantize_tensor(values, quant, which)
    flat[slots, :, :head_dim] = stored


def rms_norm(
    x: tensorplay.Tensor,
    weight: tensorplay.Tensor,
    eps: float,
) -> tensorplay.Tensor:
    variance = x.float().pow(2).mean(dim=-1, keepdim=True)
    normalized = x.float() * tensorplay.rsqrt(variance + eps)
    return (normalized * weight.float()).to(dtype=x.dtype)


def fused_add_rms_norm(
    x: tensorplay.Tensor,
    residual: tensorplay.Tensor,
    weight: tensorplay.Tensor,
    eps: float,
) -> tuple[tensorplay.Tensor, tensorplay.Tensor]:
    if x.device.type == "mps":
        from megainfer.kernels import ops as kernel_ops

        native = kernel_ops._mps_rms_norm_native(
            x, weight, eps, residual=residual, weight_offset=False
        )
        if native is not None:
            return native  # type: ignore[return-value]
    updated_residual = residual + x
    return rms_norm(updated_residual, weight, eps), updated_residual


def offset_rms_norm(
    x: tensorplay.Tensor,
    weight: tensorplay.Tensor,
    eps: float,
) -> tensorplay.Tensor:
    if x.device.type == "mps":
        from megainfer.kernels import ops as kernel_ops

        native = kernel_ops._mps_rms_norm_native(
            x, weight, eps, residual=None, weight_offset=True
        )
        if native is not None:
            return native  # type: ignore[return-value]
    variance = x.float().pow(2).mean(dim=-1, keepdim=True)
    normalized = x.float() * tensorplay.rsqrt(variance + eps)
    return (normalized * (1.0 + weight.float())).to(dtype=x.dtype)


def fused_add_offset_rms_norm(
    x: tensorplay.Tensor,
    residual: tensorplay.Tensor,
    weight: tensorplay.Tensor,
    eps: float,
) -> tuple[tensorplay.Tensor, tensorplay.Tensor]:
    if x.device.type == "mps":
        from megainfer.kernels import ops as kernel_ops

        native = kernel_ops._mps_rms_norm_native(
            x, weight, eps, residual=residual, weight_offset=True
        )
        if native is not None:
            return native  # type: ignore[return-value]
    updated_residual = residual + x
    return (
        offset_rms_norm(updated_residual, weight, eps),
        updated_residual,
    )


def silu_and_mul(gate_up: tensorplay.Tensor) -> tensorplay.Tensor:
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up


def moe_topk_softmax(
    router_logits: tensorplay.Tensor,
    top_k: int,
    *,
    normalize: bool,
    gating: str = "softmax",
) -> tuple[tensorplay.Tensor, tensorplay.Tensor]:
    """Reference routing: ``softmax/sigmoid -> topk -> optional renorm``."""

    logits = router_logits.float()
    if gating == "sigmoid":
        scores = tensorplay.sigmoid(logits)
        topk_weights, topk_ids = tensorplay.topk(scores, top_k, dim=-1)
        if normalize:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    elif gating == "softmax":
        topk_weights, topk_ids = tensorplay.topk(logits, top_k, dim=-1)
        if normalize:
            topk_weights = tensorplay.softmax(topk_weights, dim=-1)
        else:
            full_probabilities = tensorplay.softmax(logits, dim=-1)
            topk_weights = tensorplay.gather(
                full_probabilities,
                -1,
                topk_ids,
            )
    else:
        raise ValueError("gating must be softmax or sigmoid")
    return topk_weights.float(), topk_ids.long()


_CPU_STEP_CACHE: dict[str, object] | None = None


def begin_cpu_step_cache() -> dict[str, object] | None:
    """Enable per-forward-pass CPU metadata reuse across layers."""
    global _CPU_STEP_CACHE
    prev = _CPU_STEP_CACHE
    _CPU_STEP_CACHE = {}
    return prev


def end_cpu_step_cache(prev: dict[str, object] | None) -> None:
    """Restore previous CPU step cache state and release step references."""
    global _CPU_STEP_CACHE
    _CPU_STEP_CACHE = prev


def rope_and_cache_write(
    query: tensorplay.Tensor,
    key: tensorplay.Tensor,
    value: tensorplay.Tensor,
    positions: tensorplay.Tensor,
    slot_mapping: tensorplay.Tensor,
    cos_cache: tensorplay.Tensor,
    sin_cache: tensorplay.Tensor,
    key_cache: tensorplay.Tensor,
    value_cache: tensorplay.Tensor,
    active: tensorplay.Tensor | None = None,
) -> tensorplay.Tensor:
    if query.shape[0] == 0:
        return query
    half = query.shape[-1] // 2
    quant = kv_quant_of(key_cache)
    step_cache = _CPU_STEP_CACHE if query.device.type == "cpu" else None
    if step_cache is not None:
        key_id = (
            id(cos_cache),
            id(sin_cache),
            id(positions),
            id(slot_mapping),
            id(active),
            query.dtype,
        )
        cached = step_cache.get("rope")
        if cached is not None and cached[0] == key_id:
            cos, sin, all_active, active_slots = (
                cached[1],
                cached[2],
                cached[3],
                cached[4],
            )
        else:
            pos_idx = (
                positions if positions.dtype == tensorplay.int64 else positions.long()
            )
            cos = cos_cache.index_select(0, pos_idx)
            sin = sin_cache.index_select(0, pos_idx)
            if cos.dtype != query.dtype:
                cos = cos.to(query.dtype)
            if sin.dtype != query.dtype:
                sin = sin.to(query.dtype)
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
            all_active = active is None or bool(active.all().item())
            if all_active:
                active_slots = (
                    slot_mapping
                    if slot_mapping.dtype == tensorplay.int64
                    else slot_mapping.long()
                )
            else:
                assert active is not None
                active_slots = slot_mapping[active].long()
            step_cache["rope"] = (key_id, cos, sin, all_active, active_slots)
    else:
        pos_idx = positions if positions.dtype == tensorplay.int64 else positions.long()
        cos = cos_cache.index_select(0, pos_idx)
        sin = sin_cache.index_select(0, pos_idx)
        if cos.dtype != query.dtype:
            cos = cos.to(query.dtype)
        if sin.dtype != query.dtype:
            sin = sin.to(query.dtype)
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        all_active = active is None or (
            query.device.type == "cpu" and bool(active.all().item())
        )
        if all_active:
            active_slots = (
                slot_mapping
                if slot_mapping.dtype == tensorplay.int64
                else slot_mapping.long()
            )
        elif quant is not None:
            assert active is not None
            active_slots = slot_mapping[active].long()
        else:
            active_slots = (
                slot_mapping
                if slot_mapping.dtype == tensorplay.int64
                else slot_mapping.long()
            )

    from tensorplay.ops import mega as _mega_ops

    if (
        (
            query.device.type == "mps"
            or _mega_ops.has_mega_op("fused_rope", query.device)
        )
        and query.dim() == 3
        and key.dim() == 3
        and query.dtype == key.dtype
        and query.dtype in (tensorplay.float16, tensorplay.bfloat16, tensorplay.float32)
        and int(query.shape[-1]) % 2 == 0
        and int(cos.shape[-1]) == half
    ):
        mega_ops = _mega_ops

        cos_3d = cos.squeeze(1).unsqueeze(0)  # [1, T, half]
        sin_3d = sin.squeeze(1).unsqueeze(0)  # [1, T, half]
        if query.shape[0] == 1:
            # Decode fast path: [1, H, 1, D] is already contiguous when T=1.
            q4 = query.unsqueeze(2)
            k4 = key.unsqueeze(2)
            qr4, kr4 = mega_ops.fused_rope(
                q4, k4, cos_3d, sin_3d, interleaved=False
            )
            query_rotated = qr4.squeeze(2)
            key_rotated = kr4.squeeze(2)
        else:
            q4 = query.transpose(0, 1).unsqueeze(0)
            k4 = key.transpose(0, 1).unsqueeze(0)
            qr4, kr4 = mega_ops.fused_rope(
                q4, k4, cos_3d, sin_3d, interleaved=False
            )
            query_rotated = qr4.squeeze(0).transpose(0, 1).contiguous()
            key_rotated = kr4.squeeze(0).transpose(0, 1).contiguous()
    else:
        query_first, query_second = query[..., :half], query[..., half:]
        key_first, key_second = key[..., :half], key[..., half:]
        query_rotated = tensorplay.cat(
            (
                query_first * cos - query_second * sin,
                query_second * cos + query_first * sin,
            ),
            dim=-1,
        )
        key_rotated = tensorplay.cat(
            (
                key_first * cos - key_second * sin,
                key_second * cos + key_first * sin,
            ),
            dim=-1,
        )
    page_size = key_cache.shape[1]
    if all_active:
        quantize_cache_rows(
            key_rotated,
            key_cache,
            quant,
            "key",
            active_slots,
            page_size=page_size,
        )
        quantize_cache_rows(
            value,
            value_cache,
            quant,
            "value",
            active_slots,
            page_size=page_size,
        )
        return query_rotated
    assert active is not None
    if quant is None:
        # Graph-capture-safe, zero-sync masked KV write.
        num_kv_heads = key_cache.shape[-2]
        content_dim = key_cache.shape[-1]
        flat_k = key_cache.view(-1, num_kv_heads, content_dim)
        flat_v = value_cache.view(-1, num_kv_heads, content_dim)
        k_src = (
            key_rotated
            if key_rotated.dtype == flat_k.dtype
            else key_rotated.to(flat_k.dtype)
        )
        v_src = value if value.dtype == flat_v.dtype else value.to(flat_v.dtype)
        mask_3d = active[:, None, None]
        if int(active.shape[0]) == 1:
            # Single-token decode fast path: no cross-row slot collision is
            # possible, and active_slots is already pre-initialized in shared
            # memory before graph capture (zero dynamic index allocations).
            old_k = flat_k.index_select(0, active_slots)
            old_v = flat_v.index_select(0, active_slots)
            flat_k.index_copy_(
                0, active_slots, tensorplay.where(mask_3d, k_src, old_k)
            )
            flat_v.index_copy_(
                0, active_slots, tensorplay.where(mask_3d, v_src, old_v)
            )
            return tensorplay.where(
                mask_3d, query_rotated, tensorplay.zeros_like(query_rotated)
            )
        # Batched masked write (T > 1): redirect inactive rows to an active
        # anchor row (writing its exact same value), or if every row is
        # inactive (e.g. graph capture warmup), write back slot 0's existing
        # value as a fixed-shape no-op. Pre-zero index buffers so host-side
        # bounds checks during graph capture always observe valid index 0 while
        # GPU replay writes the exact runtime slots before index_select/copy.
        num_rows = int(active.shape[0])
        idx_range = tensorplay.arange(
            num_rows, dtype=tensorplay.int64, device=active.device
        )
        first_idx = active.to(tensorplay.float32).argmax(dim=0)
        is_anchor = idx_range == first_idx
        anchor_slot = tensorplay.zeros(
            (1,), dtype=active_slots.dtype, device=active_slots.device
        )
        anchor_slot.copy_(
            (active_slots * is_anchor.to(active_slots.dtype)).sum(
                dim=0, keepdim=True
            )
        )
        anchor_active = (
            (active.to(tensorplay.int64).sum(dim=0, keepdim=True) > 0)[:, None, None]
        )
        eff_slots = tensorplay.zeros_like(active_slots)
        eff_slots.copy_(
            tensorplay.where(active, active_slots, anchor_slot.expand_as(active_slots))
        )
        anchor_weight_k = is_anchor.to(k_src.dtype)[:, None, None]
        anchor_weight_v = is_anchor.to(v_src.dtype)[:, None, None]
        anchor_new_k = (k_src * anchor_weight_k).sum(dim=0, keepdim=True)
        anchor_new_v = (v_src * anchor_weight_v).sum(dim=0, keepdim=True)
        anchor_k = tensorplay.where(
            anchor_active,
            anchor_new_k,
            flat_k.index_select(0, anchor_slot),
        ).expand_as(k_src)
        anchor_v = tensorplay.where(
            anchor_active,
            anchor_new_v,
            flat_v.index_select(0, anchor_slot),
        ).expand_as(v_src)
        flat_k.index_copy_(0, eff_slots, tensorplay.where(mask_3d, k_src, anchor_k))
        flat_v.index_copy_(0, eff_slots, tensorplay.where(mask_3d, v_src, anchor_v))
        return tensorplay.where(
            mask_3d, query_rotated, tensorplay.zeros_like(query_rotated)
        )
    k_active = key_rotated[active]
    v_active = value[active]
    quantize_cache_rows(
        k_active,
        key_cache,
        quant,
        "key",
        active_slots,
        page_size=page_size,
    )
    quantize_cache_rows(
        v_active,
        value_cache,
        quant,
        "value",
        active_slots,
        page_size=page_size,
    )
    return tensorplay.where(
        active[:, None, None],
        query_rotated,
        tensorplay.zeros_like(query_rotated),
    )


def paged_decode_attention(
    query: tensorplay.Tensor,
    key_cache: tensorplay.Tensor,
    value_cache: tensorplay.Tensor,
    block_tables: tensorplay.Tensor,
    sequence_lengths: tensorplay.Tensor,
    page_size: int,
) -> tensorplay.Tensor:
    batch_size, num_query_heads, head_dim = query.shape
    num_kv_heads = key_cache.shape[-2]
    query_per_kv = num_query_heads // num_kv_heads
    pages = int(block_tables.shape[1])
    quant = kv_quant_of(key_cache)
    inv_valid: tensorplay.Tensor | None = None
    static_fp8 = quant is not None and quant.mode in (
        KVQuantMode.FP8_PER_TENSOR,
        KVQuantMode.FP8_PER_HEAD,
    )
    if quant is None or static_fp8:
        if query.device.type == "cpu":
            step_cache = _CPU_STEP_CACHE
            key_id = (id(block_tables), id(sequence_lengths), page_size)
            cached = step_cache.get("decode") if step_cache is not None else None
            if cached is not None and cached[0] == key_id:
                width, page_ids, inv_valid = cached[1], cached[2], cached[3]
            else:
                max_seq = int(sequence_lengths.max().item())
                used_pages = max(
                    1, min(pages, (max_seq + page_size - 1) // page_size)
                )
                width = used_pages * page_size
                page_ids = (
                    block_tables[:, :used_pages].clamp(min=0).long().reshape(-1)
                )
                offsets = tensorplay.arange(width, device=query.device)
                inv_valid = ~(
                    (offsets[None, :] < sequence_lengths[:, None])[:, None, None, :]
                )
                if step_cache is not None:
                    step_cache["decode"] = (key_id, width, page_ids, inv_valid)
        else:
            width = pages * page_size
            page_ids = block_tables.clamp(min=0).long().reshape(-1)
            offsets = tensorplay.arange(width, device=query.device)
            inv_valid = ~(
                (offsets[None, :] < sequence_lengths[:, None])[:, None, None, :]
            )
        if quant is None:
            keys = key_cache.index_select(0, page_ids).reshape(
                batch_size, width, num_kv_heads, head_dim
            )
            values = value_cache.index_select(0, page_ids).reshape(
                batch_size, width, num_kv_heads, head_dim
            )
            if keys.dtype != query.dtype:
                keys = keys.to(query.dtype)
            if values.dtype != query.dtype:
                values = values.to(query.dtype)
        else:
            raw_k = (
                key_cache.view(tensorplay.uint8)
                .index_select(0, page_ids)
                .view(key_cache.dtype)
            )
            raw_v = (
                value_cache.view(tensorplay.uint8)
                .index_select(0, page_ids)
                .view(value_cache.dtype)
            )
            keys = dequantize_tensor(raw_k, quant, "key", query.dtype).reshape(
                batch_size, width, num_kv_heads, head_dim
            )
            values = dequantize_tensor(
                raw_v, quant, "value", query.dtype
            ).reshape(batch_size, width, num_kv_heads, head_dim)
    else:
        width = pages * page_size
        offsets = tensorplay.arange(width, device=query.device)
        valid = offsets[None, :] < sequence_lengths[:, None]
        inv_valid = ~valid[:, None, None, :]
        slots = (
            block_tables.long().unsqueeze(-1) * page_size
            + tensorplay.arange(
                page_size,
                device=query.device,
            )[None, None, :]
        ).reshape(batch_size, width)
        safe_slots = tensorplay.where(valid, slots, 0)
        # Gather only active slots before decoding/casting so portable & DCU
        # batched decode never copies or dequantizes idle cache pages, and keep
        # K/V in KV-head layout (zero repeat_interleave replication).
        flat_slots = safe_slots.reshape(-1)
        keys = gather_cache_to_dtype(
            key_cache, flat_slots, quant, "key", query.dtype
        ).reshape(batch_size, width, num_kv_heads, head_dim)
        values = gather_cache_to_dtype(
            value_cache, flat_slots, quant, "value", query.dtype
        ).reshape(batch_size, width, num_kv_heads, head_dim)
    grouped_query = query.reshape(
        batch_size, num_kv_heads, query_per_kv, head_dim
    )
    assert inv_valid is not None
    if query.device.type == "cpu" and query.dtype != tensorplay.float32:
        # Convert contiguous [B, L, H_kv, D] buffers before transposing so CPU
        # SIMD runs on dense rows, and stay in FP32 through the V matmul.
        keys_f = keys.float().transpose(1, 2)
        values_f = values.float().transpose(1, 2)
        scores = tensorplay.matmul(
            grouped_query.float(),
            keys_f.transpose(-2, -1),
        ) * (head_dim**-0.5)
        scores = scores.masked_fill(inv_valid, float("-inf"))
        probabilities = tensorplay.softmax(scores, dim=-1)
        return (
            tensorplay.matmul(probabilities, values_f)
            .to(query.dtype)
            .reshape(batch_size, num_query_heads, head_dim)
        )
    keys_t = keys.transpose(1, 2)
    values_t = values.transpose(1, 2)
    scores = tensorplay.matmul(
        grouped_query.float(),
        keys_t.float().transpose(-2, -1),
    ) * (head_dim**-0.5)
    scores = scores.masked_fill(inv_valid, float("-inf"))
    probabilities = tensorplay.softmax(scores, dim=-1).to(values_t.dtype)
    return tensorplay.matmul(probabilities, values_t).reshape(
        batch_size, num_query_heads, head_dim
    )


def routed_moe_decode(
    hidden_states: tensorplay.Tensor,
    gate_up_weight: tensorplay.Tensor,
    down_weight: tensorplay.Tensor,
    topk_ids: tensorplay.Tensor,
    topk_weights: tensorplay.Tensor,
) -> tensorplay.Tensor:
    if hidden_states.device.type != "cpu":
        from megainfer.kernels import ops as kernel_ops

        if kernel_ops._has_native_mega_op("grouped_mm", hidden_states):
            return kernel_ops.routed_moe_grouped_mega(
                hidden_states,
                gate_up_weight,
                down_weight,
                topk_ids,
                topk_weights,
            )
    output = tensorplay.zeros_like(hidden_states)
    num_experts = gate_up_weight.shape[0]
    for expert_index in range(num_experts):
        token_indices, route_indices = tensorplay.where(topk_ids == expert_index)
        if token_indices.numel() == 0:
            continue
        selected = hidden_states.index_select(0, token_indices)
        gate_up = F.linear(selected, gate_up_weight[expert_index])
        expert_output = F.linear(
            silu_and_mul(gate_up),
            down_weight[expert_index],
        )
        route_weights = topk_weights[token_indices, route_indices].to(
            expert_output.dtype
        )
        output.index_add_(
            0,
            token_indices,
            expert_output * route_weights[:, None],
        )
    return output


def greedy_argmax(logits: tensorplay.Tensor) -> tensorplay.Tensor:
    return tensorplay.argmax(logits, dim=-1)
