# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Native Layer-1 TokenRuntime offline batched static-KV/GDN rollout engine.

Provides high-throughput offline autoregressive rollout execution for dense GQA
and hybrid GatedDeltaNet models on top of Layer-0 TensorPlay contracts:

1. Full-stage static-KV/GDN ``tp.accelerator.Graph()`` capture
   (:class:`StageGraphDecodeRunner`), captured once per run with per-slot
   ``kv_pos_vec[B_mb]`` via fused ``F.kv_cache_update``,
   ``F.gdn_conv1d_silu_step``, ``F.gdn_decode_step``, and masked GQA SDPA.
2. Mid-flight continuous slot refill with zero graph re-capture: completed
   slots are harvested and persisted atomically, replacement prompts are
   left-padded and prefilled in one batch, left padding is stripped into
   ``[0:L_i]`` of the freed static KV/GDN slots, and the exact same captured
   graphs continue replaying.
3. Single-stage and two-stage dual-microbatch ping-pong overlap:
   ``Stage1(mb_cur)`` on device 1 overlaps with ``Stage0(mb_nxt)`` on device 0
   via async peer copies, dedicated streams, and events, with static per-device
   masks so only ``h0 [B_mb, 1, H]`` crosses stage boundaries.
4. On-device sampling + strided host EOS synchronization
   (``eos_check_stride=8``) with on-device ``</think>`` premature-EOS guarding.
5. Automatic OOM batch-size ladder (``96 -> 64 -> 48 -> 32 -> 24 -> 16 -> 8 -> 4 -> 2 -> 1``)
   and atomic ``fsync`` resumable JSONL chunk flushing keyed by ``prompt_id``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
import gc
import json
import os
from pathlib import Path
import time
from typing import Any

import tensorplay as tp
import tensorplay.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Public Configuration & Telemetry Contracts
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class BatchRolloutConfig:
    """Configuration for :func:`run_batched_rollout`."""

    device: str = "cuda:0"
    eos_ids: frozenset[int] = field(default_factory=lambda: frozenset({0}))
    pad_id: int = 0
    eos_strs: tuple[str, ...] = ("<|im_end|>", "<|endoftext|>", "</s>")
    think_close_ids: frozenset[int] = field(default_factory=frozenset)
    max_new_tokens: int = 1536
    temperature: float = 0.8
    top_p: float = 0.95
    top_k: int = 40
    batch_size: int = 96
    eos_check_stride: int = 8
    min_visible_tokens_after_think: int = 2
    record_logprobs: bool = True
    dual_microbatch: bool = True
    use_accel_graph: bool = True
    seed: int = 20261230
    log_prefix: str = "[BATCH-ROLLOUT]"
    resume_jsonl_path: Path | str | None = None
    callback_chunk_size: int | None = None
    refill_threshold: int | None = None
    verbose: bool = True

    def __post_init__(self) -> None:
        self.device = str(self.device)
        self.eos_ids = _normalize_int_set(self.eos_ids)
        self.think_close_ids = _normalize_int_set(self.think_close_ids)
        self.eos_strs = tuple(str(s) for s in self.eos_strs)
        self.pad_id = int(self.pad_id)
        self.max_new_tokens = int(self.max_new_tokens)
        self.temperature = float(self.temperature)
        self.top_p = float(self.top_p)
        self.top_k = int(self.top_k)
        self.batch_size = int(self.batch_size)
        self.eos_check_stride = int(self.eos_check_stride)
        self.min_visible_tokens_after_think = int(self.min_visible_tokens_after_think)
        self.seed = int(self.seed)
        if self.resume_jsonl_path is not None:
            self.resume_jsonl_path = Path(self.resume_jsonl_path)
        if self.callback_chunk_size is not None:
            self.callback_chunk_size = int(self.callback_chunk_size)
            if self.callback_chunk_size < 1:
                raise ValueError("callback_chunk_size must be >= 1")
        if self.refill_threshold is not None:
            self.refill_threshold = int(self.refill_threshold)
            if self.refill_threshold < 1:
                raise ValueError("refill_threshold must be >= 1")
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.eos_check_stride < 1:
            raise ValueError("eos_check_stride must be >= 1")
        if self.temperature < 0.0:
            raise ValueError("temperature must be >= 0.0")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError("top_p must be in (0.0, 1.0]")
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1")
        if self.min_visible_tokens_after_think < 0:
            raise ValueError("min_visible_tokens_after_think must be >= 0")


@dataclass(slots=True)
class BatchRolloutStats:
    """Execution telemetry returned alongside records by :func:`run_batched_rollout`."""

    total_items: int = 0
    resumed_count: int = 0
    generated_items: int = 0
    total_generated_tokens: int = 0
    total_exec_slots: int = 0
    slot_util: float = 1.0
    rollout_eff_tps: float = 0.0
    elapsed_s: float = 0.0
    graph_captures: int = 0
    graph_replays: int = 0
    continuous_refills: int = 0
    dual_mb_steps: int = 0
    oom_fallbacks: int = 0
    final_batch_size: int = 0
    used_static_kv: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_int_set(values: Iterable[int]) -> frozenset[int]:
    return frozenset(int(x) for x in values)


# ---------------------------------------------------------------------------
# 2. Multi-Chip Device, Stream, Graph & Context Helpers
# ---------------------------------------------------------------------------


def inference_context(*, amp_enabled: bool = False) -> Any:
    """Use ``tp.inference_mode()`` on native BF16/FP32; fall back to ``tp.no_grad()`` under AMP."""
    if not amp_enabled:
        inf_fn = getattr(tp, "inference_mode", None)
        if callable(inf_fn):
            return inf_fn()
    return tp.no_grad()


def _device_type(device: Any) -> str:
    try:
        return str(tp.device(device).type)
    except Exception:
        return str(device).split(":", 1)[0]


def _is_accelerator_device(device: Any) -> bool:
    return _device_type(device) != "cpu"


def _device_module(device: Any) -> Any | None:
    dtype_str = _device_type(device)
    if dtype_str == "cpu":
        return None
    mod = getattr(tp, dtype_str, None)
    if mod is not None:
        return mod
    if dtype_str in ("dcu", "rocm", "hip"):
        return getattr(tp, "cuda", None)
    return None


def is_accelerator_graph_supported(device: Any) -> bool:
    """Device-agnostic graph support probe via ``tp.accelerator.is_graph_supported``."""
    if not _is_accelerator_device(device):
        return False
    acc = getattr(tp, "accelerator", None)
    check = getattr(acc, "is_graph_supported", None) if acc is not None else None
    if not callable(check):
        return False
    try:
        return bool(check(device))
    except TypeError:
        try:
            return bool(check())
        except Exception:
            return False
    except Exception:
        return False


def _device_ctx(device: Any) -> Any:
    mod = _device_module(device)
    ctx_fn = getattr(mod, "device", None) if mod is not None else None
    if callable(ctx_fn):
        return ctx_fn(device)
    return nullcontext()


def _stream_ctx(device: Any, stream: Any) -> Any:
    if stream is None:
        return nullcontext()
    mod = _device_module(device)
    ctx_fn = getattr(mod, "stream", None) if mod is not None else None
    if callable(ctx_fn):
        return ctx_fn(stream)
    return nullcontext()


def _create_stream(device: Any) -> Any | None:
    mod = _device_module(device)
    stream_cls = getattr(mod, "Stream", None) if mod is not None else None
    if not callable(stream_cls):
        return None
    try:
        return stream_cls(device=device)
    except TypeError:
        try:
            idx = tp.device(device).index
            return stream_cls(0 if idx is None else idx)
        except Exception:
            return None
    except Exception:
        return None


def _current_stream(device: Any) -> Any | None:
    mod = _device_module(device)
    fn = getattr(mod, "current_stream", None) if mod is not None else None
    if not callable(fn):
        return None
    try:
        return fn(device)
    except Exception:
        return None


def _create_event(device: Any) -> Any | None:
    mod = _device_module(device)
    event_cls = getattr(mod, "Event", None) if mod is not None else None
    if not callable(event_cls):
        return None
    try:
        return event_cls()
    except Exception:
        return None


def _wait_stream(target: Any, source: Any) -> None:
    if target is not None and source is not None and hasattr(target, "wait_stream"):
        target.wait_stream(source)


def _sync_stream(device: Any, stream: Any) -> None:
    if stream is not None and hasattr(stream, "synchronize"):
        stream.synchronize()
        return
    if _is_accelerator_device(device):
        sync = getattr(getattr(tp, "accelerator", None), "synchronize", None)
        if callable(sync):
            sync(device)


def _empty_accelerator_cache(device: Any) -> None:
    if not _is_accelerator_device(device):
        return
    acc = getattr(tp, "accelerator", None)
    fn = getattr(acc, "empty_cache", None) if acc is not None else None
    if callable(fn):
        try:
            fn()
            return
        except Exception:
            pass
    mod = _device_module(device)
    mod_fn = getattr(mod, "empty_cache", None) if mod is not None else None
    if callable(mod_fn):
        try:
            mod_fn()
        except Exception:
            pass


def _is_oom_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(
        needle in msg
        for needle in (
            "out of memory",
            "cuda oom",
            "hip out of memory",
            "hiperrormemoryallocation",
            "alloc failed",
            "memory allocation",
        )
    )


_OOM_BATCH_LADDER = (96, 64, 48, 32, 24, 16, 8, 4, 2, 1)


def _next_oom_batch_size(cur_bsz: int) -> int:
    for step in _OOM_BATCH_LADDER:
        if step < cur_bsz:
            return step
    return max(1, cur_bsz // 2)


# ---------------------------------------------------------------------------
# 3. Prompt Encoding, Decoding & Resumable JSONL Utilities
# ---------------------------------------------------------------------------


def resolve_eos_token_ids(chat_engine: Any) -> list[int]:
    """Resolve EOS token IDs from a ``ChatTemplateEngine`` or tokenizer."""
    tok = getattr(chat_engine, "_tokenizer", None) or getattr(chat_engine, "tokenizer", None)
    if tok is None and hasattr(chat_engine, "token_to_id"):
        tok = chat_engine
    ids: list[int] = []
    for cand in (
        getattr(tok, "eos_token_id", None),
        getattr(getattr(chat_engine, "spec", None), "eos_token_id", None),
    ):
        if isinstance(cand, int) and cand >= 0 and cand not in ids:
            ids.append(int(cand))
        elif isinstance(cand, (list, tuple)):
            for x in cand:
                if isinstance(x, int) and x >= 0 and int(x) not in ids:
                    ids.append(int(x))
    if tok is not None and hasattr(tok, "token_to_id"):
        for s in ("<|im_end|>", "<|endoftext|>", "</s>", "<|eot_id|>"):
            tid = tok.token_to_id(s)
            if tid is not None and int(tid) >= 0 and int(tid) not in ids:
                ids.append(int(tid))
    return ids or [0]


def render_and_encode_prompt(
    chat_engine: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    reasoning_effort: str = "medium",
    max_prompt_tokens: int = 1024,
    tools: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[list[int], bool]:
    """Render and encode chat messages, returning ``(prompt_token_ids, opened_think)``."""
    think_kwargs: dict[str, Any] = {
        "enable_thinking": reasoning_effort != "none",
        "reasoning_effort": reasoning_effort,
    }
    if tools:
        think_kwargs["tools"] = list(tools)
    rendered = chat_engine.render(
        list(messages), add_generation_prompt=True, template_kwargs=think_kwargs
    ).text
    enc = chat_engine.encode(
        list(messages), add_generation_prompt=True, template_kwargs=think_kwargs
    )
    tok = getattr(chat_engine, "_tokenizer", None) or getattr(chat_engine, "tokenizer", None)
    pad_fallback = int(getattr(tok, "pad_token_id", None) or 0)
    p_ids = [int(t) for t in enc.token_ids][-max(1, int(max_prompt_tokens)) :] or [pad_fallback]
    opened = rendered.rstrip().endswith("<think>")
    return p_ids, opened


def decode_completion_ids(
    tokenizer: Any | None,
    token_ids: Sequence[int],
    *,
    eos_ids: frozenset[int],
    eos_strs: Sequence[str],
    opened_think: bool,
) -> str:
    """Decode generated token IDs into clean raw text preserving ``<think>...</think>``."""
    trimmed = [int(t) for t in token_ids]
    while trimmed and trimmed[-1] in eos_ids:
        trimmed.pop()
    decoded = (
        str(tokenizer.decode(trimmed, skip_special_tokens=False)) if tokenizer is not None else ""
    )
    for es in eos_strs:
        if es:
            decoded = decoded.replace(es, "")
    if opened_think and not decoded.lstrip().startswith("<think>"):
        decoded = "<think>\n" + decoded
    return decoded


def load_resumed_jsonl(path: Path | str) -> dict[str, dict[str, Any]]:
    """Load already-completed rollout records keyed by ``prompt_id`` (or ``id``)."""
    src = Path(path)
    done: dict[str, dict[str, Any]] = {}
    if not src.is_file():
        return done
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        pid = str(row.get("prompt_id") or row.get("id") or "")
        if pid:
            done[pid] = row
    return done


def append_jsonl_chunk(path: Path | str, rows: Sequence[Mapping[str, Any]]) -> None:
    """Append a completed batch of rollout records to JSONL with immediate ``fsync``."""
    if not rows:
        return
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(dict(row), ensure_ascii=False) + "\n" for row in rows)
    with open(dst, "a", encoding="utf-8") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())


# ---------------------------------------------------------------------------
# 4. Full-Stage Static-KV/GDN Accelerator Graph Runner (Per-Slot KV Pos)
# ---------------------------------------------------------------------------


def _can_static_kv_decode(model: Any, start_layer: int, end_layer: int) -> bool:
    if not (
        hasattr(model, "layers")
        and hasattr(model, "embed_tokens")
        and hasattr(model, "norm")
        and callable(getattr(model, "_project_logits", None))
        and hasattr(model, "config")
    ):
        return False
    if int(getattr(model.config, "num_loops", 1)) != 1:
        return False
    if getattr(model, "cp_group", None) is not None:
        return False
    layers = model.layers
    if not layers or end_layer > len(layers) or start_layer < 0 or start_layer >= end_layer:
        return False
    for li in range(start_layer, end_layer):
        layer = layers[li]
        if getattr(layer, "is_gdn", False):
            if getattr(layer, "linear_attn", None) is None:
                return False
        else:
            attn = getattr(layer, "self_attn", None)
            if attn is None or not (
                hasattr(attn, "q_proj") and hasattr(attn, "k_proj") and hasattr(attn, "v_proj")
            ):
                return False
            if (
                getattr(attn, "sinks", None) is not None
                or int(getattr(attn, "sliding_window", 0)) > 0
            ):
                return False
        if hasattr(getattr(layer, "mlp", None), "gate"):
            return False
    return True


def _attn_static_decode_step(
    attn: Any,
    hidden: tp.Tensor,
    rot: Any,
    position_ids: tp.Tensor,
    amask_full: tp.Tensor,
    k_buf: tp.Tensor,
    v_buf: tp.Tensor,
    kv_pos_vec: tp.Tensor,
) -> tp.Tensor:
    bsz, length, _ = hidden.shape
    q_raw = attn.q_proj(hidden)
    k_raw = attn.k_proj(hidden)
    v_raw = attn.v_proj(hidden)
    attn_gate = None
    if getattr(attn, "attn_output_gate", False):
        q_pair = q_raw.reshape(bsz, length, attn.num_heads, 2, attn.head_dim)
        q = q_pair[:, :, :, 0, :]
        attn_gate = q_pair[:, :, :, 1, :].reshape(bsz, length, attn.num_heads * attn.head_dim)
    else:
        q = q_raw.reshape(bsz, length, attn.num_heads, attn.head_dim)
    k = k_raw.reshape(bsz, length, attn.num_kv_heads, attn.head_dim)
    v = v_raw.reshape(bsz, length, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
    if getattr(attn, "q_norm", None) is not None:
        q = attn.q_norm(q)
    if getattr(attn, "k_norm", None) is not None:
        k = attn.k_norm(k)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    if getattr(attn, "use_rope", True):
        if hasattr(rot, "apply_qk"):
            q, k = rot.apply_qk(q, k, position_ids, start_pos=None)
        else:
            q = rot.apply(q, position_ids)
            k = rot.apply(k, position_ids)
        if getattr(attn, "qk_l2_norm", False):
            eps = float(getattr(attn, "eps", 1e-6))
            q = (q.float() * tp.rsqrt(q.float().square().mean(dim=-1, keepdim=True) + eps)).to(
                q.dtype
            )
            k = (k.float() * tp.rsqrt(k.float().square().mean(dim=-1, keepdim=True) + eps)).to(
                k.dtype
            )
    elif float(getattr(attn, "attn_temp_scale", 0.0)) > 0.0:
        pos_f = position_ids.float()
        scales = (
            (
                tp.log(tp.floor((pos_f + 1.0) / attn.attn_temp_floor) + 1.0)
                * attn.attn_temp_scale
                + 1.0
            )
            .to(q.dtype)
            .reshape(bsz, 1, length, 1)
        )
        q = q * scales

    F.kv_cache_update(k_buf, v_buf, k, v, kv_pos_vec)

    if amask_full.dtype == tp.bool:
        attn_m = amask_full.reshape(bsz, 1, 1, int(k_buf.shape[2]))
    else:
        attn_m = amask_full.to(tp.bool).reshape(bsz, 1, 1, int(k_buf.shape[2]))
    sdpa_kwargs: dict[str, Any] = {
        "is_causal": False,
        "enable_gqa": True,
        "attn_mask": attn_m,
    }
    if getattr(attn, "attention_multiplier", None):
        sdpa_kwargs["scale"] = attn.attention_multiplier
    attended = F.scaled_dot_product_attention(q, k_buf, v_buf, **sdpa_kwargs)
    flat = attended.transpose(1, 2).reshape(bsz, length, -1)
    if attn_gate is not None:
        flat = flat * tp.sigmoid(attn_gate)
    return attn.o_proj(flat)


def _gdn_static_decode_step(
    lin: Any,
    hidden: tp.Tensor,
    gdn_mask: tp.Tensor,
    conv_buf: tp.Tensor,
    state_buf: tp.Tensor,
) -> tp.Tensor:
    batch = int(hidden.shape[0])
    mixed_qkv = lin.in_proj_qkv(hidden)
    z = lin.in_proj_z(hidden)
    b = lin.in_proj_b(hidden)
    a = lin.in_proj_a(hidden)

    conv_out = F.gdn_conv1d_silu_step(
        conv_buf, mixed_qkv, lin.conv1d.weight, lin.conv1d.bias, gdn_mask
    )
    q, k, v = conv_out.squeeze(1).split((lin.key_width, lin.key_width, lin.value_width), dim=-1)
    q = q.reshape(batch, lin.num_key_heads, lin.key_head_dim)
    k = k.reshape(batch, lin.num_key_heads, lin.key_head_dim)
    v = v.reshape(batch, lin.num_value_heads, lin.value_head_dim)
    a_2d = a.reshape(batch, lin.num_value_heads)
    b_2d = b.reshape(batch, lin.num_value_heads)
    z_3d = z.reshape(batch, lin.num_value_heads, lin.value_head_dim)
    gated = F.gdn_decode_step(
        q,
        k,
        v,
        a_2d,
        b_2d,
        lin.A_log,
        lin.dt_bias,
        state_buf,
        lin.norm.weight,
        z_3d,
        gdn_mask,
        scale=float(getattr(lin, "scale", lin.key_head_dim**-0.5)),
        eps=float(getattr(lin, "eps", 1e-6)),
        output_gate_sigmoid=(getattr(lin, "output_gate_type", "silu") == "sigmoid"),
    )
    return lin.out_proj(gated.reshape(batch, 1, lin.value_width))


def _run_layer_static_decode(
    layer: Any,
    hidden: tp.Tensor,
    rot: Any,
    pos: tp.Tensor,
    amask_full: tp.Tensor,
    gdn_mask: tp.Tensor,
    kv_pair: tuple[tp.Tensor, tp.Tensor],
    kv_pos_vec: tp.Tensor,
) -> tp.Tensor:
    res_mult = float(getattr(layer, "residual_multiplier", 1.0))
    residual = hidden
    normed = layer.input_layernorm(hidden)

    if getattr(layer, "is_gdn", False):
        lin = layer.linear_attn
        can_fused = (
            callable(getattr(F, "gdn_conv1d_silu_step", None))
            and callable(getattr(F, "gdn_decode_step", None))
            and hasattr(lin, "in_proj_qkv")
            and hasattr(lin, "conv1d")
            and hasattr(lin, "A_log")
            and hasattr(lin, "dt_bias")
            and hasattr(lin, "norm")
            and int(getattr(lin, "key_head_dim", 0)) <= 128
            and int(getattr(lin, "value_head_dim", 0)) <= 128
            and int(getattr(lin, "conv_kernel_dim", 0)) >= 2
        )
        if can_fused:
            attn_out = _gdn_static_decode_step(lin, normed, gdn_mask, kv_pair[0], kv_pair[1])
        else:
            lin._unpadded_fast_path = False
            h_out, (nc, ns) = layer(
                hidden,
                rot,
                pos,
                gdn_mask,
                past_key_value=(kv_pair[0].unsqueeze(1), kv_pair[1]),
                use_cache=True,
            )
            kv_pair[0].copy_(nc.squeeze(1) if nc.ndim == 4 else nc)
            kv_pair[1].copy_(ns)
            return h_out
    else:
        attn_out = _attn_static_decode_step(
            layer.self_attn,
            normed,
            rot,
            pos,
            amask_full,
            kv_pair[0],
            kv_pair[1],
            kv_pos_vec,
        )

    if getattr(layer, "parallel_attn_mlp", False):
        mlp_out = layer.mlp(normed)
        return residual + (attn_out + mlp_out) * res_mult
    if getattr(layer, "post_norm_sandwich", False):
        attn_out = layer.post_attention_layernorm(attn_out)
        hidden = residual + attn_out * res_mult
        residual = hidden
        hidden = layer.pre_feedforward_layernorm(hidden)
        hidden = layer.mlp(hidden)
        hidden = layer.post_feedforward_layernorm(hidden)
        return residual + hidden * res_mult
    hidden = residual + attn_out * res_mult
    residual = hidden
    hidden = layer.post_attention_layernorm(hidden)
    hidden = layer.mlp(hidden)
    return residual + hidden * res_mult


class StageGraphDecodeRunner:
    """Full-stage static-KV/GDN decode runner with per-slot ``kv_pos_vec`` and zero re-capture.

    Captured once at startup via ``tp.accelerator.Graph()`` on static buffers; supports
    mid-flight :meth:`fill_slots` continuous slot refill without invalidating the graph.
    """

    def __init__(
        self,
        model: Any,
        *,
        start_layer: int,
        end_layer: int,
        run_embed: bool,
        run_head: bool,
        bsz: int,
        max_kv_len: int,
        sample_pkv: Sequence[Any],
        hidden_dtype: Any,
        device: Any,
        stream: Any | None = None,
        pool: Any | None = None,
        enable_graph: bool = True,
    ) -> None:
        self.model = model
        self.start_layer = int(start_layer)
        self.end_layer = int(end_layer)
        self.run_embed = bool(run_embed)
        self.run_head = bool(run_head)
        self.bsz = int(bsz)
        self.max_kv_len = int(max_kv_len)
        self.device = device
        self.stream = stream
        self._owns_stream = False
        self.graph: Any = None
        self.graph_captured = False
        self.replays = 0

        rot_map = getattr(model, "_rotary_by_device", None)
        if isinstance(rot_map, dict) and str(device) in rot_map:
            self.rot = rot_map[str(device)]
        else:
            self.rot = model.rotary

        self.static_kv: list[tuple[tp.Tensor, tp.Tensor]] = []
        for offset, item in enumerate(sample_pkv):
            li = self.start_layer + offset
            if getattr(model.layers[li], "is_gdn", False):
                c0 = item[0].squeeze(1) if getattr(item[0], "ndim", 0) == 4 else item[0]
                c_shape = (self.bsz, *tuple(int(d) for d in c0.shape[1:]))
                s_shape = (self.bsz, *tuple(int(d) for d in item[1].shape[1:]))
                self.static_kv.append(
                    (
                        tp.zeros(c_shape, dtype=c0.dtype, device=device),
                        tp.zeros(s_shape, dtype=tp.float32, device=device),
                    )
                )
            else:
                k_shape = (
                    self.bsz,
                    int(item[0].shape[1]),
                    self.max_kv_len,
                    int(item[0].shape[3]),
                )
                v_shape = (
                    self.bsz,
                    int(item[1].shape[1]),
                    self.max_kv_len,
                    int(item[1].shape[3]),
                )
                self.static_kv.append(
                    (
                        tp.zeros(k_shape, dtype=item[0].dtype, device=device),
                        tp.zeros(v_shape, dtype=item[1].dtype, device=device),
                    )
                )

        hidden_size = int(model.config.hidden_size)
        self.cur_tok_buf = (
            tp.zeros((self.bsz, 1), dtype=tp.long, device=device) if self.run_embed else None
        )
        self.in_hidden_buf = (
            None
            if self.run_embed
            else tp.zeros((self.bsz, 1, hidden_size), dtype=hidden_dtype, device=device)
        )
        self.cur_pos_buf = tp.zeros((self.bsz, 1), dtype=tp.long, device=device)
        self.kv_pos_vec = tp.zeros((self.bsz,), dtype=tp.long, device=device)
        self.amask_buf = tp.zeros((self.bsz, self.max_kv_len), dtype=tp.bool, device=device)
        self.active_col_buf = tp.ones((self.bsz, 1), dtype=tp.long, device=device)
        self.active_col_bool = tp.ones((self.bsz, 1), dtype=tp.bool, device=device)
        self.out_buf: Any = None

        with _device_ctx(device):
            capture_stream = stream
            cur_stream = _current_stream(device)
            if capture_stream is None and _is_accelerator_device(device):
                capture_stream = _create_stream(device)
                if capture_stream is not None:
                    self.stream = capture_stream
                    self._owns_stream = True
            _wait_stream(capture_stream, cur_stream)

            with _stream_ctx(device, capture_stream):
                out0 = self._step_body()
                self.out_buf = tp.empty_like(out0)
                self.out_buf.copy_(out0)

                if enable_graph and is_accelerator_graph_supported(device):
                    try:
                        for _ in range(2):
                            self.out_buf.copy_(self._step_body())
                        _sync_stream(device, capture_stream)
                        g = tp.accelerator.Graph(pool=pool, device=device)
                        with tp.accelerator.graph(g, pool=pool, stream=capture_stream):
                            self.out_buf.copy_(self._step_body())
                        self.graph = g
                        self.graph_captured = True
                    except Exception:
                        self.graph = None
                        self.graph_captured = False

                # Reset scratch buffers after warmup/capture so all slots start clean.
                self.amask_buf.zero_()
                self.kv_pos_vec.zero_()
                self.cur_pos_buf.zero_()
                self.active_col_buf.zero_()
                self.active_col_bool.zero_()
                for a, b in self.static_kv:
                    a.zero_()
                    b.zero_()

            _wait_stream(cur_stream, capture_stream)

    def _step_body(self) -> tp.Tensor:
        model = self.model
        # Reveal each active slot's current KV column before attention (captured in graph).
        self.amask_buf.scatter_(1, self.kv_pos_vec.unsqueeze(1), self.active_col_bool)
        if self.run_embed:
            emb_mult = float(getattr(model.config, "embedding_multiplier", 1.0))
            hidden = model.embed_tokens(self.cur_tok_buf)
            if emb_mult != 1.0:
                hidden = hidden * emb_mult
        else:
            hidden = self.in_hidden_buf

        gdn_mask = self.active_col_buf
        for offset, li in enumerate(range(self.start_layer, self.end_layer)):
            hidden = _run_layer_static_decode(
                model.layers[li],
                hidden,
                self.rot,
                self.cur_pos_buf,
                self.amask_buf,
                gdn_mask,
                self.static_kv[offset],
                self.kv_pos_vec,
            )
        if self.run_head:
            hidden = model.norm(hidden)
            return model._project_logits(hidden)
        return hidden

    def _sync_owned_enter(self) -> Any | None:
        if self._owns_stream and self.stream is not None:
            cur = _current_stream(self.device)
            _wait_stream(self.stream, cur)
            return cur
        return None

    def _sync_owned_exit(self, cur: Any | None) -> None:
        if self._owns_stream and self.stream is not None:
            _wait_stream(cur, self.stream)

    def fill_slots(
        self,
        slot_ids: Sequence[int],
        prefill_pkv: Sequence[Any],
        prompt_lens: Sequence[int],
        pad_lens: Sequence[int],
    ) -> None:
        """Scatter ``K`` prefilled prompts into ``slot_ids`` (unpadded ``[0:L_j]``)."""
        if not slot_ids:
            return
        with _device_ctx(self.device):
            cur = self._sync_owned_enter()
            with _stream_ctx(self.device, self.stream):
                for j, s in enumerate(slot_ids):
                    l_j = int(prompt_lens[j])
                    pad_n = int(pad_lens[j])
                    self.amask_buf[s].zero_()
                    if l_j > 0:
                        self.amask_buf[s, :l_j].fill_(True)
                    self.kv_pos_vec[s].fill_(min(l_j, self.max_kv_len - 1))
                    self.cur_pos_buf[s, 0].fill_(l_j)
                    self.active_col_buf[s, 0].fill_(1)
                    self.active_col_bool[s, 0].fill_(True)
                    for offset, item in enumerate(prefill_pkv):
                        li = self.start_layer + offset
                        if getattr(self.model.layers[li], "is_gdn", False):
                            c0 = item[0].squeeze(1) if getattr(item[0], "ndim", 0) == 4 else item[0]
                            self.static_kv[offset][0][s].copy_(c0[j])
                            self.static_kv[offset][1][s].copy_(item[1][j].to(tp.float32))
                        else:
                            if l_j > 0:
                                self.static_kv[offset][0][s, :, :l_j, :].copy_(
                                    item[0][j, :, pad_n : pad_n + l_j, :]
                                )
                                self.static_kv[offset][1][s, :, :l_j, :].copy_(
                                    item[1][j, :, pad_n : pad_n + l_j, :]
                                )
            self._sync_owned_exit(cur)

    def set_tokens_for_slots(self, slot_ids: Sequence[int], tokens: Sequence[int]) -> None:
        if not slot_ids or self.cur_tok_buf is None:
            return
        with _device_ctx(self.device):
            cur = self._sync_owned_enter()
            with _stream_ctx(self.device, self.stream):
                for s, tok_id in zip(slot_ids, tokens, strict=True):
                    self.cur_tok_buf[int(s), 0].fill_(int(tok_id))
            self._sync_owned_exit(cur)

    def deactivate_slots(self, slot_ids: Sequence[int]) -> None:
        if not slot_ids:
            return
        with _device_ctx(self.device):
            cur = self._sync_owned_enter()
            with _stream_ctx(self.device, self.stream):
                for s in slot_ids:
                    self.active_col_buf[int(s), 0].fill_(0)
                    self.active_col_bool[int(s), 0].fill_(False)
            self._sync_owned_exit(cur)

    def advance_positions(self) -> None:
        """Advance ``kv_pos_vec`` and ``cur_pos_buf`` for active slots on device."""
        with _device_ctx(self.device):
            cur = self._sync_owned_enter()
            with _stream_ctx(self.device, self.stream):
                self.kv_pos_vec.add_(self.active_col_buf.squeeze(-1)).clamp_(
                    max=self.max_kv_len - 1
                )
                self.cur_pos_buf.add_(self.active_col_buf)
            self._sync_owned_exit(cur)

    def step_in_place(self) -> tp.Tensor:
        """Replay captured full-stage graph (or eager ``_step_body()``) in place."""
        with _device_ctx(self.device):
            cur = self._sync_owned_enter()
            with _stream_ctx(self.device, self.stream):
                if self.graph_captured and self.graph is not None:
                    self.graph.replay()
                    self.replays += 1
                else:
                    self.out_buf.copy_(self._step_body())
            self._sync_owned_exit(cur)
        return self.out_buf

    def close(self) -> None:
        if self.graph is not None:
            try:
                self.graph.reset()
            except Exception:
                pass
            self.graph = None
        self.graph_captured = False
        self.static_kv.clear()
        self.out_buf = None


# ---------------------------------------------------------------------------
# 5. Two-Stage & Single-Stage Prefill Helpers
# ---------------------------------------------------------------------------


def _supports_two_stage_pipeline(model: Any) -> bool:
    placement = getattr(model, "stage_placement", None)
    if placement is None or int(getattr(placement, "num_stages", 0)) != 2:
        return False
    cfg = getattr(model, "config", None)
    if int(getattr(cfg, "num_loops", 1)) != 1:
        return False
    return (
        hasattr(model, "embed_tokens")
        and hasattr(model, "layers")
        and hasattr(model, "norm")
        and callable(getattr(model, "_project_logits", None))
        and hasattr(model, "_rotary_by_device")
    )


def _run_stage0_prefill(
    model: Any,
    inp: tp.Tensor,
    amask: tp.Tensor,
    pos: tp.Tensor,
    *,
    dev0: Any,
    split: int,
) -> tuple[tp.Tensor, list[Any]]:
    emb_mult = float(getattr(model.config, "embedding_multiplier", 1.0))
    hidden = model.embed_tokens(inp)
    if emb_mult != 1.0:
        hidden = hidden * emb_mult
    rot0 = model._rotary_by_device[str(dev0)]
    cp_group = getattr(model, "cp_group", None)
    next_pkv0: list[Any] = []
    for li in range(split):
        layer = model.layers[li]
        if getattr(layer, "self_attn", None) is not None:
            layer.self_attn.cp_group = cp_group
            layer.self_attn._unpadded_fast_path = False
        if getattr(layer, "linear_attn", None) is not None:
            layer.linear_attn._unpadded_fast_path = False
        hidden, present = layer(
            hidden,
            rot0,
            pos,
            amask,
            past_key_value=None,
            use_cache=True,
        )
        next_pkv0.append(present)
    return hidden, next_pkv0


def _run_stage1_prefill(
    model: Any,
    hidden: tp.Tensor,
    amask: tp.Tensor,
    pos: tp.Tensor,
    *,
    dev1: Any,
    split: int,
) -> tuple[tp.Tensor, list[Any]]:
    rot1 = model._rotary_by_device[str(dev1)]
    cp_group = getattr(model, "cp_group", None)
    next_pkv1: list[Any] = []
    for li in range(split, len(model.layers)):
        layer = model.layers[li]
        if getattr(layer, "self_attn", None) is not None:
            layer.self_attn.cp_group = cp_group
            layer.self_attn._unpadded_fast_path = False
        if getattr(layer, "linear_attn", None) is not None:
            layer.linear_attn._unpadded_fast_path = False
        hidden, present = layer(
            hidden,
            rot1,
            pos,
            amask,
            past_key_value=None,
            use_cache=True,
        )
        next_pkv1.append(present)
    hidden = model.norm(hidden)
    return model._project_logits(hidden), next_pkv1


def _extract_logits_pkv(out: Any) -> tuple[tp.Tensor, list[Any]]:
    if isinstance(out, tuple):
        return out[0], list(out[1])
    if isinstance(out, dict):
        return out["logits"], list(out["past_key_values"])
    return out.logits, list(out.past_key_values)


def _run_full_prefill(
    model: Any,
    inp: tp.Tensor,
    amask: tp.Tensor,
    pos: tp.Tensor,
) -> tuple[tp.Tensor, list[Any]]:
    out = model(inp, attention_mask=amask, position_ids=pos, use_cache=True)
    return _extract_logits_pkv(out)


# ---------------------------------------------------------------------------
# 6. Continuous Slot-Refill Microbatch State & On-Device Sampling
# ---------------------------------------------------------------------------


@dataclass
class _ContinuousMBState:
    bsz: int
    dev0: Any
    dev1: Any
    same_dev: bool
    runner0: StageGraphDecodeRunner | None
    runner1: StageGraphDecodeRunner | None  # None in 1-stage mode

    # Host per-slot state (fixed length `bsz`)
    slot_active: list[bool]
    orig_indices: list[int | None]
    p_seqs: list[list[int]]
    opened: list[bool]
    req_mtok: list[int]
    req_temp: list[float]
    req_top_p: list[float]
    req_top_k: list[int]
    gens: list[list[int]]
    lps: list[list[float]]
    tc_done: list[bool]
    vis_n: list[int]

    # Device sampling & strided sync buffers on `dev1`
    temp_t: tp.Tensor
    top_p_t: tp.Tensor
    greedy_mask_t: tp.Tensor
    all_greedy: bool
    any_top_p: bool
    max_top_k: int
    guard_eos_dev1: tp.Tensor
    opened_dev1: tp.Tensor
    seen_tc_dev1: tp.Tensor
    vis_n_dev1: tp.Tensor
    slot_len_dev1: tp.Tensor
    req_mtok_dev1: tp.Tensor
    done_dev1: tp.Tensor
    eos_idx_dev1: tp.Tensor | None
    tc_idx_dev1: tp.Tensor | None
    stride_toks: tp.Tensor
    stride_lps: tp.Tensor
    stride_fill: int = 0
    pending_event: Any = None
    pending_next_tok_1: tp.Tensor | None = None
    pending_tok_event: Any = None

    def num_active(self) -> int:
        return sum(1 for a in self.slot_active if a)

    def free_slots(self) -> list[int]:
        return [i for i, a in enumerate(self.slot_active) if not a]


def _make_continuous_mb_state(
    *,
    bsz: int,
    dev0: Any,
    dev1: Any,
    runner0: StageGraphDecodeRunner,
    runner1: StageGraphDecodeRunner | None,
    eos_ids_list: Sequence[int],
    think_close_ids_list: Sequence[int],
    eos_check_stride: int,
) -> _ContinuousMBState:
    same_dev = str(dev0) == str(dev1)
    stride = max(1, int(eos_check_stride))
    eos_t = tp.tensor(list(eos_ids_list), dtype=tp.long, device=dev1) if eos_ids_list else None
    tc_t = (
        tp.tensor(list(think_close_ids_list), dtype=tp.long, device=dev1)
        if think_close_ids_list
        else None
    )
    return _ContinuousMBState(
        bsz=bsz,
        dev0=dev0,
        dev1=dev1,
        same_dev=same_dev,
        runner0=runner0,
        runner1=runner1,
        slot_active=[False] * bsz,
        orig_indices=[None] * bsz,
        p_seqs=[[] for _ in range(bsz)],
        opened=[False] * bsz,
        req_mtok=[1] * bsz,
        req_temp=[0.0] * bsz,
        req_top_p=[1.0] * bsz,
        req_top_k=[1] * bsz,
        gens=[[] for _ in range(bsz)],
        lps=[[] for _ in range(bsz)],
        tc_done=[True] * bsz,
        vis_n=[0] * bsz,
        temp_t=tp.ones((bsz, 1), dtype=tp.float32, device=dev1),
        top_p_t=tp.ones((bsz, 1), dtype=tp.float32, device=dev1),
        greedy_mask_t=tp.ones((bsz,), dtype=tp.bool, device=dev1),
        all_greedy=True,
        any_top_p=False,
        max_top_k=1,
        guard_eos_dev1=tp.zeros((bsz,), dtype=tp.bool, device=dev1),
        opened_dev1=tp.zeros((bsz,), dtype=tp.bool, device=dev1),
        seen_tc_dev1=tp.ones((bsz,), dtype=tp.bool, device=dev1),
        vis_n_dev1=tp.zeros((bsz,), dtype=tp.long, device=dev1),
        slot_len_dev1=tp.zeros((bsz,), dtype=tp.long, device=dev1),
        req_mtok_dev1=tp.ones((bsz,), dtype=tp.long, device=dev1),
        done_dev1=tp.ones((bsz,), dtype=tp.bool, device=dev1),
        eos_idx_dev1=eos_t,
        tc_idx_dev1=tc_t,
        stride_toks=tp.zeros((bsz, stride), dtype=tp.long, device=dev1),
        stride_lps=tp.zeros((bsz, stride), dtype=tp.float32, device=dev1),
    )


def _sample_logits_tensor(
    last_f: tp.Tensor,
    *,
    guard_eos: tp.Tensor,
    eos_idx: tp.Tensor | None,
    all_greedy: bool,
    greedy_mask: tp.Tensor | None,
    temp_t: tp.Tensor,
    top_p_t: tp.Tensor,
    any_top_p: bool,
    max_top_k: int,
    record_logprobs: bool,
) -> tuple[tp.Tensor, tp.Tensor]:
    """Pure on-device token sampling + exact unmasked FP32 logprob (zero host sync)."""
    bsz = int(last_f.shape[0])
    vocab_size = int(last_f.shape[-1])
    dev = last_f.device

    lse = tp.logsumexp(last_f, dim=-1) if record_logprobs else None

    sample_logits = last_f
    if eos_idx is not None and int(eos_idx.numel()) > 0:
        eos_clamped = eos_idx.clamp(0, max(0, vocab_size - 1))
        neg_inf = tp.full((bsz, int(eos_clamped.numel())), -1e9, dtype=tp.float32, device=dev)
        orig_eos_vals = last_f.index_select(-1, eos_clamped)
        patched_eos = tp.where(guard_eos.unsqueeze(-1), neg_inf, orig_eos_vals)
        sample_logits = last_f.clone()
        sample_logits.index_copy_(-1, eos_clamped, patched_eos)

    if all_greedy:
        next_toks = tp.argmax(sample_logits, dim=-1)
    else:
        k = min(vocab_size, max(1, int(max_top_k)))
        vals, idxs = tp.topk(sample_logits, k, dim=-1, largest=True, sorted=True)
        probs = tp.softmax(vals / temp_t, dim=-1)
        if any_top_p:
            cum = tp.cumsum(probs, dim=-1)
            keep_m = (cum - probs) < top_p_t
            probs = tp.where(keep_m, probs, tp.zeros_like(probs))
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        cdf = tp.cumsum(probs, dim=-1)
        u = tp.rand((bsz, 1), dtype=tp.float32, device=dev)
        chosen = tp.argmax((cdf >= u).to(tp.int32), dim=-1, keepdim=True)
        sampled_toks = tp.gather(idxs, -1, chosen).squeeze(-1)
        if greedy_mask is not None:
            next_toks = tp.where(greedy_mask, tp.argmax(sample_logits, dim=-1), sampled_toks)
        else:
            next_toks = sampled_toks

    if record_logprobs and lse is not None:
        chosen_logit = tp.gather(last_f, -1, next_toks.unsqueeze(-1)).squeeze(-1)
        tok_lp = chosen_logit - lse
    else:
        tok_lp = tp.zeros((bsz,), dtype=tp.float32, device=dev)
    return next_toks.to(tp.long), tok_lp


def _commit_pending_tok_to_s0(st: _ContinuousMBState, s0: Any | None) -> None:
    """Commit sampled token from ``dev1/s1`` into ``runner0.cur_tok_buf`` on ``dev0/s0``."""
    if st.pending_next_tok_1 is None:
        return
    tok_1 = st.pending_next_tok_1
    ev_1 = st.pending_tok_event
    st.pending_next_tok_1 = None
    st.pending_tok_event = None
    with _device_ctx(st.dev0), _stream_ctx(st.dev0, s0):
        if s0 is not None and ev_1 is not None:
            s0.wait_event(ev_1)
        assert st.runner0 is not None and st.runner0.cur_tok_buf is not None
        next_0 = tok_1 if st.same_dev else tok_1.to(st.dev0, non_blocking=True)
        st.runner0.cur_tok_buf.copy_(next_0.unsqueeze(-1))
        st.runner0.advance_positions()


def _sample_step_continuous_no_sync(
    st: _ContinuousMBState,
    logits: tp.Tensor,
    *,
    record_logprobs: bool,
    min_visible_tokens_after_think: int,
    s0: Any | None,
    s1: Any | None,
    defer_s0_commit: bool = False,
) -> None:
    """Sample one token per slot on ``dev1``, update guard tensors, and advance positions."""
    with _device_ctx(st.dev1), _stream_ctx(st.dev1, s1):
        last_f = logits[:, -1, :].to(tp.float32)
        next_toks, tok_lp = _sample_logits_tensor(
            last_f,
            guard_eos=st.guard_eos_dev1,
            eos_idx=st.eos_idx_dev1,
            all_greedy=st.all_greedy,
            greedy_mask=st.greedy_mask_t,
            temp_t=st.temp_t,
            top_p_t=st.top_p_t,
            any_top_p=st.any_top_p,
            max_top_k=st.max_top_k,
            record_logprobs=record_logprobs,
        )
        col = st.stride_fill
        st.stride_toks[:, col].copy_(next_toks)
        st.stride_lps[:, col].copy_(tok_lp)
        st.stride_fill += 1

        # Update on-device `<think>` close / visible token / done / guard state (zero host sync).
        is_eos = tp.zeros((st.bsz,), dtype=tp.bool, device=st.dev1)
        if st.eos_idx_dev1 is not None and int(st.eos_idx_dev1.numel()) > 0:
            is_eos = (next_toks.unsqueeze(-1) == st.eos_idx_dev1.unsqueeze(0)).any(dim=-1)

        not_done = ~st.done_dev1
        gen_step = not_done & (~is_eos)
        st.slot_len_dev1.add_(gen_step.to(tp.long))

        if st.tc_idx_dev1 is not None and int(st.tc_idx_dev1.numel()) > 0:
            is_tc = (next_toks.unsqueeze(-1) == st.tc_idx_dev1.unsqueeze(0)).any(dim=-1)
            was_tc = st.seen_tc_dev1
            st.vis_n_dev1.add_((gen_step & was_tc).to(tp.long))
            st.seen_tc_dev1 = was_tc | (gen_step & is_tc)
        else:
            st.vis_n_dev1.add_((gen_step & st.seen_tc_dev1).to(tp.long))

        hit_len = st.slot_len_dev1 >= st.req_mtok_dev1
        st.done_dev1 = st.done_dev1 | is_eos | hit_len
        need_more_vis = (~st.seen_tc_dev1) | (
            st.vis_n_dev1 < int(min_visible_tokens_after_think)
        )
        st.guard_eos_dev1 = (
            (~st.done_dev1)
            & st.opened_dev1
            & (st.slot_len_dev1 < (st.req_mtok_dev1 - 1))
            & need_more_vis
        )

        if st.runner1 is not None:
            st.runner1.advance_positions()

        ev_tok = _create_event(st.dev1) if s1 is not None else None
        if ev_tok is not None and s1 is not None:
            ev_tok.record(s1)

    st.pending_next_tok_1 = next_toks
    st.pending_tok_event = ev_tok
    if not defer_s0_commit:
        _commit_pending_tok_to_s0(st, s0)


def _sync_mb_sampling_meta_to_device(
    st: _ContinuousMBState,
    *,
    min_visible_tokens_after_think: int,
    s1: Any | None,
) -> None:
    """Refresh per-slot sampling & guard tensors on ``dev1`` after a refill or flush."""
    active_temps = [st.req_temp[i] for i in range(st.bsz) if st.slot_active[i]]
    active_top_ps = [st.req_top_p[i] for i in range(st.bsz) if st.slot_active[i]]
    active_top_ks = [st.req_top_k[i] for i in range(st.bsz) if st.slot_active[i]]
    st.all_greedy = all(t <= 0.0 for t in active_temps) if active_temps else True
    st.any_top_p = (not st.all_greedy) and any(p < 1.0 for p in active_top_ps)
    st.max_top_k = max(active_top_ks) if active_top_ks else 1

    guard_flags = [
        st.slot_active[i]
        and st.opened[i]
        and len(st.gens[i]) < st.req_mtok[i] - 1
        and (not st.tc_done[i] or st.vis_n[i] < min_visible_tokens_after_think)
        for i in range(st.bsz)
    ]
    with _device_ctx(st.dev1), _stream_ctx(st.dev1, s1):
        st.temp_t.copy_(
            tp.tensor([[max(1e-5, t)] for t in st.req_temp], dtype=tp.float32, device=st.dev1)
        )
        st.top_p_t.copy_(
            tp.tensor([[p] for p in st.req_top_p], dtype=tp.float32, device=st.dev1)
        )
        st.greedy_mask_t.copy_(
            tp.tensor([t <= 0.0 for t in st.req_temp], dtype=tp.bool, device=st.dev1)
        )
        st.guard_eos_dev1.copy_(tp.tensor(guard_flags, dtype=tp.bool, device=st.dev1))
        st.opened_dev1.copy_(tp.tensor(st.opened, dtype=tp.bool, device=st.dev1))
        st.seen_tc_dev1.copy_(tp.tensor(st.tc_done, dtype=tp.bool, device=st.dev1))
        st.vis_n_dev1.copy_(tp.tensor(st.vis_n, dtype=tp.long, device=st.dev1))
        st.slot_len_dev1.copy_(
            tp.tensor([len(g) for g in st.gens], dtype=tp.long, device=st.dev1)
        )
        st.req_mtok_dev1.copy_(tp.tensor(st.req_mtok, dtype=tp.long, device=st.dev1))
        st.done_dev1.copy_(
            tp.tensor([not a for a in st.slot_active], dtype=tp.bool, device=st.dev1)
        )


def _finalize_slot_record(
    item: Mapping[str, Any],
    p_seq: list[int],
    gens: list[int],
    lps: list[float],
    finish_reason: int,
    opened: bool,
    *,
    tokenizer: Any | None,
    eos_ids: frozenset[int],
    eos_strs: Sequence[str],
) -> dict[str, Any]:
    rec: dict[str, Any] = dict(item)
    rec.update(
        {
            "prompt_token_ids": list(p_seq),
            "token_ids": list(gens),
            "old_logprobs": list(lps),
            "finish_reason": int(finish_reason),
            "opened_think": bool(opened),
            "text": decode_completion_ids(
                tokenizer,
                gens,
                eos_ids=eos_ids,
                eos_strs=eos_strs,
                opened_think=opened,
            ),
        }
    )
    return rec


def _flush_stride_continuous(
    st: _ContinuousMBState,
    *,
    items: Sequence[Mapping[str, Any]],
    eos_ids: frozenset[int],
    think_close_ids: frozenset[int],
    tokenizer: Any | None,
    eos_strs: Sequence[str],
    min_visible_tokens_after_think: int,
    s0: Any | None,
    s1: Any | None,
) -> tuple[list[tuple[int, dict[str, Any]]], int, int]:
    """Single batched D2H flush of strided tokens; harvests newly completed slots."""
    n_cols = st.stride_fill
    if n_cols <= 0:
        return [], 0, 0

    with _device_ctx(st.dev1), _stream_ctx(st.dev1, s1):
        toks_host = st.stride_toks[:, :n_cols].to("cpu").tolist()
        lps_host = st.stride_lps[:, :n_cols].to("cpu").tolist()
    st.stride_fill = 0

    harvested: list[tuple[int, dict[str, Any]]] = []
    deactivated: list[int] = []
    active_toks = 0
    exec_slots = st.bsz * n_cols

    for bi in range(st.bsz):
        if not st.slot_active[bi]:
            continue
        row_t = toks_host[bi]
        row_lp = lps_host[bi]
        finished = False
        reason = 1
        for ci in range(n_cols):
            nt = int(row_t[ci])
            lp = float(row_lp[ci])
            active_toks += 1
            if nt in eos_ids:
                finished = True
                reason = 0
                break
            st.gens[bi].append(nt)
            st.lps[bi].append(lp)
            if not st.tc_done[bi]:
                if nt in think_close_ids or (
                    tokenizer is not None
                    and len(st.gens[bi]) % 4 == 0
                    and "</think>"
                    in str(tokenizer.decode(st.gens[bi][-12:], skip_special_tokens=False))
                ):
                    st.tc_done[bi] = True
            else:
                st.vis_n[bi] += 1
            if len(st.gens[bi]) >= st.req_mtok[bi]:
                finished = True
                reason = 1
                break

        if finished:
            orig = st.orig_indices[bi]
            assert orig is not None
            rec = _finalize_slot_record(
                items[orig],
                st.p_seqs[bi],
                st.gens[bi],
                st.lps[bi],
                reason,
                st.opened[bi],
                tokenizer=tokenizer,
                eos_ids=eos_ids,
                eos_strs=eos_strs,
            )
            harvested.append((orig, rec))
            st.slot_active[bi] = False
            st.orig_indices[bi] = None
            deactivated.append(bi)

    if deactivated:
        _commit_pending_tok_to_s0(st, s0)
        assert st.runner0 is not None
        st.runner0.deactivate_slots(deactivated)
        if st.runner1 is not None:
            st.runner1.deactivate_slots(deactivated)
    _sync_mb_sampling_meta_to_device(
        st,
        min_visible_tokens_after_think=min_visible_tokens_after_think,
        s1=s1,
    )
    return harvested, active_toks, exec_slots


# ---------------------------------------------------------------------------
# 7. Eager Fallback & Canonical Entry Point `run_batched_rollout`
# ---------------------------------------------------------------------------


def _run_eager_fallback_rollout(
    model: Any,
    items: Sequence[Mapping[str, Any]],
    pending_indices: list[int],
    *,
    cfg: BatchRolloutConfig,
    tokenizer: Any | None,
    on_wave_done: Callable[..., Any] | None,
    results: list[dict[str, Any] | None],
) -> tuple[int, int]:
    """Eager fallback for generic or non-standard models without static-KV layers."""
    placement = getattr(model, "stage_placement", None)
    in_dev = (
        str(placement.input_device)
        if placement is not None and getattr(placement, "input_device", None) is not None
        else cfg.device
    )
    out_dev = (
        str(placement.output_device)
        if placement is not None and getattr(placement, "output_device", None) is not None
        else cfg.device
    )
    eos_list = sorted(int(x) for x in cfg.eos_ids)
    eos_t = tp.tensor(eos_list, dtype=tp.long, device=out_dev) if eos_list else None
    total_active_toks = 0
    total_exec_slots = 0
    wave_num = 0
    t_eager0 = time.perf_counter()

    for start in range(0, len(pending_indices), max(1, cfg.batch_size)):
        wave_idx = pending_indices[start : start + max(1, cfg.batch_size)]
        bsz = len(wave_idx)
        p_seqs = [
            [int(t) for t in items[i]["prompt_token_ids"]] or [cfg.pad_id] for i in wave_idx
        ]
        opened = [bool(items[i].get("opened_think", False)) for i in wave_idx]
        req_mtok = [
            max(1, int(items[i].get("max_new_tokens", cfg.max_new_tokens))) for i in wave_idx
        ]
        req_temp = [float(items[i].get("temperature", cfg.temperature)) for i in wave_idx]
        req_top_p = [float(items[i].get("top_p", cfg.top_p)) for i in wave_idx]
        req_top_k = [max(1, int(items[i].get("top_k", cfg.top_k))) for i in wave_idx]
        max_p = max(len(s) for s in p_seqs)
        inp = tp.tensor(
            [[cfg.pad_id] * (max_p - len(s)) + s for s in p_seqs],
            dtype=tp.long,
            device=in_dev,
        )
        amask = tp.tensor(
            [[0] * (max_p - len(s)) + [1] * len(s) for s in p_seqs],
            dtype=tp.long,
            device=in_dev,
        )
        pos = tp.tensor(
            [[0] * (max_p - len(s)) + list(range(len(s))) for s in p_seqs],
            dtype=tp.long,
            device=in_dev,
        )
        cur_pos = tp.tensor([[len(s)] for s in p_seqs], dtype=tp.long, device=in_dev)
        gens: list[list[int]] = [[] for _ in range(bsz)]
        lps: list[list[float]] = [[] for _ in range(bsz)]
        done = [False] * bsz
        reasons = [1] * bsz
        tc_done = [not f for f in opened]
        vis_n = [0] * bsz
        all_greedy = all(t <= 0.0 for t in req_temp)
        temp_t = tp.tensor(
            [[max(1e-5, t)] for t in req_temp], dtype=tp.float32, device=out_dev
        )
        top_p_t = tp.tensor([[p] for p in req_top_p], dtype=tp.float32, device=out_dev)
        greedy_mask_t = tp.tensor(
            [t <= 0.0 for t in req_temp], dtype=tp.bool, device=out_dev
        )
        any_top_p = (not all_greedy) and any(p < 1.0 for p in req_top_p)
        pkv = None
        tp.manual_seed(cfg.seed + wave_num * 37)

        for step_i in range(max(req_mtok)):
            out = model(
                inp,
                attention_mask=amask,
                position_ids=(pos if step_i == 0 else cur_pos),
                past_key_values=pkv,
                use_cache=True,
            )
            logits, pkv = _extract_logits_pkv(out)
            guard = tp.tensor(
                [
                    (not done[bi])
                    and opened[bi]
                    and len(gens[bi]) < req_mtok[bi] - 1
                    and (not tc_done[bi] or vis_n[bi] < cfg.min_visible_tokens_after_think)
                    for bi in range(bsz)
                ],
                dtype=tp.bool,
                device=out_dev,
            )
            next_toks, tok_lp = _sample_logits_tensor(
                logits[:, -1, :].to(tp.float32),
                guard_eos=guard,
                eos_idx=eos_t,
                all_greedy=all_greedy,
                greedy_mask=greedy_mask_t,
                temp_t=temp_t,
                top_p_t=top_p_t,
                any_top_p=any_top_p,
                max_top_k=max(req_top_k),
                record_logprobs=cfg.record_logprobs,
            )
            nt_list = next_toks.to("cpu").tolist()
            lp_list = tok_lp.to("cpu").tolist()
            total_exec_slots += bsz
            for bi in range(bsz):
                if done[bi]:
                    continue
                total_active_toks += 1
                nt = int(nt_list[bi])
                if nt in cfg.eos_ids:
                    done[bi] = True
                    reasons[bi] = 0
                    continue
                gens[bi].append(nt)
                lps[bi].append(float(lp_list[bi]))
                if not tc_done[bi]:
                    if nt in cfg.think_close_ids or (
                        tokenizer is not None
                        and "</think>"
                        in str(tokenizer.decode(gens[bi][-12:], skip_special_tokens=False))
                    ):
                        tc_done[bi] = True
                else:
                    vis_n[bi] += 1
                if len(gens[bi]) >= req_mtok[bi]:
                    done[bi] = True
                    reasons[bi] = 1
            if all(done):
                break
            inp = (next_toks if in_dev == out_dev else next_toks.to(in_dev)).unsqueeze(-1)
            active_col = tp.tensor(
                [[0 if done[bi] else 1] for bi in range(bsz)],
                dtype=tp.long,
                device=in_dev,
            )
            amask = tp.cat([amask, active_col], dim=1)
            if step_i > 0:
                cur_pos = cur_pos + active_col

        wave_rows: list[dict[str, Any]] = []
        for bi, orig in enumerate(wave_idx):
            rec = _finalize_slot_record(
                items[orig],
                p_seqs[bi],
                gens[bi],
                lps[bi],
                reasons[bi],
                opened[bi],
                tokenizer=tokenizer,
                eos_ids=cfg.eos_ids,
                eos_strs=cfg.eos_strs,
            )
            results[orig] = rec
            wave_rows.append(rec)
        if cfg.resume_jsonl_path is not None:
            append_jsonl_chunk(cfg.resume_jsonl_path, wave_rows)
        wave_num += 1
        if callable(on_wave_done):
            cur_eff_tps = total_active_toks / max(1e-6, time.perf_counter() - t_eager0)
            on_wave_done(wave_num=wave_num, wave_rows=wave_rows, wave_eff_tps=cur_eff_tps)
    return total_active_toks, total_exec_slots


def run_batched_rollout(
    model: Any,
    items: Sequence[Mapping[str, Any]],
    config: BatchRolloutConfig | None = None,
    *,
    tokenizer: Any | None = None,
    on_wave_done: Callable[..., Any] | None = None,
    watchdog: Any | None = None,
) -> tuple[list[dict[str, Any]], BatchRolloutStats]:
    """Run offline continuous-refill batched rollout with zero-recapture accelerator graphs.

    Each entry in ``items`` must contain ``"prompt_token_ids"`` and may optionally
    include ``"prompt_id"`` (or ``"id"``), ``"opened_think"``, ``"max_new_tokens"``,
    ``"temperature"``, ``"top_p"``, ``"top_k"``, and arbitrary caller metadata
    preserved in the returned records and atomic resume JSONL.

    Returns:
        ``(records, stats)`` where ``records`` preserves the exact input order of
        ``items`` and ``stats`` is a :class:`BatchRolloutStats` telemetry summary.
    """
    cfg = config if config is not None else BatchRolloutConfig()
    n_items = len(items)
    if n_items == 0:
        return [], BatchRolloutStats(total_items=0, final_batch_size=cfg.batch_size)

    resume_path = Path(cfg.resume_jsonl_path) if cfg.resume_jsonl_path is not None else None
    resumed_map = load_resumed_jsonl(resume_path) if resume_path is not None else {}
    results: list[dict[str, Any] | None] = [None] * n_items
    pending_indices: list[int] = []
    for idx, it in enumerate(items):
        pid = str(it.get("prompt_id") or it.get("id") or "")
        if pid and pid in resumed_map:
            results[idx] = resumed_map[pid]
        else:
            pending_indices.append(idx)

    resumed_count = n_items - len(pending_indices)
    if resumed_count > 0 and cfg.verbose:
        print(
            f"{cfg.log_prefix} Resumed {resumed_count}/{n_items} completed rollouts "
            f"from {resume_path}",
            flush=True,
        )
    if not pending_indices:
        return [r for r in results if r is not None], BatchRolloutStats(
            total_items=n_items,
            resumed_count=resumed_count,
            generated_items=0,
            final_batch_size=cfg.batch_size,
        )

    # Sort pending prompts by length so each prefill batch minimizes left-padding waste.
    pending_indices.sort(key=lambda idx: len(items[idx]["prompt_token_ids"]))

    was_training = bool(getattr(model, "training", False))
    if callable(getattr(model, "eval", None)):
        model.eval()

    # Physical 2-stage split is strictly decoupled from dual-microbatch ping-pong:
    # a 2-stage split model must ALWAYS execute stage0 on dev0 and stage1 on dev1,
    # even when dual_microbatch=False or batch_size < 4.
    is_split = _supports_two_stage_pipeline(model)
    placement = getattr(model, "stage_placement", None) if is_split else None
    dev0 = placement.input_device if placement is not None else cfg.device
    dev1 = placement.output_device if placement is not None else cfg.device
    split = int(placement.boundaries[0]) if placement is not None else 0

    is_accel = _is_accelerator_device(dev0) or _is_accelerator_device(dev1)
    native_bf16 = is_accel and getattr(model, "dtype", None) == tp.bfloat16
    amp_enabled = is_accel and not native_bf16
    eos_ids_list = sorted(int(x) for x in cfg.eos_ids)
    tc_ids_list = sorted(int(x) for x in cfg.think_close_ids)
    stride = max(1, int(cfg.eos_check_stride))

    n_layers = len(getattr(model, "layers", []))
    can_static = (
        _can_static_kv_decode(model, 0, split) and _can_static_kv_decode(model, split, n_layers)
        if is_split
        else _can_static_kv_decode(model, 0, n_layers)
    )

    total_t0 = time.perf_counter()
    if watchdog is not None and callable(getattr(watchdog, "emit_forecast", None)):
        watchdog.emit_forecast()

    if not can_static:
        try:
            with inference_context(amp_enabled=amp_enabled):
                act_t, exec_s = _run_eager_fallback_rollout(
                    model,
                    items,
                    pending_indices,
                    cfg=cfg,
                    tokenizer=tokenizer,
                    on_wave_done=on_wave_done,
                    results=results,
                )
        finally:
            if was_training and callable(getattr(model, "train", None)):
                model.train()
        dt = max(1e-6, time.perf_counter() - total_t0)
        stats = BatchRolloutStats(
            total_items=n_items,
            resumed_count=resumed_count,
            generated_items=len(pending_indices),
            total_generated_tokens=act_t,
            total_exec_slots=exec_s,
            slot_util=round(act_t / max(1, exec_s), 4),
            rollout_eff_tps=round(act_t / dt, 2),
            elapsed_s=round(dt, 2),
            final_batch_size=cfg.batch_size,
            used_static_kv=False,
        )
        return [r for r in results if r is not None], stats

    # Full Continuous Slot-Refill + Zero-Recapture Graph Loop with OOM Batch Ladder
    cur_bsz = max(1, min(int(cfg.batch_size), len(pending_indices)))
    total_active_toks = 0
    total_exec_slots = 0
    total_graph_captures = 0
    total_graph_replays = 0
    total_refills = 0
    dual_mb_steps = 0
    oom_fallbacks = 0
    wave_num = 0
    pending_callback_rows: list[dict[str, Any]] = []
    callback_chunk_size = (
        cfg.callback_chunk_size
        if cfg.callback_chunk_size is not None
        else min(max(16, cur_bsz), 64)
    )
    wd_batch_idx = 0
    wd_prev_done = 0
    wd_prev_toks = 0
    wd_prev_trunc = 0
    wd_prev_t = total_t0

    def _maybe_record_watchdog(*, force: bool = False) -> None:
        nonlocal wd_batch_idx, wd_prev_done, wd_prev_toks, wd_prev_trunc, wd_prev_t
        if watchdog is None:
            return
        new_done = sum(1 for idx in pending_indices if results[idx] is not None)
        delta_samples = new_done - wd_prev_done
        if delta_samples <= 0:
            return
        if not force and delta_samples < cur_bsz:
            return
        now_w = time.perf_counter()
        delta_toks = max(0, total_active_toks - wd_prev_toks)
        total_trunc = sum(
            1
            for idx in pending_indices
            if results[idx] is not None and int(results[idx].get("finish_reason", 0)) != 0
        )
        delta_trunc = max(0, total_trunc - wd_prev_trunc)
        util = total_active_toks / max(1, total_exec_slots)
        wd_batch_idx += 1
        dec = watchdog.record_batch(
            batch_idx=wd_batch_idx,
            active_tokens=delta_toks,
            wall_sec=max(1e-6, now_w - wd_prev_t),
            slot_util=util,
            truncated_count=delta_trunc,
            batch_samples=delta_samples,
        )
        wd_prev_done = new_done
        wd_prev_toks = total_active_toks
        wd_prev_trunc = total_trunc
        wd_prev_t = now_w
        if hasattr(dec, "check_or_raise"):
            dec.check_or_raise()

    def _emit_harvested(harvested_pairs: list[tuple[int, dict[str, Any]]]) -> None:
        nonlocal wave_num
        if not harvested_pairs:
            return
        rows_to_save: list[dict[str, Any]] = []
        for orig_i, rec in harvested_pairs:
            results[orig_i] = rec
            rows_to_save.append(rec)
        if resume_path is not None:
            append_jsonl_chunk(resume_path, rows_to_save)
        pending_callback_rows.extend(rows_to_save)
        if callable(on_wave_done) and len(pending_callback_rows) >= callback_chunk_size:
            wave_num += 1
            batch_rows = list(pending_callback_rows)
            pending_callback_rows.clear()
            cur_eff_tps = total_active_toks / max(1e-6, time.perf_counter() - total_t0)
            on_wave_done(wave_num=wave_num, wave_rows=batch_rows, wave_eff_tps=cur_eff_tps)
        _maybe_record_watchdog(force=False)

    try:
        with inference_context(amp_enabled=amp_enabled):
            while True:
                remaining = [idx for idx in pending_indices if results[idx] is None]
                if not remaining:
                    break

                tp.manual_seed(int(cfg.seed) + oom_fallbacks * 101)
                queue: deque[int] = deque(remaining)
                b_total = max(1, min(cur_bsz, len(remaining)))
                use_dual_mb = is_split and bool(cfg.dual_microbatch) and b_total >= 4
                mb_sizes = [b_total // 2, b_total - b_total // 2] if use_dual_mb else [b_total]

                max_p_all = max(len(items[i]["prompt_token_ids"]) for i in remaining)
                max_mtok_all = max(
                    max(1, int(items[i].get("max_new_tokens", cfg.max_new_tokens)))
                    for i in remaining
                )
                max_kv_len = max_p_all + max_mtok_all + stride + 4

                use_streams = (
                    is_split
                    and _is_accelerator_device(dev0)
                    and _is_accelerator_device(dev1)
                    and str(dev0) != str(dev1)
                )
                s0 = _create_stream(dev0) if use_streams else None
                s1 = _create_stream(dev1) if use_streams else None
                if use_streams and (s0 is None or s1 is None):
                    s0 = None
                    s1 = None
                    use_streams = False

                pool0 = (
                    tp.accelerator.graph_pool_handle(dev0)
                    if (cfg.use_accel_graph and is_accelerator_graph_supported(dev0))
                    else None
                )
                pool1 = (
                    tp.accelerator.graph_pool_handle(dev1)
                    if (is_split and cfg.use_accel_graph and is_accelerator_graph_supported(dev1))
                    else None
                )

                mbs: list[_ContinuousMBState] = []
                try:
                    # 1. Tiny 1-token shape probe prefill for exact KV/GDN shapes & hidden_dtype.
                    probe_inp = tp.tensor([[cfg.pad_id]], dtype=tp.long, device=dev0)
                    probe_mask = tp.ones((1, 1), dtype=tp.long, device=dev0)
                    probe_pos = tp.zeros((1, 1), dtype=tp.long, device=dev0)
                    if is_split:
                        with _device_ctx(dev0), _stream_ctx(dev0, s0):
                            h_probe, pkv0_probe = _run_stage0_prefill(
                                model, probe_inp, probe_mask, probe_pos, dev0=dev0, split=split
                            )
                            hidden_dtype = h_probe.dtype
                            h_probe_1 = h_probe.to(dev1) if str(dev0) != str(dev1) else h_probe
                        with _device_ctx(dev1), _stream_ctx(dev1, s1):
                            m_probe_1 = (
                                probe_mask.to(dev1) if str(dev0) != str(dev1) else probe_mask
                            )
                            p_probe_1 = (
                                probe_pos.to(dev1) if str(dev0) != str(dev1) else probe_pos
                            )
                            _, pkv1_probe = _run_stage1_prefill(
                                model, h_probe_1, m_probe_1, p_probe_1, dev1=dev1, split=split
                            )
                    else:
                        with _device_ctx(dev0):
                            logits_probe, pkv_probe = _run_full_prefill(
                                model, probe_inp, probe_mask, probe_pos
                            )
                            hidden_dtype = getattr(model, "dtype", None) or logits_probe.dtype

                    # 2. Capture full-stage graphs once for all microbatches (zero re-capture).
                    for mb_sz in mb_sizes:
                        if is_split:
                            r0 = StageGraphDecodeRunner(
                                model,
                                start_layer=0,
                                end_layer=split,
                                run_embed=True,
                                run_head=False,
                                bsz=mb_sz,
                                max_kv_len=max_kv_len,
                                sample_pkv=pkv0_probe,
                                hidden_dtype=hidden_dtype,
                                device=dev0,
                                stream=s0,
                                pool=pool0,
                                enable_graph=cfg.use_accel_graph,
                            )
                            r1 = StageGraphDecodeRunner(
                                model,
                                start_layer=split,
                                end_layer=n_layers,
                                run_embed=False,
                                run_head=True,
                                bsz=mb_sz,
                                max_kv_len=max_kv_len,
                                sample_pkv=pkv1_probe,
                                hidden_dtype=hidden_dtype,
                                device=dev1,
                                stream=s1,
                                pool=pool1,
                                enable_graph=cfg.use_accel_graph,
                            )
                            if r0.graph_captured:
                                total_graph_captures += 1
                            if r1.graph_captured:
                                total_graph_captures += 1
                            mbs.append(
                                _make_continuous_mb_state(
                                    bsz=mb_sz,
                                    dev0=dev0,
                                    dev1=dev1,
                                    runner0=r0,
                                    runner1=r1,
                                    eos_ids_list=eos_ids_list,
                                    think_close_ids_list=tc_ids_list,
                                    eos_check_stride=stride,
                                )
                            )
                        else:
                            r_full = StageGraphDecodeRunner(
                                model,
                                start_layer=0,
                                end_layer=n_layers,
                                run_embed=True,
                                run_head=True,
                                bsz=mb_sz,
                                max_kv_len=max_kv_len,
                                sample_pkv=pkv_probe,
                                hidden_dtype=hidden_dtype,
                                device=dev0,
                                stream=None,
                                pool=pool0,
                                enable_graph=cfg.use_accel_graph,
                            )
                            if r_full.graph_captured:
                                total_graph_captures += 1
                            mbs.append(
                                _make_continuous_mb_state(
                                    bsz=mb_sz,
                                    dev0=dev0,
                                    dev1=dev0,
                                    runner0=r_full,
                                    runner1=None,
                                    eos_ids_list=eos_ids_list,
                                    think_close_ids_list=tc_ids_list,
                                    eos_check_stride=stride,
                                )
                            )

                    if is_split:
                        del pkv0_probe, pkv1_probe, h_probe, h_probe_1
                    else:
                        del pkv_probe, logits_probe

                    # 3. Batched left-padded prefill + scatter into freed slots (zero re-capture).
                    def _refill_mb_slots(st: _ContinuousMBState, *, force: bool = False) -> int:
                        nonlocal total_refills, total_active_toks, total_exec_slots
                        if not queue:
                            return 0
                        free = st.free_slots()
                        if not free:
                            return 0
                        refill_thresh = (
                            cfg.refill_threshold
                            if cfg.refill_threshold is not None
                            else max(4, st.bsz // 4)
                        )
                        if (
                            not force
                            and st.num_active() > 0
                            and len(free) < refill_thresh
                            and len(free) < len(queue)
                        ):
                            return 0

                        take_k = min(len(free), len(queue))
                        _commit_pending_tok_to_s0(st, s0)
                        target_slots = free[:take_k]
                        orig_batch = [queue.popleft() for _ in range(take_k)]
                        p_batch = [
                            [int(t) for t in items[oi]["prompt_token_ids"]] or [cfg.pad_id]
                            for oi in orig_batch
                        ]
                        max_p = max(len(s) for s in p_batch)
                        pad_lens = [max_p - len(s) for s in p_batch]
                        prompt_lens = [len(s) for s in p_batch]
                        inp_m = [[cfg.pad_id] * pad_lens[j] + p_batch[j] for j in range(take_k)]
                        msk_m = [[0] * pad_lens[j] + [1] * prompt_lens[j] for j in range(take_k)]
                        pos_m = [
                            [0] * pad_lens[j] + list(range(prompt_lens[j])) for j in range(take_k)
                        ]

                        if is_split:
                            with _device_ctx(dev0), _stream_ctx(dev0, s0):
                                inp_t = tp.tensor(inp_m, dtype=tp.long, device=dev0)
                                msk_0 = tp.tensor(msk_m, dtype=tp.long, device=dev0)
                                pos_0 = tp.tensor(pos_m, dtype=tp.long, device=dev0)
                                h0, pkv0 = _run_stage0_prefill(
                                    model, inp_t, msk_0, pos_0, dev0=dev0, split=split
                                )
                                assert st.runner0 is not None
                                st.runner0.fill_slots(target_slots, pkv0, prompt_lens, pad_lens)
                                h1 = (
                                    h0.contiguous().to(dev1, non_blocking=True)
                                    if not st.same_dev
                                    else h0
                                )
                                ev = _create_event(dev0) if use_streams else None
                                if ev is not None and s0 is not None:
                                    ev.record(s0)
                            with _device_ctx(dev1), _stream_ctx(dev1, s1):
                                if s1 is not None and ev is not None:
                                    s1.wait_event(ev)
                                msk_1 = (
                                    tp.tensor(msk_m, dtype=tp.long, device=dev1)
                                    if not st.same_dev
                                    else msk_0
                                )
                                pos_1 = (
                                    tp.tensor(pos_m, dtype=tp.long, device=dev1)
                                    if not st.same_dev
                                    else pos_0
                                )
                                pre_logits, pkv1 = _run_stage1_prefill(
                                    model, h1, msk_1, pos_1, dev1=dev1, split=split
                                )
                                assert st.runner1 is not None
                                st.runner1.fill_slots(target_slots, pkv1, prompt_lens, pad_lens)
                        else:
                            with _device_ctx(dev0):
                                inp_t = tp.tensor(inp_m, dtype=tp.long, device=dev0)
                                msk_0 = tp.tensor(msk_m, dtype=tp.long, device=dev0)
                                pos_0 = tp.tensor(pos_m, dtype=tp.long, device=dev0)
                                pre_logits, pkv_all = _run_full_prefill(model, inp_t, msk_0, pos_0)
                                assert st.runner0 is not None
                                st.runner0.fill_slots(target_slots, pkv_all, prompt_lens, pad_lens)

                        # Sample first generated token for the `K` prefilled prompts on `dev1`.
                        k_opened = [bool(items[oi].get("opened_think", False)) for oi in orig_batch]
                        k_mtok = [
                            max(1, int(items[oi].get("max_new_tokens", cfg.max_new_tokens)))
                            for oi in orig_batch
                        ]
                        k_temp = [
                            float(items[oi].get("temperature", cfg.temperature))
                            for oi in orig_batch
                        ]
                        k_top_p = [
                            float(items[oi].get("top_p", cfg.top_p)) for oi in orig_batch
                        ]
                        k_top_k = [
                            max(1, int(items[oi].get("top_k", cfg.top_k))) for oi in orig_batch
                        ]
                        k_all_greedy = all(t <= 0.0 for t in k_temp)
                        k_any_top_p = (not k_all_greedy) and any(p < 1.0 for p in k_top_p)

                        with _device_ctx(st.dev1), _stream_ctx(st.dev1, s1):
                            k_guard = tp.tensor(
                                [k_opened[j] and k_mtok[j] > 1 for j in range(take_k)],
                                dtype=tp.bool,
                                device=st.dev1,
                            )
                            k_temp_t = tp.tensor(
                                [[max(1e-5, t)] for t in k_temp],
                                dtype=tp.float32,
                                device=st.dev1,
                            )
                            k_top_p_t = tp.tensor(
                                [[p] for p in k_top_p], dtype=tp.float32, device=st.dev1
                            )
                            k_greedy_mask = tp.tensor(
                                [t <= 0.0 for t in k_temp], dtype=tp.bool, device=st.dev1
                            )
                            tok0_t, lp0_t = _sample_logits_tensor(
                                pre_logits[:, -1, :].to(tp.float32),
                                guard_eos=k_guard,
                                eos_idx=st.eos_idx_dev1,
                                all_greedy=k_all_greedy,
                                greedy_mask=k_greedy_mask,
                                temp_t=k_temp_t,
                                top_p_t=k_top_p_t,
                                any_top_p=k_any_top_p,
                                max_top_k=max(k_top_k),
                                record_logprobs=cfg.record_logprobs,
                            )
                            tok0_list = tok0_t.to("cpu").tolist()
                            lp0_list = lp0_t.to("cpu").tolist()

                        total_active_toks += take_k
                        total_exec_slots += take_k
                        still_active_slots: list[int] = []
                        still_active_toks: list[int] = []
                        instant_deact: list[int] = []
                        instant_harvest: list[tuple[int, dict[str, Any]]] = []

                        for j, s in enumerate(target_slots):
                            oi = orig_batch[j]
                            nt = int(tok0_list[j])
                            lp = float(lp0_list[j])
                            st.orig_indices[s] = oi
                            st.p_seqs[s] = p_batch[j]
                            st.opened[s] = k_opened[j]
                            st.req_mtok[s] = k_mtok[j]
                            st.req_temp[s] = k_temp[j]
                            st.req_top_p[s] = k_top_p[j]
                            st.req_top_k[s] = k_top_k[j]
                            st.gens[s] = []
                            st.lps[s] = []
                            st.tc_done[s] = not k_opened[j]
                            st.vis_n[s] = 0

                            if nt in cfg.eos_ids:
                                rec = _finalize_slot_record(
                                    items[oi],
                                    p_batch[j],
                                    [],
                                    [],
                                    0,
                                    k_opened[j],
                                    tokenizer=tokenizer,
                                    eos_ids=cfg.eos_ids,
                                    eos_strs=cfg.eos_strs,
                                )
                                instant_harvest.append((oi, rec))
                                st.slot_active[s] = False
                                st.orig_indices[s] = None
                                instant_deact.append(s)
                            else:
                                st.gens[s].append(nt)
                                st.lps[s].append(lp)
                                if not st.tc_done[s]:
                                    if nt in cfg.think_close_ids or (
                                        tokenizer is not None
                                        and "</think>"
                                        in str(
                                            tokenizer.decode(
                                                st.gens[s], skip_special_tokens=False
                                            )
                                        )
                                    ):
                                        st.tc_done[s] = True
                                else:
                                    st.vis_n[s] += 1
                                if len(st.gens[s]) >= k_mtok[j]:
                                    rec = _finalize_slot_record(
                                        items[oi],
                                        p_batch[j],
                                        st.gens[s],
                                        st.lps[s],
                                        1,
                                        k_opened[j],
                                        tokenizer=tokenizer,
                                        eos_ids=cfg.eos_ids,
                                        eos_strs=cfg.eos_strs,
                                    )
                                    instant_harvest.append((oi, rec))
                                    st.slot_active[s] = False
                                    st.orig_indices[s] = None
                                    instant_deact.append(s)
                                else:
                                    st.slot_active[s] = True
                                    still_active_slots.append(s)
                                    still_active_toks.append(nt)

                        assert st.runner0 is not None
                        if still_active_slots:
                            st.runner0.set_tokens_for_slots(still_active_slots, still_active_toks)
                        if instant_deact:
                            st.runner0.deactivate_slots(instant_deact)
                            if st.runner1 is not None:
                                st.runner1.deactivate_slots(instant_deact)

                        _sync_mb_sampling_meta_to_device(
                            st,
                            min_visible_tokens_after_think=cfg.min_visible_tokens_after_think,
                            s1=s1,
                        )
                        if instant_harvest:
                            _emit_harvested(instant_harvest)
                        total_refills += 1
                        return take_k

                    # 4. Initial fill of all microbatch slots.
                    for mb in mbs:
                        while mb.num_active() == 0 and queue:
                            _refill_mb_slots(mb, force=True)

                    # 5. Continuous zero-recapture decode loop.
                    last_log_t = time.perf_counter()
                    if is_split:

                        def _launch_s0(mb: _ContinuousMBState) -> None:
                            _commit_pending_tok_to_s0(mb, s0)
                            assert mb.runner0 is not None and mb.runner1 is not None
                            with _device_ctx(dev0), _stream_ctx(dev0, s0):
                                h0 = mb.runner0.step_in_place()
                                assert mb.runner1.in_hidden_buf is not None
                                if mb.same_dev:
                                    mb.runner1.in_hidden_buf.copy_(h0)
                                else:
                                    mb.runner1.in_hidden_buf.copy_(
                                        h0.to(dev1, non_blocking=True)
                                    )
                                ev = _create_event(dev0) if use_streams else None
                                if ev is not None and s0 is not None:
                                    ev.record(s0)
                                mb.pending_event = ev

                        def _finish_s1_and_sample(mb: _ContinuousMBState) -> None:
                            assert mb.runner1 is not None
                            with _device_ctx(dev1):
                                if s1 is not None and mb.pending_event is not None:
                                    s1.wait_event(mb.pending_event)
                                mb.pending_event = None
                                logits = mb.runner1.step_in_place()
                            _sample_step_continuous_no_sync(
                                mb,
                                logits,
                                record_logprobs=cfg.record_logprobs,
                                min_visible_tokens_after_think=cfg.min_visible_tokens_after_think,
                                s0=s0,
                                s1=s1,
                                defer_s0_commit=True,
                            )

                        while any(mb.num_active() > 0 for mb in mbs) or queue:
                            for mb in mbs:
                                if mb.num_active() == 0 and queue:
                                    _refill_mb_slots(mb, force=True)
                            active_mbs = [mb for mb in mbs if mb.num_active() > 0]
                            if not active_mbs:
                                break
                            if len(active_mbs) == 2:
                                # Dual-microbatch ping-pong overlap across stage0 and stage1.
                                _launch_s0(active_mbs[0])
                                _launch_s0(active_mbs[1])
                                _finish_s1_and_sample(active_mbs[0])
                                _finish_s1_and_sample(active_mbs[1])
                                dual_mb_steps += 1
                            else:
                                _launch_s0(active_mbs[0])
                                _finish_s1_and_sample(active_mbs[0])

                            for mb in mbs:
                                if mb.stride_fill >= stride or (
                                    mb.num_active() == 0 and mb.stride_fill > 0
                                ):
                                    harv, act_c, exec_c = _flush_stride_continuous(
                                        mb,
                                        items=items,
                                        eos_ids=cfg.eos_ids,
                                        think_close_ids=cfg.think_close_ids,
                                        tokenizer=tokenizer,
                                        eos_strs=cfg.eos_strs,
                                        min_visible_tokens_after_think=(
                                            cfg.min_visible_tokens_after_think
                                        ),
                                        s0=s0,
                                        s1=s1,
                                    )
                                    total_active_toks += act_c
                                    total_exec_slots += exec_c
                                    if harv:
                                        _emit_harvested(harv)
                                    if queue:
                                        _refill_mb_slots(mb, force=False)

                            now_t = time.perf_counter()
                            if cfg.verbose and now_t - last_log_t >= 30.0:
                                done_n = sum(1 for r in results if r is not None)
                                eff_tps = total_active_toks / max(1e-6, now_t - total_t0)
                                util = total_active_toks / max(1, total_exec_slots)
                                print(
                                    f"{cfg.log_prefix} progress={done_n}/{n_items} "
                                    f"eff_tps={eff_tps:.1f} tok/s slot_util={util:.2f} "
                                    f"refills={total_refills} graphs={total_graph_captures}",
                                    flush=True,
                                )
                                last_log_t = now_t
                    else:
                        mb = mbs[0]
                        assert mb.runner0 is not None
                        while mb.num_active() > 0 or queue:
                            if mb.num_active() == 0 and queue:
                                _refill_mb_slots(mb, force=True)
                                if mb.num_active() == 0:
                                    continue
                            logits = mb.runner0.step_in_place()
                            _sample_step_continuous_no_sync(
                                mb,
                                logits,
                                record_logprobs=cfg.record_logprobs,
                                min_visible_tokens_after_think=cfg.min_visible_tokens_after_think,
                                s0=None,
                                s1=None,
                            )
                            if mb.stride_fill >= stride:
                                harv, act_c, exec_c = _flush_stride_continuous(
                                    mb,
                                    items=items,
                                    eos_ids=cfg.eos_ids,
                                    think_close_ids=cfg.think_close_ids,
                                    tokenizer=tokenizer,
                                    eos_strs=cfg.eos_strs,
                                    min_visible_tokens_after_think=(
                                        cfg.min_visible_tokens_after_think
                                    ),
                                    s0=None,
                                    s1=None,
                                )
                                total_active_toks += act_c
                                total_exec_slots += exec_c
                                if harv:
                                    _emit_harvested(harv)
                                if queue:
                                    _refill_mb_slots(mb, force=False)

                    # Final flush for any partial stride buffers.
                    for mb in mbs:
                        if mb.stride_fill > 0:
                            harv, act_c, exec_c = _flush_stride_continuous(
                                mb,
                                items=items,
                                eos_ids=cfg.eos_ids,
                                think_close_ids=cfg.think_close_ids,
                                tokenizer=tokenizer,
                                eos_strs=cfg.eos_strs,
                                min_visible_tokens_after_think=cfg.min_visible_tokens_after_think,
                                s0=s0,
                                s1=s1,
                            )
                            total_active_toks += act_c
                            total_exec_slots += exec_c
                            if harv:
                                _emit_harvested(harv)

                    for mb in mbs:
                        if mb.runner0 is not None:
                            total_graph_replays += mb.runner0.replays
                            mb.runner0.close()
                        if mb.runner1 is not None:
                            total_graph_replays += mb.runner1.replays
                            mb.runner1.close()
                    break

                except RuntimeError as exc:
                    for mb in mbs:
                        if mb.runner0 is not None:
                            mb.runner0.close()
                        if mb.runner1 is not None:
                            mb.runner1.close()
                    if not _is_oom_error(exc) or cur_bsz <= 1:
                        raise
                    next_bsz = _next_oom_batch_size(cur_bsz)
                    oom_fallbacks += 1
                    if cfg.verbose:
                        print(
                            f"{cfg.log_prefix} OOM at batch_size={cur_bsz}; "
                            f"falling back to {next_bsz}",
                            flush=True,
                        )
                    cur_bsz = next_bsz
                    gc.collect()
                    _empty_accelerator_cache(dev0)
                    if str(dev1) != str(dev0):
                        _empty_accelerator_cache(dev1)

        # Fire final callback chunk & watchdog flush if any completed rows remain.
        if callable(on_wave_done) and pending_callback_rows:
            wave_num += 1
            batch_rows = list(pending_callback_rows)
            pending_callback_rows.clear()
            cur_eff_tps = total_active_toks / max(1e-6, time.perf_counter() - total_t0)
            on_wave_done(wave_num=wave_num, wave_rows=batch_rows, wave_eff_tps=cur_eff_tps)
        _maybe_record_watchdog(force=True)

    finally:
        if was_training and callable(getattr(model, "train", None)):
            model.train()

    total_dt = max(1e-6, time.perf_counter() - total_t0)
    eff_tps = total_active_toks / total_dt
    slot_util = total_active_toks / max(1, total_exec_slots)
    if cfg.verbose:
        print(
            f"{cfg.log_prefix} Done {len(pending_indices)} new (+{resumed_count} resumed) "
            f"in {total_dt:.1f}s: {total_active_toks} toks ({eff_tps:.1f} tok/s), "
            f"slot_util={slot_util:.2f}, refills={total_refills}, "
            f"graphs={total_graph_captures} (replays={total_graph_replays}), "
            f"dual_mb_steps={dual_mb_steps}, oom_fallbacks={oom_fallbacks}",
            flush=True,
        )
    stats = BatchRolloutStats(
        total_items=n_items,
        resumed_count=resumed_count,
        generated_items=len(pending_indices),
        total_generated_tokens=total_active_toks,
        total_exec_slots=total_exec_slots,
        slot_util=round(slot_util, 4),
        rollout_eff_tps=round(eff_tps, 2),
        elapsed_s=round(total_dt, 2),
        graph_captures=total_graph_captures,
        graph_replays=total_graph_replays,
        continuous_refills=total_refills,
        dual_mb_steps=dual_mb_steps,
        oom_fallbacks=oom_fallbacks,
        final_batch_size=cur_bsz,
        used_static_kv=True,
    )
    return [r for r in results if r is not None], stats


__all__ = [
    "BatchRolloutConfig",
    "BatchRolloutStats",
    "StageGraphDecodeRunner",
    "append_jsonl_chunk",
    "decode_completion_ids",
    "inference_context",
    "is_accelerator_graph_supported",
    "load_resumed_jsonl",
    "render_and_encode_prompt",
    "resolve_eos_token_ids",
    "run_batched_rollout",
]
