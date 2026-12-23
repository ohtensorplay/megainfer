# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Pure-TensorPlay SSOT Diffusion (DiT / Video-DiT / dLLM) & Talking Avatar modules.

Zero serving-runtime, Triton, FastAPI, or gateway imports — shared directly by
``megaInfer`` (inference + CUDA Graph + TeaCache + streaming talking avatar),
``megaTrain`` (Flow-Matching & Masked-Diffusion pretraining/SFT), and ``megaRL``
(Flow-GRPO / DiffNFT continuous RL & dLLM RL).
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F

from megainfer.contracts.diffusion import (
    BlockDiffusionLMGeometry,
    AvatarGeometry,
    DiTGeometry,
)
from megainfer.contracts.rotary import RotaryCache


def _sinusoidal_timestep_embedding(
    timesteps: tp.Tensor,
    dim: int,
    *,
    max_period: float = 10_000.0,
) -> tp.Tensor:
    """Create sinusoidal timestep embeddings ``[B, dim]`` in float32."""

    half = dim // 2
    freqs = tp.exp(
        -math.log(max_period)
        * tp.arange(half, dtype=tp.float32, device=timesteps.device)
        / max(1, half)
    )
    args = timesteps.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = tp.cat((tp.cos(args), tp.sin(args)), dim=-1)
    if dim % 2:
        emb = tp.cat((emb, tp.zeros((int(timesteps.shape[0]), 1), device=timesteps.device)), dim=-1)
    return emb


def _rms_norm_no_weight(x: tp.Tensor, eps: float = 1e-6) -> tp.Tensor:
    xf = x.float()
    return (xf * tp.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


class _DiTAttention(nn.Module):
    """Bidirectional multi-head Self- or Cross-Attention with optional QK-Norm."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        *,
        kv_dim: int | None = None,
        qk_norm: bool = True,
        eps: float = 1e-6,
        device: Any,
        dtype: Any,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.qk_norm = qk_norm
        self.eps = eps
        kv_in = hidden_size if kv_dim is None else kv_dim
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=True, device=device, dtype=dtype)
        self.k_proj = nn.Linear(kv_in, hidden_size, bias=True, device=device, dtype=dtype)
        self.v_proj = nn.Linear(kv_in, hidden_size, bias=True, device=device, dtype=dtype)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=True, device=device, dtype=dtype)
        if qk_norm:
            self.q_norm: nn.RMSNorm | None = nn.RMSNorm(
                self.head_dim, eps=eps, device=device, dtype=dtype
            )
            self.k_norm: nn.RMSNorm | None = nn.RMSNorm(
                self.head_dim, eps=eps, device=device, dtype=dtype
            )
        else:
            self.q_norm = None
            self.k_norm = None

    def forward(self, x: tp.Tensor, context: tp.Tensor | None = None) -> tp.Tensor:
        b, n_q, d = x.shape
        kv_src = x if context is None else context
        n_kv = int(kv_src.shape[1])
        q = self.q_proj(x).reshape(b, n_q, self.num_heads, self.head_dim)
        k = self.k_proj(kv_src).reshape(b, n_kv, self.num_heads, self.head_dim)
        v = self.v_proj(kv_src).reshape(b, n_kv, self.num_heads, self.head_dim)
        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        return self.out_proj(out.transpose(1, 2).reshape(b, n_q, d))


class _DiTFFN(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        gated: bool = True,
        hidden_act: str = "silu",
        device: Any,
        dtype: Any,
    ) -> None:
        super().__init__()
        self.gated = gated
        self.hidden_act = hidden_act
        if gated:
            self.gate_proj: nn.Linear | None = nn.Linear(
                hidden_size, intermediate_size, bias=True, device=device, dtype=dtype
            )
            self.up_proj: nn.Linear | None = nn.Linear(
                hidden_size, intermediate_size, bias=True, device=device, dtype=dtype
            )
            self.fc1: nn.Linear | None = None
        else:
            self.gate_proj = None
            self.up_proj = None
            self.fc1 = nn.Linear(
                hidden_size, intermediate_size, bias=True, device=device, dtype=dtype
            )
        self.down_proj = nn.Linear(
            intermediate_size, hidden_size, bias=True, device=device, dtype=dtype
        )

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        if self.gated:
            assert self.gate_proj is not None and self.up_proj is not None
            act = F.silu(self.gate_proj(x)) if self.hidden_act == "silu" else F.gelu(self.gate_proj(x))
            return self.down_proj(act * self.up_proj(x))
        assert self.fc1 is not None
        h = self.fc1(x)
        h = F.gelu(h, approximate="tanh") if "tanh" in self.hidden_act else F.gelu(h)
        return self.down_proj(h)


class _DiTBlock(nn.Module):
    """AdaLN-Zero DiT / MMDiT Transformer Block with optional Cross-Attention."""

    def __init__(
        self,
        config: DiTGeometry,
        *,
        device: Any,
        dtype: Any,
    ) -> None:
        super().__init__()
        d = config.hidden_size
        self.eps = config.rms_norm_eps
        self.ada_ln = nn.Linear(d, 6 * d, bias=True, device=device, dtype=dtype)
        with tp.no_grad():
            self.ada_ln.weight.zero_()
            self.ada_ln.bias.zero_()
        self.self_attn = _DiTAttention(
            d,
            config.num_attention_heads,
            qk_norm=config.qk_norm,
            eps=config.rms_norm_eps,
            device=device,
            dtype=dtype,
        )
        if config.cond_dim > 0:
            self.cross_norm: nn.RMSNorm | None = nn.RMSNorm(
                d, eps=config.rms_norm_eps, device=device, dtype=dtype
            )
            self.cross_attn: _DiTAttention | None = _DiTAttention(
                d,
                config.num_attention_heads,
                kv_dim=config.cond_dim,
                qk_norm=config.qk_norm,
                eps=config.rms_norm_eps,
                device=device,
                dtype=dtype,
            )
        else:
            self.cross_norm = None
            self.cross_attn = None
        self.ffn = _DiTFFN(
            d,
            config.intermediate_size,
            gated=config.mlp_gated,
            hidden_act=config.hidden_act,
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        x: tp.Tensor,
        t_cond: tp.Tensor,
        context: tp.Tensor | None = None,
    ) -> tp.Tensor:
        mod = self.ada_ln(F.silu(t_cond)).unsqueeze(1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=-1)
        h = _rms_norm_no_weight(x, self.eps) * (1.0 + scale_msa) + shift_msa
        x = x + gate_msa * self.self_attn(h)
        if self.cross_attn is not None and self.cross_norm is not None and context is not None:
            x = x + self.cross_attn(self.cross_norm(x), context=context)
        h2 = _rms_norm_no_weight(x, self.eps) * (1.0 + scale_mlp) + shift_mlp
        x = x + gate_mlp * self.ffn(h2)
        return x


@dataclass(frozen=True, slots=True)
class FlowSampleOutput:
    """Output of a Flow-Matching ODE/SDE sampling run."""

    latents: tp.Tensor
    trajectory: tp.Tensor | None = None  # [B, K+1, ...] when SDE trajectory is recorded
    sigmas: tuple[float, ...] = ()
    step_logprobs: tp.Tensor | None = None  # [B, K]
    teacache_skips: int = 0
    total_steps: int = 0
    used_cuda_graph: bool = False


class UniversalDiTModel(nn.Module):
    """Unified Flow-Matching DiT / Video-DiT / Audio-DiT / Avatar-DiT backbone.

    Operates on packed sequence latents ``[B, N, in_channels]`` (covering 1D
    audio/motion, 2D image patches, and 3D video spatiotemporal tokens under
    one single zero-duplication implementation).
    """

    def __init__(
        self,
        config: DiTGeometry,
        *,
        device: Any = "cpu",
        dtype: Any = tp.bfloat16,
    ) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.device = tp.device(device)
        self.dtype = dtype
        d = config.hidden_size

        self.in_proj = nn.Linear(
            config.in_channels, d, bias=True, device=self.device, dtype=dtype
        )
        self.t_mlp = nn.Sequential(
            nn.Linear(d, d, bias=True, device=self.device, dtype=dtype),
            nn.SiLU(),
            nn.Linear(d, d, bias=True, device=self.device, dtype=dtype),
        )
        self.pooled_proj: nn.Linear | None = (
            nn.Linear(config.pooled_cond_dim, d, bias=True, device=self.device, dtype=dtype)
            if config.pooled_cond_dim > 0
            else None
        )
        self.blocks = nn.ModuleList(
            [_DiTBlock(config, device=self.device, dtype=dtype) for _ in range(config.num_hidden_layers)]
        )
        self.final_ada = nn.Linear(d, 2 * d, bias=True, device=self.device, dtype=dtype)
        self.out_proj = nn.Linear(
            d, config.out_channels, bias=True, device=self.device, dtype=dtype
        )
        with tp.no_grad():
            self.final_ada.weight.zero_()
            self.final_ada.bias.zero_()
        # TeaCache inference state (reset per sample call)
        self._teacache_prev_mod: tp.Tensor | None = None
        self._teacache_prev_residual: tp.Tensor | None = None
        self._teacache_accum: float = 0.0
        self._teacache_skips: int = 0

    def reset_teacache(self) -> None:
        self._teacache_prev_mod = None
        self._teacache_prev_residual = None
        self._teacache_accum = 0.0
        self._teacache_skips = 0

    def forward(
        self,
        latents: tp.Tensor,
        timesteps: tp.Tensor,
        *,
        context: tp.Tensor | None = None,
        pooled_cond: tp.Tensor | None = None,
        use_teacache: bool = False,
    ) -> tp.Tensor:
        """Predict Flow-Matching velocity ``[B, N, out_channels]``."""

        x = self.in_proj(latents.to(device=self.device, dtype=self.dtype))
        t_emb = _sinusoidal_timestep_embedding(
            timesteps.to(device=self.device), self.config.hidden_size
        ).to(self.dtype)
        t_cond = self.t_mlp(t_emb)
        if self.pooled_proj is not None and pooled_cond is not None:
            t_cond = t_cond + self.pooled_proj(
                pooled_cond.to(device=self.device, dtype=self.dtype)
            )

        skip_blocks = False
        thresh = self.config.teacache_threshold
        if use_teacache and thresh > 0.0 and not self.training:
            mod0 = self.blocks[0].ada_ln(F.silu(t_cond))
            if self._teacache_prev_mod is not None and self._teacache_prev_residual is not None:
                denom = float(self._teacache_prev_mod.float().abs().mean().item()) + 1e-6
                rel = float((mod0 - self._teacache_prev_mod).float().abs().mean().item()) / denom
                self._teacache_accum += rel
                if self._teacache_accum < thresh:
                    skip_blocks = True
                    self._teacache_skips += 1
                else:
                    self._teacache_accum = 0.0
            self._teacache_prev_mod = mod0.detach()

        if skip_blocks and self._teacache_prev_residual is not None:
            h = x + self._teacache_prev_residual
        else:
            h = x
            for block in self.blocks:
                h = block(h, t_cond, context=context)
            if use_teacache and thresh > 0.0 and not self.training:
                self._teacache_prev_residual = (h - x).detach()

        shift, scale = self.final_ada(F.silu(t_cond)).unsqueeze(1).chunk(2, dim=-1)
        h = _rms_norm_no_weight(h, self.config.rms_norm_eps) * (1.0 + scale) + shift
        return self.out_proj(h)

    def flow_matching_loss(
        self,
        clean_latents: tp.Tensor,
        *,
        context: tp.Tensor | None = None,
        pooled_cond: tp.Tensor | None = None,
        noise: tp.Tensor | None = None,
        sigmas: tp.Tensor | None = None,
    ) -> tp.Tensor:
        """Rectified Flow velocity MSE loss for ``megaTrain`` pretraining/SFT."""

        x0 = clean_latents.to(device=self.device, dtype=self.dtype)
        bsz = int(x0.shape[0])
        eps = (
            tp.randn(x0.shape, dtype=self.dtype, device=self.device)
            if noise is None
            else noise.to(device=self.device, dtype=self.dtype)
        )
        if sigmas is None:
            t = tp.rand((bsz,), dtype=tp.float32, device=self.device).clamp(1e-3, 1.0 - 1e-3)
        else:
            t = sigmas.to(device=self.device, dtype=tp.float32)
        t_view = t.to(self.dtype).reshape(bsz, 1, 1)
        x_t = (1.0 - t_view) * x0 + t_view * eps
        target_v = eps - x0
        pred_v = self.forward(
            x_t,
            t * self.config.timestep_scale,
            context=context,
            pooled_cond=pooled_cond,
        )
        return (pred_v.float() - target_v.float()).square().mean()

    @tp.inference_mode()
    def sample_ode(
        self,
        shape: tuple[int, int, int],
        *,
        num_steps: int | None = None,
        context: tp.Tensor | None = None,
        null_context: tp.Tensor | None = None,
        pooled_cond: tp.Tensor | None = None,
        guidance_scale: float = 1.0,
        noise: tp.Tensor | None = None,
        use_teacache: bool = False,
        enable_cuda_graph: bool = False,
    ) -> FlowSampleOutput:
        """Deterministic Rectified-Flow Euler ODE sampling (+ CFG, TeaCache, CUDA Graph)."""

        steps = max(1, int(num_steps or self.config.default_num_steps))
        bsz, seq_len, ch = shape
        x = (
            tp.randn((bsz, seq_len, ch), dtype=self.dtype, device=self.device)
            if noise is None
            else noise.to(device=self.device, dtype=self.dtype).clone()
        )
        sigmas = tuple(1.0 - i / steps for i in range(steps + 1))
        self.reset_teacache()
        used_graph = False

        can_graph = (
            enable_cuda_graph
            and self.device.type == "cuda"
            and guidance_scale == 1.0
            and not use_teacache
        )
        if can_graph:
            static_x = x.clone()
            static_t = tp.zeros((bsz,), dtype=tp.float32, device=self.device)
            static_ctx = (
                context.to(device=self.device, dtype=self.dtype).clone()
                if context is not None
                else None
            )
            static_pool = (
                pooled_cond.to(device=self.device, dtype=self.dtype).clone()
                if pooled_cond is not None
                else None
            )
            cap_stream = tp.cuda.Stream(device=self.device)
            cur_stream = tp.cuda.current_stream(self.device)
            cap_stream.wait_stream(cur_stream)
            with tp.cuda.stream(cap_stream):
                for _ in range(2):
                    static_v = self.forward(
                        static_x, static_t, context=static_ctx, pooled_cond=static_pool
                    )
            cap_stream.synchronize()
            cur_stream.wait_stream(cap_stream)
            graph = tp.cuda.CUDAGraph()
            with tp.cuda.graph(graph, stream=cap_stream):
                static_v = self.forward(
                    static_x, static_t, context=static_ctx, pooled_cond=static_pool
                )
            with tp.cuda.stream(cap_stream):
                for i in range(steps):
                    s_cur, s_nxt = sigmas[i], sigmas[i + 1]
                    static_x.copy_(x)
                    static_t.fill_(s_cur * self.config.timestep_scale)
                    graph.replay()
                    x = x + (s_nxt - s_cur) * static_v
            cur_stream.wait_stream(cap_stream)
            used_graph = True
        else:
            for i in range(steps):
                s_cur, s_nxt = sigmas[i], sigmas[i + 1]
                t_tensor = tp.full(
                    (bsz,), s_cur * self.config.timestep_scale, dtype=tp.float32, device=self.device
                )
                v_cond = self.forward(
                    x,
                    t_tensor,
                    context=context,
                    pooled_cond=pooled_cond,
                    use_teacache=use_teacache,
                )
                if guidance_scale != 1.0 and null_context is not None:
                    v_uncond = self.forward(
                        x,
                        t_tensor,
                        context=null_context,
                        pooled_cond=pooled_cond,
                        use_teacache=False,
                    )
                    v = v_uncond + guidance_scale * (v_cond - v_uncond)
                else:
                    v = v_cond
                x = x + (s_nxt - s_cur) * v

        return FlowSampleOutput(
            latents=x,
            sigmas=sigmas,
            teacache_skips=self._teacache_skips,
            total_steps=steps,
            used_cuda_graph=used_graph,
        )

    @tp.inference_mode()
    def sample_sde_trajectory(
        self,
        shape: tuple[int, int, int],
        *,
        num_steps: int = 8,
        noise_level: float = 0.7,
        context: tp.Tensor | None = None,
        pooled_cond: tp.Tensor | None = None,
    ) -> FlowSampleOutput:
        """Flow-GRPO SDE sampler recording ``[B, K+1, N*C]`` latents & Gaussian log-probs."""

        bsz, seq_len, ch = shape
        x = tp.randn((bsz, seq_len, ch), dtype=tp.float32, device=self.device)
        sigmas = tuple(1.0 - i / num_steps for i in range(num_steps + 1))
        traj: list[tp.Tensor] = [x.reshape(bsz, -1).clone()]
        logprobs: list[tp.Tensor] = []

        for i in range(num_steps):
            s_cur = max(sigmas[i], 1e-4)
            s_nxt = sigmas[i + 1]
            dt = s_nxt - s_cur  # negative
            t_tensor = tp.full(
                (bsz,), s_cur * self.config.timestep_scale, dtype=tp.float32, device=self.device
            )
            v = self.forward(
                x.to(self.dtype), t_tensor, context=context, pooled_cond=pooled_cond
            ).float()
            sigma_max = min(s_cur, 1.0 - 1e-4)
            std_dev = noise_level * math.sqrt(sigma_max / max(1.0 - sigma_max, 1e-4))
            drift = v + (std_dev**2 / (2.0 * s_cur)) * (x + (1.0 - s_cur) * v)
            mean = x + drift * dt
            step_std = max(std_dev * math.sqrt(abs(dt)), 1e-4)
            if i + 1 < num_steps:
                eps = tp.randn_like(x)
                x_next = mean + step_std * eps
            else:
                x_next = mean
            lp = -0.5 * (
                ((x_next - mean) / step_std).square()
                + 2.0 * math.log(step_std)
                + math.log(2.0 * math.pi)
            ).mean(dim=(1, 2))
            logprobs.append(lp)
            x = x_next
            traj.append(x.reshape(bsz, -1).clone())

        return FlowSampleOutput(
            latents=x.to(self.dtype),
            trajectory=tp.stack(traj, dim=1),  # [B, K+1, D]
            sigmas=sigmas,
            step_logprobs=tp.stack(logprobs, dim=1),  # [B, K]
            total_steps=num_steps,
        )


class _DLLMLayer(nn.Module):
    """Bidirectional RoPE Transformer block for Masked / Block Diffusion LLMs."""

    def __init__(self, config: BlockDiffusionLMGeometry, *, device: Any, dtype: Any) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.input_norm = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, device=device, dtype=dtype
        )
        self.q_proj = nn.Linear(
            config.hidden_size, self.num_heads * self.head_dim, bias=False, device=device, dtype=dtype
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, config.hidden_size, bias=False, device=device, dtype=dtype
        )
        self.post_norm = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, device=device, dtype=dtype
        )
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False, device=device, dtype=dtype
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False, device=device, dtype=dtype
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False, device=device, dtype=dtype
        )

    def forward(
        self,
        x: tp.Tensor,
        rotary: RotaryCache,
        position_ids: tp.Tensor,
    ) -> tp.Tensor:
        b, length, _ = x.shape
        h = self.input_norm(x)
        q = self.q_proj(h).reshape(b, length, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).reshape(b, length, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).reshape(b, length, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q = rotary.apply(q, position_ids)
        k = rotary.apply(k, position_ids)
        rep = self.num_heads // self.num_kv_heads
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.o_proj(attn.transpose(1, 2).reshape(b, length, self.num_heads * self.head_dim))
        h2 = self.post_norm(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


class UniversalBlockDiffusionLM(nn.Module):
    """Day-0 Masked / Block Diffusion LLM (LLaDA / Dream / Fast-dLLM / DiffusionGemma)."""

    def __init__(
        self,
        config: BlockDiffusionLMGeometry,
        *,
        device: Any = "cpu",
        dtype: Any = tp.bfloat16,
    ) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.device = tp.device(device)
        self.dtype = dtype
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, device=self.device, dtype=dtype
        )
        self.rotary = RotaryCache(config, device=self.device)
        self.layers = nn.ModuleList(
            [_DLLMLayer(config, device=self.device, dtype=dtype) for _ in range(config.num_hidden_layers)]
        )
        self.norm = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, device=self.device, dtype=dtype
        )
        self.lm_head: nn.Linear | None = (
            None
            if config.tie_word_embeddings
            else nn.Linear(
                config.hidden_size, config.vocab_size, bias=False, device=self.device, dtype=dtype
            )
        )

    def forward(self, input_ids: tp.Tensor) -> tp.Tensor:
        ids = input_ids.to(device=self.device, dtype=tp.int64)
        bsz, length = ids.shape
        pos_ids = tp.broadcast_to(
            tp.arange(length, dtype=tp.int64, device=self.device).reshape(1, -1), (bsz, length)
        )
        h = self.embed_tokens(ids)
        for layer in self.layers:
            h = layer(h, self.rotary, pos_ids)
        h = self.norm(h)
        if self.lm_head is not None:
            return self.lm_head(h)
        return F.linear(h, self.embed_tokens.weight)

    def masked_diffusion_loss(
        self,
        input_ids: tp.Tensor,
        *,
        mask_ratio: float | None = None,
    ) -> tp.Tensor:
        """Exact MDLM / LLaDA masked-diffusion training loss (differentiable)."""

        ids = input_ids.to(device=self.device, dtype=tp.int64)
        bsz, length = ids.shape
        p_mask = (
            float(mask_ratio)
            if mask_ratio is not None
            else float(tp.rand((1,)).item() * 0.7 + 0.15)
        )
        mask = tp.rand((bsz, length), device=self.device) < p_mask
        # Guarantee at least one masked token per sequence so loss is never NaN
        mask[:, -1] = True
        noisy_ids = tp.where(
            mask, tp.full_like(ids, self.config.mask_token_id), ids
        )
        logits = self.forward(noisy_ids)
        ce = F.cross_entropy(
            logits.reshape(-1, self.config.vocab_size).float(),
            ids.reshape(-1),
            reduction="none",
        ).reshape(bsz, length)
        masked_ce = (ce * mask.float()).sum() / (mask.float().sum() + 1e-6)
        return masked_ce / max(p_mask, 0.1)

    @tp.inference_mode()
    def generate_blocks(
        self,
        prompt_ids: Sequence[int],
        *,
        num_blocks: int = 2,
        block_size: int | None = None,
        steps_per_block: int | None = None,
        confidence_threshold: float | None = None,
    ) -> tuple[int, ...]:
        """Parallel confidence-based block unmasking generation."""

        blk = int(block_size or self.config.block_size)
        steps = max(1, int(steps_per_block or self.config.num_denoise_steps))
        thresh = (
            float(confidence_threshold)
            if confidence_threshold is not None
            else self.config.confidence_threshold
        )
        mask_id = self.config.mask_token_id
        seq = list(int(t) for t in prompt_ids)
        generated: list[int] = []

        for _ in range(num_blocks):
            block_start = len(seq)
            seq.extend([mask_id] * blk)
            remaining = set(range(blk))
            for step in range(steps):
                if not remaining:
                    break
                logits = self.forward(tp.tensor([seq], dtype=tp.int64, device=self.device))[0]
                blk_logits = logits[block_start : block_start + blk].float()
                blk_logits[:, mask_id] = -1e9
                probs = tp.softmax(blk_logits, dim=-1)
                confs, pred_ids = probs.max(dim=-1)
                confs_list = confs.tolist()
                preds_list = pred_ids.tolist()

                # Unmask all positions above confidence threshold, or at least ceil(rem / left_steps)
                steps_left = steps - step
                quota = max(1, (len(remaining) + steps_left - 1) // steps_left)
                ranked = sorted(remaining, key=lambda idx: confs_list[idx], reverse=True)
                to_unmask = [idx for idx in ranked if confs_list[idx] >= thresh]
                if len(to_unmask) < quota:
                    to_unmask = ranked[:quota]
                for idx in to_unmask:
                    seq[block_start + idx] = int(preds_list[idx])
                    remaining.discard(idx)
            generated.extend(seq[block_start : block_start + blk])
        return tuple(generated)


@dataclass(frozen=True, slots=True)
class AvatarChunk:
    """One real-time streamed chunk of synchronized avatar motion/latent frames."""

    chunk_index: int
    frames: tp.Tensor  # [B, step_frames, motion_dim]
    lip_energy: tp.Tensor  # [B, step_frames] synchronized vocal-to-lip envelope
    latency_ms: float
    used_cuda_graph: bool = False


class AvatarFlowModel(nn.Module):
    """Real-time Audio-Driven Talking Avatar / Talking Avatar Flow-Matching Engine.

    Generates continuous, lip-synchronized avatar motion/blendshape or portrait
    latent video chunks driven by streaming audio + reference identity embedding,
    with overlap-window temporal cross-fading and direct ``megaRL`` Flow-GRPO
    reward alignment.
    """

    def __init__(
        self,
        config: AvatarGeometry,
        *,
        device: Any = "cpu",
        dtype: Any = tp.bfloat16,
    ) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.device = tp.device(device)
        self.dtype = dtype

        self.audio_frontend = nn.Sequential(
            nn.Conv1d(
                config.num_mel_bins,
                config.audio_dim,
                kernel_size=3,
                padding=1,
                device=self.device,
                dtype=dtype,
            ),
            nn.GELU(),
            nn.Conv1d(
                config.audio_dim,
                config.audio_dim,
                kernel_size=3,
                padding=1,
                device=self.device,
                dtype=dtype,
            ),
            nn.GELU(),
        )
        self.identity_proj = nn.Linear(
            config.identity_dim,
            config.dit.pooled_cond_dim or config.dit.hidden_size,
            bias=True,
            device=self.device,
            dtype=dtype,
        )
        self.prev_tail_proj = nn.Linear(
            config.motion_dim,
            config.audio_dim,
            bias=True,
            device=self.device,
            dtype=dtype,
        )
        self.dit = UniversalDiTModel(config.dit, device=self.device, dtype=dtype)

    def encode_audio_to_frames(
        self,
        mel_features: tp.Tensor,
        *,
        num_frames: int,
    ) -> tp.Tensor:
        """Align mel features ``[B, n_mels, T_mel]`` -> frame-rate ``[B, num_frames, audio_dim]``."""

        feat = self.audio_frontend(mel_features.to(device=self.device, dtype=self.dtype))
        # Resample temporal axis cleanly via linear index gather to exact frame count
        t_in = int(feat.shape[-1])
        if t_in != num_frames:
            idx = tp.linspace(0, max(0, t_in - 1), num_frames, device=self.device).long()
            feat = feat.index_select(-1, idx)
        return feat.transpose(1, 2)  # [B, num_frames, audio_dim]

    def build_conditioning(
        self,
        mel_features: tp.Tensor,
        identity_embed: tp.Tensor,
        *,
        num_frames: int,
        prev_tail: tp.Tensor | None = None,
    ) -> tuple[tp.Tensor, tp.Tensor]:
        audio_ctx = self.encode_audio_to_frames(mel_features, num_frames=num_frames)
        if prev_tail is not None and int(prev_tail.shape[1]) > 0:
            tail_ctx = self.prev_tail_proj(
                prev_tail.to(device=self.device, dtype=self.dtype)
            )
            context = tp.cat((tail_ctx, audio_ctx), dim=1)
        else:
            context = audio_ctx
        pooled = self.identity_proj(
            identity_embed.to(device=self.device, dtype=self.dtype)
        )
        return context, pooled

    def forward(
        self,
        noisy_frames: tp.Tensor,
        timesteps: tp.Tensor,
        *,
        mel_features: tp.Tensor,
        identity_embed: tp.Tensor,
        prev_tail: tp.Tensor | None = None,
    ) -> tp.Tensor:
        context, pooled = self.build_conditioning(
            mel_features,
            identity_embed,
            num_frames=int(noisy_frames.shape[1]),
            prev_tail=prev_tail,
        )
        return self.dit(
            noisy_frames, timesteps, context=context, pooled_cond=pooled
        )

    def flow_matching_loss(
        self,
        clean_frames: tp.Tensor,
        *,
        mel_features: tp.Tensor,
        identity_embed: tp.Tensor,
        prev_tail: tp.Tensor | None = None,
        smoothness_weight: float = 0.05,
    ) -> tp.Tensor:
        """Differentiable Flow-Matching + temporal velocity smoothness loss."""

        context, pooled = self.build_conditioning(
            mel_features,
            identity_embed,
            num_frames=int(clean_frames.shape[1]),
            prev_tail=prev_tail,
        )
        fm_loss = self.dit.flow_matching_loss(
            clean_frames, context=context, pooled_cond=pooled
        )
        if smoothness_weight > 0.0 and int(clean_frames.shape[1]) > 1:
            # Encourage smooth frame-to-frame motion transitions in audio conditioning
            audio_diff = (context[:, 1:] - context[:, :-1]).float().square().mean()
            return fm_loss + smoothness_weight * audio_diff
        return fm_loss

    @tp.inference_mode()
    def stream_chunks(
        self,
        mel_chunks: Sequence[tp.Tensor],
        identity_embed: tp.Tensor,
        *,
        num_steps: int = 8,
        enable_cuda_graph: bool = False,
        use_teacache: bool = False,
    ) -> Iterator[AvatarChunk]:
        """Stream synchronized avatar motion/video chunks with overlap blending."""

        cfg = self.config
        overlap = cfg.overlap_frames
        prev_tail: tp.Tensor | None = None

        for idx, mel in enumerate(mel_chunks):
            t0 = time.perf_counter()
            bsz = int(mel.shape[0])
            context, pooled = self.build_conditioning(
                mel,
                identity_embed,
                num_frames=cfg.chunk_frames,
                prev_tail=prev_tail,
            )
            out = self.dit.sample_ode(
                (bsz, cfg.chunk_frames, cfg.motion_dim),
                num_steps=num_steps,
                context=context,
                pooled_cond=pooled,
                use_teacache=use_teacache,
                enable_cuda_graph=enable_cuda_graph,
            )
            frames = out.latents
            if prev_tail is not None and overlap > 0:
                alpha = tp.linspace(
                    0.0, 1.0, overlap, dtype=frames.dtype, device=self.device
                ).reshape(1, overlap, 1)
                blended = (1.0 - alpha) * prev_tail + alpha * frames[:, :overlap]
                frames = tp.cat((blended, frames[:, overlap:]), dim=1)
            prev_tail = frames[:, -overlap:].clone() if overlap > 0 else None
            emit = frames[:, : cfg.step_frames] if idx + 1 < len(mel_chunks) else frames
            lip_env = emit.float().abs().mean(dim=-1)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            yield AvatarChunk(
                chunk_index=idx,
                frames=emit,
                lip_energy=lip_env,
                latency_ms=dt_ms,
                used_cuda_graph=out.used_cuda_graph,
            )


__all__ = [
    "AvatarChunk",
    "AvatarFlowModel",
    "FlowSampleOutput",
    "UniversalBlockDiffusionLM",
    "UniversalDiTModel",
]
