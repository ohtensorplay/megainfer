# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Pure-TensorPlay SSOT Latent Diffusion modules: UNet2D, AutoencoderKL, and UnifiedScheduler.

Shared across ``megaInfer`` (DiffusionEngine + UNetStageCache), ``megaTrain``
(Universal BaseTrainer / GenericUNet2DForTraining), and ``megaRL`` (deterministic
rollout distillation & continuous diffusion RL) with zero serving-runtime imports.

Parameter names preserve 1:1 compatibility with standard diffusers checkpoints
(``stabilityai/sd-vae-ft-mse`` and ``UNet2DModel``) so weights load directly via
``tensorplay.load`` without PyTorch or ad-hoc renaming scripts.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F

from megainfer.contracts.diffusion import (
    AutoencoderKLGeometry,
    DiffusionConfigError,
    DiffusionSchedulerSpec,
    UNet2DGeometry,
)


def _act_module(name: str) -> nn.Module:
    key = name.lower()
    if key == "gelu":
        return nn.GELU()
    if key == "relu":
        return nn.ReLU()
    return nn.SiLU()


# ---------------------------------------------------------------------------
# Unified Diffusion Scheduler (DDIM / DDPM / Anchor / Flow-Matching)
# ---------------------------------------------------------------------------


def cosine_alphas_cumprod(
    num_train_timesteps: int = 1000,
    s: float = 0.008,
    beta_max: float = 0.999,
) -> tp.Tensor:
    """Nichol & Dhariwal cosine alpha-bar schedule, shape ``[T + 1]`` with ``ab[0] = 1``."""

    def _f(t: int) -> float:
        return math.cos((t / num_train_timesteps + s) / (1.0 + s) * math.pi / 2.0) ** 2

    betas = [min(1.0 - _f(t + 1) / _f(t), beta_max) for t in range(num_train_timesteps)]
    ab = tp.cumprod(1.0 - tp.tensor(betas, dtype=tp.float64), 0)
    return tp.cat([tp.ones(1, dtype=tp.float64), ab], dim=0)


def linear_alphas_cumprod(
    num_train_timesteps: int = 1000,
    beta_start: float = 0.00085,
    beta_end: float = 0.012,
    beta_max: float = 0.999,
) -> tp.Tensor:
    """Linear beta schedule alpha-bar, shape ``[T + 1]`` with ``ab[0] = 1``."""

    betas = tp.linspace(beta_start, beta_end, num_train_timesteps, dtype=tp.float64).clamp_max(
        beta_max
    )
    ab = tp.cumprod(1.0 - betas, 0)
    return tp.cat([tp.ones(1, dtype=tp.float64), ab], dim=0)


def ddim_timesteps(t_start: int, num_steps: int) -> list[int]:
    """Return ``num_steps + 1`` integer timesteps ``t_start > ... > t_{K-1} > 0``."""

    if num_steps <= 0:
        return [0]
    ts = tp.linspace(t_start, 0, num_steps + 1).round().long().tolist()
    if len(set(ts)) != num_steps + 1 or ts[-1] != 0:
        raise DiffusionConfigError(
            f"degenerate DDIM schedule for t_start={t_start}, num_steps={num_steps}: {ts}"
        )
    return [int(x) for x in ts]


class UnifiedDiffusionScheduler(nn.Module):
    """SSOT discrete/continuous diffusion noise schedule and reverse sampler."""

    def __init__(self, spec: DiffusionSchedulerSpec | None = None) -> None:
        super().__init__()
        self.spec = spec or DiffusionSchedulerSpec()
        self.spec.validate()
        self.T = self.spec.num_train_timesteps
        if self.spec.schedule == "cosine":
            ab = cosine_alphas_cumprod(
                self.spec.num_train_timesteps,
                s=self.spec.cosine_s,
                beta_max=self.spec.beta_max,
            ).float()
        elif self.spec.schedule == "linear":
            ab = linear_alphas_cumprod(
                self.spec.num_train_timesteps,
                beta_start=self.spec.beta_start,
                beta_end=self.spec.beta_end,
                beta_max=self.spec.beta_max,
            ).float()
        else:
            # flow_matching linear interpolation: x_t = (1 - t/T) x_0 + (t/T) eps
            t_grid = tp.linspace(0.0, 1.0, self.spec.num_train_timesteps + 1, dtype=tp.float64)
            ab = ((1.0 - t_grid) ** 2).float()
        self.register_buffer("ab", ab, persistent=False)

    def _coef(self, t: tp.Tensor, ndim: int) -> tuple[tp.Tensor, tp.Tensor]:
        a = self.ab[t].view(-1, *([1] * (ndim - 1)))
        return a.sqrt(), (1.0 - a).clamp_min(0.0).sqrt()

    def q_sample(self, x0: tp.Tensor, t: tp.Tensor, noise: tp.Tensor) -> tp.Tensor:
        """Forward noising: ``x_t = sqrt(ab_t) * x0 + sqrt(1 - ab_t) * noise`` (or linear flow)."""

        if self.spec.schedule == "flow_matching":
            frac = (t.float() / float(self.T)).view(-1, *([1] * (x0.ndim - 1)))
            return (1.0 - frac) * x0 + frac * noise
        sa, sn = self._coef(t, x0.ndim)
        return sa * x0 + sn * noise

    def predict_x0(self, x_t: tp.Tensor, model_out: tp.Tensor, t: tp.Tensor | int) -> tp.Tensor:
        """Convert model prediction (sample / epsilon / v_prediction / velocity) to ``x0_hat``."""

        pred = self.spec.prediction_type
        out_f = model_out.float()
        x_f = x_t.float()
        if pred == "sample":
            return out_f
        if isinstance(t, int):
            t_tensor = tp.full((x_t.shape[0],), t, device=x_t.device, dtype=tp.long)
        else:
            t_tensor = t
        if pred == "velocity":
            frac = (t_tensor.float() / float(self.T)).view(-1, *([1] * (x_t.ndim - 1)))
            # v = eps - x0 => x0 = x_t - t * v
            return x_f - frac * out_f
        sa, sn = self._coef(t_tensor, x_t.ndim)
        if pred == "epsilon":
            return (x_f - sn * out_f) / sa.clamp_min(1e-6)
        # v_prediction: v = sa * eps - sn * x0 => x0 = sa * x_t - sn * v
        return sa * x_f - sn * out_f

    def ddim_step(
        self,
        x_t: tp.Tensor,
        x0_hat: tp.Tensor,
        t: int,
        t_next: int,
        *,
        eps_scale: float = 1.0,
    ) -> tp.Tensor:
        """Deterministic DDIM (``eta=0``) transition from ``t`` to ``t_next``."""

        a_t, a_n = self.ab[t], self.ab[t_next]
        eps = (x_t - a_t.sqrt() * x0_hat) / (1.0 - a_t).sqrt()
        if eps_scale != 1.0:
            eps = eps / eps_scale
        return a_n.sqrt() * x0_hat + (1.0 - a_n).sqrt() * eps

    def rollout(
        self,
        model_fn: Callable[[tp.Tensor, tp.Tensor], tp.Tensor],
        x_start: tp.Tensor,
        t_start: int,
        num_steps: int,
        *,
        return_traj: bool = False,
        sampler: str | None = None,
        eps_scale: float = 1.0,
        noise0: tp.Tensor | None = None,
        fresh: list[tp.Tensor] | None = None,
    ) -> tp.Tensor | tuple[tp.Tensor, list[dict[str, Any]]]:
        """Run ``num_steps`` reverse transitions from ``x_{t_start}`` to ``t = 0``.

        Acts as the single source of truth for inference, evaluation, and on-policy
        rollout distillation so visited reverse states match bit-for-bit.
        """

        if num_steps == 0:
            return (x_start, []) if return_traj else x_start
        mode = (sampler or self.spec.default_sampler).lower()
        ts = ddim_timesteps(t_start, num_steps)
        x = x_start
        traj: list[dict[str, Any]] = []

        for k in range(num_steps):
            t_cur, t_nxt = ts[k], ts[k + 1]
            tt = tp.full((x.shape[0],), t_cur, device=x.device, dtype=tp.long)
            raw_out = model_fn(x, tt)
            x0_hat = self.predict_x0(x, raw_out, t_cur)
            if return_traj:
                traj.append({"t": t_cur, "x_t": x, "x0_hat": x0_hat})

            if mode == "euler":
                frac_cur = float(t_cur) / float(self.T)
                frac_nxt = float(t_nxt) / float(self.T)
                if self.spec.prediction_type == "velocity":
                    v = raw_out.float()
                else:
                    v = (x.float() - x0_hat) / max(frac_cur, 1e-6)
                x = x.float() + (frac_nxt - frac_cur) * v
            elif mode == "ddim" and eps_scale == 1.0:
                x = self.ddim_step(x, x0_hat, t_cur, t_nxt)
            else:
                a_t, a_n = self.ab[t_cur], self.ab[t_nxt]
                eps = (x - a_t.sqrt() * x0_hat) / (1.0 - a_t).sqrt()
                if mode == "ddim":
                    x = a_n.sqrt() * x0_hat + (1.0 - a_n).sqrt() * eps / eps_scale
                elif mode == "anchor":
                    if noise0 is None:
                        raise DiffusionConfigError("anchor sampler requires noise0")
                    x = a_n.sqrt() * x0_hat + (1.0 - a_n).sqrt() * noise0
                elif mode == "ddpm":
                    if fresh is None or k >= len(fresh):
                        raise DiffusionConfigError("ddpm sampler requires fresh noise per step")
                    var = (1.0 - a_n) / (1.0 - a_t) * (1.0 - a_t / a_n)
                    x = (
                        a_n.sqrt() * x0_hat
                        + (1.0 - a_n - var).clamp_min(0.0).sqrt() * eps
                        + var.sqrt() * fresh[k]
                    )
                else:
                    raise DiffusionConfigError(f"unsupported rollout sampler {mode!r}")

        return (x, traj) if return_traj else x


# ---------------------------------------------------------------------------
# Shared 2D Spatial Building Blocks (UNet2D + AutoencoderKL)
# ---------------------------------------------------------------------------


class _UNetAttention2D(nn.Module):
    """Multi-head 2D self-attention matching diffusers UNet2D keys."""

    def __init__(
        self,
        query_dim: int,
        heads: int,
        dim_head: int,
        *,
        eps: float = 1e-6,
        norm_num_groups: int = 32,
        residual_connection: bool = True,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        self.scale = dim_head**-0.5
        self.residual_connection = residual_connection
        self.group_norm = nn.GroupNorm(
            num_channels=query_dim, num_groups=norm_num_groups, eps=eps, affine=True
        )
        self.to_q = nn.Linear(query_dim, query_dim, bias=True)
        self.to_k = nn.Linear(query_dim, query_dim, bias=True)
        self.to_v = nn.Linear(query_dim, query_dim, bias=True)
        self.to_out = nn.ModuleList([nn.Linear(query_dim, query_dim, bias=True)])

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        residual = x
        b, c, h, w = x.shape
        h_seq = x.view(b, c, h * w).transpose(1, 2)
        h_seq = self.group_norm(h_seq.transpose(1, 2)).transpose(1, 2)
        q, k, v = self.to_q(h_seq), self.to_k(h_seq), self.to_v(h_seq)
        length = q.shape[1]
        q = q.view(b, length, self.heads, self.dim_head).transpose(1, 2)
        k = k.view(b, length, self.heads, self.dim_head).transpose(1, 2)
        v = v.view(b, length, self.heads, self.dim_head).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, length, -1)
        out = self.to_out[0](out)
        out = out.transpose(1, 2).view(b, c, h, w)
        return out + residual if self.residual_connection else out


class _VAEAttention2D(nn.Module):
    """Multi-head 2D self-attention matching diffusers SD-VAE keys (query/key/value/proj_attn)."""

    def __init__(
        self,
        query_dim: int,
        heads: int,
        dim_head: int,
        *,
        eps: float = 1e-6,
        norm_num_groups: int = 32,
        residual_connection: bool = True,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        self.scale = dim_head**-0.5
        self.residual_connection = residual_connection
        self.group_norm = nn.GroupNorm(
            num_channels=query_dim, num_groups=norm_num_groups, eps=eps, affine=True
        )
        self.query = nn.Linear(query_dim, query_dim, bias=True)
        self.key = nn.Linear(query_dim, query_dim, bias=True)
        self.value = nn.Linear(query_dim, query_dim, bias=True)
        self.proj_attn = nn.Linear(query_dim, query_dim, bias=True)

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        residual = x
        b, c, h, w = x.shape
        h_seq = x.view(b, c, h * w).transpose(1, 2)
        h_seq = self.group_norm(h_seq.transpose(1, 2)).transpose(1, 2)
        q, k, v = self.query(h_seq), self.key(h_seq), self.value(h_seq)
        length = q.shape[1]
        q = q.view(b, length, self.heads, self.dim_head).transpose(1, 2)
        k = k.view(b, length, self.heads, self.dim_head).transpose(1, 2)
        v = v.view(b, length, self.heads, self.dim_head).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, length, -1)
        out = self.proj_attn(out)
        out = out.transpose(1, 2).view(b, c, h, w)
        return out + residual if self.residual_connection else out


class _Timesteps(nn.Module):
    def __init__(
        self,
        num_channels: int,
        flip_sin_to_cos: bool = True,
        downscale_freq_shift: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.flip_sin_to_cos = flip_sin_to_cos
        self.downscale_freq_shift = downscale_freq_shift

    def forward(self, timesteps: tp.Tensor) -> tp.Tensor:
        t = timesteps.float()
        half_dim = self.num_channels // 2
        exponent = -math.log(10000.0) * tp.arange(half_dim, dtype=t.dtype, device=t.device)
        exponent = exponent / (half_dim - self.downscale_freq_shift)
        emb = t[:, None] * tp.exp(exponent)[None, :]
        emb = tp.cat([tp.sin(emb), tp.cos(emb)], dim=1)
        if self.flip_sin_to_cos:
            emb = tp.cat([emb[:, half_dim:], emb[:, :half_dim]], dim=1)
        if self.num_channels % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class _TimestepEmbedding(nn.Module):
    def __init__(self, in_channels: int, time_embed_dim: int, act_fn: str = "silu") -> None:
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim, bias=True)
        self.act = _act_module(act_fn)
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim, bias=True)

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        return self.linear_2(self.act(self.linear_1(x)))


class _ResnetBlock2D(nn.Module):
    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int | None = None,
        temb_channels: int | None = None,
        groups: int = 32,
        groups_out: int | None = None,
        eps: float = 1e-6,
        dropout: float = 0.0,
        act_fn: str = "silu",
    ) -> None:
        super().__init__()
        out_ch = in_channels if out_channels is None else out_channels
        g_out = groups if groups_out is None else groups_out
        self.in_channels = in_channels
        self.out_channels = out_ch
        self.norm1 = nn.GroupNorm(num_groups=groups, num_channels=in_channels, eps=eps, affine=True)
        self.conv1 = nn.Conv2d(in_channels, out_ch, kernel_size=3, stride=1, padding=1)
        self.time_emb_proj: nn.Linear | None = (
            nn.Linear(temb_channels, out_ch) if temb_channels is not None else None
        )
        self.norm2 = nn.GroupNorm(num_groups=g_out, num_channels=out_ch, eps=eps, affine=True)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1)
        self.nonlinearity = _act_module(act_fn)
        self.conv_shortcut: nn.Conv2d | None = (
            nn.Conv2d(in_channels, out_ch, kernel_size=1, stride=1, padding=0, bias=True)
            if in_channels != out_ch
            else None
        )

    def forward(self, x: tp.Tensor, temb: tp.Tensor | None = None) -> tp.Tensor:
        h = self.conv1(self.nonlinearity(self.norm1(x)))
        if self.time_emb_proj is not None and temb is not None:
            h = h + self.time_emb_proj(self.nonlinearity(temb))[:, :, None, None]
        h = self.conv2(self.dropout(self.nonlinearity(self.norm2(h))))
        if self.conv_shortcut is not None:
            x = self.conv_shortcut(x)
        return x + h


class _Downsample2D(nn.Module):
    def __init__(self, channels: int, out_channels: int | None = None, padding: int = 1) -> None:
        super().__init__()
        self.out_channels = out_channels or channels
        self.padding = padding
        self.conv = nn.Conv2d(
            channels, self.out_channels, kernel_size=3, stride=2, padding=padding, bias=True
        )

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        if self.padding == 0:
            x = F.pad(x, (0, 1, 0, 1), mode="constant", value=0)
        return self.conv(x)


class _Upsample2D(nn.Module):
    def __init__(self, channels: int, out_channels: int | None = None) -> None:
        super().__init__()
        self.out_channels = out_channels or channels
        self.conv = nn.Conv2d(
            channels, self.out_channels, kernel_size=3, stride=1, padding=1, bias=True
        )

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class _UNetMidBlock2D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        temb_channels: int | None,
        *,
        dropout: float = 0.0,
        resnet_eps: float = 1e-6,
        resnet_groups: int = 32,
        attention_head_dim: int = 64,
        add_attention: bool = True,
        vae_attn_keys: bool = False,
        act_fn: str = "silu",
    ) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [
                _ResnetBlock2D(
                    in_channels=in_channels,
                    out_channels=in_channels,
                    temb_channels=temb_channels,
                    groups=resnet_groups,
                    eps=resnet_eps,
                    dropout=dropout,
                    act_fn=act_fn,
                )
            ]
        )
        attn_cls = _VAEAttention2D if vae_attn_keys else _UNetAttention2D
        self.attentions = nn.ModuleList(
            [
                attn_cls(
                    in_channels,
                    heads=in_channels // attention_head_dim,
                    dim_head=attention_head_dim,
                    eps=resnet_eps,
                    norm_num_groups=resnet_groups,
                    residual_connection=True,
                )
                if add_attention
                else None
            ]
        )
        self.resnets.append(
            _ResnetBlock2D(
                in_channels=in_channels,
                out_channels=in_channels,
                temb_channels=temb_channels,
                groups=resnet_groups,
                eps=resnet_eps,
                dropout=dropout,
                act_fn=act_fn,
            )
        )

    def forward(self, x: tp.Tensor, temb: tp.Tensor | None = None) -> tp.Tensor:
        x = self.resnets[0](x, temb)
        for attn, resnet in zip(self.attentions, self.resnets[1:]):
            if attn is not None:
                x = attn(x)
            x = resnet(x, temb)
        return x


class _DownBlock2D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        temb_channels: int,
        *,
        dropout: float = 0.0,
        num_layers: int = 2,
        resnet_eps: float = 1e-5,
        resnet_groups: int = 32,
        add_downsample: bool = True,
        downsample_padding: int = 1,
        act_fn: str = "silu",
    ) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [
                _ResnetBlock2D(
                    in_channels=in_channels if i == 0 else out_channels,
                    out_channels=out_channels,
                    temb_channels=temb_channels,
                    groups=resnet_groups,
                    eps=resnet_eps,
                    dropout=dropout,
                    act_fn=act_fn,
                )
                for i in range(num_layers)
            ]
        )
        self.downsamplers = (
            nn.ModuleList(
                [_Downsample2D(out_channels, out_channels=out_channels, padding=downsample_padding)]
            )
            if add_downsample
            else None
        )

    def forward(self, x: tp.Tensor, temb: tp.Tensor) -> tuple[tp.Tensor, tuple[tp.Tensor, ...]]:
        out: tuple[tp.Tensor, ...] = ()
        for resnet in self.resnets:
            x = resnet(x, temb)
            out = out + (x,)
        if self.downsamplers is not None:
            for down in self.downsamplers:
                x = down(x)
            out = out + (x,)
        return x, out


class _AttnDownBlock2D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        temb_channels: int,
        *,
        dropout: float = 0.0,
        num_layers: int = 2,
        resnet_eps: float = 1e-5,
        resnet_groups: int = 32,
        attention_head_dim: int = 64,
        add_downsample: bool = True,
        downsample_padding: int = 1,
        act_fn: str = "silu",
    ) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [
                _ResnetBlock2D(
                    in_channels=in_channels if i == 0 else out_channels,
                    out_channels=out_channels,
                    temb_channels=temb_channels,
                    groups=resnet_groups,
                    eps=resnet_eps,
                    dropout=dropout,
                    act_fn=act_fn,
                )
                for i in range(num_layers)
            ]
        )
        self.attentions = nn.ModuleList(
            [
                _UNetAttention2D(
                    out_channels,
                    heads=out_channels // attention_head_dim,
                    dim_head=attention_head_dim,
                    eps=resnet_eps,
                    norm_num_groups=resnet_groups,
                    residual_connection=True,
                )
                for _ in range(num_layers)
            ]
        )
        self.downsamplers = (
            nn.ModuleList(
                [_Downsample2D(out_channels, out_channels=out_channels, padding=downsample_padding)]
            )
            if add_downsample
            else None
        )

    def forward(self, x: tp.Tensor, temb: tp.Tensor) -> tuple[tp.Tensor, tuple[tp.Tensor, ...]]:
        out: tuple[tp.Tensor, ...] = ()
        for resnet, attn in zip(self.resnets, self.attentions):
            x = attn(resnet(x, temb))
            out = out + (x,)
        if self.downsamplers is not None:
            for down in self.downsamplers:
                x = down(x)
            out = out + (x,)
        return x, out


class _UpBlock2D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        prev_output_channel: int,
        out_channels: int,
        temb_channels: int,
        *,
        dropout: float = 0.0,
        num_layers: int = 3,
        resnet_eps: float = 1e-5,
        resnet_groups: int = 32,
        add_upsample: bool = True,
        act_fn: str = "silu",
    ) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [
                _ResnetBlock2D(
                    in_channels=(prev_output_channel if i == 0 else out_channels)
                    + (in_channels if i == num_layers - 1 else out_channels),
                    out_channels=out_channels,
                    temb_channels=temb_channels,
                    groups=resnet_groups,
                    eps=resnet_eps,
                    dropout=dropout,
                    act_fn=act_fn,
                )
                for i in range(num_layers)
            ]
        )
        self.upsamplers = (
            nn.ModuleList([_Upsample2D(out_channels, out_channels=out_channels)])
            if add_upsample
            else None
        )

    def forward(self, x: tp.Tensor, res: tuple[tp.Tensor, ...], temb: tp.Tensor) -> tp.Tensor:
        for resnet in self.resnets:
            res_x = res[-1]
            res = res[:-1]
            x = resnet(tp.cat([x, res_x], dim=1), temb)
        if self.upsamplers is not None:
            for up in self.upsamplers:
                x = up(x)
        return x


class _AttnUpBlock2D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        prev_output_channel: int,
        out_channels: int,
        temb_channels: int,
        *,
        dropout: float = 0.0,
        num_layers: int = 3,
        resnet_eps: float = 1e-5,
        resnet_groups: int = 32,
        attention_head_dim: int = 64,
        add_upsample: bool = True,
        act_fn: str = "silu",
    ) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [
                _ResnetBlock2D(
                    in_channels=(prev_output_channel if i == 0 else out_channels)
                    + (in_channels if i == num_layers - 1 else out_channels),
                    out_channels=out_channels,
                    temb_channels=temb_channels,
                    groups=resnet_groups,
                    eps=resnet_eps,
                    dropout=dropout,
                    act_fn=act_fn,
                )
                for i in range(num_layers)
            ]
        )
        self.attentions = nn.ModuleList(
            [
                _UNetAttention2D(
                    out_channels,
                    heads=out_channels // attention_head_dim,
                    dim_head=attention_head_dim,
                    eps=resnet_eps,
                    norm_num_groups=resnet_groups,
                    residual_connection=True,
                )
                for _ in range(num_layers)
            ]
        )
        self.upsamplers = (
            nn.ModuleList([_Upsample2D(out_channels, out_channels=out_channels)])
            if add_upsample
            else None
        )

    def forward(self, x: tp.Tensor, res: tuple[tp.Tensor, ...], temb: tp.Tensor) -> tp.Tensor:
        for resnet, attn in zip(self.resnets, self.attentions):
            res_x = res[-1]
            res = res[:-1]
            x = attn(resnet(tp.cat([x, res_x], dim=1), temb))
        if self.upsamplers is not None:
            for up in self.upsamplers:
                x = up(x)
        return x


# ---------------------------------------------------------------------------
# UniversalUNet2D (Training + Inference + Optional UNetStageCache)
# ---------------------------------------------------------------------------


class UniversalUNet2D(nn.Module):
    """SSOT 2D Latent Diffusion UNet shared by megaInfer, megaTrain, and megaRL."""

    def __init__(self, config: UNet2DGeometry) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.sample_size = config.sample_size
        self.in_channels = config.in_channels
        self.out_channels = config.out_channels
        self.block_out_channels = config.block_out_channels
        time_embed_dim = config.time_embed_dim

        self.conv_in = nn.Conv2d(
            config.in_channels, config.block_out_channels[0], kernel_size=3, padding=1
        )
        self.time_proj = _Timesteps(
            config.block_out_channels[0], flip_sin_to_cos=True, downscale_freq_shift=0.0
        )
        self.time_embedding = _TimestepEmbedding(
            config.block_out_channels[0], time_embed_dim, act_fn=config.act_fn
        )

        self.down_blocks = nn.ModuleList([])
        output_channel = config.block_out_channels[0]
        for i, bt in enumerate(config.down_block_types):
            input_channel = output_channel
            output_channel = config.block_out_channels[i]
            is_final = i == len(config.block_out_channels) - 1
            if bt == "DownBlock2D":
                blk: nn.Module = _DownBlock2D(
                    input_channel,
                    output_channel,
                    time_embed_dim,
                    dropout=config.dropout,
                    num_layers=config.layers_per_block,
                    resnet_eps=config.norm_eps,
                    resnet_groups=config.norm_num_groups,
                    add_downsample=not is_final,
                    act_fn=config.act_fn,
                )
            else:
                blk = _AttnDownBlock2D(
                    input_channel,
                    output_channel,
                    time_embed_dim,
                    dropout=config.dropout,
                    num_layers=config.layers_per_block,
                    resnet_eps=config.norm_eps,
                    resnet_groups=config.norm_num_groups,
                    attention_head_dim=config.attention_head_dim,
                    add_downsample=not is_final,
                    act_fn=config.act_fn,
                )
            self.down_blocks.append(blk)

        self.mid_block = _UNetMidBlock2D(
            config.block_out_channels[-1],
            time_embed_dim,
            dropout=config.dropout,
            resnet_eps=config.norm_eps,
            resnet_groups=config.norm_num_groups,
            attention_head_dim=config.attention_head_dim,
            add_attention=config.mid_block_add_attention,
            vae_attn_keys=False,
            act_fn=config.act_fn,
        )

        self.up_blocks = nn.ModuleList([])
        reversed_channels = list(reversed(config.block_out_channels))
        output_channel = reversed_channels[0]
        for i, bt in enumerate(config.up_block_types):
            prev_output_channel = output_channel
            output_channel = reversed_channels[i]
            input_channel = reversed_channels[min(i + 1, len(config.block_out_channels) - 1)]
            is_final = i == len(config.block_out_channels) - 1
            if bt == "UpBlock2D":
                up_blk: nn.Module = _UpBlock2D(
                    input_channel,
                    prev_output_channel,
                    output_channel,
                    time_embed_dim,
                    dropout=config.dropout,
                    num_layers=config.layers_per_block + 1,
                    resnet_eps=config.norm_eps,
                    resnet_groups=config.norm_num_groups,
                    add_upsample=not is_final,
                    act_fn=config.act_fn,
                )
            else:
                up_blk = _AttnUpBlock2D(
                    input_channel,
                    prev_output_channel,
                    output_channel,
                    time_embed_dim,
                    dropout=config.dropout,
                    num_layers=config.layers_per_block + 1,
                    resnet_eps=config.norm_eps,
                    resnet_groups=config.norm_num_groups,
                    attention_head_dim=config.attention_head_dim,
                    add_upsample=not is_final,
                    act_fn=config.act_fn,
                )
            self.up_blocks.append(up_blk)

        self.conv_norm_out = nn.GroupNorm(
            num_channels=config.block_out_channels[0],
            num_groups=config.norm_num_groups,
            eps=config.norm_eps,
        )
        self.conv_act = _act_module(config.act_fn)
        self.conv_out = nn.Conv2d(
            config.block_out_channels[0], config.out_channels, kernel_size=3, padding=1
        )

    def _prepare_sample(self, sample: tp.Tensor, ref: tp.Tensor | None) -> tp.Tensor:
        if ref is not None:
            return tp.cat([sample, ref], dim=1)
        if sample.shape[1] < self.in_channels:
            pad_ch = self.in_channels - sample.shape[1]
            zeros = tp.zeros(
                (sample.shape[0], pad_ch, sample.shape[2], sample.shape[3]),
                device=sample.device,
                dtype=sample.dtype,
            )
            return tp.cat([sample, zeros], dim=1)
        return sample

    def forward(
        self,
        sample: tp.Tensor,
        timestep: tp.Tensor,
        ref: tp.Tensor | None = None,
        *,
        stage_cache: Any | None = None,
        stream: str = "default",
    ) -> tp.Tensor:
        x_in = self._prepare_sample(sample, ref)
        t = timestep
        if t.ndim == 0:
            t = t[None].to(x_in.device)
        t = t * tp.ones(x_in.shape[0], dtype=t.dtype, device=x_in.device)
        emb = self.time_embedding(self.time_proj(t))

        x = self.conv_in(x_in)
        down_res: tuple[tp.Tensor, ...] = (x,)

        n_stages = len(self.down_blocks)
        use_cache = (
            stage_cache is not None
            and getattr(stage_cache, "enabled", False)
            and 1 <= int(stage_cache.branch_depth) < n_stages
        )

        if use_cache:
            branch_depth = int(stage_cache.branch_depth)
            for idx in range(branch_depth):
                x, res = self.down_blocks[idx](x, emb)
                down_res = down_res + res

            # Decide whether to skip deep stages [branch_depth .. mid .. up_resume_idx)
            up_resume_idx = n_stages - branch_depth
            shallow_keep = sum(
                len(self.up_blocks[j].resnets) for j in range(up_resume_idx, n_stages)
            )
            shallow_res = down_res[:shallow_keep]
            cached_deep = stage_cache.try_reuse(x, stream=stream)
            if cached_deep is not None:
                x = cached_deep.to(device=x.device, dtype=x.dtype)
            else:
                deep_res = down_res[shallow_keep:]
                for idx in range(branch_depth, n_stages):
                    x, res = self.down_blocks[idx](x, emb)
                    deep_res = deep_res + res
                x = self.mid_block(x, emb)
                for idx in range(up_resume_idx):
                    blk = self.up_blocks[idx]
                    n = len(blk.resnets)
                    res = deep_res[-n:]
                    deep_res = deep_res[:-n]
                    x = blk(x, res, emb)
                stage_cache.store(x, probe=down_res[-1], stream=stream)

            for idx in range(up_resume_idx, n_stages):
                blk = self.up_blocks[idx]
                n = len(blk.resnets)
                res = shallow_res[-n:]
                shallow_res = shallow_res[:-n]
                x = blk(x, res, emb)
        else:
            for blk in self.down_blocks:
                x, res = blk(x, emb)
                down_res = down_res + res
            x = self.mid_block(x, emb)
            for blk in self.up_blocks:
                n = len(blk.resnets)
                res = down_res[-n:]
                down_res = down_res[:-n]
                x = blk(x, res, emb)

        x = self.conv_act(self.conv_norm_out(x))
        return self.conv_out(x)


# ---------------------------------------------------------------------------
# UniversalAutoencoderKL (SD-VAE / SDXL-VAE / Flux-VAE)
# ---------------------------------------------------------------------------


class _DownEncoderBlock2D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        num_layers: int = 2,
        resnet_eps: float = 1e-6,
        resnet_groups: int = 32,
        add_downsample: bool = True,
        downsample_padding: int = 0,
        act_fn: str = "silu",
    ) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [
                _ResnetBlock2D(
                    in_channels=in_channels if i == 0 else out_channels,
                    out_channels=out_channels,
                    groups=resnet_groups,
                    eps=resnet_eps,
                    act_fn=act_fn,
                )
                for i in range(num_layers)
            ]
        )
        self.downsamplers = (
            nn.ModuleList(
                [_Downsample2D(out_channels, out_channels=out_channels, padding=downsample_padding)]
            )
            if add_downsample
            else None
        )

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        for resnet in self.resnets:
            x = resnet(x)
        if self.downsamplers is not None:
            for down in self.downsamplers:
                x = down(x)
        return x


class _UpDecoderBlock2D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        num_layers: int = 3,
        resnet_eps: float = 1e-6,
        resnet_groups: int = 32,
        add_upsample: bool = True,
        act_fn: str = "silu",
    ) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [
                _ResnetBlock2D(
                    in_channels=in_channels if i == 0 else out_channels,
                    out_channels=out_channels,
                    groups=resnet_groups,
                    eps=resnet_eps,
                    act_fn=act_fn,
                )
                for i in range(num_layers)
            ]
        )
        self.upsamplers = (
            nn.ModuleList([_Upsample2D(out_channels, out_channels=out_channels)])
            if add_upsample
            else None
        )

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        for resnet in self.resnets:
            x = resnet(x)
        if self.upsamplers is not None:
            for up in self.upsamplers:
                x = up(x)
        return x


class _VAEEncoder(nn.Module):
    def __init__(self, config: AutoencoderKLGeometry) -> None:
        super().__init__()
        self.conv_in = nn.Conv2d(
            config.in_channels, config.block_out_channels[0], kernel_size=3, stride=1, padding=1
        )
        self.down_blocks = nn.ModuleList([])
        output_channel = config.block_out_channels[0]
        for i, oc in enumerate(config.block_out_channels):
            input_channel = output_channel
            output_channel = oc
            is_final = i == len(config.block_out_channels) - 1
            self.down_blocks.append(
                _DownEncoderBlock2D(
                    input_channel,
                    output_channel,
                    num_layers=config.layers_per_block,
                    resnet_eps=config.norm_eps,
                    resnet_groups=config.norm_num_groups,
                    add_downsample=not is_final,
                    downsample_padding=0,
                    act_fn=config.act_fn,
                )
            )
        self.mid_block = _UNetMidBlock2D(
            config.block_out_channels[-1],
            None,
            resnet_eps=config.norm_eps,
            resnet_groups=config.norm_num_groups,
            attention_head_dim=config.block_out_channels[-1],
            add_attention=config.mid_block_add_attention,
            vae_attn_keys=True,
            act_fn=config.act_fn,
        )
        self.conv_norm_out = nn.GroupNorm(
            num_channels=config.block_out_channels[-1],
            num_groups=config.norm_num_groups,
            eps=config.norm_eps,
        )
        self.conv_act = _act_module(config.act_fn)
        conv_out_ch = 2 * config.latent_channels if config.double_z else config.latent_channels
        self.conv_out = nn.Conv2d(
            config.block_out_channels[-1], conv_out_ch, kernel_size=3, padding=1
        )

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        x = self.conv_in(x)
        for blk in self.down_blocks:
            x = blk(x)
        x = self.mid_block(x)
        x = self.conv_act(self.conv_norm_out(x))
        return self.conv_out(x)


class _VAEDecoder(nn.Module):
    def __init__(self, config: AutoencoderKLGeometry) -> None:
        super().__init__()
        self.conv_in = nn.Conv2d(
            config.latent_channels,
            config.block_out_channels[-1],
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.mid_block = _UNetMidBlock2D(
            config.block_out_channels[-1],
            None,
            resnet_eps=config.norm_eps,
            resnet_groups=config.norm_num_groups,
            attention_head_dim=config.block_out_channels[-1],
            add_attention=config.mid_block_add_attention,
            vae_attn_keys=True,
            act_fn=config.act_fn,
        )
        self.up_blocks = nn.ModuleList([])
        reversed_channels = list(reversed(config.block_out_channels))
        output_channel = reversed_channels[0]
        for i, oc in enumerate(reversed_channels):
            prev_output_channel = output_channel
            output_channel = oc
            is_final = i == len(config.block_out_channels) - 1
            self.up_blocks.append(
                _UpDecoderBlock2D(
                    prev_output_channel,
                    output_channel,
                    num_layers=config.layers_per_block + 1,
                    resnet_eps=config.norm_eps,
                    resnet_groups=config.norm_num_groups,
                    add_upsample=not is_final,
                    act_fn=config.act_fn,
                )
            )
        self.conv_norm_out = nn.GroupNorm(
            num_channels=config.block_out_channels[0],
            num_groups=config.norm_num_groups,
            eps=config.norm_eps,
        )
        self.conv_act = _act_module(config.act_fn)
        self.conv_out = nn.Conv2d(
            config.block_out_channels[0], config.out_channels, kernel_size=3, padding=1
        )

    def forward(self, z: tp.Tensor) -> tp.Tensor:
        z = self.conv_in(z)
        z = self.mid_block(z)
        for blk in self.up_blocks:
            z = blk(z)
        z = self.conv_act(self.conv_norm_out(z))
        return self.conv_out(z)


class UniversalAutoencoderKL(nn.Module):
    """SSOT Latent Diffusion VAE with diffusers-compatible weight keys & fp32 precision boundary."""

    def __init__(
        self,
        config: AutoencoderKLGeometry,
        *,
        requires_grad: bool = False,
    ) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.encoder = _VAEEncoder(config)
        self.decoder = _VAEDecoder(config)
        self.quant_conv: nn.Conv2d | None = (
            nn.Conv2d(2 * config.latent_channels, 2 * config.latent_channels, 1)
            if config.use_quant_conv and config.double_z
            else None
        )
        self.post_quant_conv: nn.Conv2d | None = (
            nn.Conv2d(config.latent_channels, config.latent_channels, 1)
            if config.use_post_quant_conv
            else None
        )
        if not requires_grad:
            self.eval().requires_grad_(False)

    def encode_moments(self, x: tp.Tensor) -> tuple[tp.Tensor, tp.Tensor]:
        """Encode ``[-1, 1]`` image tensor into posterior ``(mean, logvar)``."""

        h = self.encoder(x)
        if self.quant_conv is not None:
            h = self.quant_conv(h)
        if self.config.double_z:
            mean, logvar = h.chunk(2, dim=1)
            return mean, logvar
        return h, tp.zeros_like(h)

    def decode_raw(self, z: tp.Tensor) -> tp.Tensor:
        """Decode unscaled latent tensor into ``[-1, 1]`` image space."""

        if self.post_quant_conv is not None:
            z = self.post_quant_conv(z)
        return self.decoder(z)

    def encode_latents(
        self,
        x01: tp.Tensor,
        *,
        deterministic: bool = True,
        generator: Any | None = None,
    ) -> tp.Tensor:
        """Encode ``[0, 1]`` image to scaled latent tensor, enforcing ``force_fp32`` when set."""

        dev_type = "cuda" if str(x01.device).startswith("cuda") else "cpu"
        with tp.autocast(dev_type, enabled=not self.config.force_fp32):
            inp = (x01.float() if self.config.force_fp32 else x01) * 2.0 - 1.0
            mean, logvar = self.encode_moments(inp)
            if deterministic:
                z = mean
            else:
                std = (0.5 * logvar.clamp(-30.0, 20.0)).exp()
                eps = tp.randn(mean.shape, device=mean.device, dtype=mean.dtype, generator=generator)
                z = mean + std * eps
        return (z.float() - self.config.shift_factor) * self.config.scaling_factor

    def decode_latents(self, z: tp.Tensor) -> tp.Tensor:
        """Decode scaled latent tensor back to ``[0, 1]`` image space."""

        dev_type = "cuda" if str(z.device).startswith("cuda") else "cpu"
        with tp.autocast(dev_type, enabled=not self.config.force_fp32):
            z_raw = (z.float() if self.config.force_fp32 else z) / self.config.scaling_factor
            if self.config.shift_factor != 0.0:
                z_raw = z_raw + self.config.shift_factor
            x = self.decode_raw(z_raw)
        return ((x.float() + 1.0) / 2.0).clamp_(0.0, 1.0)

    @classmethod
    def from_pretrained(
        cls,
        repo_dir: str | Path,
        *,
        scaling_factor: float | None = None,
        device: Any = "cpu",
        requires_grad: bool = False,
    ) -> UniversalAutoencoderKL:
        """Load diffusers-layout ``config.json`` + ``.safetensors`` / ``.mega`` via pure ``tp.load``."""

        root = Path(repo_dir)
        geom = AutoencoderKLGeometry.from_path(root)
        if scaling_factor is not None:
            geom = AutoencoderKLGeometry(
                in_channels=geom.in_channels,
                out_channels=geom.out_channels,
                latent_channels=geom.latent_channels,
                block_out_channels=geom.block_out_channels,
                layers_per_block=geom.layers_per_block,
                norm_num_groups=geom.norm_num_groups,
                norm_eps=geom.norm_eps,
                scaling_factor=scaling_factor,
                shift_factor=geom.shift_factor,
                double_z=geom.double_z,
                use_quant_conv=geom.use_quant_conv,
                use_post_quant_conv=geom.use_post_quant_conv,
                mid_block_add_attention=geom.mid_block_add_attention,
                force_fp32=geom.force_fp32,
                act_fn=geom.act_fn,
                model_type=geom.model_type,
            )
        vae = cls(geom, requires_grad=requires_grad)
        candidates = (
            root / "diffusion_pytorch_model.safetensors",
            root / "model.safetensors",
            root / "diffusion_pytorch_model.mega",
            root / "diffusion_pytorch_model.bin",
        )
        weight_file = next((p for p in candidates if p.exists()), None)
        if weight_file is None:
            raise FileNotFoundError(f"no VAE weight file found under {root}")
        sd = tp.load(weight_file, map_location="cpu")
        vae.load_state_dict(sd)
        return vae.to(device)


__all__ = [
    "UnifiedDiffusionScheduler",
    "UniversalAutoencoderKL",
    "UniversalUNet2D",
    "cosine_alphas_cumprod",
    "ddim_timesteps",
    "linear_alphas_cumprod",
]
