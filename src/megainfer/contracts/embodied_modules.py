# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Pure-TensorPlay SSOT Embodied AI modules (ActionFlow + Dual-System VLA + World Model).

Shared directly by ``megaInfer`` (dual-system inference + Real-Time Chunking +
streaming world model), ``megaTrain`` (VLA / World-Model SFT & pretraining), and
``megaRL`` (Flow-GRPO / DiffNFT continuous policy optimization & imagined rollouts)
with zero serving-runtime imports and zero duplicated model definitions.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F

from megainfer.contracts.diffusion_modules import FlowSampleOutput, UniversalDiTModel
from megainfer.contracts.embodied import (
    ActionSafetyEnvelope,
    EmbodiedConfigError,
    EmbodimentNormStats,
    JEPAGeometry,
    LocomotionPolicyGeometry,
    VALID_RTC_SCHEDULES,
    VLAGeometry,
    WorldModelGeometry,
)
from megainfer.contracts.multimodal_modules import UniversalVisionTower
from megainfer.diffusion_cache import (
    DiTCacheConfig,
    DiTCacheSession,
    RollingTemporalCacheConfig,
    RollingTemporalKVCache,
)


def rtc_prefix_weights(
    start: int,
    end: int,
    total: int,
    schedule: str = "exp",
    *,
    device: Any = "cpu",
    dtype: Any = tp.float32,
) -> tp.Tensor:
    """Compute Real-Time Chunking (RTC) prefix guidance weights of length ``total``.

    Matches the Physical Intelligence RTC schedule:
    * ``[0, start)`` has weight ``1.0`` (already committed during inference delay).
    * ``[start, end)`` decays smoothly from ``1.0`` toward ``0.0`` under
      ``"linear"`` or ``"exp"`` schedules (or stays ``1.0`` / ``0.0`` for
      ``"ones"`` / ``"zeros"``).
    * ``[end, total)`` has weight ``0.0`` (free future horizon).
    """

    if total <= 0:
        raise EmbodiedConfigError("total horizon must be positive")
    if schedule not in VALID_RTC_SCHEDULES:
        raise EmbodiedConfigError(f"unsupported RTC schedule: {schedule!r}")

    eff_end = max(0, min(int(end), int(total)))
    eff_start = max(0, min(int(start), eff_end))

    weights: list[float] = []
    denom = max(1, eff_end - eff_start + 1)
    exp_scale = math.expm1(1.0)
    for idx in range(total):
        if idx >= eff_end:
            w = 0.0
        elif schedule == "ones":
            w = 1.0
        elif schedule == "zeros":
            w = 1.0 if idx < eff_start else 0.0
        else:
            raw = (eff_start - 1 - idx) / denom + 1.0
            w = max(0.0, min(1.0, raw))
            if schedule == "exp":
                w = w * math.expm1(w) / exp_scale
        weights.append(w)
    return tp.tensor(weights, dtype=dtype, device=device)


@dataclass(slots=True)
class PrefixContextSnapshot:
    """Immutable System-2 VLM prefix representation consumed asynchronously by System-1."""

    context: tp.Tensor  # [B, N_ctx, prefix_cond_dim]
    pooled: tp.Tensor  # [B, prefix_cond_dim]
    obs_ts_ns: int
    policy_version: int = 0
    embodiment_id: str = "default"
    prompt_hash: str = ""


@dataclass(slots=True)
class ActionChunkOutput:
    """Output bundle from one System-1 action chunk generation."""

    actions: tp.Tensor  # [B, H, padded_action_dim] (normalized)
    physical_actions: (
        tp.Tensor | None
    )  # [B, H, action_dim] (denormalized if stats supplied)
    sigmas: tuple[float, ...]
    latency_ms: float
    used_rtc: bool = False
    used_cuda_graph: bool = False
    frozen_prefix_steps: int = 0
    obs_ts_ns: int = 0


@dataclass(slots=True)
class WorldStepOutput:
    """Output bundle from one action-conditioned World Model chunk prediction."""

    next_latents: tp.Tensor  # [B, frame_chunk_size, latent_dim]
    reward: tp.Tensor | None = None  # [B]
    done_logits: tp.Tensor | None = None  # [B]
    latency_ms: float = 0.0


class ActionFlowExpert(nn.Module):
    """Flow-Matching Action Expert with native Real-Time Chunking (RTC) & Flow-RL hooks.

    Composes :class:`UniversalDiTModel` directly so VLA action generation inherits
    DiT caching, CUDA Graph replay, and ``megaRL`` Flow-GRPO / DiffNFT SDE sampling
    with zero duplicate transformer code.
    """

    def __init__(
        self,
        config: VLAGeometry,
        *,
        device: Any = "cpu",
        dtype: Any = tp.bfloat16,
    ) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.device = tp.device(device)
        self.dtype = dtype

        pad_state = config.proprio.padded_state_dim
        cond_width = config.action_expert.cond_dim or config.prefix_cond_dim
        pooled_width = (
            config.action_expert.pooled_cond_dim or config.action_expert.hidden_size
        )

        self.proprio_proj = nn.Linear(
            pad_state,
            cond_width,
            bias=True,
            device=self.device,
            dtype=dtype,
        )
        self.prefix_proj = nn.Linear(
            config.prefix_cond_dim,
            cond_width,
            bias=True,
            device=self.device,
            dtype=dtype,
        )
        self.pooled_proj = nn.Linear(
            config.prefix_cond_dim + pad_state,
            pooled_width,
            bias=True,
            device=self.device,
            dtype=dtype,
        )
        self.embodiment_embed = nn.Embedding(
            config.num_embodiments,
            pooled_width,
            device=self.device,
            dtype=dtype,
        )
        self.dit = UniversalDiTModel(
            config.action_expert, device=self.device, dtype=dtype
        )

    def _build_conditioning(
        self,
        proprio: tp.Tensor,
        prefix_context: tp.Tensor,
        *,
        prefix_pooled: tp.Tensor | None = None,
        embodiment_idx: tp.Tensor | None = None,
    ) -> tuple[tp.Tensor, tp.Tensor]:
        w_p = self.proprio_proj.weight
        dev = w_p.device
        dt = w_p.dtype
        p = (
            proprio
            if (proprio.device == dev and proprio.dtype == dt)
            else proprio.to(device=dev, dtype=dt)
        )
        if p.ndim == 2:
            p = p.unsqueeze(1)  # [B, 1, D_state]
        ctx_raw = (
            prefix_context
            if (prefix_context.device == dev and prefix_context.dtype == dt)
            else prefix_context.to(device=dev, dtype=dt)
        )
        ctx = tp.cat((self.proprio_proj(p), self.prefix_proj(ctx_raw)), dim=1)

        if prefix_pooled is None:
            pool_vlm = ctx_raw.mean(dim=1)
        else:
            pool_vlm = (
                prefix_pooled
                if (prefix_pooled.device == dev and prefix_pooled.dtype == dt)
                else prefix_pooled.to(device=dev, dtype=dt)
            )
        pooled = self.pooled_proj(tp.cat((pool_vlm, p[:, -1, :]), dim=-1))
        if embodiment_idx is not None:
            e_idx = (
                embodiment_idx
                if (embodiment_idx.device == dev and embodiment_idx.dtype == tp.int64)
                else embodiment_idx.to(device=dev, dtype=tp.int64)
            )
            emb = self.embodiment_embed(e_idx)
            pooled = pooled + emb
        return ctx, pooled

    def forward(
        self,
        noisy_actions: tp.Tensor,
        timesteps: tp.Tensor,
        *,
        proprio: tp.Tensor,
        prefix_context: tp.Tensor,
        prefix_pooled: tp.Tensor | None = None,
        embodiment_idx: tp.Tensor | None = None,
    ) -> tp.Tensor:
        """Predict Rectified-Flow velocity ``[B, H, D_act]`` for an action chunk."""
        context, pooled = self._build_conditioning(
            proprio,
            prefix_context,
            prefix_pooled=prefix_pooled,
            embodiment_idx=embodiment_idx,
        )
        w_p = self.proprio_proj.weight
        na = (
            noisy_actions
            if (noisy_actions.device == w_p.device and noisy_actions.dtype == w_p.dtype)
            else noisy_actions.to(device=w_p.device, dtype=w_p.dtype)
        )
        return self.dit(
            na,
            timesteps,
            context=context,
            pooled_cond=pooled,
        )

    def flow_matching_loss(
        self,
        clean_actions: tp.Tensor,
        *,
        proprio: tp.Tensor,
        prefix_context: tp.Tensor,
        prefix_pooled: tp.Tensor | None = None,
        embodiment_idx: tp.Tensor | None = None,
        action_mask: tp.Tensor | None = None,
        noise: tp.Tensor | None = None,
        sigmas: tp.Tensor | None = None,
    ) -> tp.Tensor:
        """Masked Rectified-Flow velocity MSE loss supporting cross-embodiment padding."""

        x0 = clean_actions.to(device=self.device, dtype=self.dtype)
        bsz = int(x0.shape[0])
        eps = (
            tp.randn(x0.shape, dtype=self.dtype, device=self.device)
            if noise is None
            else noise.to(device=self.device, dtype=self.dtype)
        )
        if sigmas is None:
            t = tp.rand((bsz,), dtype=tp.float32, device=self.device).clamp(
                1e-3, 1.0 - 1e-3
            )
        else:
            t = sigmas.to(device=self.device, dtype=tp.float32)
        t_view = t.to(self.dtype).reshape(bsz, 1, 1)
        x_t = (1.0 - t_view) * x0 + t_view * eps
        target_v = eps - x0
        pred_v = self.forward(
            x_t,
            t * self.config.action_expert.timestep_scale,
            proprio=proprio,
            prefix_context=prefix_context,
            prefix_pooled=prefix_pooled,
            embodiment_idx=embodiment_idx,
        )
        sq_err = (pred_v.float() - target_v.float()).square()
        if action_mask is None:
            return sq_err.mean()
        mask = action_mask.to(device=self.device, dtype=tp.float32)
        if mask.ndim == 1:
            mask = mask.reshape(1, 1, -1)
        elif mask.ndim == 2:
            mask = mask.unsqueeze(1)
        mask = mask.expand_as(sq_err)
        denom = mask.sum().clamp_min(1.0)
        return (sq_err * mask).sum() / denom

    def sample_action_chunk(
        self,
        proprio: tp.Tensor,
        prefix_context: tp.Tensor,
        *,
        prefix_pooled: tp.Tensor | None = None,
        embodiment_idx: tp.Tensor | None = None,
        num_steps: int | None = None,
        noise: tp.Tensor | None = None,
        prev_action_chunk: tp.Tensor | None = None,
        inference_delay: int = 0,
        prefix_attention_horizon: int | None = None,
        rtc_schedule: str | None = None,
        max_guidance_weight: float | None = None,
        norm_stats: EmbodimentNormStats | None = None,
        enable_cuda_graph: bool = False,
        cache: DiTCacheSession | DiTCacheConfig | None = None,
        obs_ts_ns: int = 0,
    ) -> ActionChunkOutput:
        """Generate an action chunk ``[B, H, D_act]``, optionally with RTC guidance.

        When ``prev_action_chunk`` is provided and ``prefix_attention_horizon > 0``,
        applies Real-Time Chunking (pseudoinverse-guided Rectified-Flow velocity
        correction) so the newly generated chunk joins seamlessly with already
        committed actions during inference latency.
        """

        t0 = time.perf_counter()
        cfg = self.config
        horizon = cfg.action_space.chunk_horizon
        pad_dim = cfg.action_space.padded_action_dim
        steps = max(1, int(num_steps or cfg.default_num_denoise_steps))
        bsz = int(proprio.shape[0])

        use_rtc = (
            prev_action_chunk is not None
            and int(
                prefix_attention_horizon
                if prefix_attention_horizon is not None
                else horizon
            )
            > 0
        )

        if not use_rtc:
            with tp.inference_mode():
                context, pooled = self._build_conditioning(
                    proprio,
                    prefix_context,
                    prefix_pooled=prefix_pooled,
                    embodiment_idx=embodiment_idx,
                )
                out = self.dit.sample_ode(
                    (bsz, horizon, pad_dim),
                    num_steps=steps,
                    context=context,
                    pooled_cond=pooled,
                    noise=noise,
                    cache=cache,
                    enable_cuda_graph=enable_cuda_graph,
                )
            actions = out.latents
            sigmas = out.sigmas
            used_graph = out.used_cuda_graph
            frozen_steps = 0
        else:
            assert prev_action_chunk is not None
            schedule = rtc_schedule or cfg.default_rtc_schedule
            max_g = (
                cfg.default_max_guidance_weight
                if max_guidance_weight is None
                else float(max_guidance_weight)
            )
            att_horizon = (
                horizon
                if prefix_attention_horizon is None
                else max(0, min(int(prefix_attention_horizon), horizon))
            )
            weights = rtc_prefix_weights(
                inference_delay,
                att_horizon,
                horizon,
                schedule,
                device=self.device,
                dtype=tp.float32,
            ).reshape(1, horizon, 1)
            target_prev = prev_action_chunk.to(device=self.device, dtype=tp.float32)

            with tp.no_grad():
                context, pooled = self._build_conditioning(
                    proprio,
                    prefix_context,
                    prefix_pooled=prefix_pooled,
                    embodiment_idx=embodiment_idx,
                )
                context = context.detach()
                pooled = pooled.detach()

            x = (
                tp.randn((bsz, horizon, pad_dim), dtype=tp.float32, device=self.device)
                if noise is None
                else noise.to(device=self.device, dtype=tp.float32).clone()
            )
            sigmas = tuple(1.0 - i / steps for i in range(steps + 1))

            for i in range(steps):
                s_cur = float(sigmas[i])
                s_nxt = float(sigmas[i + 1])
                dt = s_nxt - s_cur  # negative
                t_tensor = tp.full(
                    (bsz,),
                    s_cur * cfg.action_expert.timestep_scale,
                    dtype=tp.float32,
                    device=self.device,
                )
                # Pseudoinverse-guided velocity correction via VJP through x0_hat(x_sigma)
                x_req = x.detach().requires_grad_(True)
                v_pred = self.dit(
                    x_req.to(self.dtype),
                    t_tensor,
                    context=context,
                    pooled_cond=pooled,
                ).float()
                # Rectified Flow: x_sigma = (1 - sigma) x_0 + sigma eps, v = eps - x_0
                # => x0_hat = x_sigma - sigma * v
                x0_hat = x_req - s_cur * v_pred
                err = (target_prev - x0_hat.detach()) * weights
                (pinv_grad,) = tp.autograd.grad(
                    (x0_hat * err).sum(),
                    x_req,
                    retain_graph=False,
                    create_graph=False,
                )
                t_rtc = 1.0 - s_cur
                if s_cur <= 1e-4:
                    g_weight = 0.0
                elif t_rtc <= 1e-4:
                    g_weight = max_g
                else:
                    inv_r2 = (t_rtc * t_rtc + s_cur * s_cur) / (s_cur * s_cur)
                    g_weight = min((s_cur / t_rtc) * inv_r2, max_g)
                # Moving x0_hat toward target_prev under negative dt subtracts g * pinv_grad
                v_guided = v_pred.detach() - g_weight * pinv_grad.detach()
                x = (x + dt * v_guided).detach()

            actions = x.to(self.dtype)
            used_graph = False
            frozen_steps = max(0, min(int(inference_delay), horizon))

        physical: tp.Tensor | None = None
        if norm_stats is not None:
            physical = _denormalize_action_tensor(
                actions, norm_stats, active_dim=cfg.action_space.action_dim
            )

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return ActionChunkOutput(
            actions=actions,
            physical_actions=physical,
            sigmas=sigmas,
            latency_ms=dt_ms,
            used_rtc=use_rtc,
            used_cuda_graph=used_graph,
            frozen_prefix_steps=frozen_steps,
            obs_ts_ns=obs_ts_ns,
        )

    @tp.inference_mode()
    def sample_sde_trajectory(
        self,
        proprio: tp.Tensor,
        prefix_context: tp.Tensor,
        *,
        prefix_pooled: tp.Tensor | None = None,
        embodiment_idx: tp.Tensor | None = None,
        num_steps: int | None = None,
        noise_level: float = 0.7,
    ) -> FlowSampleOutput:
        """Record SDE denoising trajectory & per-step Gaussian log-probs for Flow-GRPO."""
        cfg = self.config
        context, pooled = self._build_conditioning(
            proprio,
            prefix_context,
            prefix_pooled=prefix_pooled,
            embodiment_idx=embodiment_idx,
        )
        return self.dit.sample_sde_trajectory(
            (
                int(proprio.shape[0]),
                cfg.action_space.chunk_horizon,
                cfg.action_space.padded_action_dim,
            ),
            num_steps=int(num_steps or cfg.default_num_denoise_steps),
            noise_level=noise_level,
            context=context,
            pooled_cond=pooled,
        )


def _denormalize_action_tensor(
    actions: tp.Tensor,
    stats: EmbodimentNormStats,
    *,
    active_dim: int,
) -> tp.Tensor:
    """Vectorized TensorPlay denormalization matching :class:`EmbodimentNormStats`."""
    stats.validate()
    trimmed = actions[:, :, :active_dim].float()
    dev = trimmed.device
    if stats.mode == "mean_std":
        mean = tp.tensor(stats.action_mean[:active_dim], dtype=tp.float32, device=dev)
        std = tp.tensor(
            [max(s, stats.eps) for s in stats.action_std[:active_dim]],
            dtype=tp.float32,
            device=dev,
        )
        return trimmed * std.reshape(1, 1, -1) + mean.reshape(1, 1, -1)
    q01 = tp.tensor(stats.action_q01[:active_dim], dtype=tp.float32, device=dev)
    span = tp.tensor(
        [
            max(hi - lo, stats.eps)
            for lo, hi in zip(
                stats.action_q01[:active_dim], stats.action_q99[:active_dim]
            )
        ],
        dtype=tp.float32,
        device=dev,
    )
    return ((trimmed + 1.0) * 0.5) * span.reshape(1, 1, -1) + q01.reshape(1, 1, -1)


class UniversalVLAModel(nn.Module):
    """Dual-System Vision-Language-Action (VLA) SSOT module.

    * **System-2 prefix encoder** (:meth:`encode_prefix_context`): runs visual
      encoding (optional :class:`UniversalVisionTower`) + text/task conditioning
      at low frequency (0.5–5 Hz) and emits an immutable
      :class:`PrefixContextSnapshot`.
    * **System-1 action expert** (:meth:`predict_action_chunk`): runs
      :class:`ActionFlowExpert` at high frequency (10–50 Hz) with optional
      Real-Time Chunking (RTC), reusing the latest ``PrefixContextSnapshot``.
    """

    def __init__(
        self,
        config: VLAGeometry,
        *,
        device: Any = "cpu",
        dtype: Any = tp.bfloat16,
    ) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.device = tp.device(device)
        self.dtype = dtype

        self.vision_tower: UniversalVisionTower | None = None
        self.vision_to_prefix: nn.Linear | None = None
        if config.multimodal is not None and config.multimodal.vision is not None:
            self.vision_tower = UniversalVisionTower(
                config.multimodal.vision,
                device=self.device,
                dtype=dtype,
            )
            self.vision_to_prefix = nn.Linear(
                config.multimodal.vision.text_hidden_size,
                config.prefix_cond_dim,
                bias=True,
                device=self.device,
                dtype=dtype,
            )

        self.action_expert = ActionFlowExpert(config, device=self.device, dtype=dtype)

    def encode_prefix_context(
        self,
        *,
        pixel_values: tp.Tensor | None = None,
        text_context: tp.Tensor | None = None,
        obs_ts_ns: int = 0,
        policy_version: int = 0,
        embodiment_id: str | None = None,
    ) -> PrefixContextSnapshot:
        """Build a reusable System-2 prefix snapshot from camera frames and/or VLM hidden states."""

        parts: list[tp.Tensor] = []
        if pixel_values is not None:
            if self.vision_tower is None or self.vision_to_prefix is None:
                raise EmbodiedConfigError(
                    "pixel_values supplied but VLAGeometry has no vision tower configured"
                )
            pv = pixel_values.to(device=self.device, dtype=self.dtype)
            if pv.ndim == 4:
                # Patchify standard [B, C, H, W] camera frames -> [B, N_patches, C*P*P]
                bsz, ch, h_img, w_img = (int(d) for d in pv.shape)
                p = self.vision_tower.config.patch_size
                if h_img % p != 0 or w_img % p != 0:
                    raise EmbodiedConfigError(
                        f"camera frame {(h_img, w_img)} not divisible by patch_size={p}"
                    )
                gh, gw = h_img // p, w_img // p
                pv = (
                    pv.reshape(bsz, ch, gh, p, gw, p)
                    .permute(0, 2, 4, 1, 3, 5)
                    .reshape(bsz, gh * gw, ch * p * p)
                )
            vis = self.vision_tower(pv)
            parts.append(self.vision_to_prefix(vis))
        if text_context is not None:
            parts.append(text_context.to(device=self.device, dtype=self.dtype))
        if not parts:
            raise EmbodiedConfigError(
                "encode_prefix_context requires pixel_values and/or text_context"
            )
        context = parts[0] if len(parts) == 1 else tp.cat(parts, dim=1)
        pooled = context.mean(dim=1)
        return PrefixContextSnapshot(
            context=context,
            pooled=pooled,
            obs_ts_ns=int(obs_ts_ns),
            policy_version=int(policy_version),
            embodiment_id=embodiment_id or self.config.action_space.embodiment_id,
        )

    def vla_loss(
        self,
        clean_actions: tp.Tensor,
        *,
        proprio: tp.Tensor,
        pixel_values: tp.Tensor | None = None,
        text_context: tp.Tensor | None = None,
        embodiment_idx: tp.Tensor | None = None,
        action_mask: tp.Tensor | None = None,
        noise: tp.Tensor | None = None,
        sigmas: tp.Tensor | None = None,
    ) -> tp.Tensor:
        """End-to-end differentiable VLA Flow-Matching loss (gradients flow through vision tower)."""
        snapshot = self.encode_prefix_context(
            pixel_values=pixel_values,
            text_context=text_context,
        )
        return self.action_expert.flow_matching_loss(
            clean_actions,
            proprio=proprio,
            prefix_context=snapshot.context,
            prefix_pooled=snapshot.pooled,
            embodiment_idx=embodiment_idx,
            action_mask=action_mask,
            noise=noise,
            sigmas=sigmas,
        )

    def predict_action_chunk(
        self,
        proprio: tp.Tensor,
        prefix: PrefixContextSnapshot,
        *,
        embodiment_idx: tp.Tensor | None = None,
        num_steps: int | None = None,
        noise: tp.Tensor | None = None,
        prev_action_chunk: tp.Tensor | None = None,
        inference_delay: int = 0,
        prefix_attention_horizon: int | None = None,
        rtc_schedule: str | None = None,
        max_guidance_weight: float | None = None,
        norm_stats: EmbodimentNormStats | None = None,
        enable_cuda_graph: bool = False,
        cache: DiTCacheSession | DiTCacheConfig | None = None,
    ) -> ActionChunkOutput:
        """Fast System-1 action chunk synthesis reusing a cached System-2 prefix snapshot."""
        return self.action_expert.sample_action_chunk(
            proprio,
            prefix.context,
            prefix_pooled=prefix.pooled,
            embodiment_idx=embodiment_idx,
            num_steps=num_steps,
            noise=noise,
            prev_action_chunk=prev_action_chunk,
            inference_delay=inference_delay,
            prefix_attention_horizon=prefix_attention_horizon,
            rtc_schedule=rtc_schedule,
            max_guidance_weight=max_guidance_weight,
            norm_stats=norm_stats,
            enable_cuda_graph=enable_cuda_graph,
            cache=cache,
            obs_ts_ns=prefix.obs_ts_ns,
        )


class UniversalWorldModel(nn.Module):
    """Action-Conditioned Streaming Latent/Video World Model (Cosmos / FastWAM style).

    Reuses :class:`UniversalDiTModel` and :class:`RollingTemporalKVCache` so
    world-model rollouts run inside the same inference engine and plug straight
    into ``megaRL``'s ``WorldModelEnvBackend``.
    """

    def __init__(
        self,
        config: WorldModelGeometry,
        *,
        device: Any = "cpu",
        dtype: Any = tp.bfloat16,
    ) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.device = tp.device(device)
        self.dtype = dtype

        cond_width = config.dit.cond_dim or config.dit.hidden_size
        pooled_width = config.dit.pooled_cond_dim or config.dit.hidden_size

        self.action_proj = nn.Linear(
            config.action_dim,
            cond_width,
            bias=True,
            device=self.device,
            dtype=dtype,
        )
        self.context_proj = nn.Linear(
            config.latent_dim,
            cond_width,
            bias=True,
            device=self.device,
            dtype=dtype,
        )
        self.action_pool_proj = nn.Linear(
            config.action_dim,
            pooled_width,
            bias=True,
            device=self.device,
            dtype=dtype,
        )
        self.dit = UniversalDiTModel(config.dit, device=self.device, dtype=dtype)

        self.reward_head: nn.Linear | None = (
            nn.Linear(config.latent_dim, 1, bias=True, device=self.device, dtype=dtype)
            if config.predict_reward
            else None
        )
        self.done_head: nn.Linear | None = (
            nn.Linear(config.latent_dim, 1, bias=True, device=self.device, dtype=dtype)
            if config.predict_done
            else None
        )

    def _build_conditioning(
        self,
        context_latents: tp.Tensor,
        actions: tp.Tensor,
    ) -> tuple[tp.Tensor, tp.Tensor]:
        ctx_lat = context_latents.to(device=self.device, dtype=self.dtype)
        act = actions.to(device=self.device, dtype=self.dtype)
        if act.ndim == 2:
            act = act.unsqueeze(1)
        context = tp.cat((self.context_proj(ctx_lat), self.action_proj(act)), dim=1)
        pooled = self.action_pool_proj(act.mean(dim=1))
        return context, pooled

    def world_model_loss(
        self,
        context_latents: tp.Tensor,
        actions: tp.Tensor,
        target_latents: tp.Tensor,
        *,
        target_reward: tp.Tensor | None = None,
        target_done: tp.Tensor | None = None,
        reward_weight: float = 0.5,
        done_weight: float = 0.5,
    ) -> tp.Tensor:
        """Joint Rectified-Flow dynamics loss + optional reward / termination supervision."""
        context, pooled = self._build_conditioning(context_latents, actions)
        total = self.dit.flow_matching_loss(
            target_latents, context=context, pooled_cond=pooled
        )

        summary = target_latents.to(device=self.device, dtype=self.dtype).mean(dim=1)
        if target_reward is not None and self.reward_head is not None:
            pred_r = self.reward_head(summary).squeeze(-1).float()
            total = (
                total
                + float(reward_weight)
                * (pred_r - target_reward.to(device=self.device, dtype=tp.float32))
                .square()
                .mean()
            )
        if target_done is not None and self.done_head is not None:
            pred_d = self.done_head(summary).squeeze(-1).float()
            tgt_d = target_done.to(device=self.device, dtype=tp.float32)
            # Numerically stable binary cross-entropy with logits
            bce = F.relu(pred_d) - pred_d * tgt_d + tp.log1p(tp.exp(-pred_d.abs()))
            total = total + float(done_weight) * bce.mean()
        return total

    @tp.inference_mode()
    def step_chunk(
        self,
        context_latents: tp.Tensor,
        actions: tp.Tensor,
        *,
        num_steps: int = 4,
        temporal_cache: RollingTemporalKVCache
        | RollingTemporalCacheConfig
        | None = None,
        cache: DiTCacheSession | DiTCacheConfig | None = None,
        enable_cuda_graph: bool = False,
    ) -> WorldStepOutput:
        """Predict next latent chunk (+ optional reward & done logits) with streaming KV."""

        t0 = time.perf_counter()
        cfg = self.config
        bsz = int(context_latents.shape[0])
        context, pooled = self._build_conditioning(context_latents, actions)

        temporal_kv: RollingTemporalKVCache | None = None
        if isinstance(temporal_cache, RollingTemporalKVCache):
            temporal_kv = temporal_cache
        elif isinstance(temporal_cache, RollingTemporalCacheConfig):
            temporal_kv = RollingTemporalKVCache(len(self.dit.blocks), temporal_cache)

        out = self.dit.sample_ode(
            (bsz, cfg.frame_chunk_size, cfg.latent_dim),
            num_steps=num_steps,
            context=context,
            pooled_cond=pooled,
            cache=cache,
            temporal_kv=temporal_kv,
            enable_cuda_graph=enable_cuda_graph,
        )
        next_latents = out.latents
        if temporal_kv is not None:
            t_zero = tp.zeros((bsz,), dtype=tp.float32, device=self.device)
            self.dit(
                next_latents,
                t_zero,
                context=context,
                pooled_cond=pooled,
                temporal_kv=temporal_kv,
                commit_temporal=True,
            )

        summary = next_latents.mean(dim=1)
        reward = (
            self.reward_head(summary).squeeze(-1).float()
            if self.reward_head is not None
            else None
        )
        done_logits = (
            self.done_head(summary).squeeze(-1).float()
            if self.done_head is not None
            else None
        )
        return WorldStepOutput(
            next_latents=next_latents,
            reward=reward,
            done_logits=done_logits,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


def _build_mlp(
    in_dim: int,
    hidden_dims: tuple[int, ...],
    out_dim: int,
    activation: str,
    *,
    device: Any,
    dtype: Any,
) -> nn.Sequential:
    act_map = {
        "elu": nn.ELU,
        "silu": nn.SiLU,
        "gelu": nn.GELU,
        "relu": nn.ReLU,
        "tanh": nn.Tanh,
    }
    act_cls = act_map[activation]
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h, bias=True, device=device, dtype=dtype))
        layers.append(act_cls())
        prev = h
    layers.append(nn.Linear(prev, out_dim, bias=True, device=device, dtype=dtype))
    return nn.Sequential(*layers)


class EmpiricalNormalization(nn.Module):
    """Online Welford running mean/std normalizer (RSL-RL style) exportable to SSOT stats."""

    def __init__(
        self,
        dim: int,
        *,
        eps: float = 1e-2,
        until: int | None = None,
        device: Any = "cpu",
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.until = until
        self.device = tp.device(device)
        self.register_buffer(
            "_mean", tp.zeros((1, self.dim), dtype=tp.float32, device=self.device)
        )
        self.register_buffer(
            "_var", tp.ones((1, self.dim), dtype=tp.float32, device=self.device)
        )
        self.register_buffer(
            "_std", tp.ones((1, self.dim), dtype=tp.float32, device=self.device)
        )
        self._count: int = 0

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        return (x.float() - self._mean) / (self._std + self.eps)

    @tp.no_grad()
    def update(self, x: tp.Tensor) -> None:
        if self.until is not None and self._count >= self.until:
            return
        flat = x.detach().float().reshape(-1, self.dim)
        batch_n = int(flat.shape[0])
        if batch_n <= 0:
            return
        batch_mean = flat.mean(dim=0, keepdim=True)
        batch_var = (flat - batch_mean).square().mean(dim=0, keepdim=True)
        if self._count == 0:
            self._mean.copy_(batch_mean)
            self._var.copy_(batch_var)
            self._count = batch_n
        else:
            new_count = self._count + batch_n
            delta = batch_mean - self._mean
            w_old = self._count / new_count
            w_new = batch_n / new_count
            self._mean.copy_(self._mean + delta * w_new)
            m2 = w_old * self._var + w_new * batch_var + w_old * w_new * delta.square()
            self._var.copy_(m2)
            self._count = new_count
        self._std.copy_(self._var.clamp_min(1e-6).sqrt())

    def export_state_stats(
        self, embodiment_id: str, action_dim: int
    ) -> EmbodimentNormStats:
        """Freeze learned running observation stats into a manifest-lockable SSOT contract."""
        mean_list = tuple(float(v) for v in self._mean.reshape(-1).cpu().tolist())
        std_list = tuple(float(v) for v in self._std.reshape(-1).cpu().tolist())
        stats = EmbodimentNormStats(
            embodiment_id=embodiment_id,
            mode="mean_std",
            action_mean=(0.0,) * action_dim,
            action_std=(1.0,) * action_dim,
            state_mean=mean_list,
            state_std=std_list,
            eps=self.eps,
        )
        stats.validate()
        return stats


class AsymmetricActorCritic(nn.Module):
    """System-0.5 High-Frequency Legged / WBC Asymmetric Actor-Critic (RSL-RL style).

    * ``actor`` consumes deployable proprioception (``actor_obs_dim``).
    * ``critic`` consumes privileged simulator observations (``critic_obs_dim``).
    * Gaussian diagonal policy with state-independent log-std (or clamped std),
      supporting exact PPO log-prob/entropy evaluation and zero-overhead
      deterministic inference (:meth:`act_inference`) at 50–500 Hz.
    """

    def __init__(
        self,
        config: LocomotionPolicyGeometry,
        *,
        device: Any = "cpu",
        dtype: Any = tp.float32,
    ) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.device = tp.device(device)
        self.dtype = dtype

        self.actor_obs_norm: EmpiricalNormalization | None = (
            EmpiricalNormalization(config.actor_obs_dim, device=self.device)
            if config.use_obs_norm
            else None
        )
        self.critic_obs_norm: EmpiricalNormalization | None = (
            EmpiricalNormalization(config.effective_critic_obs_dim, device=self.device)
            if config.use_obs_norm
            else None
        )
        self.actor = _build_mlp(
            config.actor_obs_dim,
            config.actor_hidden_dims,
            config.action_dim,
            config.activation,
            device=self.device,
            dtype=dtype,
        )
        self.critic = _build_mlp(
            config.effective_critic_obs_dim,
            config.critic_hidden_dims,
            1,
            config.activation,
            device=self.device,
            dtype=dtype,
        )
        init_log_std = math.log(max(config.init_noise_std, config.min_noise_std))
        self.log_std = nn.Parameter(
            tp.full(
                (config.action_dim,), init_log_std, dtype=tp.float32, device=self.device
            )
        )

    @property
    def action_std(self) -> tp.Tensor:
        return self.log_std.exp().clamp_min(self.config.min_noise_std)

    def _norm_actor(self, obs: tp.Tensor) -> tp.Tensor:
        x = obs.to(device=self.device, dtype=self.dtype)
        return (
            self.actor_obs_norm(x).to(self.dtype)
            if self.actor_obs_norm is not None
            else x
        )

    def _norm_critic(self, obs: tp.Tensor) -> tp.Tensor:
        x = obs.to(device=self.device, dtype=self.dtype)
        return (
            self.critic_obs_norm(x).to(self.dtype)
            if self.critic_obs_norm is not None
            else x
        )

    def update_normalization(
        self, actor_obs: tp.Tensor, critic_obs: tp.Tensor | None = None
    ) -> None:
        if self.actor_obs_norm is not None:
            self.actor_obs_norm.update(actor_obs)
        if self.critic_obs_norm is not None:
            self.critic_obs_norm.update(actor_obs if critic_obs is None else critic_obs)

    def actor_mean(self, actor_obs: tp.Tensor) -> tp.Tensor:
        return self.actor(self._norm_actor(actor_obs)).float()

    def evaluate_value(self, critic_obs: tp.Tensor) -> tp.Tensor:
        return self.critic(self._norm_critic(critic_obs)).float().squeeze(-1)

    @tp.inference_mode()
    def act_inference(self, actor_obs: tp.Tensor) -> tp.Tensor:
        """Deterministic low-latency action mean for sim2real / edge deployment."""
        return self.actor_mean(actor_obs)

    @staticmethod
    def _gaussian_log_prob(
        actions: tp.Tensor, mean: tp.Tensor, std: tp.Tensor
    ) -> tp.Tensor:
        var = std.square()
        log_scale = std.log()
        per_dim = -0.5 * (
            (actions - mean).square() / var + 2.0 * log_scale + math.log(2.0 * math.pi)
        )
        return per_dim.sum(dim=-1)

    @staticmethod
    def _gaussian_entropy(std: tp.Tensor) -> tp.Tensor:
        per_dim = 0.5 + 0.5 * math.log(2.0 * math.pi) + std.log()
        return per_dim.sum(dim=-1)

    def act(
        self, actor_obs: tp.Tensor
    ) -> tuple[tp.Tensor, tp.Tensor, tp.Tensor, tp.Tensor]:
        """Sample stochastic actions -> ``(actions, log_probs, mean, std)``."""
        mean = self.actor_mean(actor_obs)
        std = self.action_std.unsqueeze(0).expand_as(mean)
        eps = tp.randn(mean.shape, dtype=tp.float32, device=mean.device)
        actions = mean + eps * std
        log_prob = self._gaussian_log_prob(actions, mean, std)
        return actions, log_prob, mean, std

    def evaluate_actions(
        self,
        actor_obs: tp.Tensor,
        critic_obs: tp.Tensor,
        actions: tp.Tensor,
    ) -> tuple[tp.Tensor, tp.Tensor, tp.Tensor, tp.Tensor, tp.Tensor]:
        """Compute ``(log_probs, entropy, values, mean, std)`` for PPO updates."""
        mean = self.actor_mean(actor_obs)
        std = self.action_std.unsqueeze(0).expand_as(mean)
        act_f = actions.to(device=self.device, dtype=tp.float32)
        log_prob = self._gaussian_log_prob(act_f, mean, std)
        entropy = self._gaussian_entropy(std)
        values = self.evaluate_value(critic_obs)
        return log_prob, entropy, values, mean, std


def _build_block_causal_mask(
    num_frames: int,
    tokens_per_step: int,
    *,
    device: Any,
    dtype: Any,
) -> tp.Tensor:
    """Additive block-causal attention mask: tokens in frame t attend only to frames <= t."""
    total = num_frames * tokens_per_step
    frame_ids = tp.arange(num_frames, device=device).repeat_interleave(tokens_per_step)
    allowed = frame_ids.unsqueeze(1) >= frame_ids.unsqueeze(0)  # [total, total]
    mask = tp.zeros((total, total), dtype=dtype, device=device)
    return mask.masked_fill(~allowed, -1e9)


class _JEPAPredictorBlock(nn.Module):
    """Pre-norm block-causal Transformer block for Action-Conditioned JEPA prediction."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_dim: int,
        *,
        device: Any,
        dtype: Any,
    ) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim, device=device, dtype=dtype)
        self.qkv = nn.Linear(dim, 3 * dim, bias=True, device=device, dtype=dtype)
        self.proj = nn.Linear(dim, dim, bias=True, device=device, dtype=dtype)
        self.norm2 = nn.LayerNorm(dim, device=device, dtype=dtype)
        self.fc1 = nn.Linear(dim, mlp_dim, bias=True, device=device, dtype=dtype)
        self.fc2 = nn.Linear(mlp_dim, dim, bias=True, device=device, dtype=dtype)

    def forward(self, x: tp.Tensor, attn_mask: tp.Tensor) -> tp.Tensor:
        bsz, seq_len, dim = (int(d) for d in x.shape)
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, H, S, Dh]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = tp.matmul(q, k.transpose(-2, -1)) * scale + attn_mask.unsqueeze(
            0
        ).unsqueeze(0)
        weights = F.softmax(scores.float(), dim=-1).to(x.dtype)
        attn_out = tp.matmul(weights, v).transpose(1, 2).reshape(bsz, seq_len, dim)
        x = x + self.proj(attn_out)
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


class ActionConditionedJEPA(nn.Module):
    """Action-Conditioned Latent JEPA World Model (V-JEPA 2-AC / RoboJEPA style).

    * Optional context/EMA target :class:`UniversalVisionTower` pair (or direct
      latent-space input when pre-encoded patches are supplied).
    * Single-pass (1 NFE) block-causal Transformer predictor conditioned on
      per-step actions (and optional proprio states).
    * V-JEPA 2-AC dual loss: teacher-forcing latent L1 + autoregressive multi-step
      rollout L1 in stop-grad normalized latent space (zero pixel reconstruction).
    * Exposes :meth:`step_chunk` returning :class:`WorldStepOutput` so it drops
      directly into ``megaRL``'s ``WorldModelEnvBackend`` for 1-NFE imagined RL.
    """

    def __init__(
        self,
        config: JEPAGeometry,
        *,
        device: Any = "cpu",
        dtype: Any = tp.bfloat16,
    ) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.device = tp.device(device)
        self.dtype = dtype

        self.context_encoder: UniversalVisionTower | None = None
        self.target_encoder: UniversalVisionTower | None = None
        if config.vision is not None:
            self.context_encoder = UniversalVisionTower(
                config.vision, device=self.device, dtype=dtype, requires_grad=True
            )
            self.target_encoder = UniversalVisionTower(
                config.vision, device=self.device, dtype=dtype, requires_grad=False
            )
            self.target_encoder.load_state_dict(self.context_encoder.state_dict())

        pdim = config.predictor_dim
        self.predictor_embed = nn.Linear(
            config.latent_dim, pdim, bias=True, device=self.device, dtype=dtype
        )
        self.action_encoder = nn.Linear(
            config.action_dim, pdim, bias=True, device=self.device, dtype=dtype
        )
        self.state_encoder: nn.Linear | None = (
            nn.Linear(
                config.state_dim, pdim, bias=True, device=self.device, dtype=dtype
            )
            if config.state_dim > 0
            else None
        )
        self.blocks = nn.ModuleList(
            [
                _JEPAPredictorBlock(
                    pdim,
                    config.predictor_heads,
                    config.predictor_mlp_dim,
                    device=self.device,
                    dtype=dtype,
                )
                for _ in range(config.predictor_layers)
            ]
        )
        self.predictor_norm = nn.LayerNorm(pdim, device=self.device, dtype=dtype)
        self.predictor_proj = nn.Linear(
            pdim, config.latent_dim, bias=True, device=self.device, dtype=dtype
        )
        self.reward_head: nn.Linear | None = (
            nn.Linear(config.latent_dim, 1, bias=True, device=self.device, dtype=dtype)
            if config.predict_reward
            else None
        )
        self.done_head: nn.Linear | None = (
            nn.Linear(config.latent_dim, 1, bias=True, device=self.device, dtype=dtype)
            if config.predict_done
            else None
        )

    @tp.no_grad()
    def ema_update(self, decay: float | None = None) -> None:
        """Sync stop-grad EMA target encoder: ``target = d * target + (1 - d) * context``."""
        if self.context_encoder is None or self.target_encoder is None:
            return
        d = self.config.ema_decay if decay is None else float(decay)
        if not 0.0 <= d <= 1.0:
            raise EmbodiedConfigError("ema decay must be in [0, 1]")
        for tgt, src in zip(
            self.target_encoder.parameters(), self.context_encoder.parameters()
        ):
            tgt.lerp_(src.detach(), 1.0 - d)

    def encode_frames(
        self,
        pixel_values: tp.Tensor,
        *,
        use_target: bool = False,
    ) -> tp.Tensor:
        """Encode ``[B, T, C, H, W]`` or ``[B, T, N_patches, P]`` frames to ``[B, T, K, D]``."""
        enc = self.target_encoder if use_target else self.context_encoder
        if enc is None:
            raise EmbodiedConfigError("JEPAGeometry has no vision encoder configured")
        pv = pixel_values.to(device=self.device, dtype=self.dtype)
        bsz, t_frames = int(pv.shape[0]), int(pv.shape[1])
        flat = pv.reshape(bsz * t_frames, *pv.shape[2:])
        if flat.ndim == 4:
            ch, h_img, w_img = (int(d) for d in flat.shape[1:])
            p = enc.config.patch_size
            gh, gw = h_img // p, w_img // p
            flat = (
                flat.reshape(bsz * t_frames, ch, gh, p, gw, p)
                .permute(0, 2, 4, 1, 3, 5)
                .reshape(bsz * t_frames, gh * gw, ch * p * p)
            )
        out = enc(flat)
        return out.reshape(bsz, t_frames, int(out.shape[1]), int(out.shape[2]))

    def _canonicalize_latents(self, z: tp.Tensor) -> tuple[tp.Tensor, bool]:
        """Accept ``[B, T, D]`` (single token/frame) or ``[B, T, K, D]``."""
        t = z.to(device=self.device, dtype=self.dtype)
        if t.ndim == 3:
            return t.unsqueeze(2), True
        if t.ndim == 4:
            return t, False
        raise EmbodiedConfigError(
            f"expected 3D or 4D latent tensor, got shape {tuple(t.shape)}"
        )

    def predict_next_frames(
        self,
        z_seq: tp.Tensor,
        actions: tp.Tensor,
        *,
        states: tp.Tensor | None = None,
    ) -> tp.Tensor:
        """Single-pass (1 NFE) block-causal next-frame latent prediction.

        Args:
            z_seq: ``[B, T, K, D]`` or ``[B, T, D]`` input latents at steps ``0..T-1``.
            actions: ``[B, T, D_act]`` actions taken at steps ``0..T-1``.
            states: optional ``[B, T, D_state]`` proprioceptive states.

        Returns:
            Predicted latents for steps ``1..T`` with the same rank as ``z_seq``.
        """
        z4, squeezed = self._canonicalize_latents(z_seq)
        bsz, t_steps, k_tok, _ = (int(d) for d in z4.shape)
        act = actions.to(device=self.device, dtype=self.dtype)
        if act.ndim == 2:
            act = act.unsqueeze(1).expand(bsz, t_steps, -1)

        z_tok = self.predictor_embed(z4)  # [B, T, K, pdim]
        a_tok = self.action_encoder(act).unsqueeze(2)  # [B, T, 1, pdim]
        if self.state_encoder is not None:
            if states is None:
                s_in = tp.zeros(
                    (bsz, t_steps, self.config.state_dim),
                    dtype=self.dtype,
                    device=self.device,
                )
            else:
                s_in = states.to(device=self.device, dtype=self.dtype)
                if s_in.ndim == 2:
                    s_in = s_in.unsqueeze(1).expand(bsz, t_steps, -1)
            s_tok = self.state_encoder(s_in).unsqueeze(2)  # [B, T, 1, pdim]
            step_tokens = tp.cat((a_tok, s_tok, z_tok), dim=2)  # [B, T, K+2, pdim]
            extra = 2
        else:
            step_tokens = tp.cat((a_tok, z_tok), dim=2)  # [B, T, K+1, pdim]
            extra = 1

        tokens_per_step = k_tok + extra
        seq = step_tokens.reshape(
            bsz, t_steps * tokens_per_step, self.config.predictor_dim
        )
        mask = _build_block_causal_mask(
            t_steps, tokens_per_step, device=self.device, dtype=self.dtype
        )
        for blk in self.blocks:
            seq = blk(seq, mask)
        seq = self.predictor_norm(seq).reshape(bsz, t_steps, tokens_per_step, -1)
        pred_z = self.predictor_proj(seq[:, :, extra:, :])  # [B, T, K, latent_dim]
        return pred_z.squeeze(2) if squeezed else pred_z

    def predict_rollout(
        self,
        z_init: tp.Tensor,
        action_seq: tp.Tensor,
        *,
        states: tp.Tensor | None = None,
    ) -> tp.Tensor:
        """Autoregressive multi-step rollout over ``action_seq [B, H, D_act]`` (1 NFE/step)."""
        z4, squeezed = self._canonicalize_latents(z_init)
        horizon = int(action_seq.shape[1])
        act = action_seq.to(device=self.device, dtype=self.dtype)
        window = max(1, self.config.context_frames)

        cur_z = z4  # [B, T_ctx, K, D]
        preds: list[tp.Tensor] = []
        for h in range(horizon):
            t_ctx = int(cur_z.shape[1])
            # Repeat latest action across context prefix, apply candidate action at tail
            a_step = act[:, h : h + 1, :].expand(int(cur_z.shape[0]), t_ctx, -1)
            s_step = None
            if states is not None:
                s_idx = min(h, int(states.shape[1]) - 1)
                s_step = states[:, s_idx : s_idx + 1, :].expand(
                    int(cur_z.shape[0]), t_ctx, -1
                )
            pred_all = self.predict_next_frames(cur_z, a_step, states=s_step)
            z_next = pred_all[:, -1:, :, :]  # [B, 1, K, D]
            preds.append(z_next)
            cur_z = tp.cat((cur_z, z_next), dim=1)[:, -window:, :, :]

        out = tp.cat(preds, dim=1)  # [B, H, K, D]
        return out.squeeze(2) if squeezed else out

    @staticmethod
    def _latent_distance(pred: tp.Tensor, target: tp.Tensor, exp: float) -> tp.Tensor:
        diff = (pred.float() - target.float()).abs()
        return diff.mean() if exp == 1.0 else diff.pow(exp).mean()

    def jepa_loss(
        self,
        z_seq: tp.Tensor,
        actions: tp.Tensor,
        *,
        states: tp.Tensor | None = None,
        rollout_steps: int | None = None,
        rollout_weight: float = 1.0,
        target_reward: tp.Tensor | None = None,
        target_done: tp.Tensor | None = None,
    ) -> tuple[tp.Tensor, dict[str, tp.Tensor]]:
        """V-JEPA 2-AC dual objective: teacher-forcing L1 + multi-step rollout L1."""
        z4, _ = self._canonicalize_latents(z_seq)
        t_total = int(z4.shape[1])
        if t_total < 2:
            raise EmbodiedConfigError("jepa_loss requires at least 2 frames in z_seq")

        # Stop-grad layer-normalized targets prevent representation collapse
        targets = F.layer_norm(z4[:, 1:, :, :].detach(), (self.config.latent_dim,))
        inputs = z4[:, :-1, :, :]
        act_in = actions[:, : t_total - 1, :]
        st_in = None if states is None else states[:, : t_total - 1, :]

        pred_tf = self.predict_next_frames(inputs, act_in, states=st_in)
        tf_loss = self._latent_distance(pred_tf, targets, self.config.loss_exp)

        r_steps = (
            self.config.rollout_steps if rollout_steps is None else int(rollout_steps)
        )
        r_steps = min(r_steps, t_total - 1)
        if r_steps > 0 and rollout_weight > 0.0:
            pred_ro = self.predict_rollout(
                z4[:, :1, :, :],
                actions[:, :r_steps, :],
                states=None if states is None else states[:, :r_steps, :],
            )
            ro_loss = self._latent_distance(
                pred_ro, targets[:, :r_steps, :, :], self.config.loss_exp
            )
        else:
            ro_loss = tp.zeros((), dtype=tp.float32, device=self.device)

        total = tf_loss + float(rollout_weight) * ro_loss
        diag: dict[str, tp.Tensor] = {
            "jepa/tf_loss": tf_loss.detach(),
            "jepa/rollout_loss": ro_loss.detach(),
        }

        summary = pred_tf[:, -1, :, :].mean(dim=1)
        if target_reward is not None and self.reward_head is not None:
            pred_r = self.reward_head(summary).squeeze(-1).float()
            r_loss = (
                (pred_r - target_reward.to(device=self.device, dtype=tp.float32))
                .square()
                .mean()
            )
            total = total + 0.5 * r_loss
            diag["jepa/reward_loss"] = r_loss.detach()
        if target_done is not None and self.done_head is not None:
            pred_d = self.done_head(summary).squeeze(-1).float()
            tgt_d = target_done.to(device=self.device, dtype=tp.float32)
            d_loss = (
                F.relu(pred_d) - pred_d * tgt_d + tp.log1p(tp.exp(-pred_d.abs()))
            ).mean()
            total = total + 0.5 * d_loss
            diag["jepa/done_loss"] = d_loss.detach()
        diag["jepa/total_loss"] = total.detach()
        return total, diag

    @tp.inference_mode()
    def step_chunk(
        self,
        context_latents: tp.Tensor,
        actions: tp.Tensor,
        *,
        num_steps: int = 1,  # ignored: JEPA is 1-NFE deterministic
        states: tp.Tensor | None = None,
    ) -> WorldStepOutput:
        """Drop-in ``WorldModelEnvBackend`` step interface (1-NFE fast latent rollout)."""
        del num_steps
        t0 = time.perf_counter()
        act = actions.to(device=self.device, dtype=self.dtype)
        if act.ndim == 2:
            act = act.unsqueeze(1)
        pred = self.predict_rollout(context_latents, act, states=states)
        summary = pred.mean(dim=1) if pred.ndim == 3 else pred.mean(dim=(1, 2))
        reward = (
            self.reward_head(summary).squeeze(-1).float()
            if self.reward_head is not None
            else None
        )
        done_logits = (
            self.done_head(summary).squeeze(-1).float()
            if self.done_head is not None
            else None
        )
        return WorldStepOutput(
            next_latents=pred,
            reward=reward,
            done_logits=done_logits,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


@dataclass(slots=True)
class CEMPlanOutput:
    """Output of zero-shot Latent MPC / CEM planning through :class:`ActionConditionedJEPA`."""

    best_actions: tp.Tensor  # [H, action_dim]
    best_cost: float
    elite_mean_cost: float
    initial_mean_cost: float
    latency_ms: float


class LatentCEMPlanner:
    """Zero-shot Latent MPC / Cross-Entropy Method (CEM) planner (V-JEPA 2-AC / RoboJEPA).

    Evaluates ``num_samples`` candidate action sequences in parallel inside
    JEPA's latent space without any task-specific reward model or policy
    fine-tuning, optionally enforcing :class:`ActionSafetyEnvelope` bounds and
    per-step slew-rate limits at every iteration.
    """

    def __init__(
        self,
        world_model: ActionConditionedJEPA,
        *,
        horizon: int = 4,
        num_samples: int = 64,
        num_elites: int = 8,
        num_iters: int = 4,
        init_std: float = 0.5,
        min_std: float = 0.05,
        momentum: float = 0.25,
        safety_envelope: ActionSafetyEnvelope | None = None,
    ) -> None:
        if horizon <= 0 or num_samples <= 0 or num_elites <= 0 or num_iters <= 0:
            raise EmbodiedConfigError(
                "CEM horizon, samples, elites, and iters must be positive"
            )
        if num_elites > num_samples:
            raise EmbodiedConfigError("num_elites must be <= num_samples")
        self.world_model = world_model
        self.horizon = int(horizon)
        self.num_samples = int(num_samples)
        self.num_elites = int(num_elites)
        self.num_iters = int(num_iters)
        self.init_std = float(init_std)
        self.min_std = float(min_std)
        self.momentum = float(momentum)
        self.safety_envelope = safety_envelope

    def _clamp_candidates(
        self, candidates: tp.Tensor, prev_action: tp.Tensor | None
    ) -> tp.Tensor:
        env = self.safety_envelope
        if env is None:
            return candidates
        dev = candidates.device
        lo = tp.tensor(env.min_values, dtype=tp.float32, device=dev).reshape(1, 1, -1)
        hi = tp.tensor(env.max_values, dtype=tp.float32, device=dev).reshape(1, 1, -1)
        out = candidates.clamp(lo, hi)
        if env.max_delta_per_step:
            delta = tp.tensor(
                env.max_delta_per_step, dtype=tp.float32, device=dev
            ).reshape(1, -1)
            steps: list[tp.Tensor] = []
            prev = (
                prev_action.to(device=dev, dtype=tp.float32)
                .reshape(1, -1)
                .expand(out.shape[0], -1)
                if prev_action is not None
                else tp.zeros(
                    (int(out.shape[0]), int(out.shape[2])), dtype=tp.float32, device=dev
                )
            )
            for h in range(int(out.shape[1])):
                cur = out[:, h, :]
                cur = prev + (cur - prev).clamp(-delta, delta)
                cur = cur.clamp(lo.squeeze(1), hi.squeeze(1))
                steps.append(cur)
                prev = cur
            out = tp.stack(steps, dim=1)
        return out

    @tp.inference_mode()
    def plan(
        self,
        current_latent: tp.Tensor,
        goal_latent: tp.Tensor,
        *,
        current_state: tp.Tensor | None = None,
        prev_action: tp.Tensor | None = None,
        init_mean: tp.Tensor | None = None,
    ) -> CEMPlanOutput:
        """Optimize an action sequence ``[H, action_dim]`` reaching ``goal_latent``."""
        t0 = time.perf_counter()
        wm = self.world_model
        dev = wm.device
        act_dim = wm.config.action_dim

        z_cur = current_latent.to(device=dev, dtype=wm.dtype)
        if z_cur.ndim == 2:
            z_cur = z_cur.unsqueeze(0)
        z_goal = goal_latent.to(device=dev, dtype=tp.float32)
        if z_goal.ndim == 2 and z_cur.ndim == 3:
            z_goal = z_goal.unsqueeze(0)
        elif z_goal.ndim == 3 and z_cur.ndim == 4:
            z_goal = z_goal.unsqueeze(0)

        mean = (
            tp.zeros((self.horizon, act_dim), dtype=tp.float32, device=dev)
            if init_mean is None
            else init_mean.to(device=dev, dtype=tp.float32).clone()
        )
        std = tp.full(
            (self.horizon, act_dim), self.init_std, dtype=tp.float32, device=dev
        )

        z_batch = z_cur.expand(self.num_samples, *z_cur.shape[1:])
        s_batch = (
            None
            if current_state is None
            else current_state.to(device=dev, dtype=wm.dtype).expand(
                self.num_samples, *current_state.shape[1:]
            )
        )

        best_actions = mean.clone()
        best_cost = float("inf")
        initial_mean_cost = float("inf")
        elite_mean_cost = float("inf")

        for it in range(self.num_iters):
            eps = tp.randn(
                (self.num_samples, self.horizon, act_dim), dtype=tp.float32, device=dev
            )
            samples = mean.unsqueeze(0) + eps * std.unsqueeze(0)
            samples[0].copy_(mean)  # always evaluate current mean
            samples = self._clamp_candidates(samples, prev_action)

            pred = wm.predict_rollout(
                z_batch, samples.to(wm.dtype), states=s_batch
            ).float()
            z_final = pred[:, -1]  # [N, D] or [N, K, D]
            goal_ref = z_goal[:, -1] if z_goal.ndim == pred.ndim else z_goal
            reduce_dims = tuple(range(1, z_final.ndim))
            costs = (z_final - goal_ref).abs().mean(dim=reduce_dims)  # [N]

            if it == 0:
                initial_mean_cost = float(costs.mean().item())

            cost_list = costs.cpu().tolist()
            order = sorted(range(self.num_samples), key=lambda i: cost_list[i])
            elite_idx = tp.tensor(order[: self.num_elites], dtype=tp.int64, device=dev)
            elites = samples.index_select(0, elite_idx)

            if cost_list[order[0]] < best_cost:
                best_cost = float(cost_list[order[0]])
                best_actions = samples[order[0]].clone()
            elite_mean_cost = (
                sum(cost_list[i] for i in order[: self.num_elites]) / self.num_elites
            )

            new_mean = elites.mean(dim=0)
            new_std = elites.std(dim=0).clamp_min(self.min_std)
            mean = self.momentum * mean + (1.0 - self.momentum) * new_mean
            std = (self.momentum * std + (1.0 - self.momentum) * new_std).clamp_min(
                self.min_std
            )

        return CEMPlanOutput(
            best_actions=best_actions,
            best_cost=best_cost,
            elite_mean_cost=elite_mean_cost,
            initial_mean_cost=initial_mean_cost,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


__all__ = [
    "ActionChunkOutput",
    "ActionConditionedJEPA",
    "ActionFlowExpert",
    "AsymmetricActorCritic",
    "CEMPlanOutput",
    "EmpiricalNormalization",
    "LatentCEMPlanner",
    "PrefixContextSnapshot",
    "UniversalVLAModel",
    "UniversalWorldModel",
    "WorldStepOutput",
    "rtc_prefix_weights",
]
