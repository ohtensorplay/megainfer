# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""TensorPlay-native continuous-field neural operator and physics world model modules.

Instantiated directly from SSOT contracts in :mod:`megainfer.contracts.physics`:
* :class:`PhysicsAttentionBlock`: Transolver / Transolver++-style linear-time
  Physics-Attention block with optional spatial domain parallelism, FP32 slice
  accumulation, and AdaLN time/physics-prompt modulation.
* :class:`UniversalNeuralOperator`: Geometry-general physics foundation model
  backbone handling unstructured meshes, point clouds, and flattened grids.
* :class:`PhysicsGroundedWorldModel`: Explicit continuous-field world model
  combining :class:`UniversalNeuralOperator` dynamics with embodied action
  conditioning and optional scalar reward / termination heads.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F

from megainfer.contracts.physics import (
    NeuralOperatorGeometry,
    PhysicsWorldModelGeometry,
)


@dataclass(slots=True)
class PhysicsStepOutput:
    """Result of one continuous-field world model rollout step."""

    next_field: tp.Tensor  # [B, N, C]
    delta_field: tp.Tensor  # [B, N, C]
    reward: tp.Tensor | None  # [B]
    done_logits: tp.Tensor | None  # [B]
    latency_ms: float


class PhysicsAttentionBlock(nn.Module):
    """Transolver / Transolver++ Physics-Attention Transformer block."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        num_slices: int,
        *,
        mlp_ratio: float = 4.0,
        cond_dim: int = 0,
        fp32_slice_reduce: bool = True,
        slice_temperature: float = 1.0,
        dropout: float = 0.0,
        device: Any = "cpu",
        dtype: Any = tp.float32,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_dim // self.num_heads
        self.num_slices = int(num_slices)
        self.fp32_slice_reduce = bool(fp32_slice_reduce)
        self.slice_temperature = float(slice_temperature)
        self.dropout = float(dropout)
        self.cond_dim = int(cond_dim)

        self.norm1 = nn.LayerNorm(self.hidden_dim, device=device, dtype=dtype)
        self.in_proj_x = nn.Linear(
            self.hidden_dim, self.hidden_dim, device=device, dtype=dtype
        )
        self.in_proj_fx = nn.Linear(
            self.hidden_dim, self.hidden_dim, device=device, dtype=dtype
        )
        self.slice_proj = nn.Linear(
            self.head_dim, self.num_slices, device=device, dtype=dtype
        )
        self.q_proj = nn.Linear(
            self.head_dim, self.head_dim, bias=False, device=device, dtype=dtype
        )
        self.k_proj = nn.Linear(
            self.head_dim, self.head_dim, bias=False, device=device, dtype=dtype
        )
        self.v_proj = nn.Linear(
            self.head_dim, self.head_dim, bias=False, device=device, dtype=dtype
        )
        self.out_proj = nn.Linear(
            self.hidden_dim, self.hidden_dim, device=device, dtype=dtype
        )

        self.norm2 = nn.LayerNorm(self.hidden_dim, device=device, dtype=dtype)
        mlp_hidden = max(1, int(round(self.hidden_dim * float(mlp_ratio))))
        self.mlp_fc1 = nn.Linear(
            self.hidden_dim, mlp_hidden, device=device, dtype=dtype
        )
        self.mlp_fc2 = nn.Linear(
            mlp_hidden, self.hidden_dim, device=device, dtype=dtype
        )

        self.ada_mod: nn.Linear | None = (
            nn.Linear(self.cond_dim, 4 * self.hidden_dim, device=device, dtype=dtype)
            if self.cond_dim > 0
            else None
        )
        if self.ada_mod is not None:
            # Zero-init AdaLN modulation so blocks start as standard residual layers.
            with tp.no_grad():
                self.ada_mod.weight.zero_()
                self.ada_mod.bias.zero_()

    def forward(
        self,
        x: tp.Tensor,
        *,
        cond: tp.Tensor | None = None,
        point_mask: tp.Tensor | None = None,
        domain_group: Any = None,
        _cond_silu: tp.Tensor | None = None,
    ) -> tp.Tensor:
        bsz, n_pts, _ = x.shape
        h1 = self.norm1(x)
        shift1 = scale1 = shift2 = scale2 = None
        if self.ada_mod is not None and (cond is not None or _cond_silu is not None):
            c_act = _cond_silu if _cond_silu is not None else F.silu(cond)
            mod = self.ada_mod(c_act).unsqueeze(1)  # [B, 1, 4*D]
            shift1, scale1, shift2, scale2 = tp.chunk(mod, 4, dim=-1)
            h1 = h1 * (1.0 + scale1) + shift1

        x_mid = (
            self.in_proj_x(h1)
            .reshape(bsz, n_pts, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        fx_mid = (
            self.in_proj_fx(h1)
            .reshape(bsz, n_pts, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        slice_logits = self.slice_proj(x_mid)  # [B, H, N, M]

        attn_out = F.physics_attention(
            fx_mid,
            slice_logits,
            self.q_proj.weight,
            self.k_proj.weight,
            self.v_proj.weight,
            temperature=self.slice_temperature,
            point_mask=point_mask,
            domain_group=domain_group,
            fp32_reduce=self.fp32_slice_reduce,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attn_out = (
            attn_out.transpose(1, 2).contiguous().reshape(bsz, n_pts, self.hidden_dim)
        )
        x = x + self.out_proj(attn_out)

        h2 = self.norm2(x)
        if shift2 is not None and scale2 is not None:
            h2 = h2 * (1.0 + scale2) + shift2
        mlp_out = self.mlp_fc2(F.gelu(self.mlp_fc1(h2)))
        return x + mlp_out


class UniversalNeuralOperator(nn.Module):
    """Geometry-general continuous-field physics foundation model."""

    def __init__(
        self,
        config: NeuralOperatorGeometry,
        *,
        device: Any = "cpu",
        dtype: Any = tp.float32,
    ) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.device = device
        self.dtype = dtype
        self.domain_group: Any = None
        self.domain_size: int = 1
        self.domain_rank: int = 0

        in_total = config.coord_dim + config.in_channels
        self.input_embed = nn.Sequential(
            nn.Linear(in_total, config.hidden_dim, device=device, dtype=dtype),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.hidden_dim, device=device, dtype=dtype),
        )

        cond_dim = 0
        if config.use_physics_prompt or config.time_conditioned:
            cond_dim = config.hidden_dim
        self.cond_dim = cond_dim

        self.prompt_proj: nn.Linear | None = (
            nn.Linear(config.physics_prompt_dim, cond_dim, device=device, dtype=dtype)
            if config.use_physics_prompt
            else None
        )
        self.time_proj: nn.Sequential | None = (
            nn.Sequential(
                nn.Linear(1, cond_dim, device=device, dtype=dtype),
                nn.SiLU(),
                nn.Linear(cond_dim, cond_dim, device=device, dtype=dtype),
            )
            if config.time_conditioned
            else None
        )

        self.blocks = nn.ModuleList(
            [
                PhysicsAttentionBlock(
                    config.hidden_dim,
                    config.num_heads,
                    config.num_slices,
                    mlp_ratio=config.mlp_ratio,
                    cond_dim=cond_dim,
                    fp32_slice_reduce=config.fp32_slice_reduce,
                    slice_temperature=config.slice_temperature,
                    dropout=config.dropout,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(config.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(config.hidden_dim, device=device, dtype=dtype)
        self.head = nn.Linear(
            config.hidden_dim, config.out_channels, device=device, dtype=dtype
        )

    def _build_cond(
        self,
        bsz: int,
        device: Any,
        dtype: Any,
        physics_prompt: tp.Tensor | None,
        t_val: tp.Tensor | None,
    ) -> tp.Tensor | None:
        if self.cond_dim == 0:
            return None
        cond: tp.Tensor | None = None
        if self.prompt_proj is not None and physics_prompt is not None:
            pp = (
                physics_prompt
                if (physics_prompt.device == device and physics_prompt.dtype == dtype)
                else physics_prompt.to(device=device, dtype=dtype)
            )
            cond = self.prompt_proj(pp)
        if self.time_proj is not None and t_val is not None:
            tv = (
                t_val
                if (t_val.device == device and t_val.dtype == dtype)
                else t_val.to(device=device, dtype=dtype)
            )
            if tv.dim() == 1:
                tv = tv.unsqueeze(-1)
            t_emb = self.time_proj(tv)
            cond = t_emb if cond is None else cond + t_emb
        if cond is None:
            cond = tp.zeros((bsz, self.cond_dim), device=device, dtype=dtype)
        return cond

    def forward(
        self,
        coords: tp.Tensor,
        features: tp.Tensor,
        *,
        point_mask: tp.Tensor | None = None,
        physics_prompt: tp.Tensor | None = None,
        t: tp.Tensor | None = None,
        domain_group: Any = None,
    ) -> tp.Tensor:
        """Predict continuous physical field values ``[B, N, out_channels]``."""
        head_w = self.head.weight
        target_dev = head_w.device
        target_dtype = head_w.dtype
        c = (
            coords
            if (coords.device == target_dev and coords.dtype == target_dtype)
            else coords.to(device=target_dev, dtype=target_dtype)
        )
        f = (
            features
            if (features.device == target_dev and features.dtype == target_dtype)
            else features.to(device=target_dev, dtype=target_dtype)
        )
        x = self.input_embed(tp.cat((c, f), dim=-1))

        group = domain_group if domain_group is not None else self.domain_group
        cond = self._build_cond(
            int(x.shape[0]), target_dev, target_dtype, physics_prompt, t
        )
        cond_silu: tp.Tensor | None = None
        if cond is not None:
            x = x + cond.unsqueeze(1)
            cond_silu = F.silu(cond)

        for block in self.blocks:
            x = block(
                x,
                cond=cond,
                point_mask=point_mask,
                domain_group=group,
                _cond_silu=cond_silu,
            )
        out = self.head(self.final_norm(x))
        if point_mask is not None:
            pm_t = (
                point_mask
                if (point_mask.device == out.device and point_mask.dtype == out.dtype)
                else point_mask.to(device=out.device, dtype=out.dtype)
            )
            out = out * pm_t.unsqueeze(-1)
        return out

    def relative_l2_loss(
        self,
        coords: tp.Tensor,
        features: tp.Tensor,
        target: tp.Tensor,
        *,
        point_mask: tp.Tensor | None = None,
        physics_prompt: tp.Tensor | None = None,
        t: tp.Tensor | None = None,
        eps: float = 1e-6,
    ) -> tp.Tensor:
        """Per-sample relative L2 field loss accumulated in float32/float64."""
        pred = self.forward(
            coords,
            features,
            point_mask=point_mask,
            physics_prompt=physics_prompt,
            t=t,
        )
        work_dtype = tp.float64 if pred.dtype == tp.float64 else tp.float32
        diff = pred.to(work_dtype) - target.to(device=pred.device, dtype=work_dtype)
        tgt = target.to(device=pred.device, dtype=work_dtype)
        if point_mask is not None:
            pm = point_mask.to(device=pred.device, dtype=work_dtype).unsqueeze(-1)
            diff = diff * pm
            tgt = tgt * pm
        err_norm = diff.square().sum(dim=(1, 2)).sqrt()
        ref_norm = tgt.square().sum(dim=(1, 2)).sqrt().clamp(min=eps)
        return (err_norm / ref_norm).mean()


class PhysicsGroundedWorldModel(nn.Module):
    """Explicit continuous-field world model conditioned on control actions."""

    def __init__(
        self,
        config: PhysicsWorldModelGeometry,
        *,
        device: Any = "cpu",
        dtype: Any = tp.float32,
    ) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.device = device
        self.dtype = dtype

        # Build operator with action conditioning injected through physics_prompt.
        op_cfg = config.operator
        if (
            not op_cfg.use_physics_prompt
            or op_cfg.physics_prompt_dim != config.action_dim
        ):
            op_cfg = NeuralOperatorGeometry(
                coord_dim=op_cfg.coord_dim,
                in_channels=op_cfg.in_channels,
                out_channels=op_cfg.out_channels,
                hidden_dim=op_cfg.hidden_dim,
                num_layers=op_cfg.num_layers,
                num_heads=op_cfg.num_heads,
                num_slices=op_cfg.num_slices,
                mlp_ratio=op_cfg.mlp_ratio,
                geometry_kind=op_cfg.geometry_kind,
                use_physics_prompt=True,
                physics_prompt_dim=config.action_dim,
                time_conditioned=True,
                fp32_slice_reduce=op_cfg.fp32_slice_reduce,
                slice_temperature=op_cfg.slice_temperature,
                dropout=op_cfg.dropout,
                model_type=op_cfg.model_type,
            )
        self.operator = UniversalNeuralOperator(op_cfg, device=device, dtype=dtype)
        self.reward_head: nn.Linear | None = (
            nn.Linear(op_cfg.out_channels, 1, device=device, dtype=dtype)
            if config.predict_reward
            else None
        )
        self.done_head: nn.Linear | None = (
            nn.Linear(op_cfg.out_channels, 1, device=device, dtype=dtype)
            if config.predict_done
            else None
        )

    def forward(
        self,
        coords: tp.Tensor,
        field_state: tp.Tensor,
        action: tp.Tensor,
        *,
        dt: tp.Tensor | float | None = None,
        point_mask: tp.Tensor | None = None,
    ) -> tuple[tp.Tensor, tp.Tensor]:
        """Return ``(next_field, delta_field)`` for one physics step."""
        bsz = int(field_state.shape[0])
        dev = next(self.parameters()).device
        dty = next(self.parameters()).dtype
        if dt is None:
            dt_t = tp.full(
                (bsz, 1), float(self.config.dt_default), device=dev, dtype=dty
            )
        elif isinstance(dt, (int, float)):
            dt_t = tp.full((bsz, 1), float(dt), device=dev, dtype=dty)
        else:
            dt_t = dt.to(device=dev, dtype=dty)
        delta = self.operator(
            coords,
            field_state,
            point_mask=point_mask,
            physics_prompt=action,
            t=dt_t,
        )
        if self.config.residual_step:
            next_field = field_state.to(device=dev, dtype=dty) + delta
        else:
            next_field = delta
        if point_mask is not None:
            pm = point_mask.to(device=dev, dtype=dty).unsqueeze(-1)
            next_field = next_field * pm
            delta = delta * pm
        return next_field, delta

    @tp.inference_mode()
    def step_field(
        self,
        coords: tp.Tensor,
        field_state: tp.Tensor,
        action: tp.Tensor,
        *,
        dt: float | None = None,
        point_mask: tp.Tensor | None = None,
    ) -> PhysicsStepOutput:
        t0 = time.perf_counter()
        next_field, delta = self.forward(
            coords, field_state, action, dt=dt, point_mask=point_mask
        )
        if point_mask is not None:
            pm = point_mask.to(
                device=next_field.device, dtype=next_field.dtype
            ).unsqueeze(-1)
            summary = (next_field * pm).sum(dim=1) / pm.sum(dim=1).clamp(min=1.0)
        else:
            summary = next_field.mean(dim=1)
        reward = (
            self.reward_head(summary).squeeze(-1)
            if self.reward_head is not None
            else None
        )
        done_logits = (
            self.done_head(summary).squeeze(-1) if self.done_head is not None else None
        )
        return PhysicsStepOutput(
            next_field=next_field,
            delta_field=delta,
            reward=reward,
            done_logits=done_logits,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


__all__ = [
    "PhysicsAttentionBlock",
    "PhysicsGroundedWorldModel",
    "PhysicsStepOutput",
    "UniversalNeuralOperator",
]
