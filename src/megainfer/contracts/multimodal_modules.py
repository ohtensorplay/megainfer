# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Pure-TensorPlay SSOT multimodal towers shared by megaInfer, megaTrain, and megaRL.

Contains zero serving-runtime, Triton, FastAPI, or gateway imports so
``megaTrain`` and ``megaRL`` can import :class:`UniversalVisionTower` and
:class:`UniversalAudioTower` directly without coupling to ``megainfer.runtime``.

Both towers are 100% autograd-differentiable when ``requires_grad=True`` (for
``megaTrain`` SFT / RL training) and zero-overhead when ``requires_grad=False``
(for ``megaInfer`` Day-0 inference), guaranteeing bit-identical math across
inference and training with zero code duplication.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
import json
from pathlib import Path
from typing import Any

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F

from megainfer.contracts.multimodal import (
    AudioTowerGeometry,
    MultimodalConfigError,
    VisionTowerGeometry,
)
from megainfer.contracts.quant import dequantize_fp8_blockwise


def _apply_act(x: tp.Tensor, name: str) -> tp.Tensor:
    act = name.lower()
    if act in {"gelu_pytorch_tanh", "gelu_new", "gelu_fast"}:
        return F.gelu(x, approximate="tanh")
    if act == "quick_gelu":
        return x * tp.sigmoid(1.702 * x)
    if act in {"silu", "swiglu"}:
        return F.silu(x)
    return F.gelu(x)


def _make_tower_norm(
    dim: int,
    *,
    norm_type: str,
    eps: float,
    device: Any,
    dtype: Any,
) -> nn.Module:
    if norm_type == "rms_norm":
        return nn.RMSNorm(dim, eps=eps, device=device, dtype=dtype)
    return nn.LayerNorm(dim, eps=eps, device=device, dtype=dtype)


class _TowerAttention(nn.Module):
    """Bidirectional multi-head self-attention for Vision/Audio encoders."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        *,
        bias: bool = True,
        device: Any,
        dtype: Any,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(
            hidden_size, hidden_size, bias=bias, device=device, dtype=dtype
        )
        self.k_proj = nn.Linear(
            hidden_size, hidden_size, bias=bias, device=device, dtype=dtype
        )
        self.v_proj = nn.Linear(
            hidden_size, hidden_size, bias=bias, device=device, dtype=dtype
        )
        self.out_proj = nn.Linear(
            hidden_size, hidden_size, bias=bias, device=device, dtype=dtype
        )

    def forward(
        self, x: tp.Tensor, *, key_padding_mask: tp.Tensor | None = None
    ) -> tp.Tensor:
        b, n, d = x.shape
        q = self.q_proj(x).reshape(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        if key_padding_mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            scores = (q.float() @ k.float().transpose(-2, -1)) * self.scale
            mask = key_padding_mask.to(tp.bool).reshape(b, 1, 1, n)
            scores = tp.where(mask, scores, tp.full_like(scores, -1e9))
            probs = tp.softmax(scores, dim=-1).to(v.dtype)
            out = probs @ v
        return self.out_proj(out.transpose(1, 2).reshape(b, n, d))


class _TowerMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        hidden_act: str = "gelu",
        gated: bool = False,
        bias: bool = True,
        device: Any,
        dtype: Any,
    ) -> None:
        super().__init__()
        self.hidden_act = hidden_act
        self.gated = gated
        if gated:
            self.gate_proj: nn.Linear | None = nn.Linear(
                hidden_size, intermediate_size, bias=bias, device=device, dtype=dtype
            )
            self.up_proj: nn.Linear | None = nn.Linear(
                hidden_size, intermediate_size, bias=bias, device=device, dtype=dtype
            )
            self.fc1: nn.Linear | None = None
        else:
            self.gate_proj = None
            self.up_proj = None
            self.fc1 = nn.Linear(
                hidden_size, intermediate_size, bias=bias, device=device, dtype=dtype
            )
        self.fc2 = nn.Linear(
            intermediate_size, hidden_size, bias=bias, device=device, dtype=dtype
        )

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        if self.gated:
            assert self.gate_proj is not None and self.up_proj is not None
            return self.fc2(_apply_act(self.gate_proj(x), self.hidden_act) * self.up_proj(x))
        assert self.fc1 is not None
        return self.fc2(_apply_act(self.fc1(x), self.hidden_act))


class _LayerScale(nn.Module):
    def __init__(
        self,
        dim: int,
        *,
        init_value: float = 1.0,
        device: Any,
        dtype: Any,
    ) -> None:
        super().__init__()
        self.gamma = nn.Parameter(
            tp.full((dim,), init_value, device=device, dtype=dtype)
        )

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        return x * self.gamma


class _EncoderBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        *,
        norm_type: str = "layer_norm",
        eps: float = 1e-6,
        hidden_act: str = "gelu",
        mlp_gated: bool = False,
        use_layer_scale: bool = False,
        layer_scale_init_value: float = 1.0,
        bias: bool = True,
        device: Any,
        dtype: Any,
    ) -> None:
        super().__init__()
        self.layer_norm1 = _make_tower_norm(
            hidden_size, norm_type=norm_type, eps=eps, device=device, dtype=dtype
        )
        self.self_attn = _TowerAttention(
            hidden_size, num_heads, bias=bias, device=device, dtype=dtype
        )
        self.ls1: _LayerScale | None = (
            _LayerScale(
                hidden_size,
                init_value=layer_scale_init_value,
                device=device,
                dtype=dtype,
            )
            if use_layer_scale
            else None
        )
        self.layer_norm2 = _make_tower_norm(
            hidden_size, norm_type=norm_type, eps=eps, device=device, dtype=dtype
        )
        self.mlp = _TowerMLP(
            hidden_size,
            intermediate_size,
            hidden_act=hidden_act,
            gated=mlp_gated,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        self.ls2: _LayerScale | None = (
            _LayerScale(
                hidden_size,
                init_value=layer_scale_init_value,
                device=device,
                dtype=dtype,
            )
            if use_layer_scale
            else None
        )

    def forward(
        self, x: tp.Tensor, *, key_padding_mask: tp.Tensor | None = None
    ) -> tp.Tensor:
        attn_out = self.self_attn(self.layer_norm1(x), key_padding_mask=key_padding_mask)
        if self.ls1 is not None:
            attn_out = self.ls1(attn_out)
        x = x + attn_out
        mlp_out = self.mlp(self.layer_norm2(x))
        if self.ls2 is not None:
            mlp_out = self.ls2(mlp_out)
        return x + mlp_out


class _MultimodalProjector(nn.Module):
    """Universal 1-layer linear or 2-layer MLP modality-to-LLM projector."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        *,
        projector_type: str = "mlp_gelu",
        hidden_dim: int = 0,
        device: Any,
        dtype: Any,
    ) -> None:
        super().__init__()
        self.projector_type = projector_type
        if projector_type == "linear":
            self.linear_1 = nn.Linear(in_dim, out_dim, bias=True, device=device, dtype=dtype)
            self.linear_2: nn.Linear | None = None
        else:
            mid = hidden_dim if hidden_dim > 0 else out_dim
            self.linear_1 = nn.Linear(in_dim, mid, bias=True, device=device, dtype=dtype)
            self.linear_2 = nn.Linear(mid, out_dim, bias=True, device=device, dtype=dtype)

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        h = self.linear_1(x)
        if self.linear_2 is None:
            return h
        act = "silu" if self.projector_type == "mlp_silu" else "gelu"
        return self.linear_2(_apply_act(h, act))


class UniversalVisionTower(nn.Module):
    """Day-0 Vision Transformer + Spatial Merger + Projector (inference & training)."""

    def __init__(
        self,
        config: VisionTowerGeometry,
        *,
        device: Any = "cpu",
        dtype: Any = tp.bfloat16,
        requires_grad: bool = False,
    ) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.device = tp.device(device)
        self.dtype = dtype
        patch_dim = (
            config.num_channels
            * config.temporal_patch_size
            * config.patch_size
            * config.patch_size
        )
        self.patch_embedding = nn.Linear(
            patch_dim, config.hidden_size, bias=True, device=self.device, dtype=dtype
        )
        self.class_embedding: nn.Parameter | None = (
            nn.Parameter(
                tp.zeros((1, 1, config.hidden_size), device=self.device, dtype=dtype)
            )
            if config.has_class_token
            else None
        )
        self.register_tokens: nn.Parameter | None = (
            nn.Parameter(
                tp.zeros(
                    (1, config.num_register_tokens, config.hidden_size),
                    device=self.device,
                    dtype=dtype,
                )
            )
            if config.num_register_tokens > 0
            else None
        )
        pos_len = config.num_patches + (1 if config.has_class_token else 0)
        self.position_embedding = nn.Embedding(
            pos_len, config.hidden_size, device=self.device, dtype=dtype
        )
        self.layers = nn.ModuleList(
            [
                _EncoderBlock(
                    config.hidden_size,
                    config.intermediate_size,
                    config.num_attention_heads,
                    norm_type=config.norm_type,
                    eps=config.layer_norm_eps,
                    hidden_act=config.hidden_act,
                    mlp_gated=config.mlp_gated,
                    use_layer_scale=config.use_layer_scale,
                    layer_scale_init_value=config.layer_scale_init_value,
                    bias=True,
                    device=self.device,
                    dtype=dtype,
                )
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.post_layernorm: nn.Module | None = (
            _make_tower_norm(
                config.hidden_size,
                norm_type=config.norm_type,
                eps=config.layer_norm_eps,
                device=self.device,
                dtype=dtype,
            )
            if config.has_post_layernorm
            else None
        )
        merge = max(1, config.spatial_merge_size)
        proj_in = config.hidden_size * merge * merge
        self.projector: _MultimodalProjector | None = (
            None
            if config.projector_type in {"none", "identity"}
            else _MultimodalProjector(
                proj_in,
                config.text_hidden_size,
                projector_type=config.projector_type,
                hidden_dim=config.projector_hidden_size,
                device=self.device,
                dtype=dtype,
            )
        )
        if not requires_grad:
            for p in self.parameters():
                p.requires_grad_(False)

    def forward(
        self,
        pixel_values: tp.Tensor,
        grid_thw: tp.Tensor | None = None,
    ) -> tp.Tensor:
        """Encode packed patches ``[N_patches, C*P*P]`` or ``[B, N_patches, C*P*P]``."""

        cfg = self.config
        if pixel_values.ndim == 3:
            bsz, n_patches, _ = pixel_values.shape
            grid_h = grid_w = int(round(n_patches**0.5))
            return self._encode_batched(pixel_values, grid_h=grid_h, grid_w=grid_w)

        # Packed VisionPipeline format: [total_patches, C*P*P] + grid_thw [num_images, 3]
        if grid_thw is None:
            g = cfg.grid_size
            out = self._encode_batched(pixel_values.unsqueeze(0), grid_h=g, grid_w=g)
            return out.squeeze(0)

        outputs: list[tp.Tensor] = []
        offset = 0
        for row in grid_thw.tolist():
            t_frames, gh, gw = int(row[0]), int(row[1]), int(row[2])
            count = t_frames * gh * gw
            chunk = pixel_values[offset : offset + count].reshape(t_frames, gh * gw, -1)
            encoded = self._encode_batched(chunk, grid_h=gh, grid_w=gw)
            outputs.append(encoded.reshape(-1, cfg.text_hidden_size))
            offset += count
        return tp.cat(outputs, dim=0)

    def encode_images(
        self,
        pixel_values: tp.Tensor,
        grid_thw: tp.Tensor,
    ) -> tp.Tensor:
        """``VisionPipeline``-compatible entry point returning ``[total_tokens, H_text]``."""

        return self.forward(
            pixel_values.to(device=self.device, dtype=self.dtype),
            grid_thw,
        )

    def _interpolated_pos_embed(
        self,
        *,
        grid_h: int,
        grid_w: int,
        dtype: Any,
    ) -> tp.Tensor:
        cfg = self.config
        weight = self.position_embedding.weight
        has_cls = self.class_embedding is not None
        base_patches = int(weight.shape[0]) - (1 if has_cls else 0)
        target_patches = grid_h * grid_w
        if not cfg.interpolate_pos_embed or (target_patches == base_patches and grid_h == grid_w):
            return weight[: target_patches + (1 if has_cls else 0)].unsqueeze(0).to(dtype)
        pos_f = weight.float()
        cls_pos = pos_f[:1] if has_cls else None
        patch_pos = pos_f[1:] if has_cls else pos_f
        dim = int(pos_f.shape[-1])
        m_side = int(round(base_patches**0.5))
        if m_side * m_side != base_patches:
            raise MultimodalConfigError(
                f"non-square base position embedding count {base_patches} cannot interpolate"
            )
        if cfg.interpolate_offset:
            sx = float(grid_h + cfg.interpolate_offset) / float(m_side)
            sy = float(grid_w + cfg.interpolate_offset) / float(m_side)
            patch_2d = F.interpolate(
                patch_pos.reshape(1, m_side, m_side, dim).permute(0, 3, 1, 2),
                scale_factor=(sx, sy),
                mode="bicubic",
                antialias=cfg.interpolate_antialias,
            )
        else:
            patch_2d = F.interpolate(
                patch_pos.reshape(1, m_side, m_side, dim).permute(0, 3, 1, 2),
                size=(grid_h, grid_w),
                mode="bicubic",
                antialias=cfg.interpolate_antialias,
            )
        patch_flat = patch_2d.permute(0, 2, 3, 1).reshape(1, grid_h * grid_w, dim)
        if cls_pos is not None:
            return tp.cat([cls_pos.unsqueeze(0), patch_flat], dim=1).to(dtype)
        return patch_flat.to(dtype)

    def _encode_tokens(
        self,
        patches: tp.Tensor,
        *,
        grid_h: int,
        grid_w: int,
    ) -> tuple[tp.Tensor | None, tp.Tensor, tp.Tensor]:
        cfg = self.config
        bsz = int(patches.shape[0])
        x = self.patch_embedding(patches.to(device=self.device, dtype=self.dtype))
        if self.class_embedding is not None:
            cls_tok = self.class_embedding.expand(bsz, 1, cfg.hidden_size)
            x = tp.cat((cls_tok, x), dim=1)
        pos = self._interpolated_pos_embed(grid_h=grid_h, grid_w=grid_w, dtype=x.dtype)
        if int(pos.shape[1]) == int(x.shape[1]):
            x = x + pos
        elif int(x.shape[1]) <= int(self.position_embedding.weight.shape[0]):
            pos_ids = tp.arange(int(x.shape[1]), dtype=tp.int64, device=self.device)
            x = x + self.position_embedding(pos_ids).unsqueeze(0)
        if self.register_tokens is not None:
            reg = self.register_tokens.expand(bsz, -1, -1)
            if self.class_embedding is not None:
                x = tp.cat((x[:, :1, :], reg, x[:, 1:, :]), dim=1)
            else:
                x = tp.cat((reg, x), dim=1)
        for layer in self.layers:
            x = layer(x)
        x_norm = self.post_layernorm(x) if self.post_layernorm is not None else x
        cls_out: tp.Tensor | None = x_norm[:, 0] if self.class_embedding is not None else None
        patch_offset = (1 if self.class_embedding is not None else 0) + (
            cfg.num_register_tokens if self.register_tokens is not None else 0
        )
        patch_tokens = x_norm[:, patch_offset:, :]
        return cls_out, patch_tokens, x_norm

    def _patchify_4d(self, images: tp.Tensor) -> tuple[tp.Tensor, int, int]:
        """Convert 4D ``[B, C, H, W]`` image tensor to ``[B, gh*gw, C*P*P]`` matching Conv2d."""

        b, c, h, w = images.shape
        p = self.config.patch_size
        if h % p != 0 or w % p != 0:
            raise MultimodalConfigError(
                f"image spatial size ({h}, {w}) must be divisible by patch_size={p}"
            )
        gh, gw = h // p, w // p
        patches = (
            images.reshape(b, c, gh, p, gw, p)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(b, gh * gw, c * p * p)
        )
        return patches, gh, gw

    def forward_features(self, images: tp.Tensor) -> dict[str, tp.Tensor]:
        """Encode 4D ``[B, C, H, W]`` normalized images -> CLS, patch tokens, and 2D patch grid."""

        patches, gh, gw = self._patchify_4d(images)
        cls_out, patch_tokens, all_tokens = self._encode_tokens(
            patches, grid_h=gh, grid_w=gw
        )
        out: dict[str, tp.Tensor] = {
            "patch_tokens": patch_tokens,
            "patch_grid": patch_tokens.transpose(1, 2).reshape(
                int(images.shape[0]), self.config.hidden_size, gh, gw
            ),
            "tokens": all_tokens,
        }
        if cls_out is not None:
            out["cls_token"] = cls_out
        return out

    def _prep_image01(self, x01: tp.Tensor, size: int) -> tp.Tensor:
        x = F.interpolate(
            x01.to(device=self.device, dtype=tp.float32),
            size=(size, size),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        mean = tp.tensor(self.config.image_mean, device=self.device, dtype=tp.float32).view(
            1, 3, 1, 1
        )
        std = tp.tensor(self.config.image_std, device=self.device, dtype=tp.float32).view(
            1, 3, 1, 1
        )
        return ((x - mean) / std).to(self.dtype)

    @tp.no_grad()
    def encode_global_features(self, x01: tp.Tensor, *, size: int = 224) -> tp.Tensor:
        """L2-normalized fp32 global feature (CLS token or mean-pooled patch tokens)."""

        feats = self.forward_features(self._prep_image01(x01, size))
        vec = feats["cls_token"] if "cls_token" in feats else feats["patch_tokens"].mean(dim=1)
        return F.normalize(vec.float(), dim=-1)

    @tp.no_grad()
    def encode_patch_features(self, x01: tp.Tensor, *, size: int = 448) -> tp.Tensor:
        """Fp32 2D patch grid ``[B, C, size//P, size//P]`` (e.g. for DINOv2 foreground/dense maps)."""

        return self.forward_features(self._prep_image01(x01, size))["patch_grid"].float()

    def _encode_batched(
        self,
        patches: tp.Tensor,
        *,
        grid_h: int,
        grid_w: int,
    ) -> tp.Tensor:
        cfg = self.config
        bsz = int(patches.shape[0])
        _, x, _ = self._encode_tokens(patches, grid_h=grid_h, grid_w=grid_w)
        merge = max(1, cfg.spatial_merge_size)
        if merge > 1:
            if grid_h % merge != 0 or grid_w % merge != 0:
                raise MultimodalConfigError(
                    f"vision grid ({grid_h}, {grid_w}) not divisible by spatial_merge_size={merge}"
                )
            x = (
                x.reshape(bsz, grid_h // merge, merge, grid_w // merge, merge, cfg.hidden_size)
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(bsz, (grid_h // merge) * (grid_w // merge), cfg.hidden_size * merge * merge)
            )
        return self.projector(x) if self.projector is not None else x

    def hf_named_tensors(self) -> Iterator[tuple[str, tp.Tensor]]:
        """Yield HF-canonical vision & projector tensors for live megaRL weight sync."""

        vp = self.config.vision_prefix
        pp = self.config.projector_prefix
        yield f"{vp}embeddings.patch_embedding.weight", self.patch_embedding.weight
        if self.patch_embedding.bias is not None:
            yield f"{vp}embeddings.patch_embedding.bias", self.patch_embedding.bias
        if self.class_embedding is not None:
            yield f"{vp}embeddings.class_embedding", self.class_embedding
        yield f"{vp}embeddings.position_embedding.weight", self.position_embedding.weight
        for i, layer in enumerate(self.layers):
            lp = f"{vp}encoder.layers.{i}."
            for name, param in layer.named_parameters():
                yield f"{lp}{name}", param
        if self.post_layernorm is not None:
            for name, param in self.post_layernorm.named_parameters():
                yield f"{vp}post_layernorm.{name}", param
        if self.projector is not None:
            yield f"{pp}linear_1.weight", self.projector.linear_1.weight
            if self.projector.linear_1.bias is not None:
                yield f"{pp}linear_1.bias", self.projector.linear_1.bias
            if self.projector.linear_2 is not None:
                yield f"{pp}linear_2.weight", self.projector.linear_2.weight
                if self.projector.linear_2.bias is not None:
                    yield f"{pp}linear_2.bias", self.projector.linear_2.bias

    def load_hf_tensors(self, tensors: Mapping[str, tp.Tensor]) -> int:
        """Load HF safetensors weights across SigLIP / CLIP / LLaVA / Qwen-VL layouts."""

        vp = self.config.vision_prefix
        pp = self.config.projector_prefix
        loaded = 0

        def _copy(dst: tp.Tensor, *keys: str, reshape_patch: bool = False) -> bool:
            nonlocal loaded
            for k in keys:
                if k in tensors:
                    src = tensors[k]
                    if reshape_patch and src.ndim in (4, 5):
                        # Conv2d [D, C, P, P] or Conv3d [D, C, T_p, P, P] -> Linear [D, C*(T_p)*P*P]
                        src = src.reshape(int(src.shape[0]), -1)
                    elif src.ndim == dst.ndim + 1 and src.shape[0] == 1:
                        src = src.squeeze(0)
                    elif src.ndim + 1 == dst.ndim and dst.shape[0] == 1:
                        src = src.unsqueeze(0)
                    with tp.no_grad():
                        dst.copy_(src.to(device=self.device, dtype=dst.dtype))
                    loaded += 1
                    return True
            return False

        _copy(
            self.patch_embedding.weight,
            f"{vp}embeddings.patch_embedding.weight",
            f"{vp}patch_embed.proj.weight",
            f"{vp}patch_embedding.weight",
            reshape_patch=True,
        )
        if self.patch_embedding.bias is not None:
            if not _copy(
                self.patch_embedding.bias,
                f"{vp}embeddings.patch_embedding.bias",
                f"{vp}patch_embed.proj.bias",
                f"{vp}patch_embedding.bias",
            ):
                with tp.no_grad():
                    self.patch_embedding.bias.zero_()
        if self.class_embedding is not None:
            _copy(
                self.class_embedding,
                f"{vp}embeddings.class_embedding",
                f"{vp}class_embedding",
                f"{vp}cls_token",
            )
        if self.register_tokens is not None:
            _copy(
                self.register_tokens,
                f"{vp}register_tokens",
                f"{vp}embeddings.register_tokens",
            )
        _copy(
            self.position_embedding.weight,
            f"{vp}embeddings.position_embedding.weight",
            f"{vp}position_embedding.weight",
            f"{vp}pos_embed.weight",
            f"{vp}pos_embed",
        )
        for i, layer in enumerate(self.layers):
            for layer_root in (
                f"{vp}encoder.layers.{i}.",
                f"{vp}layers.{i}.",
                f"{vp}blocks.{i}.",
            ):
                if any(k.startswith(layer_root) for k in tensors):
                    loaded += _load_encoder_block(layer, tensors, layer_root, self.device)
                    break
        if self.post_layernorm is not None:
            _copy(
                self.post_layernorm.weight,
                f"{vp}post_layernorm.weight",
                f"{vp}post_ln.weight",
                f"{vp}ln_post.weight",
                f"{vp}layernorm.weight",
                f"{vp}norm.weight",
                f"{pp}norm.weight",
            )
            if getattr(self.post_layernorm, "bias", None) is not None:
                if not _copy(
                    self.post_layernorm.bias,
                    f"{vp}post_layernorm.bias",
                    f"{vp}post_ln.bias",
                    f"{vp}ln_post.bias",
                    f"{vp}layernorm.bias",
                    f"{vp}norm.bias",
                    f"{pp}norm.bias",
                ):
                    with tp.no_grad():
                        self.post_layernorm.bias.zero_()

        if self.projector is not None:
            loaded += _load_projector(self.projector, tensors, pp, self.device)
        return loaded


class UniversalAudioTower(nn.Module):
    """Day-0 Conv1D + Transformer Audio Encoder + Projector (Whisper / Omni / Voxtral)."""

    def __init__(
        self,
        config: AudioTowerGeometry,
        *,
        device: Any = "cpu",
        dtype: Any = tp.bfloat16,
        requires_grad: bool = False,
    ) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.device = tp.device(device)
        self.dtype = dtype
        self.conv1 = nn.Conv1d(
            config.num_mel_bins,
            config.hidden_size,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True,
            device=self.device,
            dtype=dtype,
        )
        self.conv2 = nn.Conv1d(
            config.hidden_size,
            config.hidden_size,
            kernel_size=3,
            stride=config.conv_stride,
            padding=1,
            bias=True,
            device=self.device,
            dtype=dtype,
        )
        self.embed_positions = nn.Embedding(
            config.max_source_positions,
            config.hidden_size,
            device=self.device,
            dtype=dtype,
        )
        self.layers = nn.ModuleList(
            [
                _EncoderBlock(
                    config.hidden_size,
                    config.intermediate_size,
                    config.num_attention_heads,
                    norm_type="layer_norm",
                    eps=config.layer_norm_eps,
                    hidden_act=config.hidden_act,
                    mlp_gated=False,
                    bias=True,
                    device=self.device,
                    dtype=dtype,
                )
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.layer_norm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps, device=self.device, dtype=dtype
        )
        self.projector = _MultimodalProjector(
            config.hidden_size,
            config.text_hidden_size,
            projector_type=config.projector_type,
            hidden_dim=config.projector_hidden_size,
            device=self.device,
            dtype=dtype,
        )
        if not requires_grad:
            for p in self.parameters():
                p.requires_grad_(False)

    def forward(
        self,
        input_features: tp.Tensor,
        feature_lengths: Sequence[int] | None = None,
    ) -> tuple[tp.Tensor, tuple[int, ...]]:
        """Encode mel spectrograms ``[B, n_mels, T]`` -> ``([total_tokens, H_text], counts)``."""

        x = input_features.to(device=self.device, dtype=self.dtype)
        bsz = int(x.shape[0])
        h = F.gelu(self.conv1(x))
        h = F.gelu(self.conv2(h))
        # [B, D, T_out] -> [B, T_out, D]
        h = h.transpose(1, 2)
        t_out = int(h.shape[1])
        pos_ids = tp.arange(t_out, dtype=tp.int64, device=self.device)
        if t_out <= int(self.embed_positions.weight.shape[0]):
            h = h + self.embed_positions(pos_ids).unsqueeze(0)

        if feature_lengths is None:
            counts = tuple(t_out for _ in range(bsz))
            mask = None
        else:
            counts = tuple(
                min(t_out, self.config.output_length(int(length)))
                for length in feature_lengths
            )
            pos_row = tp.arange(t_out, dtype=tp.int64, device=self.device).unsqueeze(0)
            len_col = tp.tensor(counts, dtype=tp.int64, device=self.device).unsqueeze(1)
            mask = pos_row < len_col

        for layer in self.layers:
            h = layer(h, key_padding_mask=mask)
        h = self.layer_norm(h)
        projected = self.projector(h)
        packed = tp.cat([projected[i, : counts[i]] for i in range(bsz)], dim=0)
        return packed, counts

    def encode_audios(
        self,
        input_features: tp.Tensor,
        feature_lengths: Sequence[int],
    ) -> tuple[tp.Tensor, tuple[int, ...]]:
        """``AudioPipeline``-compatible entry point."""

        return self.forward(input_features, feature_lengths)

    def hf_named_tensors(self) -> Iterator[tuple[str, tp.Tensor]]:
        ap = self.config.audio_prefix
        pp = self.config.projector_prefix
        yield f"{ap}conv1.weight", self.conv1.weight
        if self.conv1.bias is not None:
            yield f"{ap}conv1.bias", self.conv1.bias
        yield f"{ap}conv2.weight", self.conv2.weight
        if self.conv2.bias is not None:
            yield f"{ap}conv2.bias", self.conv2.bias
        yield f"{ap}embed_positions.weight", self.embed_positions.weight
        for i, layer in enumerate(self.layers):
            lp = f"{ap}layers.{i}."
            for name, param in layer.named_parameters():
                yield f"{lp}{name}", param
        yield f"{ap}layer_norm.weight", self.layer_norm.weight
        if self.layer_norm.bias is not None:
            yield f"{ap}layer_norm.bias", self.layer_norm.bias
        yield f"{pp}linear_1.weight", self.projector.linear_1.weight
        if self.projector.linear_1.bias is not None:
            yield f"{pp}linear_1.bias", self.projector.linear_1.bias
        if self.projector.linear_2 is not None:
            yield f"{pp}linear_2.weight", self.projector.linear_2.weight
            if self.projector.linear_2.bias is not None:
                yield f"{pp}linear_2.bias", self.projector.linear_2.bias

    def load_hf_tensors(self, tensors: Mapping[str, tp.Tensor]) -> int:
        ap = self.config.audio_prefix
        pp = self.config.projector_prefix
        loaded = 0

        def _copy(dst: tp.Tensor, *keys: str) -> bool:
            nonlocal loaded
            for k in keys:
                if k in tensors:
                    with tp.no_grad():
                        dst.copy_(tensors[k].to(device=self.device, dtype=dst.dtype))
                    loaded += 1
                    return True
            return False

        _copy(self.conv1.weight, f"{ap}conv1.weight")
        if self.conv1.bias is not None:
            _copy(self.conv1.bias, f"{ap}conv1.bias")
        _copy(self.conv2.weight, f"{ap}conv2.weight")
        if self.conv2.bias is not None:
            _copy(self.conv2.bias, f"{ap}conv2.bias")
        _copy(self.embed_positions.weight, f"{ap}embed_positions.weight")
        for i, layer in enumerate(self.layers):
            for layer_root in (f"{ap}layers.{i}.", f"{ap}encoder.layers.{i}."):
                if any(k.startswith(layer_root) for k in tensors):
                    loaded += _load_encoder_block(layer, tensors, layer_root, self.device)
                    break
        _copy(self.layer_norm.weight, f"{ap}layer_norm.weight", f"{ap}ln_post.weight")
        if self.layer_norm.bias is not None:
            _copy(self.layer_norm.bias, f"{ap}layer_norm.bias", f"{ap}ln_post.bias")
        loaded += _load_projector(self.projector, tensors, pp, self.device)
        return loaded


def _load_encoder_block(
    block: _EncoderBlock,
    tensors: Mapping[str, tp.Tensor],
    lp: str,
    device: tp.device,
) -> int:
    loaded = 0

    def _copy(dst: tp.Tensor, *keys: str) -> bool:
        nonlocal loaded
        for k in keys:
            if k in tensors:
                with tp.no_grad():
                    dst.copy_(tensors[k].to(device=device, dtype=dst.dtype))
                loaded += 1
                return True
        return False

    _copy(
        block.layer_norm1.weight,
        f"{lp}layer_norm1.weight",
        f"{lp}self_attn_layer_norm.weight",
        f"{lp}norm1.weight",
        f"{lp}ln1.weight",
    )
    if getattr(block.layer_norm1, "bias", None) is not None:
        if not _copy(
            block.layer_norm1.bias,
            f"{lp}layer_norm1.bias",
            f"{lp}self_attn_layer_norm.bias",
            f"{lp}norm1.bias",
            f"{lp}ln1.bias",
        ):
            with tp.no_grad():
                block.layer_norm1.bias.zero_()

    _copy(
        block.layer_norm2.weight,
        f"{lp}layer_norm2.weight",
        f"{lp}final_layer_norm.weight",
        f"{lp}norm2.weight",
        f"{lp}ln2.weight",
    )
    if getattr(block.layer_norm2, "bias", None) is not None:
        if not _copy(
            block.layer_norm2.bias,
            f"{lp}layer_norm2.bias",
            f"{lp}final_layer_norm.bias",
            f"{lp}norm2.bias",
            f"{lp}ln2.bias",
        ):
            with tp.no_grad():
                block.layer_norm2.bias.zero_()

    # Attention projections: split q/k/v or packed qkv
    packed_qkv = tensors.get(f"{lp}self_attn.qkv.weight")
    if packed_qkv is None:
        packed_qkv = tensors.get(f"{lp}attn.qkv.weight")
    if packed_qkv is not None:
        q_w, k_w, v_w = packed_qkv.chunk(3, dim=0)
        with tp.no_grad():
            block.self_attn.q_proj.weight.copy_(
                q_w.to(device=device, dtype=block.self_attn.q_proj.weight.dtype)
            )
            block.self_attn.k_proj.weight.copy_(
                k_w.to(device=device, dtype=block.self_attn.k_proj.weight.dtype)
            )
            block.self_attn.v_proj.weight.copy_(
                v_w.to(device=device, dtype=block.self_attn.v_proj.weight.dtype)
            )
        loaded += 3
        packed_b = tensors.get(f"{lp}self_attn.qkv.bias")
        if packed_b is None:
            packed_b = tensors.get(f"{lp}attn.qkv.bias")
        if packed_b is not None and block.self_attn.q_proj.bias is not None:
            q_b, k_b, v_b = packed_b.chunk(3, dim=0)
            with tp.no_grad():
                block.self_attn.q_proj.bias.copy_(
                    q_b.to(device=device, dtype=block.self_attn.q_proj.bias.dtype)
                )
                block.self_attn.k_proj.bias.copy_(
                    k_b.to(device=device, dtype=block.self_attn.k_proj.bias.dtype)
                )
                block.self_attn.v_proj.bias.copy_(
                    v_b.to(device=device, dtype=block.self_attn.v_proj.bias.dtype)
                )
            loaded += 3
    else:
        for proj_name, mod in (
            ("q_proj", block.self_attn.q_proj),
            ("k_proj", block.self_attn.k_proj),
            ("v_proj", block.self_attn.v_proj),
        ):
            _copy(mod.weight, f"{lp}self_attn.{proj_name}.weight", f"{lp}attn.{proj_name}.weight")
            if mod.bias is not None:
                if not _copy(
                    mod.bias, f"{lp}self_attn.{proj_name}.bias", f"{lp}attn.{proj_name}.bias"
                ):
                    with tp.no_grad():
                        mod.bias.zero_()

    _copy(
        block.self_attn.out_proj.weight,
        f"{lp}self_attn.out_proj.weight",
        f"{lp}self_attn.o_proj.weight",
        f"{lp}attn.proj.weight",
    )
    if block.self_attn.out_proj.bias is not None:
        if not _copy(
            block.self_attn.out_proj.bias,
            f"{lp}self_attn.out_proj.bias",
            f"{lp}self_attn.o_proj.bias",
            f"{lp}attn.proj.bias",
        ):
            with tp.no_grad():
                block.self_attn.out_proj.bias.zero_()

    # MLP projections
    if block.mlp.gated:
        assert block.mlp.gate_proj is not None and block.mlp.up_proj is not None
        _copy(block.mlp.gate_proj.weight, f"{lp}mlp.gate_proj.weight")
        _copy(block.mlp.up_proj.weight, f"{lp}mlp.up_proj.weight")
        if block.mlp.gate_proj.bias is not None:
            if not _copy(block.mlp.gate_proj.bias, f"{lp}mlp.gate_proj.bias"):
                with tp.no_grad():
                    block.mlp.gate_proj.bias.zero_()
        if block.mlp.up_proj.bias is not None:
            if not _copy(block.mlp.up_proj.bias, f"{lp}mlp.up_proj.bias"):
                with tp.no_grad():
                    block.mlp.up_proj.bias.zero_()
        _copy(block.mlp.fc2.weight, f"{lp}mlp.down_proj.weight", f"{lp}mlp.fc2.weight")
        if block.mlp.fc2.bias is not None:
            if not _copy(block.mlp.fc2.bias, f"{lp}mlp.down_proj.bias", f"{lp}mlp.fc2.bias"):
                with tp.no_grad():
                    block.mlp.fc2.bias.zero_()
    else:
        assert block.mlp.fc1 is not None
        _copy(
            block.mlp.fc1.weight,
            f"{lp}mlp.fc1.weight",
            f"{lp}mlp.linear_fc1.weight",
            f"{lp}fc1.weight",
        )
        if block.mlp.fc1.bias is not None:
            if not _copy(
                block.mlp.fc1.bias,
                f"{lp}mlp.fc1.bias",
                f"{lp}mlp.linear_fc1.bias",
                f"{lp}fc1.bias",
            ):
                with tp.no_grad():
                    block.mlp.fc1.bias.zero_()
        _copy(
            block.mlp.fc2.weight,
            f"{lp}mlp.fc2.weight",
            f"{lp}mlp.linear_fc2.weight",
            f"{lp}fc2.weight",
        )
        if block.mlp.fc2.bias is not None:
            if not _copy(
                block.mlp.fc2.bias,
                f"{lp}mlp.fc2.bias",
                f"{lp}mlp.linear_fc2.bias",
                f"{lp}fc2.bias",
            ):
                with tp.no_grad():
                    block.mlp.fc2.bias.zero_()

    if block.ls1 is not None:
        _copy(block.ls1.gamma, f"{lp}ls1.gamma", f"{lp}layer_scale1.lambda1")
    if block.ls2 is not None:
        _copy(block.ls2.gamma, f"{lp}ls2.gamma", f"{lp}layer_scale2.lambda1")
    return loaded


def _load_projector(
    proj: _MultimodalProjector,
    tensors: Mapping[str, tp.Tensor],
    pp: str,
    device: tp.device,
) -> int:
    loaded = 0

    def _copy(dst: tp.Tensor, *keys: str) -> bool:
        nonlocal loaded
        for k in keys:
            if k in tensors:
                with tp.no_grad():
                    dst.copy_(tensors[k].to(device=device, dtype=dst.dtype))
                loaded += 1
                return True
        return False

    _copy(
        proj.linear_1.weight,
        f"{pp}linear_1.weight",
        f"{pp}linear_fc1.weight",
        f"{pp}0.weight",
        f"{pp}mlp.0.weight",
        f"{pp}linear.weight",
        f"{pp}weight",
    )
    if proj.linear_1.bias is not None:
        if not _copy(
            proj.linear_1.bias,
            f"{pp}linear_1.bias",
            f"{pp}linear_fc1.bias",
            f"{pp}0.bias",
            f"{pp}mlp.0.bias",
            f"{pp}linear.bias",
            f"{pp}bias",
        ):
            with tp.no_grad():
                proj.linear_1.bias.zero_()
    if proj.linear_2 is not None:
        _copy(
            proj.linear_2.weight,
            f"{pp}linear_2.weight",
            f"{pp}linear_fc2.weight",
            f"{pp}2.weight",
            f"{pp}mlp.2.weight",
        )
        if proj.linear_2.bias is not None:
            if not _copy(
                proj.linear_2.bias,
                f"{pp}linear_2.bias",
                f"{pp}linear_fc2.bias",
                f"{pp}2.bias",
                f"{pp}mlp.2.bias",
            ):
                with tp.no_grad():
                    proj.linear_2.bias.zero_()
    return loaded


def load_multimodal_safetensors(
    model_path: str | Path,
    prefixes: Sequence[str],
) -> dict[str, tp.Tensor]:
    """Stream only tensors matching ``prefixes`` from ``.mega`` or ``.safetensors`` shards."""

    root = Path(model_path)
    if root.is_file():
        root = root.parent

    def _shards_from_index(index_paths: list[Path]) -> list[Path] | None:
        if not index_paths:
            return None
        try:
            payload = json.loads(index_paths[0].read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        weight_map = payload.get("weight_map")
        if not isinstance(weight_map, dict):
            return None
        needed = sorted(
            {
                root / str(fname)
                for k, fname in weight_map.items()
                if any(str(k).startswith(p) for p in prefixes)
            }
        )
        return [p for p in needed if p.is_file()]

    mega_shards = _shards_from_index(sorted(root.glob("*.mega.index.json")))
    if mega_shards is None:
        mega_shards = sorted(
            p
            for p in root.glob("*.mega")
            if p.name != "mtp.mega" and not p.name.startswith("adapter_")
        )
    st_shards = _shards_from_index(sorted(root.glob("*.safetensors.index.json")))
    if st_shards is None:
        st_shards = sorted(
            p
            for p in root.glob("*.safetensors")
            if p.name != "mtp.safetensors" and not p.name.startswith("adapter_")
        )
    shards = mega_shards if mega_shards else st_shards

    raw: dict[str, tp.Tensor] = {}
    scales: dict[str, tp.Tensor] = {}
    for shard in shards:
        data = tp.load(str(shard), map_location="cpu", mmap=True)
        for k, v in data.items():
            if not any(k.startswith(p) for p in prefixes):
                continue
            if k.endswith("_scale_inv"):
                scales[k[: -len("_scale_inv")]] = v
            else:
                raw[k] = v
    out: dict[str, tp.Tensor] = {}
    for k, v in raw.items():
        if "float8" in str(v.dtype).lower():
            sc = scales.get(k)
            out[k] = dequantize_fp8_blockwise(v, sc) if sc is not None else v.float()
        else:
            out[k] = v
    return out


__all__ = [
    "UniversalAudioTower",
    "UniversalVisionTower",
    "load_multimodal_safetensors",
]
