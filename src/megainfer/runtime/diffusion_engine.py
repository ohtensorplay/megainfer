# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Next-generation unified serving engine for Diffusion (DiT / dLLM) & Talking Avatars.

Integrates :mod:`megainfer.contracts.diffusion_modules` and
:mod:`megainfer.diffusion_cache` into MegaInfer's serving runtime with:
* Unified generation & streaming APIs across DiT (Image/Video/Audio),
  Block Diffusion LLMs (LLaDA/Dream/Fast-dLLM), and Real-Time Talking Avatars.
* Full ``megainfer.diffusion_cache`` acceleration (DBCache, TaylorSeer, HiCache,
  TeaCache, lossless Cross-Attn KV-Cache, FasterCache CFG Cache, Fast-dLLM
  Prefix/DualCache, and CausVid/Self-Forcing Rolling Temporal KV-Cache).
* Zero-disk live ``update_weights`` for ``megaRL`` Flow-GRPO / dLLM RL loops.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import tensorplay as tp

from megainfer.contracts.diffusion_modules import (
    AvatarChunk,
    AvatarFlowModel,
    FlowSampleOutput,
    UnifiedDiffusionScheduler,
    UniversalAutoencoderKL,
    UniversalBlockDiffusionLM,
    UniversalDiTModel,
    UniversalUNet2D,
)
from megainfer.contracts.digest import hash_named_tensor_bytes
from megainfer.diffusion_cache.config import (
    DiTCacheConfig,
    DLLMCacheConfig,
    RollingTemporalCacheConfig,
    UNetStageCacheConfig,
)
from megainfer.diffusion_cache.cross_attn import DiTCacheSession
from megainfer.diffusion_cache.dllm_cache import DLLMKVCache
from megainfer.diffusion_cache.temporal_kv import RollingTemporalKVCache
from megainfer.diffusion_cache.unet_cache import UNetStageCacheContext


class DiffusionEngineError(RuntimeError):
    """Raised when a DiffusionEngine request violates model or runtime invariants."""


@dataclass(frozen=True, slots=True)
class DiffusionGenerationRequest:
    """Serving request for Flow-Matching DiT (Image / Video / Audio) generation."""

    shape: tuple[int, int, int]
    num_steps: int | None = None
    guidance_scale: float = 1.0
    context: tp.Tensor | None = None
    null_context: tp.Tensor | None = None
    pooled_cond: tp.Tensor | None = None
    noise: tp.Tensor | None = None
    cache_config: DiTCacheConfig | None = None
    enable_cuda_graph: bool = False


@dataclass(frozen=True, slots=True)
class DiffusionGenerationResult:
    """Structured serving result for one DiT generation request."""

    latents: tp.Tensor
    sigmas: tuple[float, ...]
    total_steps: int
    cached_steps: int
    used_cuda_graph: bool
    latency_ms: float
    weight_version: int
    cache_telemetry: dict[str, float | int] | None = None


@dataclass(frozen=True, slots=True)
class DLLMDenoiseRequest:
    """Serving request for parallel block-diffusion text generation."""

    prompt_ids: Sequence[int]
    num_blocks: int = 2
    block_size: int | None = None
    steps_per_block: int | None = None
    confidence_threshold: float | None = None
    cache_config: DLLMCacheConfig | None = field(
        default_factory=lambda: DLLMCacheConfig(enable_prefix_cache=True)
    )


@dataclass(frozen=True, slots=True)
class DLLMDenoiseResult:
    """Structured serving result for one dLLM block-unmasking request."""

    token_ids: tuple[int, ...]
    latency_ms: float
    weight_version: int
    cache_telemetry: dict[str, float | int] | None = None


@dataclass(frozen=True, slots=True)
class AvatarStreamRequest:
    """Serving request for real-time audio-driven Talking Avatar chunk streaming."""

    mel_chunks: Sequence[tp.Tensor]
    identity_embed: tp.Tensor
    num_steps: int = 8
    enable_cuda_graph: bool = False
    cache_config: DiTCacheConfig | None = None
    temporal_cache_config: RollingTemporalCacheConfig | None = None


@dataclass(frozen=True, slots=True)
class UNetReconstructRequest:
    """Serving / evaluation request for partial-noise latent UNet2D reconstruction."""

    latents: tp.Tensor
    t_start: int
    num_steps: int
    noise: tp.Tensor | None = None
    ref: tp.Tensor | None = None
    sampler: str | None = None
    eps_scale: float = 1.0
    fresh_noise: list[tp.Tensor] | None = None
    decode_images: bool = False
    return_traj: bool = False
    cache_config: UNetStageCacheConfig | None = None


@dataclass(frozen=True, slots=True)
class UNetReconstructResult:
    """Structured result for one UNet2D latent reconstruction request."""

    latents: tp.Tensor
    images: tp.Tensor | None
    trajectory: list[dict[str, Any]] | None
    total_steps: int
    cached_steps: int
    latency_ms: float
    weight_version: int
    cache_telemetry: dict[str, float | int] | None = None


@dataclass(slots=True)
class DiffusionEngineMetrics:
    """Observable runtime telemetry for ``DiffusionEngine``."""

    requests_completed: int = 0
    chunks_emitted: int = 0
    total_latency_ms: float = 0.0
    weight_updates: int = 0
    last_cache_telemetry: dict[str, float | int] | None = None

    def snapshot(self, *, weight_version: int, weight_digest: str) -> dict[str, Any]:
        avg_ms = (
            self.total_latency_ms / self.requests_completed
            if self.requests_completed > 0
            else 0.0
        )
        return {
            "requests_completed": self.requests_completed,
            "chunks_emitted": self.chunks_emitted,
            "avg_latency_ms": avg_ms,
            "weight_updates": self.weight_updates,
            "weight_version": weight_version,
            "weight_digest": weight_digest,
            "last_cache_telemetry": self.last_cache_telemetry,
        }


class DiffusionEngine:
    """Unified TensorPlay-native serving engine for DiT, UNet2D, Block dLLM, and Avatars."""

    def __init__(
        self,
        model: UniversalDiTModel
        | UniversalUNet2D
        | UniversalBlockDiffusionLM
        | AvatarFlowModel,
        *,
        vae: UniversalAutoencoderKL | None = None,
        scheduler: UnifiedDiffusionScheduler | None = None,
        default_dit_cache: DiTCacheConfig | None = None,
        default_unet_cache: UNetStageCacheConfig | None = None,
        default_dllm_cache: DLLMCacheConfig | None = None,
        default_temporal_cache: RollingTemporalCacheConfig | None = None,
        compile_model: bool = False,
        compile_vae: bool = False,
        amp_dtype: Any | None = None,
    ) -> None:
        self.model = model
        self.model.eval()
        self.vae = vae
        if self.vae is not None:
            self.vae.eval()
        self.scheduler = scheduler
        self.default_dit_cache = default_dit_cache
        self.default_unet_cache = default_unet_cache
        self.default_dllm_cache = default_dllm_cache
        self.default_temporal_cache = default_temporal_cache
        self.amp_dtype = amp_dtype
        self._compiled_model = tp.compile(self.model) if compile_model else None
        self._compiled_vae_decode = (
            tp.compile(self.vae.decode_latents)
            if (compile_vae and self.vae is not None)
            else None
        )
        self.weight_version: int = 0
        self.weight_digest: str = self._compute_weight_digest()
        self.metrics = DiffusionEngineMetrics()

    @property
    def kind(self) -> str:
        if isinstance(self.model, AvatarFlowModel):
            return "avatar"
        if isinstance(self.model, UniversalBlockDiffusionLM):
            return "dllm"
        if isinstance(self.model, UniversalDiTModel):
            return "dit"
        if isinstance(self.model, UniversalUNet2D):
            return "unet2d"
        return type(self.model).__name__

    def _compute_weight_digest(self) -> str:
        named = sorted(
            (
                (name, param.detach().to("cpu"))
                for name, param in self.model.named_parameters()
            ),
            key=lambda item: item[0],
        )
        return hash_named_tensor_bytes(
            (name, tuple(t.shape), str(t.dtype), t.contiguous().numpy().tobytes())
            for name, t in named
        )

    def update_weights(
        self,
        tensors: Mapping[str, tp.Tensor],
        *,
        partial: bool = True,
    ) -> dict[str, Any]:
        """Zero-disk live parameter sync (compatible with ``megaRL`` Flow-GRPO / dLLM RL)."""

        params = dict(self.model.named_parameters())
        updated = 0
        with tp.no_grad():
            for name, value in tensors.items():
                target = params.get(name)
                if target is None:
                    if not partial:
                        raise DiffusionEngineError(f"unknown diffusion parameter {name!r}")
                    continue
                if tuple(target.shape) != tuple(value.shape):
                    raise DiffusionEngineError(
                        f"shape mismatch for {name!r}: expected {tuple(target.shape)}, "
                        f"got {tuple(value.shape)}"
                    )
                target.copy_(value.to(device=target.device, dtype=target.dtype))
                updated += 1
        if not partial and updated != len(params):
            raise DiffusionEngineError(
                f"incomplete full weight update: {updated}/{len(params)} parameters"
            )
        new_digest = self._compute_weight_digest()
        if new_digest != self.weight_digest:
            self.weight_digest = new_digest
            self.weight_version += 1
            self.metrics.weight_updates += 1
        return {
            "updated_tensors": updated,
            "weight_version": self.weight_version,
            "weight_digest": self.weight_digest,
        }

    def generate_latents(
        self,
        request: DiffusionGenerationRequest,
        *,
        cache_session: DiTCacheSession | None = None,
    ) -> DiffusionGenerationResult:
        """Execute one Flow-Matching DiT generation request."""

        if not isinstance(self.model, UniversalDiTModel):
            raise DiffusionEngineError(
                f"generate_latents requires UniversalDiTModel, got {self.kind!r}"
            )
        t0 = time.perf_counter()
        cache_arg: DiTCacheSession | DiTCacheConfig | None = (
            cache_session
            if cache_session is not None
            else (
                request.cache_config
                if request.cache_config is not None
                else self.default_dit_cache
            )
        )
        out: FlowSampleOutput = self.model.sample_ode(
            request.shape,
            num_steps=request.num_steps,
            context=request.context,
            null_context=request.null_context,
            pooled_cond=request.pooled_cond,
            guidance_scale=request.guidance_scale,
            noise=request.noise,
            cache=cache_arg,
            enable_cuda_graph=request.enable_cuda_graph,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.metrics.requests_completed += 1
        self.metrics.total_latency_ms += dt_ms
        self.metrics.last_cache_telemetry = out.cache_telemetry
        return DiffusionGenerationResult(
            latents=out.latents,
            sigmas=out.sigmas,
            total_steps=out.total_steps,
            cached_steps=out.cached_steps,
            used_cuda_graph=out.used_cuda_graph,
            latency_ms=dt_ms,
            weight_version=self.weight_version,
            cache_telemetry=out.cache_telemetry,
        )

    def generate_tokens(
        self,
        request: DLLMDenoiseRequest,
        *,
        kv_cache: DLLMKVCache | None = None,
    ) -> DLLMDenoiseResult:
        """Execute one parallel Block Diffusion LLM generation request."""

        if not isinstance(self.model, UniversalBlockDiffusionLM):
            raise DiffusionEngineError(
                f"generate_tokens requires UniversalBlockDiffusionLM, got {self.kind!r}"
            )
        t0 = time.perf_counter()
        cache_cfg = (
            request.cache_config
            if request.cache_config is not None
            else self.default_dllm_cache
        )
        tokens = self.model.generate_blocks(
            request.prompt_ids,
            num_blocks=request.num_blocks,
            block_size=request.block_size,
            steps_per_block=request.steps_per_block,
            confidence_threshold=request.confidence_threshold,
            cache_config=cache_cfg,
            kv_cache=kv_cache,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.metrics.requests_completed += 1
        self.metrics.total_latency_ms += dt_ms
        self.metrics.last_cache_telemetry = self.model.last_cache_telemetry
        return DLLMDenoiseResult(
            token_ids=tokens,
            latency_ms=dt_ms,
            weight_version=self.weight_version,
            cache_telemetry=self.model.last_cache_telemetry,
        )

    def stream_avatar(
        self,
        request: AvatarStreamRequest,
        *,
        cache_session: DiTCacheSession | None = None,
        temporal_cache: RollingTemporalKVCache | None = None,
    ) -> Iterator[AvatarChunk]:
        """Stream real-time audio-driven Talking Avatar chunks."""

        if not isinstance(self.model, AvatarFlowModel):
            raise DiffusionEngineError(
                f"stream_avatar requires AvatarFlowModel, got {self.kind!r}"
            )
        t0 = time.perf_counter()
        cache_arg: DiTCacheSession | DiTCacheConfig | None = (
            cache_session
            if cache_session is not None
            else (
                request.cache_config
                if request.cache_config is not None
                else self.default_dit_cache
            )
        )
        temporal_arg: RollingTemporalKVCache | RollingTemporalCacheConfig | None = (
            temporal_cache
            if temporal_cache is not None
            else (
                request.temporal_cache_config
                if request.temporal_cache_config is not None
                else self.default_temporal_cache
            )
        )
        last_tel: dict[str, float | int] | None = None
        for chunk in self.model.stream_chunks(
            request.mel_chunks,
            request.identity_embed,
            num_steps=request.num_steps,
            enable_cuda_graph=request.enable_cuda_graph,
            cache=cache_arg,
            temporal_cache=temporal_arg,
        ):
            self.metrics.chunks_emitted += 1
            if chunk.cache_telemetry is not None:
                last_tel = chunk.cache_telemetry
            yield chunk
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.metrics.requests_completed += 1
        self.metrics.total_latency_ms += dt_ms
        self.metrics.last_cache_telemetry = last_tel

    @tp.no_grad()
    def reconstruct_latents(
        self,
        request: UNetReconstructRequest,
        *,
        stage_cache: UNetStageCacheContext | None = None,
    ) -> UNetReconstructResult:
        """Execute one partial-noise UNet2D latent reconstruction (with optional VAE decode)."""

        if not isinstance(self.model, UniversalUNet2D):
            raise DiffusionEngineError(
                f"reconstruct_latents requires UniversalUNet2D, got {self.kind!r}"
            )
        scheduler = self.scheduler or UnifiedDiffusionScheduler().to(request.latents.device)
        t0 = time.perf_counter()
        z0 = request.latents
        cache_ctx: UNetStageCacheContext | None = stage_cache
        if cache_ctx is None:
            cache_cfg = (
                request.cache_config
                if request.cache_config is not None
                else self.default_unet_cache
            )
            if cache_cfg is not None and cache_cfg.enabled:
                cache_ctx = UNetStageCacheContext(cache_cfg)
        elif cache_ctx is not None:
            cache_ctx.reset()

        if request.num_steps == 0:
            z_rec = z0
            traj: list[dict[str, Any]] | None = [] if request.return_traj else None
        else:
            noise = request.noise if request.noise is not None else tp.randn_like(z0)
            t_start = tp.full((z0.shape[0],), request.t_start, device=z0.device, dtype=tp.long)
            x_start = scheduler.q_sample(z0, t_start, noise)
            dev_type = "cuda" if str(z0.device).startswith("cuda") else "cpu"
            use_amp = self.amp_dtype is not None and dev_type == "cuda"
            runner = self._compiled_model if (self._compiled_model is not None and cache_ctx is None) else self.model

            def _step_fn(x_t: tp.Tensor, tt: tp.Tensor) -> tp.Tensor:
                with tp.autocast(dev_type, dtype=self.amp_dtype, enabled=use_amp):
                    if cache_ctx is not None:
                        return self.model(x_t, tt, request.ref, stage_cache=cache_ctx)
                    return runner(x_t, tt, request.ref)

            out = scheduler.rollout(
                _step_fn,
                x_start,
                request.t_start,
                request.num_steps,
                return_traj=request.return_traj,
                sampler=request.sampler,
                eps_scale=request.eps_scale,
                noise0=noise,
                fresh=request.fresh_noise,
            )
            if request.return_traj:
                z_rec, traj = out  # type: ignore[misc]
            else:
                z_rec, traj = out, None  # type: ignore[assignment]

        images: tp.Tensor | None = None
        if request.decode_images:
            if self.vae is None:
                raise DiffusionEngineError("decode_images=True requires a VAE attached to DiffusionEngine")
            decode_fn = self._compiled_vae_decode or self.vae.decode_latents
            images = decode_fn(z_rec)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        tel = cache_ctx.telemetry.snapshot() if cache_ctx is not None else None
        cached_steps = int(tel["cached_steps"]) if tel is not None else 0
        self.metrics.requests_completed += 1
        self.metrics.total_latency_ms += dt_ms
        self.metrics.last_cache_telemetry = tel
        return UNetReconstructResult(
            latents=z_rec,
            images=images,
            trajectory=traj,
            total_steps=request.num_steps,
            cached_steps=cached_steps,
            latency_ms=dt_ms,
            weight_version=self.weight_version,
            cache_telemetry=tel,
        )

    def snapshot_metrics(self) -> dict[str, Any]:
        return self.metrics.snapshot(
            weight_version=self.weight_version,
            weight_digest=self.weight_digest,
        )


__all__ = [
    "AvatarStreamRequest",
    "DLLMDenoiseRequest",
    "DLLMDenoiseResult",
    "DiffusionEngine",
    "DiffusionEngineError",
    "DiffusionEngineMetrics",
    "DiffusionGenerationRequest",
    "DiffusionGenerationResult",
    "UNetReconstructRequest",
    "UNetReconstructResult",
]
