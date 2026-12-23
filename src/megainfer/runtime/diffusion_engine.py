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
    UniversalBlockDiffusionLM,
    UniversalDiTModel,
)
from megainfer.contracts.digest import hash_named_tensor_bytes
from megainfer.diffusion_cache.config import (
    DiTCacheConfig,
    DLLMCacheConfig,
    RollingTemporalCacheConfig,
)
from megainfer.diffusion_cache.cross_attn import DiTCacheSession
from megainfer.diffusion_cache.dllm_cache import DLLMKVCache
from megainfer.diffusion_cache.temporal_kv import RollingTemporalKVCache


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
    """Unified TensorPlay-native serving engine for DiT, Block dLLM, and Talking Avatars."""

    def __init__(
        self,
        model: UniversalDiTModel | UniversalBlockDiffusionLM | AvatarFlowModel,
        *,
        default_dit_cache: DiTCacheConfig | None = None,
        default_dllm_cache: DLLMCacheConfig | None = None,
        default_temporal_cache: RollingTemporalCacheConfig | None = None,
    ) -> None:
        self.model = model
        self.model.eval()
        self.default_dit_cache = default_dit_cache
        self.default_dllm_cache = default_dllm_cache
        self.default_temporal_cache = default_temporal_cache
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
]
