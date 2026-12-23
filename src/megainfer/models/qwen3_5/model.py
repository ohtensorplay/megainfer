from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Callable

import tensorplay
import tensorplay.nn as nn
import tensorplay.nn.functional as F

from megainfer.kernels.bindings import KernelBindings, bind_kernel_plan
from megainfer.kernels.ops import GroupedMoEWorkspace, KernelPolicy
from megainfer.loading import WeightLoadReport
from megainfer.models.components.mtp import MTPTargetMixin
from megainfer.models.qwen3_5.attention import MRoPE
from megainfer.models.qwen3_5.config import Qwen35Config, Qwen35TextConfig
from megainfer.models.qwen3_5.layers import Qwen35DecoderLayer
from megainfer.loading import TensorSource
from megainfer.models.qwen3_5.loading import load_qwen35_weights
from megainfer.models.qwen3_5.moe import Qwen35SparseMoeBlock
from megainfer.models.qwen3_5.mtp import Qwen35MultiTokenPredictor
from megainfer.models.qwen3_5.norms import OffsetRMSNorm, frozen_parameter
from megainfer.models.qwen3_5.tp import (
    Qwen35ShardGeometry,
    Qwen35TPSharder,
    noop_all_reduce,
)
from megainfer.models.qwen3_5.vision import Qwen35VisionTransformer
from megainfer.runtime.batch import ExecutionBatch
from megainfer.runtime.collectives import (
    CollectiveGroup,
    NOOP_COLLECTIVE,
    bind_all_reduce,
)
from megainfer.runtime.hybrid_cache import HybridCache


class Qwen35TextModel(nn.Module):
    def __init__(
        self,
        config: Qwen35TextConfig,
        *,
        device: tensorplay.device,
        dtype: tensorplay.dtype,
        kernel_bindings: KernelBindings,
        all_reduce: Callable[[tensorplay.Tensor], None] | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        reduce = noop_all_reduce if all_reduce is None else all_reduce
        self.embed_tokens = nn.Embedding(
            config.vocab_size,
            config.hidden_size,
            device=device,
            dtype=dtype,
        )
        self.embed_tokens.requires_grad_(False)
        self.rotary = MRoPE(config, device=device)
        self.layers = nn.ModuleList(
            [
                Qwen35DecoderLayer(
                    config,
                    layer_index=layer_index,
                    rotary=self.rotary,
                    device=device,
                    dtype=dtype,
                    kernel_bindings=kernel_bindings,
                    all_reduce=reduce,
                )
                for layer_index in range(config.num_hidden_layers)
            ]
        )
        self.norm = OffsetRMSNorm(
            config.hidden_size,
            config.rms_norm_eps,
            device=device,
            dtype=dtype,
            kernel_bindings=kernel_bindings,
        )

    def forward(
        self,
        batch: ExecutionBatch,
        cache: HybridCache,
    ) -> tensorplay.Tensor:
        hidden_states = (
            self.embed_tokens(batch.input_ids)
            if batch.input_embeddings is None
            else batch.input_embeddings
        )
        positions = (
            batch.positions
            if batch.mrope_positions is None
            else batch.mrope_positions
        )
        position_embeddings = self.rotary(
            positions,
            dtype=hidden_states.dtype,
        )
        residual: tensorplay.Tensor | None = None
        for layer in self.layers:
            hidden_states, residual = layer.forward_with_residual(
                hidden_states,
                residual,
                batch=batch,
                cache=cache,
                position_embeddings=position_embeddings,
            )
        if residual is None:
            raise RuntimeError("Qwen3.5 text model has no decoder layers")
        hidden_states, _ = self.norm.with_residual(
            hidden_states,
            residual,
        )
        return hidden_states


class Qwen35Model(nn.Module):
    def __init__(
        self,
        config: Qwen35Config,
        *,
        device: tensorplay.device,
        dtype: tensorplay.dtype,
        kernel_bindings: KernelBindings,
        all_reduce: Callable[[tensorplay.Tensor], None] | None = None,
    ) -> None:
        super().__init__()
        self.visual = Qwen35VisionTransformer(
            config.vision_config,
            device=device,
            dtype=dtype,
        )
        self.language_model = Qwen35TextModel(
            config.text_config,
            device=device,
            dtype=dtype,
            kernel_bindings=kernel_bindings,
            all_reduce=all_reduce,
        )


class Qwen35ForConditionalGeneration(MTPTargetMixin, nn.Module):
    """Native Qwen3.5 image-text generation model; no Transformers runtime."""

    uses_mrope = True

    def __init__(
        self,
        config: Qwen35Config,
        *,
        device: tensorplay.device | str,
        dtype: tensorplay.dtype,
        kernel_policy: KernelPolicy,
        kernel_bindings: KernelBindings | None = None,
        enable_mtp: bool = False,
        tp_size: int = 1,
        tp_rank: int = 0,
        collective: CollectiveGroup | None = None,
    ) -> None:
        super().__init__()
        if enable_mtp and config.text_config.is_moe:
            raise NotImplementedError(
                "native MTP is available only for dense Qwen3.5 checkpoints"
            )
        if tp_size < 1 or not 0 <= tp_rank < tp_size:
            raise ValueError("invalid tensor-parallel rank or size")
        if tp_size > 1:
            if config.text_config.is_moe:
                raise NotImplementedError(
                    "TP>1 is not supported for Qwen3.5-MoE checkpoints"
                )
            if enable_mtp:
                raise NotImplementedError(
                    "TP>1 is not supported with Qwen3.5 MTP"
                )
        self.full_config = config
        text_config = config.text_config
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self._collective = (
            collective if collective is not None else NOOP_COLLECTIVE
        )
        self._all_reduce = bind_all_reduce(self._collective)
        self._sharder = Qwen35TPSharder(
            Qwen35ShardGeometry(
                hidden_size=text_config.hidden_size,
                num_attention_heads=text_config.num_attention_heads,
                num_key_value_heads=text_config.num_key_value_heads,
                head_dim=text_config.head_dim,
                intermediate_size=text_config.intermediate_size,
                linear_num_key_heads=text_config.linear_num_key_heads,
                linear_key_head_dim=text_config.linear_key_head_dim,
                linear_num_value_heads=text_config.linear_num_value_heads,
                linear_value_head_dim=text_config.linear_value_head_dim,
                vocab_size=config.vocab_size,
            ),
            tp_size,
            tp_rank,
            shard_lm_head=not config.tie_word_embeddings,
        )
        if tp_size > 1:
            text_config = replace(
                text_config,
                num_attention_heads=text_config.num_attention_heads // tp_size,
                num_key_value_heads=(
                    text_config.num_key_value_heads // tp_size
                ),
                intermediate_size=text_config.intermediate_size // tp_size,
                linear_num_key_heads=(
                    text_config.linear_num_key_heads // tp_size
                ),
                linear_num_value_heads=(
                    text_config.linear_num_value_heads // tp_size
                ),
            )
            config = replace(config, text_config=text_config)
        self.config = config
        self.device = tensorplay.device(device)
        self.dtype = dtype
        self.kernel_policy = kernel_policy
        self.cache_num_kv_heads = text_config.num_key_value_heads
        self.cache_head_dim = text_config.head_dim
        self.cache_gdn_num_key_heads = text_config.linear_num_key_heads
        self.cache_gdn_num_value_heads = text_config.linear_num_value_heads
        if kernel_bindings is None:
            kernel_bindings = bind_kernel_plan(
                kernel_policy,
                device=self.device,
                dtype=dtype,
                model_type=config.model_type,
            )
        self.kernel_bindings = kernel_bindings
        self.model = Qwen35Model(
            config,
            device=self.device,
            dtype=dtype,
            kernel_bindings=kernel_bindings,
            all_reduce=self._all_reduce,
        )
        self.mtp = (
            Qwen35MultiTokenPredictor(
                config.text_config,
                embed_tokens=self.model.language_model.embed_tokens,
                rotary=self.model.language_model.rotary,
                device=self.device,
                dtype=dtype,
                kernel_bindings=kernel_bindings,
            )
            if enable_mtp
            else None
        )
        self._init_mtp_state(dtype=dtype, device=self.device)
        self._shard_lm_head = tp_size > 1 and not config.tie_word_embeddings
        if config.tie_word_embeddings:
            self.register_parameter("lm_head_weight", None)
            self.lm_head_weight = None
        else:
            lm_head_rows = (
                config.vocab_size // tp_size
                if self._shard_lm_head
                else config.vocab_size
            )
            self.lm_head_weight = frozen_parameter(
                (lm_head_rows, config.text_config.hidden_size),
                device=self.device,
                dtype=dtype,
            )

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        *,
        device: tensorplay.device | str = "cuda",
        dtype: tensorplay.dtype = tensorplay.bfloat16,
        kernel_policy: KernelPolicy,
        kernel_bindings: KernelBindings | None = None,
        enable_mtp: bool = False,
        tp_size: int = 1,
        tp_rank: int = 0,
        collective: CollectiveGroup | None = None,
    ) -> tuple[Qwen35ForConditionalGeneration, WeightLoadReport]:
        config = Qwen35Config.from_path(model_path)
        model = cls(
            config,
            device=device,
            dtype=dtype,
            kernel_policy=kernel_policy,
            kernel_bindings=kernel_bindings,
            enable_mtp=enable_mtp,
            tp_size=tp_size,
            tp_rank=tp_rank,
            collective=collective,
        )
        report = load_qwen35_weights(model, model_path)
        model.eval()
        return model, report

    def load_weights(self, model_path: str | Path) -> WeightLoadReport:
        return load_qwen35_weights(self, model_path)

    def load_weight_tensors(
        self,
        tensors,
        *,
        partial: bool = False,
    ) -> WeightLoadReport:
        return load_qwen35_weights(
            self,
            source=TensorSource(tensors),
            partial=partial,
        )

    def forward(
        self,
        batch: ExecutionBatch,
        cache: HybridCache,
    ) -> tensorplay.Tensor:
        hidden_states = self.forward_hidden(batch, cache)
        self._capture_mtp_hidden(hidden_states)
        return self.compute_logits(hidden_states, batch)

    def forward_hidden(
        self,
        batch: ExecutionBatch,
        cache: HybridCache,
    ) -> tensorplay.Tensor:
        return self.model.language_model(batch, cache)

    def lm_head(self) -> tensorplay.Tensor:
        lm_head = (
            self.model.language_model.embed_tokens.weight
            if self.config.tie_word_embeddings
            else self.lm_head_weight
        )
        assert lm_head is not None
        return lm_head

    def compute_logits(
        self,
        hidden_states: tensorplay.Tensor,
        batch: ExecutionBatch,
    ) -> tensorplay.Tensor:
        lm_head = self.lm_head()
        if batch.all_decode:
            logits = F.linear(hidden_states, lm_head)
            if self._shard_lm_head:
                self._all_reduce(logits)
            return logits
        indices = batch.sample_indices.clamp_min(0).long()
        logits = F.linear(hidden_states.index_select(0, indices), lm_head)
        if self._shard_lm_head:
            self._all_reduce(logits)
        return tensorplay.where(
            (batch.sample_indices >= 0)[:, None],
            logits,
            0,
        )

    def encode_images(
        self,
        pixel_values: tensorplay.Tensor,
        grid_thw: tensorplay.Tensor,
    ) -> tensorplay.Tensor:
        return self.model.visual(pixel_values, grid_thw)

    def input_embeddings(self, input_ids: tensorplay.Tensor) -> tensorplay.Tensor:
        return self.model.language_model.embed_tokens(input_ids)

    def merge_image_embeddings(
        self,
        input_ids: tensorplay.Tensor,
        image_embeddings: tensorplay.Tensor,
    ) -> tensorplay.Tensor:
        mask = input_ids == self.config.image_token_id
        if int(mask.sum().item()) != image_embeddings.shape[0]:
            raise ValueError(
                "image placeholder count differs from vision features"
            )
        embeddings = self.input_embeddings(input_ids)
        embeddings[mask] = image_embeddings.to(embeddings.dtype)
        return embeddings

    def _moe_layers(self) -> list[Qwen35SparseMoeBlock]:
        return [
            layer.mlp
            for layer in self.model.language_model.layers
            if isinstance(layer.mlp, Qwen35SparseMoeBlock)
        ]

    def configure_moe_workspace(self, max_batched_tokens: int) -> int:
        if max_batched_tokens <= 0:
            raise ValueError("workspace token budget must be positive")
        moe_layers = self._moe_layers()
        if not self.kernel_policy.use_triton or not moe_layers:
            return 0
        first = moe_layers[0]
        geometry = (
            first.gate_up_weight.shape[0],
            first.gate_up_weight.shape[2],
            first.gate_up_weight.shape[1] // 2,
        )
        if any(
            (
                mlp.gate_up_weight.shape[0],
                mlp.gate_up_weight.shape[2],
                mlp.gate_up_weight.shape[1] // 2,
            )
            != geometry
            for mlp in moe_layers
        ):
            raise ValueError(
                "shared MoE workspace requires one expert geometry"
            )
        num_experts, hidden_size, intermediate_size = geometry
        workspace = GroupedMoEWorkspace.allocate(
            max_tokens=max_batched_tokens,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            dtype=first.gate_up_weight.dtype,
            device=first.gate_up_weight.device,
            max_top_k=max(mlp.top_k for mlp in moe_layers),
        )
        for mlp in moe_layers:
            mlp.workspace = workspace
        return workspace.nbytes

    @tensorplay.inference_mode()
    def warmup_prefill_kernels(
        self,
        *,
        max_batched_tokens: int,
    ) -> tuple[int, ...]:
        if max_batched_tokens <= 0:
            raise ValueError("warmup token budget must be positive")
        moe_layers = self._moe_layers()
        if not self.kernel_policy.use_triton or not moe_layers:
            return ()
        grouped_min = self.kernel_policy.grouped_moe_min_tokens
        if grouped_min > max_batched_tokens:
            return ()
        token_counts = [max(grouped_min, min(64, max_batched_tokens))]
        large_count = max(512, grouped_min)
        if large_count <= max_batched_tokens:
            token_counts.append(large_count)
        warmed_geometries: set[tuple[int, int, int, int, object]] = set()
        for mlp in moe_layers:
            geometry = (
                mlp.gate_up_weight.shape[0],
                mlp.gate_up_weight.shape[2],
                mlp.gate_up_weight.shape[1] // 2,
                mlp.top_k,
                mlp.gate_up_weight.dtype,
            )
            if geometry in warmed_geometries:
                continue
            warmed_geometries.add(geometry)
            hidden_size = mlp.gate_up_weight.shape[2]
            for token_count in token_counts:
                hidden_states = tensorplay.zeros(
                    (token_count, hidden_size),
                    dtype=mlp.gate_up_weight.dtype,
                    device=mlp.gate_up_weight.device,
                )
                mlp(hidden_states, decode=False)
        return tuple(token_counts)
