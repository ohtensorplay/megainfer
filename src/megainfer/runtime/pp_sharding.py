# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Pipeline-parallel layer sharding and single-graph stage execution.

Built as a thin orchestration layer on top of Layer 0 ``tensorplay.distributed``
(``ProcessGroupTB`` on Apple Silicon, NCCL on CUDA, Gloo on CPU):

1. :class:`PPWeightSharder`: filters checkpoint parameters per pipeline stage so
   each node keeps only its assigned ``[layer_start, layer_end)`` layers,
   embedding only on stage 0, and final norm + LM head only on the last stage.
2. :class:`PipelineStageGraphRunner`: captures ALL layers of a pipeline stage
   into ONE reusable pre-encoded Metal 4 ``tp.accelerator.Graph`` (zero
   per-token graph rebuild), transfers hidden states with zero-metadata
   fixed-shape P2P (``send_activation`` / ``recv_activation_into``), and
   broadcasts ONLY the 8-byte sampled token id from the last stage back to
   stage 0 (avoiding redundant full-hidden-state gathers and redundant LM head
   projection on non-final stages).
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import time
from typing import Any, Callable, Mapping

import tensorplay as tp

from megainfer.runtime.mac_cluster import MacClusterCollectiveGroup, MacClusterError


_LAYER_IDX_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.")
_EMBED_RE = re.compile(r"(?:^|\.)(?:embed_tokens|wte|word_embeddings)\.")
_FINAL_NORM_RE = re.compile(r"^(?:model\.|transformer\.)?(?:norm|ln_f)\.")
_LM_HEAD_RE = re.compile(r"^(?:lm_head|output)\.")


@dataclass(frozen=True, slots=True)
class PPStageConfig:
    """Layer slice and boundary flags for one pipeline stage."""

    stage_rank: int
    pp_size: int
    layer_start: int
    layer_end: int
    total_layers: int

    def __post_init__(self) -> None:
        if self.pp_size <= 0:
            raise MacClusterError("pp_size must be positive")
        if not 0 <= self.stage_rank < self.pp_size:
            raise MacClusterError("stage_rank out of range")
        if not 0 <= self.layer_start < self.layer_end <= self.total_layers:
            raise MacClusterError(
                f"invalid layer range [{self.layer_start}, {self.layer_end}) "
                f"for total_layers={self.total_layers}"
            )

    @property
    def num_layers(self) -> int:
        return self.layer_end - self.layer_start

    @property
    def is_first_stage(self) -> bool:
        return self.stage_rank == 0

    @property
    def is_last_stage(self) -> bool:
        return self.stage_rank == self.pp_size - 1

    @property
    def prev_rank(self) -> int | None:
        return None if self.is_first_stage else self.stage_rank - 1

    @property
    def next_rank(self) -> int | None:
        return None if self.is_last_stage else self.stage_rank + 1


class PPWeightSharder:
    """Filter and remap checkpoint weights for one pipeline stage."""

    def __init__(self, stage: PPStageConfig) -> None:
        self.stage = stage

    def owns_parameter(self, name: str) -> bool:
        if self.stage.pp_size == 1:
            return True
        m = _LAYER_IDX_RE.search(name)
        if m is not None:
            layer_idx = int(m.group(1))
            return self.stage.layer_start <= layer_idx < self.stage.layer_end
        if _EMBED_RE.search(name):
            # Keep embed_tokens on stage 0 (and on last stage only when tied).
            return self.stage.is_first_stage
        if _FINAL_NORM_RE.search(name) or _LM_HEAD_RE.search(name):
            return self.stage.is_last_stage
        return True

    def local_layer_index(self, global_layer_idx: int) -> int:
        if not self.stage.layer_start <= global_layer_idx < self.stage.layer_end:
            raise MacClusterError(
                f"layer {global_layer_idx} does not belong to stage {self.stage.stage_rank}"
            )
        return global_layer_idx - self.stage.layer_start

    def filter_state_dict(
        self,
        weights: Mapping[str, tp.Tensor],
        *,
        tied_lm_head: bool = False,
    ) -> dict[str, tp.Tensor]:
        """Keep only weights needed by this stage, re-indexing local layers to 0..L-1."""
        out: dict[str, tp.Tensor] = {}
        for name, tensor in weights.items():
            if tied_lm_head and _EMBED_RE.search(name) and self.stage.is_last_stage:
                out[name] = tensor
            if not self.owns_parameter(name):
                continue
            m = _LAYER_IDX_RE.search(name)
            if m is not None:
                local_idx = self.local_layer_index(int(m.group(1)))
                start, end = m.span(1)
                remapped = name[:start] + str(local_idx) + name[end:]
                out[remapped] = tensor
            else:
                out[name] = tensor
        return out


@dataclass(slots=True)
class PipelineStageStats:
    decode_steps: int = 0
    prefill_calls: int = 0
    total_compute_ns: int = 0
    total_comm_ns: int = 0
    graph_captured: bool = False
    uses_metal4_replay: bool = False
    uses_preencoded_metal4: bool = False


class PipelineStageGraphRunner:
    """Single-graph Metal 4 decode runner + zero-metadata P2P relay for one PP stage.

    Stage 0:
      ``input_token (int64 [1]) -> [Graph: embed + layers 0..k-1] -> send_activation -> recv 8B next_token``
    Middle stage ``r``:
      ``recv_activation_into(static_in) -> [Graph: layers a..b-1] -> send_activation -> recv 8B next_token``
    Last stage ``W - 1``:
      ``recv_activation_into(static_in) -> [Graph: layers c..L-1 + norm + lm_head + argmax] -> broadcast 8B next_token``
    """

    def __init__(
        self,
        *,
        stage: PPStageConfig,
        collective: MacClusterCollectiveGroup,
        stage_forward_fn: Callable[[tp.Tensor], tp.Tensor],
        sample_input: tp.Tensor,
        capture: bool = True,
        activation_tag: int = 10,
        token_tag: int = 20,
    ) -> None:
        self.stage = stage
        self.collective = collective
        self._forward_fn = stage_forward_fn
        self._device = sample_input.device
        self._activation_tag = int(activation_tag)
        self._token_tag = int(token_tag)
        self._static_in = sample_input.clone().contiguous()
        self._static_out: tp.Tensor | None = None
        self._graph: Any = None
        self._token_buf = tp.zeros((1,), dtype=tp.int64, device="cpu")
        self.stats = PipelineStageStats()

        if capture and tp.accelerator.is_graph_supported(self._device):
            self._capture_stage_graph()

    @property
    def is_captured(self) -> bool:
        return self._graph is not None

    def _capture_stage_graph(self) -> None:
        from megainfer.runtime.graphs import (
            _create_capture_stream,
            _stream_ctx,
            _sync_stream,
            _wait_stream,
        )

        capture_stream, current_stream = _create_capture_stream(self._device)
        pool = tp.accelerator.graph_pool_handle(self._device)
        with _stream_ctx(self._device, capture_stream), tp.inference_mode():
            for _ in range(2):
                _ = self._forward_fn(self._static_in)
        _sync_stream(self._device, capture_stream)
        _wait_stream(current_stream, capture_stream)

        g = tp.accelerator.Graph(device=self._device)
        with tp.accelerator.graph(g, pool=pool, stream=capture_stream), tp.inference_mode():
            out = self._forward_fn(self._static_in)
        with _stream_ctx(self._device, capture_stream):
            g.replay()
        _sync_stream(self._device, capture_stream)

        self._graph = g
        self._static_out = out
        self.stats.graph_captured = True
        m4_fn = getattr(g, "uses_metal4_replay", None)
        pre_fn = getattr(g, "uses_preencoded_metal4", None)
        self.stats.uses_metal4_replay = bool(callable(m4_fn) and m4_fn())
        self.stats.uses_preencoded_metal4 = (
            bool(pre_fn()) if callable(pre_fn) else self.stats.uses_metal4_replay
        )

    @tp.inference_mode()
    def step_decode(self, token_id: int | None = None) -> int:
        """Execute one pipeline decode step across all stages and return next token id."""
        self.stats.decode_steps += 1
        st = self.stage

        if st.is_first_stage:
            if token_id is None:
                raise MacClusterError("stage 0 requires token_id for decode step")
            self._token_buf[0] = int(token_id)
            if self._static_in.dtype == tp.int64 and self._static_in.numel() == 1:
                self._static_in.copy_(self._token_buf.to(self._device).reshape(self._static_in.shape))
        else:
            tc0 = time.perf_counter_ns()
            self.collective.recv_activation_into(
                self._static_in, src=st.prev_rank, tag=self._activation_tag
            )
            self.stats.total_comm_ns += time.perf_counter_ns() - tc0

        t0 = time.perf_counter_ns()
        if self._graph is not None:
            self._graph.replay()
            assert self._static_out is not None
            out = self._static_out
        else:
            out = self._forward_fn(self._static_in)
        self.stats.total_compute_ns += time.perf_counter_ns() - t0

        tc1 = time.perf_counter_ns()
        if not st.is_last_stage:
            self.collective.send_activation(
                out, dst=st.next_rank, tag=self._activation_tag
            )
            self.collective.broadcast_tensor(self._token_buf, src=st.pp_size - 1)
        else:
            # Last stage writes only the 8-byte sampled token id and broadcasts it.
            self._token_buf.copy_(out.reshape(1).to(dtype=tp.int64, device="cpu"))
            self.collective.broadcast_tensor(self._token_buf, src=st.pp_size - 1)
        self.stats.total_comm_ns += time.perf_counter_ns() - tc1
        return int(self._token_buf[0].item())


__all__ = [
    "PPStageConfig",
    "PPWeightSharder",
    "PipelineStageGraphRunner",
    "PipelineStageStats",
]
