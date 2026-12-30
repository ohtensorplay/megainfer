from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any, Callable

import tensorplay

from megainfer.runtime.batch import BatchPhase, ExecutionBatch
from megainfer.runtime.cache import PagedKVCache
from megainfer.runtime.hybrid_cache import HybridCache


def _create_capture_stream(
    device: Any,
    priority: int = 0,
) -> tuple[Any, Any]:
    """Return ``(capture_stream, current_stream)`` for ``device``.

    Stream-based graph backends (CUDA, Ascend NPU ACLGraph, DCU, MetaX) capture
    on a dedicated non-default stream synchronized against the caller's current
    stream. Non-stream graph backends (e.g. Apple Silicon MPS Metal 4) capture
    directly on the active stream after synchronizing prior work.
    """
    dev = tensorplay.device(device)
    if dev.type == "cuda":
        capture_stream = tensorplay.cuda.Stream(
            device=dev,
            priority=priority,
        )
        current_stream = tensorplay.cuda.current_stream(dev)
        capture_stream.wait_stream(current_stream)
        return capture_stream, current_stream
    mod = getattr(tensorplay, dev.type, None)
    stream_cls = getattr(mod, "Stream", None) if mod is not None else None
    cur_stream_fn = getattr(mod, "current_stream", None) if mod is not None else None
    if callable(stream_cls) and callable(cur_stream_fn):
        try:
            capture_stream = stream_cls(device=dev)
        except TypeError:
            try:
                capture_stream = stream_cls(dev.index if dev.index is not None else 0)
            except (AttributeError, NotImplementedError, TypeError):
                capture_stream = None
        if capture_stream is not None:
            try:
                current_stream = cur_stream_fn(dev)
            except (AttributeError, NotImplementedError, TypeError):
                current_stream = None
            if current_stream is not None and hasattr(capture_stream, "wait_stream"):
                capture_stream.wait_stream(current_stream)
            elif dev.type != "cpu":
                sync = getattr(tensorplay.accelerator, "synchronize", None)
                if callable(sync):
                    sync(dev)
            return capture_stream, current_stream
    if dev.type != "cpu":
        sync = getattr(tensorplay.accelerator, "synchronize", None)
        if callable(sync):
            sync(dev)
    return None, None


def _stream_ctx(device: Any, stream: Any) -> Any:
    if stream is None:
        return nullcontext()
    dev = tensorplay.device(device)
    if dev.type == "cuda":
        return tensorplay.cuda.stream(stream)
    mod = getattr(tensorplay, dev.type, None)
    ctx_fn = getattr(mod, "stream", None)
    if callable(ctx_fn):
        return ctx_fn(stream)
    return nullcontext()


def _sync_stream(device: Any, stream: Any) -> None:
    if stream is not None and hasattr(stream, "synchronize"):
        stream.synchronize()
        return
    dev = tensorplay.device(device)
    if dev.type != "cpu":
        sync = getattr(tensorplay.accelerator, "synchronize", None)
        if callable(sync):
            sync(dev)


def _wait_stream(target: Any, source: Any) -> None:
    if (
        target is not None
        and source is not None
        and hasattr(target, "wait_stream")
    ):
        target.wait_stream(source)


def _relay_decode_batch_portable(
    source_input_ids: tensorplay.Tensor,
    source_positions: tensorplay.Tensor,
    source_slots: tensorplay.Tensor,
    source_block_tables: tensorplay.Tensor,
    source_sequence_lengths: tensorplay.Tensor,
    source_active: tensorplay.Tensor,
    target_input_ids: tensorplay.Tensor,
    target_positions: tensorplay.Tensor,
    target_slots: tensorplay.Tensor,
    target_block_tables: tensorplay.Tensor,
    target_sequence_lengths: tensorplay.Tensor,
    target_active: tensorplay.Tensor,
    source_gdn_state_indices: tensorplay.Tensor | None = None,
    source_mrope_positions: tensorplay.Tensor | None = None,
    target_gdn_state_indices: tensorplay.Tensor | None = None,
    target_mrope_positions: tensorplay.Tensor | None = None,
) -> None:
    active_rows = int(source_input_ids.numel())
    bucket_size = int(target_input_ids.numel())
    if active_rows > bucket_size:
        raise ValueError("decode relay source exceeds its graph bucket")
    target_input_ids[:active_rows].copy_(source_input_ids)
    target_positions[:active_rows].copy_(source_positions)
    target_slots[:active_rows].copy_(source_slots)
    cols = min(int(source_block_tables.shape[1]), int(target_block_tables.shape[1]))
    target_block_tables[:active_rows, :cols].copy_(source_block_tables[:, :cols])
    if cols < int(target_block_tables.shape[1]):
        target_block_tables[:active_rows, cols:].zero_()
    target_sequence_lengths[:active_rows].copy_(source_sequence_lengths)
    target_active[:active_rows].copy_(source_active)
    if active_rows < bucket_size:
        target_input_ids[active_rows:].zero_()
        target_positions[active_rows:].zero_()
        target_slots[active_rows:].zero_()
        target_block_tables[active_rows:].zero_()
        target_sequence_lengths[active_rows:].fill_(1)
        target_active[active_rows:].zero_()
    if (
        source_gdn_state_indices is not None
        and target_gdn_state_indices is not None
    ):
        target_gdn_state_indices[:active_rows].copy_(source_gdn_state_indices)
        if active_rows < bucket_size:
            target_gdn_state_indices[active_rows:].zero_()
    if (
        source_mrope_positions is not None
        and target_mrope_positions is not None
    ):
        target_mrope_positions[:, :active_rows].copy_(source_mrope_positions)
        if active_rows < bucket_size:
            target_mrope_positions[:, active_rows:].zero_()


def _advance_decode_state_portable(
    *,
    input_ids: tensorplay.Tensor,
    positions: tensorplay.Tensor,
    slot_mapping: tensorplay.Tensor,
    block_tables: tensorplay.Tensor,
    sequence_lengths: tensorplay.Tensor,
    token_active: tensorplay.Tensor,
    sampled: tensorplay.Tensor,
    record: tensorplay.Tensor,
    counter: tensorplay.Tensor,
    mrope_positions: tensorplay.Tensor | None,
    page_size: int,
) -> None:
    record_steps = int(record.shape[0])
    step = tensorplay.clamp(counter.long(), 0, record_steps - 1)
    record.index_copy_(0, step, sampled.unsqueeze(0))
    counter.add_(1)
    next_position = positions + 1
    max_blocks = int(block_tables.shape[1])
    block = tensorplay.clamp(next_position // page_size, 0, max_blocks - 1).long()
    pages = block_tables.gather(1, block.unsqueeze(1)).squeeze(1).long()
    next_slots = tensorplay.clamp(pages, min=0) * page_size + (next_position % page_size)
    input_ids.copy_(tensorplay.where(token_active, sampled, input_ids))
    positions.copy_(tensorplay.where(token_active, next_position, positions))
    slot_mapping.copy_(tensorplay.where(token_active, next_slots, slot_mapping))
    sequence_lengths.copy_(
        tensorplay.where(token_active, sequence_lengths + 1, sequence_lengths)
    )
    if mrope_positions is not None:
        mrope_positions.copy_(
            tensorplay.where(
                token_active.unsqueeze(0),
                mrope_positions + 1,
                mrope_positions,
            )
        )


def _relay_speculative_chain_portable(
    source_input_ids: tensorplay.Tensor,
    source_positions: tensorplay.Tensor,
    source_slots: tensorplay.Tensor,
    source_blocks: tensorplay.Tensor,
    target_input_ids: tensorplay.Tensor,
    target_positions: tensorplay.Tensor,
    target_slots: tensorplay.Tensor,
    target_blocks: tensorplay.Tensor,
    target_sequence_lengths: tensorplay.Tensor,
    *,
    source_mrope: tensorplay.Tensor | None = None,
    target_mrope: tensorplay.Tensor | None = None,
) -> None:
    target_input_ids.copy_(source_input_ids)
    target_positions.copy_(source_positions)
    target_slots.copy_(source_slots)
    target_blocks.copy_(source_blocks)
    target_sequence_lengths.copy_(source_positions.to(target_sequence_lengths.dtype))
    target_sequence_lengths.add_(1)
    if source_mrope is not None and target_mrope is not None:
        target_mrope.copy_(source_mrope)


def _relay_decode_batch(*args: Any, **kwargs: Any) -> Any:
    source = args[0] if args else kwargs.get("source_input_ids")
    if source is not None and getattr(source, "is_cuda", False):
        from megainfer.kernels.decode_relay import relay_decode_batch

        return relay_decode_batch(*args, **kwargs)
    return _relay_decode_batch_portable(*args, **kwargs)


def _advance_decode_state(*args: Any, **kwargs: Any) -> Any:
    source = kwargs.get("input_ids") if kwargs else (args[0] if args else None)
    if source is not None and getattr(source, "is_cuda", False):
        from megainfer.kernels.decode_relay import advance_decode_state

        return advance_decode_state(*args, **kwargs)
    return _advance_decode_state_portable(*args, **kwargs)


def _relay_speculative_chain(*args: Any, **kwargs: Any) -> Any:
    source = args[0] if args else kwargs.get("source_input_ids")
    if source is not None and getattr(source, "is_cuda", False):
        from megainfer.kernels.speculative_relay import relay_speculative_chain

        return relay_speculative_chain(*args, **kwargs)
    return _relay_speculative_chain_portable(*args, **kwargs)


def _device_memory_allocated(device: Any) -> int:
    dev = tensorplay.device(device)
    mod = getattr(tensorplay, dev.type, None)
    fn = getattr(mod, "memory_allocated", None)
    if callable(fn):
        try:
            return int(fn(dev))
        except Exception:  # noqa: BLE001
            return 0
    return 0


@contextmanager
def _capture_mode(model: Any):
    """Signal the model that a CUDA graph capture is in progress.

    Models whose hot path needs host synchronization (e.g. data-dependent
    MoE dispatch) switch to a capture-safe equivalent for the duration.
    """

    set_active = getattr(model, "set_capture_active", None)
    if set_active is not None:
        set_active(True)
    try:
        yield
    finally:
        if set_active is not None:
            set_active(False)


class CUDAGraphError(RuntimeError):
    """Raised when a requested production graph bucket cannot be captured."""


@dataclass(slots=True)
class GraphReplayMetrics:
    captures: int = 0
    greedy_captures: int = 0
    speculative_captures: int = 0
    replays: int = 0
    model_replays: int = 0
    greedy_replays: int = 0
    speculative_replays: int = 0
    greedy_loop_steps: int = 0
    eager_fallbacks: int = 0
    # Capture health (USE "errors" signal).
    capture_failures: int = 0
    capture_capable: int = 0


@dataclass(slots=True)
class _GraphBucket:
    size: int
    batch: ExecutionBatch
    model_graph: Any
    logits: tensorplay.Tensor
    model_input_embeddings: tensorplay.Tensor | None
    model_hidden_states: tensorplay.Tensor | None
    greedy_graph: Any
    sampled: tensorplay.Tensor
    greedy_input_embeddings: tensorplay.Tensor | None
    greedy_hidden_states: tensorplay.Tensor | None
    # Optional device-side self-loop: model -> argmax -> advance static inputs.
    loop_graph: Any | None = None
    loop_record: tensorplay.Tensor | None = None
    loop_counter: tensorplay.Tensor | None = None


@dataclass(slots=True)
class _SpeculativeGraphBucket:
    length: int
    input_ids: tensorplay.Tensor
    positions: tensorplay.Tensor
    slot_mapping: tensorplay.Tensor
    block_tables: tensorplay.Tensor
    sequence_lengths: tensorplay.Tensor
    gdn_state_indices: tensorplay.Tensor | None
    mrope_positions: tensorplay.Tensor | None
    batches: tuple[ExecutionBatch, ...]
    graph: Any
    sampled: tensorplay.Tensor
    target_hidden_states: tensorplay.Tensor | None


@dataclass(slots=True)
class _MTPUpdateGraphBucket:
    length: int
    batch: ExecutionBatch
    target_hidden_states: tensorplay.Tensor
    graph: Any
    sampled: tensorplay.Tensor


class MTPUpdateGraphRunner:
    """Captured one- and two-token native MTP cache updates."""

    def __init__(
        self,
        predictor: Any,
        lm_head_weight: tensorplay.Tensor,
        cache: PagedKVCache,
        *,
        max_blocks_per_sequence: int,
        page_size: int,
        hidden_size: int,
        dtype: tensorplay.dtype,
        stream_priority: int = 0,
        strict: bool = True,
    ) -> None:
        self.predictor = predictor
        self.lm_head_weight = lm_head_weight
        self.cache = cache
        self.max_blocks_per_sequence = max_blocks_per_sequence
        self.page_size = page_size
        self.device = cache.device
        self.hidden_size = hidden_size
        self.dtype = dtype
        self.stream_priority = int(stream_priority)
        self.strict = strict
        self.replays = 0
        allocated_before = _device_memory_allocated(self.device)
        self._buckets: dict[int, _MTPUpdateGraphBucket] = {}
        self._capture((1, 2))
        self.memory_bytes = max(
            0,
            _device_memory_allocated(self.device) - allocated_before,
        )

    def run(
        self,
        batch: ExecutionBatch,
        target_hidden_states: tensorplay.Tensor,
    ) -> tensorplay.Tensor:
        try:
            bucket = self._buckets[batch.num_tokens]
        except KeyError as exc:
            raise CUDAGraphError(
                "no MTP update graph for the requested token count"
            ) from exc
        if batch.num_tokens == 1:
            _relay_decode_batch(
                batch.input_ids,
                batch.positions,
                batch.slot_mapping,
                batch.block_tables,
                batch.sequence_lengths,
                batch.token_active,
                bucket.batch.input_ids,
                bucket.batch.positions,
                bucket.batch.slot_mapping,
                bucket.batch.block_tables,
                bucket.batch.sequence_lengths,
                bucket.batch.token_active,
                None,
                None,
                None,
                None,
            )
        else:
            bucket.batch.input_ids.copy_(batch.input_ids)
            bucket.batch.positions.copy_(batch.positions)
            bucket.batch.slot_mapping.copy_(batch.slot_mapping)
            bucket.batch.block_tables.copy_(batch.block_tables)
            bucket.batch.sequence_lengths.copy_(batch.sequence_lengths)
        bucket.target_hidden_states.copy_(target_hidden_states)
        bucket.graph.replay()
        self.replays += 1
        return bucket.sampled

    def _capture(self, lengths: tuple[int, ...]) -> None:
        capture_stream, current_stream = _create_capture_stream(
            self.device,
            priority=self.stream_priority,
        )
        shared_pool = tensorplay.accelerator.graph_pool_handle(self.device)
        for length in lengths:
            positions = tensorplay.arange(
                length,
                dtype=tensorplay.int64,
                device=self.device,
            )
            query_starts = tensorplay.tensor(
                (0, length),
                dtype=tensorplay.int32,
                device=self.device,
            )
            phase = (
                BatchPhase.DECODE
                if length == 1
                else BatchPhase.PREFILL
            )
            batch = ExecutionBatch(
                input_ids=tensorplay.zeros(
                    length,
                    dtype=tensorplay.int64,
                    device=self.device,
                ),
                positions=positions,
                slot_mapping=positions.clone(),
                block_tables=tensorplay.zeros(
                    (1, self.max_blocks_per_sequence),
                    dtype=tensorplay.int32,
                    device=self.device,
                ),
                sequence_lengths=tensorplay.tensor(
                    (length,),
                    dtype=tensorplay.int32,
                    device=self.device,
                ),
                token_active=tensorplay.ones(
                    length,
                    dtype=tensorplay.bool,
                    device=self.device,
                ),
                query_start_loc=(0, length),
                query_lengths=(length,),
                context_lengths=(0,),
                phases=(phase,),
                sample_indices=tensorplay.tensor(
                    (length - 1,),
                    dtype=tensorplay.int64,
                    device=self.device,
                ),
                page_size=self.page_size,
                query_start_loc_device=query_starts,
                validate_contract=False,
            )
            target_hidden_states = tensorplay.zeros(
                (length, self.hidden_size),
                dtype=self.dtype,
                device=self.device,
            )

            def run_update() -> tensorplay.Tensor:
                hidden_states = self.predictor(
                    batch,
                    target_hidden_states,
                    self.cache,
                )
                logits = self.predictor.compute_logits(
                    hidden_states,
                    self.lm_head_weight,
                )
                return tensorplay.argmax(logits, dim=-1)

            try:
                with _stream_ctx(self.device, capture_stream), tensorplay.inference_mode():
                    for _ in range(2):
                        sampled = run_update()
                _sync_stream(self.device, capture_stream)
                _wait_stream(current_stream, capture_stream)
                graph = tensorplay.accelerator.Graph(device=self.device)
                with _capture_mode(self.predictor), tensorplay.accelerator.graph(
                    graph,
                    pool=shared_pool,
                    stream=capture_stream,
                ), tensorplay.inference_mode():
                    sampled = run_update()
                with _stream_ctx(self.device, capture_stream):
                    graph.replay()
                _sync_stream(self.device, capture_stream)
            except Exception as exc:
                if self.strict:
                    raise CUDAGraphError(
                        f"failed to capture MTP update length {length}"
                    ) from exc
                continue
            self._buckets[length] = _MTPUpdateGraphBucket(
                length=length,
                batch=batch,
                target_hidden_states=target_hidden_states,
                graph=graph,
                sampled=sampled,
            )
        if len(self._buckets) != len(lengths):
            raise CUDAGraphError("not every MTP update graph was captured")


class DecodeGraphRunner:
    """Static-address CUDA Graph capture/replay for decode batch buckets."""

    def __init__(
        self,
        model: Any,
        cache: PagedKVCache | HybridCache,
        *,
        batch_sizes: tuple[int, ...],
        max_blocks_per_sequence: int,
        page_size: int,
        greedy_argmax: Callable[[tensorplay.Tensor], tensorplay.Tensor],
        speculative_lengths: tuple[int, ...] = (),
        stream_priority: int = 0,
        strict: bool = True,
        loop_steps: int = 1,
    ) -> None:
        if not tensorplay.accelerator.is_graph_supported(model.device):
            raise CUDAGraphError(
                f"Accelerator graph capture is not supported on device {model.device}"
            )
        normalized = tuple(sorted(set(batch_sizes)))
        if not normalized or any(size <= 0 for size in normalized):
            raise CUDAGraphError("graph batch buckets must be positive")
        self.model = model
        self.cache = cache
        self.max_blocks_per_sequence = max_blocks_per_sequence
        self.page_size = page_size
        self.greedy_argmax = greedy_argmax
        self.stream_priority = int(stream_priority)
        self.strict = strict
        # Chunked decode: how many replays a device-side self-loop may chain
        # before the host has to commit.  1 disables the loop entirely.
        self.loop_steps = max(1, int(loop_steps))
        self.hybrid_state = isinstance(cache, HybridCache)
        self.uses_mrope = bool(getattr(model, "uses_mrope", False))
        self.metrics = GraphReplayMetrics()
        allocated_before = _device_memory_allocated(model.device)
        self._buckets: dict[int, _GraphBucket] = {}
        self._speculative_buckets: dict[
            int,
            _SpeculativeGraphBucket,
        ] = {}
        self._last_features: tuple[tensorplay.Tensor, tensorplay.Tensor] | None = None
        shared_pool = tensorplay.accelerator.graph_pool_handle(model.device)
        # Models whose hot path needs data-dependent host dispatch (e.g.
        # grouped int4 MoE without a fused kernel) opt out of capture; decode
        # then runs eager instead of failing capture after loading weights.
        self.capture_capable = bool(getattr(model, "graph_capable", True))
        self.metrics.capture_capable = int(self.capture_capable)
        if self.capture_capable:
            self._capture(normalized, shared_pool)
            normalized_speculative = tuple(
                sorted(set(speculative_lengths))
            )
            if any(length < 2 or length > 32 for length in normalized_speculative):
                raise CUDAGraphError(
                    "speculative graph lengths must be in [2, 32]"
                )
            if normalized_speculative and getattr(
                getattr(self.model, "config", None), "model_type", None
            ) not in {"inkling2", "inkling2_loop"}:
                self._capture_speculative(
                    normalized_speculative,
                    shared_pool,
                )
            self._warm_relay()
        self.memory_bytes = max(
            0,
            _device_memory_allocated(model.device) - allocated_before,
        )

    @property
    def batch_sizes(self) -> tuple[int, ...]:
        return tuple(self._buckets)

    def can_replay(self, batch: ExecutionBatch) -> bool:
        return (
            batch.all_decode
            and any(size >= batch.num_sequences for size in self._buckets)
        )

    def bucket_size_for(self, batch: ExecutionBatch) -> int | None:
        if not batch.all_decode:
            return None
        return next(
            (size for size in self._buckets if size >= batch.num_sequences),
            None,
        )

    def run(self, batch: ExecutionBatch) -> tensorplay.Tensor:
        bucket, count = self._relay(batch)
        bucket.model_graph.replay()
        self._last_features = _graph_features(
            bucket.model_input_embeddings,
            bucket.model_hidden_states,
            count,
        )
        self.metrics.replays += 1
        self.metrics.model_replays += 1
        return bucket.logits[:count]

    def run_greedy(self, batch: ExecutionBatch) -> tensorplay.Tensor:
        """Replay one model-plus-greedy graph without a second host launch."""

        bucket, count = self._relay(batch)
        bucket.greedy_graph.replay()
        self._last_features = _graph_features(
            bucket.greedy_input_embeddings,
            bucket.greedy_hidden_states,
            count,
        )
        self.metrics.replays += 1
        self.metrics.greedy_replays += 1
        return bucket.sampled[:count]

    def loop_capacity_for(self, batch: ExecutionBatch) -> int:
        """Chunk length this bucket can chain without a host round trip."""

        if self.loop_steps <= 1 or self.hybrid_state:
            return 1
        bucket_size = self.bucket_size_for(batch)
        if bucket_size is None:
            return 1
        bucket = self._buckets[bucket_size]
        if bucket.loop_graph is None or bucket.loop_record is None:
            return 1
        return min(self.loop_steps, int(bucket.loop_record.shape[0]))

    def run_greedy_loop(
        self,
        batch: ExecutionBatch,
        steps: int,
    ) -> tensorplay.Tensor:
        """Replay ``steps`` chained decode iterations and return their tokens.

        The graph folds each argmax back into its own static inputs, so the
        whole chunk is one host launch.  The returned tensor is
        ``[steps, live_rows]`` in replay order.
        """

        bucket, count = self._relay(batch)
        if (
            bucket.loop_graph is None
            or bucket.loop_record is None
            or bucket.loop_counter is None
        ):
            raise CUDAGraphError("decode bucket has no self-loop graph")
        capacity = int(bucket.loop_record.shape[0])
        if steps < 1 or steps > capacity:
            raise CUDAGraphError(
                f"decode self-loop chunk {steps} exceeds capacity {capacity}"
            )
        bucket.loop_counter.zero_()
        for _ in range(steps):
            bucket.loop_graph.replay()
        self.metrics.replays += steps
        self.metrics.greedy_replays += steps
        self.metrics.greedy_loop_steps += steps
        return bucket.loop_record[:steps, :count]

    def last_features(self) -> tuple[tensorplay.Tensor, tensorplay.Tensor]:
        if self._last_features is None:
            raise CUDAGraphError("decode graph has not produced model features")
        return self._last_features

    @property
    def speculative_lengths(self) -> tuple[int, ...]:
        return tuple(self._speculative_buckets)

    def can_replay_speculative(self, batch: ExecutionBatch) -> bool:
        return (
            batch.is_speculative
            and batch.num_tokens in self._speculative_buckets
        )

    def run_speculative_greedy(
        self,
        batch: ExecutionBatch,
    ) -> tensorplay.Tensor:
        """Replay one captured chain of exact B1 decode forwards."""

        if not self.can_replay_speculative(batch):
            raise CUDAGraphError(
                "no exact speculative graph for the requested length"
            )
        bucket = self._speculative_buckets[batch.num_tokens]
        _relay_speculative_chain(
            batch.input_ids,
            batch.positions,
            batch.slot_mapping,
            batch.block_tables,
            bucket.input_ids,
            bucket.positions,
            bucket.slot_mapping,
            bucket.block_tables,
            bucket.sequence_lengths,
            source_mrope=batch.mrope_positions,
            target_mrope=bucket.mrope_positions,
        )
        if self.hybrid_state:
            if (
                batch.gdn_state_indices is None
                or bucket.gdn_state_indices is None
            ):
                raise CUDAGraphError(
                    "hybrid speculative graph has no GDN state indices"
                )
            bucket.gdn_state_indices.copy_(batch.gdn_state_indices)
        bucket.graph.replay()
        self.metrics.replays += 1
        self.metrics.greedy_replays += 1
        self.metrics.speculative_replays += 1
        return bucket.sampled

    def speculative_hidden_states(
        self,
        length: int,
    ) -> tensorplay.Tensor | None:
        try:
            return self._speculative_buckets[length].target_hidden_states
        except KeyError as exc:
            raise CUDAGraphError(
                "no speculative graph for the requested hidden states"
            ) from exc

    def _relay(self, batch: ExecutionBatch) -> tuple[_GraphBucket, int]:
        if not batch.all_decode:
            raise CUDAGraphError("only decode batches can use graph replay")
        bucket_size = self.bucket_size_for(batch)
        if bucket_size is None:
            self.metrics.eager_fallbacks += 1
            raise CUDAGraphError(
                f"no graph bucket for batch size {batch.num_sequences}"
            )
        bucket = self._buckets[bucket_size]
        static = bucket.batch
        count = batch.num_sequences
        _relay_decode_batch(
            batch.input_ids,
            batch.positions,
            batch.slot_mapping,
            batch.block_tables,
            batch.sequence_lengths,
            batch.token_active,
            static.input_ids,
            static.positions,
            static.slot_mapping,
            static.block_tables,
            static.sequence_lengths,
            static.token_active,
            batch.gdn_state_indices if self.hybrid_state else None,
            batch.mrope_positions if self.uses_mrope else None,
            static.gdn_state_indices,
            static.mrope_positions,
        )
        if batch.state_slots is not None:
            static.state_slots[:count].copy_(batch.state_slots)
            if count < bucket_size:
                static.state_slots[count:].zero_()
        return bucket, count

    def _capture(
        self,
        batch_sizes: tuple[int, ...],
        shared_pool: Any,
    ) -> None:
        capture_stream, current_stream = _create_capture_stream(
            self.model.device,
            priority=self.stream_priority,
        )
        for batch_size in batch_sizes:
            static_batch = self._static_batch(batch_size)
            try:
                with _stream_ctx(self.model.device, capture_stream), tensorplay.inference_mode():
                    for _ in range(2):
                        self.model(static_batch, self.cache)
                _sync_stream(self.model.device, capture_stream)
                _wait_stream(current_stream, capture_stream)
                model_graph = tensorplay.accelerator.Graph(device=self.model.device)
                with _capture_mode(self.model), tensorplay.accelerator.graph(
                    model_graph,
                    pool=shared_pool,
                    stream=capture_stream,
                ), tensorplay.inference_mode():
                    logits = self.model(static_batch, self.cache)
                    model_input_embeddings = getattr(
                        self.model,
                        "last_input_embeddings",
                        None,
                    )
                    model_hidden_states = getattr(
                        self.model,
                        "last_hidden_states",
                        None,
                    )
                with _stream_ctx(self.model.device, capture_stream), tensorplay.inference_mode():
                    model_graph.replay()
                    for _ in range(2):
                        greedy_logits = self.model(static_batch, self.cache)
                        self._greedy_sample(greedy_logits)
                _sync_stream(self.model.device, capture_stream)
                greedy_graph = tensorplay.accelerator.Graph(device=self.model.device)
                with _capture_mode(self.model), tensorplay.accelerator.graph(
                    greedy_graph,
                    pool=shared_pool,
                    stream=capture_stream,
                ), tensorplay.inference_mode():
                    greedy_logits = self.model(static_batch, self.cache)
                    sampled = self._greedy_sample(greedy_logits)
                    greedy_input_embeddings = getattr(
                        self.model,
                        "last_input_embeddings",
                        None,
                    )
                    greedy_hidden_states = getattr(
                        self.model,
                        "last_hidden_states",
                        None,
                    )
                with _stream_ctx(self.model.device, capture_stream):
                    greedy_graph.replay()
                _sync_stream(self.model.device, capture_stream)
                loop_graph = None
                loop_record = None
                loop_counter = None
                if self.loop_steps > 1 and not self.hybrid_state:
                    loop_record = tensorplay.zeros(
                        (self.loop_steps, batch_size),
                        dtype=tensorplay.long,
                        device=self.model.device,
                    )
                    loop_counter = tensorplay.zeros(
                        1,
                        dtype=tensorplay.int32,
                        device=self.model.device,
                    )
                    warm_sampled = tensorplay.zeros(
                        batch_size,
                        dtype=tensorplay.long,
                        device=self.model.device,
                    )
                    with _stream_ctx(self.model.device, capture_stream):
                        _advance_decode_state(
                            input_ids=static_batch.input_ids,
                            positions=static_batch.positions,
                            slot_mapping=static_batch.slot_mapping,
                            block_tables=static_batch.block_tables,
                            sequence_lengths=static_batch.sequence_lengths,
                            token_active=static_batch.token_active,
                            sampled=warm_sampled,
                            record=loop_record,
                            counter=loop_counter,
                            mrope_positions=(
                                static_batch.mrope_positions
                                if self.uses_mrope
                                else None
                            ),
                            page_size=self.page_size,
                        )
                    _sync_stream(self.model.device, capture_stream)
                    _wait_stream(current_stream, capture_stream)
                    loop_graph = tensorplay.accelerator.Graph(device=self.model.device)
                    with _capture_mode(self.model), tensorplay.accelerator.graph(
                        loop_graph,
                        pool=shared_pool,
                        stream=capture_stream,
                    ), tensorplay.inference_mode():
                        loop_logits = self.model(static_batch, self.cache)
                        loop_sampled = self._greedy_sample(loop_logits)
                        _advance_decode_state(
                            input_ids=static_batch.input_ids,
                            positions=static_batch.positions,
                            slot_mapping=static_batch.slot_mapping,
                            block_tables=static_batch.block_tables,
                            sequence_lengths=static_batch.sequence_lengths,
                            token_active=static_batch.token_active,
                            sampled=loop_sampled,
                            record=loop_record,
                            counter=loop_counter,
                            mrope_positions=(
                                static_batch.mrope_positions
                                if self.uses_mrope
                                else None
                            ),
                            page_size=self.page_size,
                        )
                    with _stream_ctx(self.model.device, capture_stream):
                        loop_graph.replay()
                    _sync_stream(self.model.device, capture_stream)
                    loop_counter.zero_()
            except Exception as exc:
                self.metrics.capture_failures += 1
                if self.strict:
                    raise CUDAGraphError(
                        f"failed to capture decode bucket {batch_size}"
                    ) from exc
                continue
            self._buckets[batch_size] = _GraphBucket(
                size=batch_size,
                batch=static_batch,
                model_graph=model_graph,
                logits=logits,
                model_input_embeddings=model_input_embeddings,
                model_hidden_states=model_hidden_states,
                greedy_graph=greedy_graph,
                sampled=sampled,
                greedy_input_embeddings=greedy_input_embeddings,
                greedy_hidden_states=greedy_hidden_states,
                loop_graph=loop_graph,
                loop_record=loop_record,
                loop_counter=loop_counter,
            )
            self.metrics.captures += 1
            self.metrics.greedy_captures += 1
        if not self._buckets:
            raise CUDAGraphError("no CUDA Graph decode bucket was captured")
    def _capture_speculative(
        self,
        lengths: tuple[int, ...],
        shared_pool: Any,
    ) -> None:
        """Capture each exact-decode chain as one host replay."""

        capture_stream, current_stream = _create_capture_stream(
            self.model.device,
            priority=self.stream_priority,
        )
        for length in lengths:
            device = self.model.device
            input_ids = tensorplay.zeros(
                length,
                dtype=tensorplay.int64,
                device=device,
            )
            positions = tensorplay.zeros_like(input_ids)
            slot_mapping = tensorplay.zeros_like(input_ids)
            block_tables = tensorplay.zeros(
                (1, self.max_blocks_per_sequence),
                dtype=tensorplay.int32,
                device=device,
            )
            sequence_lengths = tensorplay.ones(
                length,
                dtype=tensorplay.int32,
                device=device,
            )
            token_active = tensorplay.ones(
                length,
                dtype=tensorplay.bool,
                device=device,
            )
            sample_indices = tensorplay.zeros(
                length,
                dtype=tensorplay.int64,
                device=device,
            )
            mrope_positions = (
                tensorplay.zeros(
                    (3, length),
                    dtype=tensorplay.int64,
                    device=device,
                )
                if self.uses_mrope
                else None
            )
            gdn_state_indices = (
                tensorplay.zeros(
                    (1, 2),
                    dtype=tensorplay.int32,
                    device=device,
                )
                if self.hybrid_state
                else None
            )
            batches = tuple(
                ExecutionBatch(
                    input_ids=input_ids[index : index + 1],
                    positions=positions[index : index + 1],
                    slot_mapping=slot_mapping[index : index + 1],
                    block_tables=block_tables,
                    sequence_lengths=sequence_lengths[
                        index : index + 1
                    ],
                    token_active=token_active[index : index + 1],
                    query_start_loc=(0, 1),
                    query_lengths=(1,),
                    context_lengths=(index,),
                    phases=(BatchPhase.DECODE,),
                    sample_indices=sample_indices[index : index + 1],
                    page_size=self.page_size,
                    gdn_state_indices=gdn_state_indices,
                    mrope_positions=(
                        None
                        if mrope_positions is None
                        else mrope_positions[:, index : index + 1]
                    ),
                    validate_contract=False,
                )
                for index in range(length)
            )
            sampled = tensorplay.empty(
                length,
                dtype=tensorplay.int64,
                device=device,
            )
            target_hidden_states = (
                tensorplay.empty(
                    self.model.mtp_buffer_shape(length),
                    dtype=self.model.dtype,
                    device=device,
                )
                if getattr(self.model, "mtp", None) is not None
                else None
            )

            def run_chain() -> None:
                for index, decode_batch in enumerate(batches):
                    logits = self.model(decode_batch, self.cache)
                    if target_hidden_states is not None:
                        target_hidden_states[index].copy_(
                            self.model.last_hidden_states[0]
                        )
                    token = self._greedy_sample(logits)
                    sampled[index : index + 1].copy_(token)

            try:
                with _stream_ctx(self.model.device, capture_stream), tensorplay.inference_mode():
                    for _ in range(2):
                        run_chain()
                _sync_stream(self.model.device, capture_stream)
                _wait_stream(current_stream, capture_stream)
                graph = tensorplay.accelerator.Graph(device=self.model.device)
                with _capture_mode(self.model), tensorplay.accelerator.graph(
                    graph,
                    pool=shared_pool,
                    stream=capture_stream,
                ), tensorplay.inference_mode():
                    run_chain()
                with _stream_ctx(self.model.device, capture_stream):
                    graph.replay()
                _sync_stream(self.model.device, capture_stream)
            except Exception as exc:
                self.metrics.capture_failures += 1
                if self.strict:
                    raise CUDAGraphError(
                        "failed to capture speculative decode chain "
                        f"{length}"
                    ) from exc
                continue
            self._speculative_buckets[length] = _SpeculativeGraphBucket(
                length=length,
                input_ids=input_ids,
                positions=positions,
                slot_mapping=slot_mapping,
                block_tables=block_tables,
                sequence_lengths=sequence_lengths,
                gdn_state_indices=gdn_state_indices,
                mrope_positions=mrope_positions,
                batches=batches,
                graph=graph,
                sampled=sampled,
                target_hidden_states=target_hidden_states,
            )
            self.metrics.captures += 1
            self.metrics.greedy_captures += 1
            self.metrics.speculative_captures += 1
        if len(self._speculative_buckets) != len(lengths):
            raise CUDAGraphError(
                "not every speculative decode chain was captured"
            )

    def _warm_relay(self) -> None:
        """Compile the one metadata relay before the Replica becomes ready."""

        static = next(iter(self._buckets.values())).batch
        _relay_decode_batch(
            static.input_ids,
            static.positions,
            static.slot_mapping,
            static.block_tables,
            static.sequence_lengths,
            static.token_active,
            static.input_ids,
            static.positions,
            static.slot_mapping,
            static.block_tables,
            static.sequence_lengths,
            static.token_active,
            static.gdn_state_indices,
            static.mrope_positions,
            static.gdn_state_indices,
            static.mrope_positions,
        )
        for speculative in self._speculative_buckets.values():
            _relay_speculative_chain(
                speculative.input_ids,
                speculative.positions,
                speculative.slot_mapping,
                speculative.block_tables,
                speculative.input_ids,
                speculative.positions,
                speculative.slot_mapping,
                speculative.block_tables,
                speculative.sequence_lengths,
                source_mrope=speculative.mrope_positions,
                target_mrope=speculative.mrope_positions,
            )
            if speculative.gdn_state_indices is not None:
                speculative.gdn_state_indices.copy_(
                    speculative.gdn_state_indices
                )

    def _greedy_sample(self, logits: tensorplay.Tensor) -> tensorplay.Tensor:
        if logits.shape[0] == 1:
            return tensorplay.argmax(logits, dim=-1)
        return self.greedy_argmax(logits)

    def _static_batch(self, batch_size: int) -> ExecutionBatch:
        device = self.model.device
        return ExecutionBatch(
            input_ids=tensorplay.zeros(
                batch_size,
                dtype=tensorplay.long,
                device=device,
            ),
            positions=tensorplay.zeros(
                batch_size,
                dtype=tensorplay.long,
                device=device,
            ),
            slot_mapping=tensorplay.zeros(
                batch_size,
                dtype=tensorplay.long,
                device=device,
            ),
            block_tables=tensorplay.zeros(
                (batch_size, self.max_blocks_per_sequence),
                dtype=tensorplay.int32,
                device=device,
            ),
            sequence_lengths=tensorplay.ones(
                batch_size,
                dtype=tensorplay.int32,
                device=device,
            ),
            token_active=tensorplay.zeros(
                batch_size,
                dtype=tensorplay.bool,
                device=device,
            ),
            query_start_loc=tuple(range(batch_size + 1)),
            query_lengths=(1,) * batch_size,
            context_lengths=(1,) * batch_size,
            phases=(BatchPhase.DECODE,) * batch_size,
            sample_indices=tensorplay.arange(
                batch_size,
                dtype=tensorplay.long,
                device=device,
            ),
            page_size=self.page_size,
            gdn_state_indices=(
                tensorplay.zeros(
                    (batch_size, 2),
                    dtype=tensorplay.int32,
                    device=device,
                )
                if self.hybrid_state
                else None
            ),
            state_slots=tensorplay.zeros(
                batch_size,
                dtype=tensorplay.int32,
                device=device,
            ),
            mrope_positions=(
                tensorplay.zeros(
                    (3, batch_size),
                    dtype=tensorplay.long,
                    device=device,
                )
                if self.uses_mrope
                else None
            ),
        )


def _graph_features(
    inputs: tensorplay.Tensor | None,
    hidden: tensorplay.Tensor | None,
    count: int,
) -> tuple[tensorplay.Tensor, tensorplay.Tensor] | None:
    if inputs is None or hidden is None:
        return None
    return inputs[:count], hidden[:count]


@dataclass(slots=True)
class _BatchedTreeVerifyBucket:
    batch_size: int
    tree_size: int
    tree_tokens: tensorplay.Tensor
    context_lengths: tensorplay.Tensor
    block_tables: tensorplay.Tensor
    graph: Any
    target_logits: tensorplay.Tensor
    target_argmax: tensorplay.Tensor
    target_hidden: tensorplay.Tensor | None


class BatchedTreeVerifyGraphRunner:
    """Static-address ``tp.accelerator.Graph`` runner for batched EAGLE-3 tree verification.

    Captures bucketed batch sizes (e.g. ``(1, 2, 4, 8, 16)``) for a fixed
    :class:`SpeculativeTreeSpec`, replaying parallel ``[B, T]`` tree-masked
    target forward + argmax in a single host graph launch.
    """

    def __init__(
        self,
        tree_forward: Callable[
            [
                tensorplay.Tensor,
                tensorplay.Tensor,
                tensorplay.Tensor,
                tensorplay.Tensor,
                tensorplay.Tensor,
            ],
            tuple[tensorplay.Tensor, tensorplay.Tensor | None],
        ],
        *,
        tree_mask: tensorplay.Tensor,
        position_offsets: tensorplay.Tensor,
        batch_sizes: tuple[int, ...],
        max_blocks_per_sequence: int,
        device: tensorplay.device | str,
        stream_priority: int = 0,
        strict: bool = True,
    ) -> None:
        self.device = tensorplay.device(device)
        if not tensorplay.accelerator.is_graph_supported(self.device):
            raise CUDAGraphError(
                f"Accelerator graph capture is not supported on device {self.device}"
            )
        normalized = tuple(sorted(set(int(b) for b in batch_sizes)))
        if not normalized or any(b <= 0 for b in normalized):
            raise CUDAGraphError("batched tree graph buckets must be positive")
        self.tree_forward = tree_forward
        self.tree_mask = tree_mask.to(device=self.device, dtype=tensorplay.bool).contiguous()
        self.position_offsets = position_offsets.to(
            device=self.device, dtype=tensorplay.int64
        ).contiguous()
        self.tree_size = int(self.tree_mask.shape[0])
        self.max_blocks_per_sequence = int(max_blocks_per_sequence)
        self.stream_priority = int(stream_priority)
        self.strict = strict
        self.replays = 0
        self._buckets: dict[int, _BatchedTreeVerifyBucket] = {}

        allocated_before = _device_memory_allocated(self.device)
        shared_pool = tensorplay.accelerator.graph_pool_handle(self.device)
        self._capture(normalized, shared_pool)
        self.memory_bytes = max(
            0,
            _device_memory_allocated(self.device) - allocated_before,
        )

    @property
    def batch_sizes(self) -> tuple[int, ...]:
        return tuple(self._buckets)

    def bucket_size_for(self, batch_size: int) -> int | None:
        return next((size for size in self._buckets if size >= batch_size), None)

    def _capture(
        self,
        batch_sizes: tuple[int, ...],
        shared_pool: Any,
    ) -> None:
        capture_stream, current_stream = _create_capture_stream(
            self.device,
            priority=self.stream_priority,
        )

        for batch_size in batch_sizes:
            tree_tokens = tensorplay.zeros(
                (batch_size, self.tree_size),
                dtype=tensorplay.int64,
                device=self.device,
            )
            context_lengths = tensorplay.ones(
                (batch_size,),
                dtype=tensorplay.int32,
                device=self.device,
            )
            block_tables = tensorplay.zeros(
                (batch_size, self.max_blocks_per_sequence),
                dtype=tensorplay.int32,
                device=self.device,
            )

            def _run() -> tuple[tensorplay.Tensor, tensorplay.Tensor, tensorplay.Tensor | None]:
                logits, hidden = self.tree_forward(
                    tree_tokens,
                    self.position_offsets,
                    self.tree_mask,
                    context_lengths,
                    block_tables,
                )
                return logits, tensorplay.argmax(logits, dim=-1), hidden

            try:
                with _stream_ctx(self.device, capture_stream), tensorplay.inference_mode():
                    for _ in range(2):
                        target_logits, target_argmax, target_hidden = _run()
                _sync_stream(self.device, capture_stream)
                _wait_stream(current_stream, capture_stream)
                graph = tensorplay.accelerator.Graph(device=self.device)
                with tensorplay.accelerator.graph(
                    graph,
                    pool=shared_pool,
                    stream=capture_stream,
                ), tensorplay.inference_mode():
                    target_logits, target_argmax, target_hidden = _run()
                with _stream_ctx(self.device, capture_stream):
                    graph.replay()
                _sync_stream(self.device, capture_stream)
            except Exception as exc:
                if self.strict:
                    raise CUDAGraphError(
                        f"failed to capture batched tree verify bucket B={batch_size} T={self.tree_size}"
                    ) from exc
                continue
            self._buckets[batch_size] = _BatchedTreeVerifyBucket(
                batch_size=batch_size,
                tree_size=self.tree_size,
                tree_tokens=tree_tokens,
                context_lengths=context_lengths,
                block_tables=block_tables,
                graph=graph,
                target_logits=target_logits,
                target_argmax=target_argmax,
                target_hidden=target_hidden,
            )
        if not self._buckets:
            raise CUDAGraphError("no batched tree verify graph bucket was captured")

    def run(
        self,
        tree_tokens: tensorplay.Tensor,
        context_lengths: tensorplay.Tensor,
        block_tables: tensorplay.Tensor,
    ) -> tuple[tensorplay.Tensor, tensorplay.Tensor, tensorplay.Tensor | None]:
        """Replay the smallest fitting bucket and slice to the live batch size ``B``."""
        live_b = int(tree_tokens.shape[0])
        bucket_size = self.bucket_size_for(live_b)
        if bucket_size is None:
            raise CUDAGraphError(
                f"no batched tree verify graph bucket covers batch size {live_b}"
            )
        bucket = self._buckets[bucket_size]
        bucket.tree_tokens[:live_b].copy_(tree_tokens)
        bucket.context_lengths[:live_b].copy_(context_lengths)
        cols = min(int(block_tables.shape[1]), self.max_blocks_per_sequence)
        bucket.block_tables[:live_b, :cols].copy_(block_tables[:, :cols])
        if live_b < bucket_size:
            bucket.tree_tokens[live_b:].zero_()
            bucket.context_lengths[live_b:].fill_(1)
            bucket.block_tables[live_b:].zero_()
        bucket.graph.replay()
        self.replays += 1
        hidden = None if bucket.target_hidden is None else bucket.target_hidden[:live_b]
        return bucket.target_logits[:live_b], bucket.target_argmax[:live_b], hidden


@dataclass(slots=True)
class SegmentedTPGraphMetrics:
    segments: int = 0
    replays: int = 0
    collective_calls: int = 0
    uses_metal4_replay: bool = False
    uses_preencoded_metal4: bool = False


class SegmentedTPDecodeGraphRunner:
    """Segmented pre-encoded Metal 4 / CUDA Graph runner across TP collective sites.

    Unlike single-graph capture, which cannot span host/RDMA/TCP collective
    boundaries on Apple Silicon MPS, this runner captures each contiguous GPU
    compute segment between collective sites into its own reusable pre-encoded
    ``tp.accelerator.Graph`` sharing one graph memory pool, then interleaves
    ``graph.replay()`` with in-place Layer 0 collectives on unified memory.
    """

    def __init__(
        self,
        segment_fns: tuple[Callable[[tensorplay.Tensor], tensorplay.Tensor], ...],
        collective_hooks: tuple[Callable[[tensorplay.Tensor], None] | None, ...],
        *,
        sample_input: tensorplay.Tensor,
        stream_priority: int = 0,
        capture: bool = True,
    ) -> None:
        if not segment_fns:
            raise CUDAGraphError("SegmentedTPDecodeGraphRunner requires >= 1 segment")
        if len(segment_fns) != len(collective_hooks):
            raise CUDAGraphError("collective_hooks length must match segment_fns")
        self.device = sample_input.device
        self.stream_priority = int(stream_priority)
        self._segment_fns = tuple(segment_fns)
        self._collective_hooks = tuple(collective_hooks)
        self._static_in = sample_input.clone().contiguous()
        self._static_outs: list[tensorplay.Tensor] = []
        self._graphs: list[Any] = []
        self.metrics = SegmentedTPGraphMetrics(segments=len(segment_fns))
        self._captured = False
        if capture and tensorplay.accelerator.is_graph_supported(self.device):
            self._capture()

    @property
    def is_captured(self) -> bool:
        return self._captured

    def _capture(self) -> None:
        capture_stream, current_stream = _create_capture_stream(
            self.device,
            priority=self.stream_priority,
        )
        pool = tensorplay.accelerator.graph_pool_handle(self.device)
        cur = self._static_in
        graphs: list[Any] = []
        outs: list[tensorplay.Tensor] = []

        for seg_fn, hook in zip(self._segment_fns, self._collective_hooks, strict=True):
            with _stream_ctx(self.device, capture_stream), tensorplay.inference_mode():
                for _ in range(2):
                    _ = seg_fn(cur)
            _sync_stream(self.device, capture_stream)
            _wait_stream(current_stream, capture_stream)

            g = tensorplay.accelerator.Graph(device=self.device)
            with tensorplay.accelerator.graph(
                g, pool=pool, stream=capture_stream
            ), tensorplay.inference_mode():
                out = seg_fn(cur)
            with _stream_ctx(self.device, capture_stream):
                g.replay()
            _sync_stream(self.device, capture_stream)
            graphs.append(g)
            outs.append(out)
            if hook is not None:
                hook(out)
            cur = out

        self._graphs = graphs
        self._static_outs = outs
        self._captured = True
        if graphs:
            m4_fn = getattr(graphs[0], "uses_metal4_replay", None)
            pre_fn = getattr(graphs[0], "uses_preencoded_metal4", None)
            self.metrics.uses_metal4_replay = bool(callable(m4_fn) and m4_fn())
            self.metrics.uses_preencoded_metal4 = (
                bool(pre_fn()) if callable(pre_fn) else self.metrics.uses_metal4_replay
            )

    @tensorplay.inference_mode()
    def run(self, x: tensorplay.Tensor) -> tensorplay.Tensor:
        if self._captured:
            if x.data_ptr() != self._static_in.data_ptr():
                self._static_in.copy_(x)
            for idx, (g, hook) in enumerate(
                zip(self._graphs, self._collective_hooks, strict=True)
            ):
                g.replay()
                if hook is not None:
                    hook(self._static_outs[idx])
                    self.metrics.collective_calls += 1
            self.metrics.replays += 1
            return self._static_outs[-1]

        cur = x
        for seg_fn, hook in zip(self._segment_fns, self._collective_hooks, strict=True):
            cur = seg_fn(cur)
            if hook is not None:
                hook(cur)
                self.metrics.collective_calls += 1
        return cur
