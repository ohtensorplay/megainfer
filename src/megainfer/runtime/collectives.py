"""Tensor-parallel collective abstraction.

The plan fixes collective sites at seal time (``ExecutionPlan.collectives``).
This module supplies the runtime half: a single, typed object that model
layers call at those fixed sites.

Design rules from ``devdoc/GAP-PLAN.md`` §2 and §13:

* TP=1 is a no-op singleton. No group lookup, allocation, or synchronization
  is performed on the hot path, and no extra process is started.
* TP>1 uses TensorPlay's distributed process group (NCCL on CUDA, Gloo on CPU).
* The group is created once during startup and shared by every layer. Layers
  bind the callable at construction time so the forward path does no dispatch.
* A recording backend supports unit tests on single-GPU hosts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, Protocol, runtime_checkable

import tensorplay.distributed as dist


class CollectiveError(RuntimeError):
    """Raised when a tensor-parallel collective group is unusable."""


@runtime_checkable
class CollectiveGroup(Protocol):
    """The surface model layers and the engine need from a TP group."""

    rank: int
    world_size: int
    enabled: bool

    def all_reduce(self, tensor: Any) -> None:
        """Sum ``tensor`` across ranks, in place."""

    def broadcast_object(self, obj: Any, *, src: int = 0) -> Any:
        """Pickle-and-broadcast a host object (used for BatchPlan/tokens)."""

    def all_gather_object(self, obj: Any) -> list[Any]:
        """Gather one host object from every rank, ordered by rank."""

    def barrier(self) -> None:
        """Block until every rank reaches this point."""

    def check_health(self) -> None:
        """Raise if any rank has left the group."""

    def close(self) -> None:
        """Tear down the group; idempotent."""


class _NoopCollectiveGroup:
    """TP=1 singleton. Every method is a genuine no-op."""

    rank = 0
    world_size = 1
    enabled = False
    comm_name = ""

    def all_reduce(self, tensor: Any) -> None:
        return None

    def all_reduce_add_rms_norm(
        self,
        partial: Any,
        residual: Any,
        weight: Any,
        eps: float = 1e-6,
    ) -> tuple[Any, Any]:
        from tensorplay.ops import mega as mega_ops

        updated = residual + partial
        return mega_ops.rms_norm(updated, weight, eps), updated

    def send_activation(self, tensor: Any, dst: int, tag: int = 0) -> None:
        return None

    def recv_activation_into(self, out: Any, src: int, tag: int = 0) -> Any:
        return out

    def broadcast_tensor(self, tensor: Any, *, src: int = 0) -> None:
        return None

    def broadcast_object(self, obj: Any, *, src: int = 0) -> Any:
        return obj

    def all_gather_object(self, obj: Any) -> list[Any]:
        return [obj]

    def barrier(self) -> None:
        return None

    def check_health(self) -> None:
        return None

    def close(self) -> None:
        return None


NOOP_COLLECTIVE: CollectiveGroup = _NoopCollectiveGroup()


@dataclass(frozen=True, slots=True)
class TPGroupConfig:
    """How to form the tensor-parallel process group."""

    rank: int
    world_size: int
    init_method: str = "env://"
    backend: str = "nccl"
    timeout_seconds: float = 600.0

    def __post_init__(self) -> None:
        if self.world_size <= 0:
            raise CollectiveError("TP world size must be positive")
        if not 0 <= self.rank < self.world_size:
            raise CollectiveError("TP rank is outside the world")
        if self.world_size > 1 and not self.init_method:
            raise CollectiveError("TP init method must not be empty")
        if self.timeout_seconds <= 0:
            raise CollectiveError("TP timeout must be positive")


def _resolve_tp_backend(requested: str) -> str:
    norm = str(requested or "auto").strip().lower()
    if norm != "auto":
        return norm
    import tensorplay as tp

    if tp.cuda.is_available() and dist.is_backend_available("nccl"):
        return "nccl"
    mps_mod = getattr(tp, "mps", None)
    if (
        mps_mod is not None
        and callable(getattr(mps_mod, "is_available", None))
        and mps_mod.is_available()
        and dist.is_backend_available("tb")
    ):
        return "tb"
    if dist.is_backend_available("gloo"):
        return "gloo"
    if dist.is_backend_available("tb"):
        return "tb"
    return "gloo"


class DistributedCollectiveGroup:
    """A real TP/PP group backed directly by Layer 0 ``tensorplay.distributed``."""

    def __init__(self, config: TPGroupConfig) -> None:
        self._config = config
        self._closed = False
        self.active_transport = "noop"
        if config.world_size == 1:
            # Still a distinct object so callers can close it uniformly, but
            # no process group is created and the hot path stays dispatchable.
            self.rank = 0
            self.world_size = 1
            self.enabled = False
            self.comm_name = ""
            return
        if not dist.is_available():
            raise CollectiveError("TensorPlay distributed is not available")
        resolved_backend = _resolve_tp_backend(config.backend)
        try:
            dist.init_process_group(
                backend=resolved_backend,
                init_method=config.init_method,
                world_size=config.world_size,
                rank=config.rank,
                timeout=timedelta(seconds=config.timeout_seconds),
            )
        except Exception as exc:  # pragma: no cover - backend specific
            raise CollectiveError(f"failed to initialize TP group: {exc}") from exc
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        if self.world_size != config.world_size:
            raise CollectiveError("TP world size disagree with process group")
        self.enabled = True
        self.comm_name = ""
        getter = getattr(dist, "get_comm_name", None)
        if callable(getter):
            try:
                self.comm_name = str(getter() or "")
            except (AttributeError, NotImplementedError, TypeError):
                self.comm_name = ""
        tb_stats = self.transport_stats()
        self.active_transport = (
            str(tb_stats["active_transport"]) if tb_stats is not None else resolved_backend
        )

    def transport_stats(self) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        getter = getattr(dist, "get_tb_transport_stats", None)
        if callable(getter):
            try:
                return getter()
            except (AttributeError, NotImplementedError, TypeError):
                return None
        return None

    def all_reduce(self, tensor: Any) -> None:
        if not self.enabled:
            return
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)

    def all_reduce_add_rms_norm(
        self,
        partial: Any,
        residual: Any,
        weight: Any,
        eps: float = 1e-6,
    ) -> tuple[Any, Any]:
        from tensorplay.ops import mega as mega_ops

        self.all_reduce(partial)
        updated = residual + partial
        return mega_ops.rms_norm(updated, weight, eps), updated

    def send_activation(self, tensor: Any, dst: int, tag: int = 0) -> None:
        if not self.enabled:
            return
        dist.send(tensor, dst=int(dst), tag=int(tag))

    def recv_activation_into(self, out: Any, src: int, tag: int = 0) -> Any:
        if not self.enabled:
            return out
        dist.recv(out, src=int(src), tag=int(tag))
        return out

    def broadcast_tensor(self, tensor: Any, *, src: int = 0) -> None:
        if not self.enabled:
            return
        dist.broadcast(tensor, src=int(src))

    def broadcast_object(self, obj: Any, *, src: int = 0) -> Any:
        if not self.enabled:
            return obj
        objects = [obj] if self.rank == src else [None]
        dist.broadcast_object_list(objects, src=src)
        return objects[0]

    def all_gather_object(self, obj: Any) -> list[Any]:
        if not self.enabled:
            return [obj]
        objects: list[Any] = [None] * self.world_size
        dist.all_gather_object(objects, obj)
        return objects

    def barrier(self) -> None:
        if self.enabled:
            dist.barrier()

    def check_health(self) -> None:
        if self.enabled:
            # A barrier is the only reliable liveness signal for NCCL/Gloo:
            # a dead or wedged rank makes this raise on the configured timeout.
            self.barrier()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.enabled:
            self.enabled = False
            try:
                dist.destroy_process_group()
            except Exception:  # pragma: no cover - teardown best effort
                pass


@dataclass
class RecordingCollectiveGroup:
    """In-process fake for TP logic tests (no group, no GPU required).

    ``reduce`` maps a local tensor to the value the rank would see after a
    real reduction. Tests use an identity by default and can inject a sum or
    a counter when they need to assert reduction behaviour.
    """

    rank: int = 0
    world_size: int = 2
    reduce: Any = None
    gather: Any = None
    all_reduce_calls: list[int] = field(default_factory=list)
    broadcasts: list[Any] = field(default_factory=list)
    barriers: int = 0
    closed: bool = False
    fail_health: bool = False

    @property
    def enabled(self) -> bool:
        return True

    def all_reduce(self, tensor: Any) -> None:
        self.all_reduce_calls.append(self.rank)
        if self.reduce is not None:
            reduced = self.reduce(tensor, self.rank)
            # In-place update keeps captured graphs and callers valid.
            tensor.copy_(reduced)

    def broadcast_object(self, obj: Any, *, src: int = 0) -> Any:
        self.broadcasts.append(obj)
        return obj

    def all_gather_object(self, obj: Any) -> list[Any]:
        if self.gather is not None:
            return list(self.gather(obj, self.rank))
        return [obj] * self.world_size

    def barrier(self) -> None:
        self.barriers += 1

    def check_health(self) -> None:
        if self.fail_health:
            raise CollectiveError("simulated rank failure")

    def close(self) -> None:
        self.closed = True


def bind_all_reduce(group: CollectiveGroup):
    """Return the exact callable a layer should store on its instance.

    For TP=1 this returns a function that does nothing; layers still call it
    unconditionally so the compiled/captured graph shape is identical across
    TP degrees. There is no branch or group lookup in the forward path.
    """

    if not group.enabled:
        return _noop_all_reduce
    return group.all_reduce


def _noop_all_reduce(tensor: Any) -> None:
    return None


def require_tp_group(group: CollectiveGroup | None) -> CollectiveGroup:
    if group is None:  # defensive: layers must be constructed with one
        raise CollectiveError("tensor-parallel group was not bound")
    return group
