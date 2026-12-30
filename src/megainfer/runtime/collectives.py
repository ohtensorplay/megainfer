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
import os
from typing import Any, Protocol, runtime_checkable

import tensorplay.distributed as dist

_KV_TAG_BASE = 60000
_OTHER_ACCEL_ATTRS = ("npu", "dcu", "musa", "rocm", "metax", "corex", "mlu", "gcu")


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

    def kv_send(
        self,
        k_cache: Any,
        v_cache: Any,
        dst: int,
        tag: int = 0,
        codec: str = "auto",
    ) -> None:
        return None

    def kv_recv(
        self,
        k_cache: Any,
        v_cache: Any,
        src: int,
        tag: int = 0,
    ) -> tuple[Any, Any]:
        return (k_cache, v_cache)

    def hetero_stats(self) -> dict[str, Any] | None:
        return None

    def peer_liveness(self, *, timeout_ms: int = 2000) -> dict[int, dict[str, Any]]:
        return {0: {"alive": True, "device": "local", "rtt_ms": 0.0}}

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
    if norm in ("hetero", "heterogeneous"):
        return "hetero"
    if norm != "auto":
        return norm
    import tensorplay as tp

    if (
        os.environ.get("TP_HETERO_TRANSPORT", "").strip()
        or os.environ.get("MEGAINFER_HETERO", "").strip().lower() in ("1", "true", "yes")
    ) and dist.is_backend_available("hetero"):
        return "hetero"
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
    for attr in _OTHER_ACCEL_ATTRS:
        mod = getattr(tp, attr, None)
        avail = getattr(mod, "is_available", None)
        if callable(avail) and avail() and dist.is_backend_available("hetero"):
            return "hetero"
    if dist.is_backend_available("gloo"):
        return "gloo"
    if dist.is_backend_available("hetero"):
        return "hetero"
    if dist.is_backend_available("tb"):
        return "tb"
    return "gloo"


def _normalize_liveness_map(raw: Any) -> dict[int, dict[str, Any]]:
    """Normalize Layer 0 health probe output into ``{rank: {alive, device, rtt_ms}}``."""
    if isinstance(raw, dict) and "peers" in raw and isinstance(raw["peers"], dict):
        raw = raw["peers"]
    if not isinstance(raw, dict):
        raise CollectiveError(f"unexpected peer liveness payload type: {type(raw).__name__}")
    out: dict[int, dict[str, Any]] = {}
    for rank_key, info in raw.items():
        r = int(rank_key)
        if isinstance(info, dict):
            out[r] = {
                "alive": bool(info.get("alive", False)),
                "device": str(info.get("device", "unknown")),
                "rtt_ms": float(info.get("rtt_ms", 0.0)),
            }
        else:
            out[r] = {"alive": bool(info), "device": "unknown", "rtt_ms": 0.0}
    return out


class DistributedCollectiveGroup:
    """A real TP/PP/Hetero group backed directly by Layer 0 ``tensorplay.distributed``."""

    def __init__(self, config: TPGroupConfig) -> None:
        self._config = config
        self._closed = False
        self.backend = "noop"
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
        self.backend = resolved_backend
        self.comm_name = ""
        getter = getattr(dist, "get_comm_name", None)
        if callable(getter):
            try:
                self.comm_name = str(getter() or "")
            except (AttributeError, NotImplementedError, TypeError):
                self.comm_name = ""
        if resolved_backend == "hetero":
            h_stats = self.hetero_stats()
            if h_stats is not None:
                self.active_transport = str(
                    h_stats.get("active_transport")
                    or h_stats.get("wire_transport")
                    or h_stats.get("transport")
                    or "hetero"
                )
            else:
                self.active_transport = "hetero"
        else:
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

    def hetero_stats(self) -> dict[str, Any] | None:
        """Return Layer 0 heterogeneous collective telemetry, or ``None``."""
        if not self.enabled:
            return None
        getter = getattr(dist, "get_hetero_stats", None)
        if callable(getter):
            return getter()
        return None

    def peer_liveness(self, *, timeout_ms: int = 2000) -> dict[int, dict[str, Any]]:
        """Query per-rank liveness via Layer 0 ``check_hetero_health`` or barrier."""
        if not self.enabled:
            return {self.rank: {"alive": True, "device": "local", "rtt_ms": 0.0}}
        checker = getattr(dist, "check_hetero_health", None)
        if self.backend == "hetero" and callable(checker):
            return _normalize_liveness_map(checker(timeout_ms=int(timeout_ms)))
        self.barrier()
        return {
            r: {"alive": True, "device": self.backend, "rtt_ms": 0.0}
            for r in range(self.world_size)
        }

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

    def kv_send(
        self,
        k_cache: Any,
        v_cache: Any,
        dst: int,
        tag: int = 0,
        codec: str = "auto",
    ) -> None:
        """Transfer K/V cache tensors via Layer 0 ``dist.kv_send`` or P2P fallback."""
        if not self.enabled:
            return
        native_send = getattr(dist, "kv_send", None)
        if self.backend == "hetero" and callable(native_send):
            work = native_send(
                k_cache, v_cache, int(dst), tag=int(tag), codec=str(codec)
            )
            if work is not None and callable(getattr(work, "wait", None)):
                work.wait()
            return
        k_tag = _KV_TAG_BASE + int(tag) * 2
        v_tag = k_tag + 1
        k_buf = k_cache if k_cache.is_contiguous() else k_cache.contiguous()
        v_buf = v_cache if v_cache.is_contiguous() else v_cache.contiguous()
        dist.send(k_buf, dst=int(dst), tag=k_tag)
        dist.send(v_buf, dst=int(dst), tag=v_tag)

    def kv_recv(
        self,
        k_cache: Any,
        v_cache: Any,
        src: int,
        tag: int = 0,
    ) -> tuple[Any, Any]:
        """Receive K/V cache tensors via Layer 0 ``dist.kv_recv`` or P2P fallback."""
        if not self.enabled:
            return (k_cache, v_cache)
        native_recv = getattr(dist, "kv_recv", None)
        if self.backend == "hetero" and callable(native_recv):
            work = native_recv(k_cache, v_cache, int(src), tag=int(tag))
            if work is not None and callable(getattr(work, "wait", None)):
                work.wait()
            return (k_cache, v_cache)
        k_tag = _KV_TAG_BASE + int(tag) * 2
        v_tag = k_tag + 1
        if k_cache.is_contiguous():
            dist.recv(k_cache, src=int(src), tag=k_tag)
        else:
            k_buf = k_cache.contiguous()
            dist.recv(k_buf, src=int(src), tag=k_tag)
            k_cache.copy_(k_buf)
        if v_cache.is_contiguous():
            dist.recv(v_cache, src=int(src), tag=v_tag)
        else:
            v_buf = v_cache.contiguous()
            dist.recv(v_buf, src=int(src), tag=v_tag)
            v_cache.copy_(v_buf)
        return (k_cache, v_cache)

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
        if not self.enabled:
            return
        if self.backend == "hetero" and callable(getattr(dist, "check_hetero_health", None)):
            liveness = self.peer_liveness()
            dead = sorted(r for r, info in liveness.items() if not info.get("alive", False))
            if dead:
                raise CollectiveError(
                    f"hetero health check detected unhealthy ranks: {dead}"
                )
            return
        # A barrier is the reliable liveness signal for non-hetero backends:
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
            except (RuntimeError, OSError, AttributeError):  # pragma: no cover - teardown best effort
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
    kv_sends: list[tuple[int, int, str]] = field(default_factory=list)
    kv_recvs: list[tuple[int, int]] = field(default_factory=list)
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

    def kv_send(
        self,
        k_cache: Any,
        v_cache: Any,
        dst: int,
        tag: int = 0,
        codec: str = "auto",
    ) -> None:
        self.kv_sends.append((int(dst), int(tag), str(codec)))

    def kv_recv(
        self,
        k_cache: Any,
        v_cache: Any,
        src: int,
        tag: int = 0,
    ) -> tuple[Any, Any]:
        self.kv_recvs.append((int(src), int(tag)))
        return (k_cache, v_cache)

    def hetero_stats(self) -> dict[str, Any]:
        return {
            "transport": "recording",
            "rank": self.rank,
            "world_size": self.world_size,
            "kv_transfers": len(self.kv_sends) + len(self.kv_recvs),
        }

    def peer_liveness(self, *, timeout_ms: int = 2000) -> dict[int, dict[str, Any]]:
        alive = not self.fail_health
        return {
            r: {"alive": alive, "device": "recording", "rtt_ms": 0.0}
            for r in range(self.world_size)
        }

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
