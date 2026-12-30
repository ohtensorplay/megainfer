"""Hardware provider registry and per-provider capability evidence lock.

This is the cold-path counterpart of ``kernels/capabilities.py``: the latter
guards *backend* selection inside one hardware family, while this module owns
*which hardware provider* is discovered, what dtype/backend set it declares,
and a digest that DISCOVER and DRAFT can compare to detect drift.

Design constraints from ``devdoc/GAP-PLAN.md`` §6 (G5):

* No universal hardware abstraction layer — a provider is just a name, a
  probe, and a declaration of supported dtypes / backend ids.
* **An unselected provider is neither imported nor allocated.** Providers are
  registered as factories; ``tensorplay`` is imported inside
  :meth:`CUDAProvider.probe`, never at module import.
* Disabled providers (``MEGAINFER_DISABLE_PROVIDERS=cpu,cuda``) are not even
  constructed; ``select`` rejects them with a cold error.
* Unsupported hardware / dtype / backend is rejected before serving, never
  through a runtime kernel exception.
* Each provider has an independent evidence digest, sealed into the plan by
  comparing DISCOVER and DRAFT evidence.

The CPU provider produces a *portable plan* (tensorplay / sdpa backends only);
full CPU inference serving is a later step. The CUDA provider reproduces the
existing Ampere probe exactly so enabling this registry does not change the
current NVIDIA path.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from typing import Callable, Iterable, Mapping, Protocol

_PROVIDER_ENV = "MEGAINFER_DISABLE_PROVIDERS"

# Backend ids that need a CUDA/Triton provider. Kept as a declaration here so a
# new kernel must be admitted before it can be selected for a hardware family.
_CUDA_ONLY_BACKENDS = frozenset(
    {
        "megainfer.triton.batch_invariant_linear",
        "megainfer.triton.varlen_paged_flash_prefill",
        "megainfer.triton.single_pass_paged_online_softmax",
        "megainfer.triton.split_kv_online_softmax",
    }
)

_PORTABLE_BACKENDS = frozenset(
    {
        "tensorplay.cublas.linear",
        "tensorplay.sdpa.paged_gather",
        "megainfer.tensorplay.paged_decode",
        "megainfer.attention.non_causal_sdpa",
        "megainfer.attention.sink_sdpa",
        "megainfer.attention.sparse_index_sdpa",
        "megainfer.attention.mla_latent_prefill",
        "megainfer.attention.mla_latent_decode",
    }
)


def _mega_op_backends(backend_name: str) -> frozenset[str]:
    """Query Layer 0 ``tensorplay.ops.mega`` native registrations for ``backend_name``."""
    try:
        from tensorplay.ops import mega as mega_ops

        ops_map = mega_ops.list_mega_ops(backend_name)
        if backend_name == "mps" and not ops_map:
            try:
                from tensorplay.mps.mega_ops import register_mps_mega_ops
            except (ImportError, AttributeError):
                pass
            else:
                register_mps_mega_ops()
                ops_map = mega_ops.list_mega_ops(backend_name)
            if not ops_map and backend_name == "mps":
                canonical = getattr(mega_ops, "CANONICAL_MEGA_OPS", ())
                ops_map = {
                    str(op_name): (backend_name,) for op_name in canonical
                }
    except (ImportError, AttributeError, NotImplementedError):
        return frozenset()
    return frozenset(
        f"tensorplay.ops.mega.{op_name}"
        for op_name, registered in ops_map.items()
        if backend_name in registered
    )

_CUDA_BACKENDS = _PORTABLE_BACKENDS | _CUDA_ONLY_BACKENDS
_DTYPES = ("float16", "bfloat16")


class ProviderError(RuntimeError):
    """A hardware provider is missing, disabled, or cannot satisfy a request."""


@dataclass(frozen=True, slots=True)
class ProviderEvidence:
    """Immutable probe result plus its capability-evidence digest."""

    provider: str
    accelerator: str
    device_name: str
    compute_capability: tuple[int, int]
    total_memory_bytes: int
    free_memory_bytes: int
    supported_dtypes: tuple[str, ...]
    backends: tuple[str, ...]
    digest: str

    @classmethod
    def create(
        cls,
        *,
        provider: str,
        accelerator: str,
        device_name: str,
        compute_capability: tuple[int, int],
        total_memory_bytes: int,
        free_memory_bytes: int,
        supported_dtypes: Iterable[str],
        backends: Iterable[str],
    ) -> ProviderEvidence:
        dtypes = tuple(sorted(supported_dtypes))
        ids = tuple(sorted(backends))
        if not provider or not accelerator or not device_name:
            raise ProviderError("provider evidence identity is incomplete")
        if total_memory_bytes <= 0 or free_memory_bytes < 0:
            raise ProviderError("provider memory evidence must be non-negative")
        payload = {
            "provider": provider,
            "accelerator": accelerator,
            "device_name": device_name,
            "compute_capability": list(compute_capability),
            "total_memory_bytes": total_memory_bytes,
            "supported_dtypes": list(dtypes),
            "backends": list(ids),
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        return cls(
            provider=provider,
            accelerator=accelerator,
            device_name=device_name,
            compute_capability=tuple(compute_capability),
            total_memory_bytes=total_memory_bytes,
            free_memory_bytes=free_memory_bytes,
            supported_dtypes=dtypes,
            backends=ids,
            digest=digest,
        )

    def verify(self, expected: ProviderEvidence) -> None:
        """Reject drift between a DISCOVER probe and a DRAFT probe."""

        if self.digest != expected.digest:
            raise ProviderError(
                f"provider evidence drift for {self.provider}: "
                f"{expected.digest[:12]} -> {self.digest[:12]}"
            )

    def describe(self) -> dict[str, object]:
        return {
            "provider": self.provider,
            "accelerator": self.accelerator,
            "device_name": self.device_name,
            "compute_capability": self.compute_capability,
            "total_memory_bytes": self.total_memory_bytes,
            "supported_dtypes": self.supported_dtypes,
            "backends": self.backends,
            "digest": self.digest,
        }


class HardwareProvider(Protocol):
    """A hardware family's probe and declarations (no universal HAL)."""

    name: str
    accelerator: str

    def probe(
        self, *, device: str, total_memory_bytes: int | None = None
    ) -> ProviderEvidence: ...

    def supports(self, *, dtype: str, backends: Iterable[str]) -> bool: ...

    def validate(self, *, dtype: str, backends: Iterable[str]) -> None: ...


@dataclass(frozen=True, slots=True)
class _ProviderBase:
    supported_dtypes: tuple[str, ...]
    backends: frozenset[str]

    def effective_backends(self) -> frozenset[str]:
        """Declared static backends unioned with Layer 0 registered mega ops."""
        return self.backends | _mega_op_backends(self.accelerator)

    def supports(self, *, dtype: str, backends: Iterable[str]) -> bool:
        return dtype in self.supported_dtypes and set(backends) <= self.effective_backends()

    def validate(self, *, dtype: str, backends: Iterable[str]) -> None:
        if dtype not in self.supported_dtypes:
            raise ProviderError(
                f"{self.name} provider does not support dtype {dtype!r}"
            )
        unknown = sorted(set(backends) - self.effective_backends())
        if unknown:
            raise ProviderError(
                f"{self.name} provider does not declare backends {unknown}"
            )


_PORTABLE_DTYPES_FP16_BF16 = ("float16", "bfloat16")
_PORTABLE_DTYPES_WITH_FP32 = ("float16", "bfloat16", "float32")
_VULKAN_DTYPES = ("float16", "float32")


def _host_memory_bytes(default_bytes: int = 4 << 30) -> int:
    """Return available/total host memory using stdlib only (no tensorplay)."""

    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
        if page_size > 0 and phys_pages > 0:
            return page_size * phys_pages
    except (AttributeError, OSError, ValueError):
        pass
    return default_bytes


@dataclass(frozen=True, slots=True)
class CPUProvider(_ProviderBase):
    """Portable reference provider. Imports no CUDA / Triton module."""

    name: str = "cpu"
    accelerator: str = "cpu"
    supported_dtypes: tuple[str, ...] = _DTYPES + ("float32",)
    backends: frozenset[str] = _PORTABLE_BACKENDS

    def probe(
        self, *, device: str = "cpu", total_memory_bytes: int | None = None
    ) -> ProviderEvidence:
        memory = total_memory_bytes or _host_memory_bytes()
        return ProviderEvidence.create(
            provider=self.name,
            accelerator=self.accelerator,
            device_name="cpu-reference",
            compute_capability=(0, 0),
            total_memory_bytes=memory,
            free_memory_bytes=memory,
            supported_dtypes=self.supported_dtypes,
            backends=self.backends,
        )


@dataclass(frozen=True, slots=True)
class _TensorPlayBackendProvider(_ProviderBase):
    """Lazy portable provider for non-CUDA TensorPlay accelerator backends.

    Imports ``tensorplay`` only inside :meth:`probe`, so unselected backends
    incur zero import and zero device allocation cost.
    """

    name: str = ""
    accelerator: str = ""
    module_attr: str = ""
    supported_dtypes: tuple[str, ...] = _PORTABLE_DTYPES_FP16_BF16
    backends: frozenset[str] = _PORTABLE_BACKENDS

    def probe(
        self, *, device: str = "", total_memory_bytes: int | None = None
    ) -> ProviderEvidence:
        import tensorplay  # lazy: an unselected provider never imports this

        target = device or self.accelerator
        backend_mod = getattr(tensorplay, self.module_attr, None)
        is_avail = getattr(backend_mod, "is_available", None)
        if backend_mod is None or not callable(is_avail) or not is_avail():
            raise ProviderError(
                f"{self.name} provider is unavailable on this host"
            )
        sync = getattr(backend_mod, "synchronize", None)
        if callable(sync):
            try:
                sync(target)
            except TypeError:
                sync()
        free_bytes = total_memory_bytes
        total_bytes = total_memory_bytes
        mem_info = getattr(backend_mod, "mem_get_info", None)
        if callable(mem_info) and total_bytes is None:
            try:
                free_val, total_val = mem_info(target)
            except TypeError:
                free_val, total_val = mem_info()
            free_bytes, total_bytes = int(free_val), int(total_val)
        if total_bytes is None:
            total_bytes = _host_memory_bytes()
        if free_bytes is None:
            free_bytes = total_bytes
        device_name = f"{self.accelerator}-device"
        get_name = getattr(backend_mod, "get_device_name", None)
        if callable(get_name):
            try:
                device_name = str(get_name(target))
            except TypeError:
                try:
                    device_name = str(get_name())
                except (AttributeError, NotImplementedError):
                    pass
            except (AttributeError, NotImplementedError):
                pass
        return ProviderEvidence.create(
            provider=self.name,
            accelerator=self.accelerator,
            device_name=device_name,
            compute_capability=(0, 0),
            total_memory_bytes=int(total_bytes),
            free_memory_bytes=int(free_bytes),
            supported_dtypes=self.supported_dtypes,
            backends=self.effective_backends(),
        )


@dataclass(frozen=True, slots=True)
class ROCmProvider(_TensorPlayBackendProvider):
    """AMD ROCm / HIP provider (portable TensorPlay path)."""

    name: str = "rocm"
    accelerator: str = "rocm"
    module_attr: str = "cuda"
    supported_dtypes: tuple[str, ...] = _PORTABLE_DTYPES_FP16_BF16


@dataclass(frozen=True, slots=True)
class DCUProvider(_TensorPlayBackendProvider):
    """Hygon DCU (DTK / HIP) portable TensorPlay provider."""

    name: str = "dcu"
    accelerator: str = "dcu"
    module_attr: str = "dcu"
    supported_dtypes: tuple[str, ...] = _PORTABLE_DTYPES_FP16_BF16

    def probe(
        self, *, device: str = "dcu", total_memory_bytes: int | None = None
    ) -> ProviderEvidence:
        import tensorplay  # lazy: an unselected provider never imports this

        dcu_mod = getattr(tensorplay, "dcu", None)
        is_avail = getattr(dcu_mod, "is_available", None)
        if dcu_mod is None or not callable(is_avail) or not is_avail():
            raise ProviderError(
                f"{self.name} provider is unavailable on this host"
            )
        hip_mod = getattr(tensorplay, "cuda", None)
        dev_idx = device.split(":", 1)[1] if ":" in device else "0"
        hip_target = f"cuda:{dev_idx}"
        sync = getattr(dcu_mod, "synchronize", None) or getattr(
            hip_mod, "synchronize", None
        )
        if callable(sync):
            try:
                sync(hip_target)
            except TypeError:
                sync()
        free_bytes = total_memory_bytes
        total_bytes = total_memory_bytes
        mem_info = getattr(dcu_mod, "mem_get_info", None) or getattr(
            hip_mod, "mem_get_info", None
        )
        if callable(mem_info) and total_bytes is None:
            try:
                free_val, total_val = mem_info(hip_target)
            except TypeError:
                free_val, total_val = mem_info()
            free_bytes, total_bytes = int(free_val), int(total_val)
        if total_bytes is None:
            total_bytes = _host_memory_bytes()
        if free_bytes is None:
            free_bytes = total_bytes
        device_name = "hygon-dcu"
        get_name = getattr(dcu_mod, "get_device_name", None) or getattr(
            hip_mod, "get_device_name", None
        )
        if callable(get_name):
            try:
                device_name = str(get_name(hip_target))
            except TypeError:
                try:
                    device_name = str(get_name())
                except (AttributeError, NotImplementedError):
                    pass
            except (AttributeError, NotImplementedError):
                pass
        return ProviderEvidence.create(
            provider=self.name,
            accelerator=self.accelerator,
            device_name=device_name,
            compute_capability=(0, 0),
            total_memory_bytes=int(total_bytes),
            free_memory_bytes=int(free_bytes),
            supported_dtypes=self.supported_dtypes,
            backends=self.effective_backends(),
        )


@dataclass(frozen=True, slots=True)
class MPSProvider(_TensorPlayBackendProvider):
    """Apple Metal Performance Shaders provider."""

    name: str = "mps"
    accelerator: str = "mps"
    module_attr: str = "mps"
    supported_dtypes: tuple[str, ...] = _PORTABLE_DTYPES_WITH_FP32

    def probe(
        self, *, device: str = "mps", total_memory_bytes: int | None = None
    ) -> ProviderEvidence:
        import tensorplay  # lazy: an unselected provider never imports this

        mps_mod = getattr(tensorplay, "mps", None)
        is_avail = getattr(mps_mod, "is_available", None)
        if mps_mod is None or not callable(is_avail) or not is_avail():
            raise ProviderError(
                f"{self.name} provider is unavailable on this host"
            )
        sync = getattr(mps_mod, "synchronize", None)
        if callable(sync):
            try:
                sync()
            except (AttributeError, NotImplementedError):
                pass
        device_name = "apple-silicon-mps"
        recommended_max = 0
        get_props = getattr(mps_mod, "get_device_properties", None)
        if callable(get_props):
            try:
                props = get_props()
                if isinstance(props, Mapping):
                    name_val = props.get("name")
                    if name_val:
                        device_name = str(name_val)
                    rec_val = props.get("recommended_max_memory")
                    if isinstance(rec_val, (int, float)) and rec_val > 0:
                        recommended_max = int(rec_val)
            except (ImportError, AttributeError, NotImplementedError):
                pass
        if recommended_max <= 0:
            rec_fn = getattr(mps_mod, "recommended_max_memory", None)
            if callable(rec_fn):
                try:
                    recommended_max = int(rec_fn())
                except (ImportError, AttributeError, NotImplementedError):
                    recommended_max = 0
        total_bytes = (
            int(total_memory_bytes)
            if total_memory_bytes is not None
            else (recommended_max if recommended_max > 0 else _host_memory_bytes())
        )
        allocated = 0
        for attr in ("driver_allocated_memory", "current_allocated_memory", "memory_allocated"):
            fn = getattr(mps_mod, attr, None)
            if callable(fn):
                try:
                    allocated = int(fn())
                    break
                except (ImportError, AttributeError, NotImplementedError):
                    continue
        free_bytes = max(0, total_bytes - max(0, allocated))
        return ProviderEvidence.create(
            provider=self.name,
            accelerator=self.accelerator,
            device_name=device_name,
            compute_capability=(0, 0),
            total_memory_bytes=total_bytes,
            free_memory_bytes=free_bytes,
            supported_dtypes=self.supported_dtypes,
            backends=self.effective_backends(),
        )


@dataclass(frozen=True, slots=True)
class VulkanProvider(_TensorPlayBackendProvider):
    """Vulkan portable compute provider."""

    name: str = "vulkan"
    accelerator: str = "vulkan"
    module_attr: str = "vulkan"
    supported_dtypes: tuple[str, ...] = _VULKAN_DTYPES


@dataclass(frozen=True, slots=True)
class MUSAProvider(_TensorPlayBackendProvider):
    """Moore Threads MUSA accelerator provider."""

    name: str = "musa"
    accelerator: str = "musa"
    module_attr: str = "musa"


@dataclass(frozen=True, slots=True)
class CoreXProvider(_TensorPlayBackendProvider):
    """Iluvatar CoreX accelerator provider."""

    name: str = "corex"
    accelerator: str = "corex"
    module_attr: str = "corex"


@dataclass(frozen=True, slots=True)
class GCUProvider(_TensorPlayBackendProvider):
    """Enflame GCU accelerator provider."""

    name: str = "gcu"
    accelerator: str = "gcu"
    module_attr: str = "gcu"


@dataclass(frozen=True, slots=True)
class MetaXProvider(_TensorPlayBackendProvider):
    """MetaX (MACA / C500 / C550) accelerator provider."""

    name: str = "metax"
    accelerator: str = "metax"
    module_attr: str = "cuda"
    supported_dtypes: tuple[str, ...] = _PORTABLE_DTYPES_FP16_BF16


@dataclass(frozen=True, slots=True)
class MLUProvider(_TensorPlayBackendProvider):
    """Cambricon MLU accelerator provider."""

    name: str = "mlu"
    accelerator: str = "mlu"
    module_attr: str = "mlu"
    supported_dtypes: tuple[str, ...] = _PORTABLE_DTYPES_FP16_BF16


@dataclass(frozen=True, slots=True)
class NPUProvider(_TensorPlayBackendProvider):
    """Ascend NPU accelerator provider."""

    name: str = "npu"
    accelerator: str = "npu"
    module_attr: str = "npu"


@dataclass(frozen=True, slots=True)
class CUDAProvider(_ProviderBase):
    """NVIDIA provider; imports tensorplay only when probed."""

    name: str = "cuda"
    accelerator: str = "cuda"
    supported_dtypes: tuple[str, ...] = _DTYPES
    backends: frozenset[str] = _CUDA_BACKENDS

    def probe(
        self, *, device: str = "cuda", total_memory_bytes: int | None = None
    ) -> ProviderEvidence:
        import tensorplay  # lazy: an unselected provider never imports this

        tensorplay.cuda.synchronize(device)
        free, total = tensorplay.cuda.mem_get_info(device)
        props = tensorplay.cuda.get_device_properties(device)
        if (props.major, props.minor) < (8, 0):
            raise ProviderError("MegaInfer v1 requires NVIDIA Ampere or newer")
        return ProviderEvidence.create(
            provider=self.name,
            accelerator=self.accelerator,
            device_name=props.name,
            compute_capability=(int(props.major), int(props.minor)),
            total_memory_bytes=int(total),
            free_memory_bytes=int(free),
            supported_dtypes=self.supported_dtypes,
            backends=self.effective_backends(),
        )


_PROVIDER_ALIASES: dict[str, str] = {
    "hip": "rocm",
    "maca": "metax",
    "iluvatar": "corex",
    "ix": "corex",
    "ascend": "npu",
    "cambricon": "mlu",
    "enflame": "gcu",
    "moore": "musa",
}


class ProviderRegistry:
    """Factories + disabled set; selects exactly one provider cold."""

    def __init__(
        self,
        factories: Mapping[str, Callable[[], HardwareProvider]],
        *,
        disabled: Iterable[str] = (),
    ) -> None:
        self._factories = dict(factories)
        self._disabled = frozenset(disabled)
        unknown = self._disabled - set(self._factories)
        if unknown:
            raise ProviderError(f"unknown disabled providers {sorted(unknown)}")

    @property
    def disabled(self) -> frozenset[str]:
        return self._disabled

    @property
    def available(self) -> tuple[str, ...]:
        return tuple(sorted(set(self._factories) - self._disabled))

    def select(
        self, *, device: str = "cuda", provider: str | None = None
    ) -> HardwareProvider:
        if provider:
            raw_name = provider.strip().lower()
        else:
            raw_name = device.split(":", 1)[0].strip().lower() or "cpu"
        name = _PROVIDER_ALIASES.get(raw_name, raw_name)
        if name in self._disabled:
            raise ProviderError(f"hardware provider {name!r} is disabled")
        factory = self._factories.get(name)
        if factory is None:
            raise ProviderError(f"unknown hardware provider {name!r}")
        return factory()

    def for_accelerator(self, accelerator: str) -> HardwareProvider:
        for name in self.available:
            instance = self._factories[name]()
            if instance.accelerator == accelerator:
                return instance
        raise ProviderError(f"no provider for accelerator {accelerator!r}")

    def validate(
        self, *, accelerator: str, dtype: str, backends: Iterable[str]
    ) -> None:
        self.for_accelerator(accelerator).validate(dtype=dtype, backends=backends)

    def snapshot(self) -> dict[str, object]:
        return {"available": list(self.available), "disabled": list(sorted(self._disabled))}


def _disabled_from_env() -> tuple[str, ...]:
    raw = os.environ.get(_PROVIDER_ENV, "")
    return tuple(item.strip() for item in raw.split(",") if item.strip())


ALL_CANONICAL_BACKENDS: tuple[str, ...] = (
    "cpu",
    "cuda",
    "rocm",
    "metax",
    "corex",
    "dcu",
    "vulkan",
    "mps",
    "mlu",
    "npu",
    "musa",
    "gcu",
)


DEFAULT_REGISTRY = ProviderRegistry(
    {
        "cpu": CPUProvider,
        "cuda": CUDAProvider,
        "rocm": ROCmProvider,
        "metax": MetaXProvider,
        "corex": CoreXProvider,
        "dcu": DCUProvider,
        "vulkan": VulkanProvider,
        "mps": MPSProvider,
        "mlu": MLUProvider,
        "npu": NPUProvider,
        "musa": MUSAProvider,
        "gcu": GCUProvider,
    },
    disabled=_disabled_from_env(),
)


def probe_hardware(
    *, device: str = "cuda", provider: str | None = None
) -> ProviderEvidence:
    """Select one provider and probe its capability evidence."""

    return DEFAULT_REGISTRY.select(device=device, provider=provider).probe(device=device)


__all__ = [
    "ALL_CANONICAL_BACKENDS",
    "CPUProvider",
    "CUDAProvider",
    "CoreXProvider",
    "DCUProvider",
    "DEFAULT_REGISTRY",
    "GCUProvider",
    "HardwareProvider",
    "MLUProvider",
    "MPSProvider",
    "MUSAProvider",
    "MetaXProvider",
    "NPUProvider",
    "ProviderError",
    "ProviderEvidence",
    "ProviderRegistry",
    "ROCmProvider",
    "VulkanProvider",
    "probe_hardware",
]
