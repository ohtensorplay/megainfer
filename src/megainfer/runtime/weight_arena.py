"""VMM-backed parameter allocation for resident model weights.

A :class:`VMMWeightAllocator` owns one named ``weights`` region inside a CUDA
virtual-memory arena.  Model construction helpers allocate parameters from the
active allocator context so loading a checkpoint writes directly into fixed
virtual addresses.  An in-place weight update therefore changes bytes without
moving any parameter address, which keeps captured graphs valid.
"""

from __future__ import annotations

import contextlib
import contextvars
from typing import Iterator

import tensorplay
import tensorplay.nn as nn

_CURRENT_ALLOCATOR: contextvars.ContextVar["VMMWeightAllocator | None"] = (
    contextvars.ContextVar("megainfer_weight_allocator", default=None)
)
_DEFAULT_ALIGNMENT = 256


class WeightArenaError(RuntimeError):
    """Raised when a VMM weight allocation cannot be served."""


def _device_index(device: object) -> int | None:
    parsed = tensorplay.device(device)
    if parsed.type != "cuda":
        return None
    index = parsed.index
    if index is None or int(index) < 0:
        return int(tensorplay.cuda.current_device())
    return int(index)


class VMMWeightAllocator:
    """Allocate fixed-address parameter bytes inside one named VMM region."""

    def __init__(
        self,
        device: object,
        reserve_bytes: int,
        *,
        region_name: str = "weights",
        alignment: int = _DEFAULT_ALIGNMENT,
        arena: object | None = None,
    ) -> None:
        index = _device_index(device)
        if index is None:
            raise WeightArenaError("VMM weight arena requires a CUDA device")
        if int(reserve_bytes) <= 0:
            raise WeightArenaError("VMM weight arena reserve must be positive")
        if arena is None:
            try:
                probe = tensorplay.cuda.VMMArena(index, 4)
            except Exception as exc:
                raise WeightArenaError(
                    f"CUDA VMM is unavailable for the weight arena: {exc}"
                ) from exc
            chunk = int(probe.chunk_size)
            del probe
            reservation = ((int(reserve_bytes) + chunk - 1) // chunk) * chunk
            arena = tensorplay.cuda.VMMArena(index, reservation)
        else:
            chunk = int(arena.chunk_size)
            if int(arena.device) != index:
                raise WeightArenaError(
                    "shared VMM arena belongs to a different CUDA device"
                )
        region_bytes = ((int(reserve_bytes) + chunk - 1) // chunk) * chunk
        region = arena.add_region(region_name, region_bytes)
        self.device_index = index
        self.chunk_size = chunk
        self.alignment = max(1, int(alignment))
        self._arena = arena
        self._region = region
        self._offset = 0
        self._tensor_count = 0
        self._allocated_bytes = 0

    @property
    def arena(self) -> object:
        return self._arena

    @property
    def device(self) -> tensorplay.device:
        return tensorplay.device(f"cuda:{self.device_index}")

    @property
    def region_name(self) -> str:
        return self._region.name

    @property
    def base(self) -> int:
        return int(self._region.base)

    @property
    def size(self) -> int:
        return int(self._region.size)

    @property
    def used_bytes(self) -> int:
        return self._offset

    @property
    def allocated_bytes(self) -> int:
        return self._allocated_bytes

    @property
    def tensor_count(self) -> int:
        return self._tensor_count

    @property
    def mapped_bytes(self) -> int:
        return int(self._region.mapped_bytes)

    def matches_device(self, device: object) -> bool:
        return _device_index(device) == self.device_index

    def contains(self, tensor: tensorplay.Tensor) -> bool:
        pointer = int(tensor.data_ptr())
        return self.base <= pointer < self.base + self.size

    def empty(
        self,
        shape: tuple[int, ...],
        dtype: tensorplay.dtype,
    ) -> tensorplay.Tensor:
        dimensions = tuple(int(dim) for dim in shape)
        itemsize = int(tensorplay.empty((), dtype=dtype).element_size())
        elements = 1
        for dim in dimensions:
            elements *= dim
        nbytes = elements * itemsize
        start = (
            (self._offset + self.alignment - 1) // self.alignment
        ) * self.alignment
        end = start + nbytes
        if end > self.size:
            raise WeightArenaError(
                "VMM weight region exhausted: requested "
                f"{nbytes} bytes at offset {start}, capacity {self.size}"
            )
        if nbytes:
            first_chunk = (start // self.chunk_size) * self.chunk_size
            last_chunk = (
                (end + self.chunk_size - 1) // self.chunk_size
            ) * self.chunk_size
            self._region.map(first_chunk, last_chunk - first_chunk)
            tensor = self._region.tensor(dimensions, dtype, offset=start)
        else:
            tensor = tensorplay.empty(
                dimensions, dtype=dtype, device=self.device
            )
        self._offset = end
        self._allocated_bytes += nbytes
        self._tensor_count += 1
        return tensor

    def unmap(self) -> bool:
        if self._region.mapped_bytes == 0:
            return False
        self._region.unmap()
        return True

    def map(self) -> bool:
        if self._offset == 0:
            return False
        mapped_end = (
            (self._offset + self.chunk_size - 1) // self.chunk_size
        ) * self.chunk_size
        if self._region.mapped_bytes == mapped_end:
            return False
        self._region.map(0, mapped_end)
        return True


def current_weight_allocator(device: object) -> VMMWeightAllocator | None:
    allocator = _CURRENT_ALLOCATOR.get()
    if allocator is None or not allocator.matches_device(device):
        return None
    return allocator


@contextlib.contextmanager
def use_weight_allocator(
    allocator: VMMWeightAllocator | None,
) -> Iterator[VMMWeightAllocator | None]:
    token = _CURRENT_ALLOCATOR.set(allocator)
    try:
        yield allocator
    finally:
        _CURRENT_ALLOCATOR.reset(token)


def allocated_tensor(
    shape: tuple[int, ...],
    *,
    device: object,
    dtype: tensorplay.dtype,
) -> tensorplay.Tensor:
    allocator = current_weight_allocator(device)
    if allocator is not None:
        return allocator.empty(tuple(int(dim) for dim in shape), dtype)
    return tensorplay.empty(shape, device=device, dtype=dtype)


def allocated_parameter(
    shape: tuple[int, ...],
    *,
    device: object,
    dtype: tensorplay.dtype,
    requires_grad: bool = False,
) -> nn.Parameter:
    return nn.Parameter(
        allocated_tensor(shape, device=device, dtype=dtype),
        requires_grad=requires_grad,
    )


def adopt_parameters_into_arena(
    model: nn.Module,
    allocator: VMMWeightAllocator | None,
) -> int:
    """Move any parameter created outside the allocator scope into the arena.

    Module constructors such as ``nn.Linear``, ``nn.Embedding`` and the vision
    tower allocate their parameters through the ordinary device allocator.
    Re-allocate those tensors inside the arena after construction, copy their
    loaded values once, and rebind every module slot while preserving shared
    parameter identity.  Parameters already backed by the arena (including
    views into an arena allocation) are left untouched.
    """

    if allocator is None:
        return 0
    replacements: dict[int, nn.Parameter] = {}
    pending: list[tuple[nn.Module, str, nn.Parameter]] = []
    for module in model.modules():
        parameters = getattr(module, "_parameters", None)
        if not parameters:
            continue
        for name, parameter in parameters.items():
            if parameter is None or allocator.contains(parameter):
                continue
            if not allocator.matches_device(parameter.device):
                raise WeightArenaError(
                    "cannot adopt a parameter on a different CUDA device"
                )
            replacement = replacements.get(id(parameter))
            if replacement is None:
                storage = allocator.empty(
                    tuple(int(dim) for dim in parameter.shape),
                    parameter.dtype,
                )
                with tensorplay.no_grad():
                    storage.copy_(parameter.detach())
                replacement = nn.Parameter(
                    storage,
                    requires_grad=parameter.requires_grad,
                )
                replacements[id(parameter)] = replacement
            pending.append((module, name, replacement))
    for module, name, replacement in pending:
        module._parameters[name] = replacement
    return len(replacements)


__all__ = [
    "VMMWeightAllocator",
    "WeightArenaError",
    "adopt_parameters_into_arena",
    "allocated_parameter",
    "allocated_tensor",
    "current_weight_allocator",
    "use_weight_allocator",
]
