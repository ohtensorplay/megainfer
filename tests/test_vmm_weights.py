from __future__ import annotations

import pytest
import tensorplay

from megalm.runtime.weight_arena import (
    VMMWeightAllocator,
    WeightArenaError,
    allocated_parameter,
    allocated_tensor,
    use_weight_allocator,
)


def _vmm_supported() -> bool:
    if not tensorplay.cuda.is_available():
        return False
    try:
        from tensorplay.cuda import _lcuda

        return hasattr(_lcuda, "_VMMArena")
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _vmm_supported(),
    reason="VMM weight arena requires TensorPlay CUDA VMM support",
)


def test_vmm_weight_allocator_allocates_parameters_in_named_region() -> None:
    probe = tensorplay.cuda.VMMArena(0, 4)
    chunk = int(probe.chunk_size)
    del probe
    allocator = VMMWeightAllocator("cuda:0", 2 * chunk)
    assert allocator.region_name == "weights"
    assert allocator.device == tensorplay.device("cuda:0")

    with use_weight_allocator(allocator):
        weight = allocated_parameter(
            (8,), device="cuda:0", dtype=tensorplay.float32
        )
        bias = allocated_parameter(
            (4, 4), device="cuda:0", dtype=tensorplay.float16
        )
        scratch = allocated_tensor(
            (2,), device="cuda:0", dtype=tensorplay.float32
        )
    assert allocator.tensor_count == 3
    assert allocator.allocated_bytes == 32 + 32 + 8
    assert allocator.used_bytes >= allocator.allocated_bytes
    assert allocator.mapped_bytes > 0
    assert allocator.base <= weight.data_ptr() < allocator.base + allocator.size
    assert allocator.contains(weight)
    assert allocator.contains(bias)
    assert allocator.contains(scratch)
    assert weight.data_ptr() < bias.data_ptr() < scratch.data_ptr()
    for tensor in (weight, bias, scratch):
        assert (tensor.data_ptr() - allocator.base) % allocator.alignment == 0

    weight.copy_(tensorplay.arange(8, dtype=tensorplay.float32))
    expected = weight.cpu().clone()
    pointer = weight.data_ptr()
    assert allocator.unmap() is True
    assert allocator.unmap() is False
    assert allocator.mapped_bytes == 0
    assert weight.data_ptr() == pointer
    assert allocator.map() is True
    assert allocator.map() is False
    assert weight.data_ptr() == pointer
    assert allocator.mapped_bytes > 0
    weight.copy_(expected)
    assert tensorplay.equal(weight.cpu(), expected)

    # Allocations outside an active scope use the ordinary device allocator.
    outside = allocated_parameter(
        (4,), device="cuda:0", dtype=tensorplay.float32
    )
    assert not allocator.contains(outside)

    with pytest.raises(WeightArenaError, match="CUDA device"):
        VMMWeightAllocator("cpu", 1024)
    with pytest.raises(WeightArenaError, match="exhausted"):
        tiny = VMMWeightAllocator("cuda:0", chunk)
        with use_weight_allocator(tiny):
            allocated_parameter(
                (chunk + 1,), device="cuda:0", dtype=tensorplay.uint8
            )
