from __future__ import annotations

import pytest
import tensorplay

from megainfer.runtime.weight_arena import (
    VMMWeightAllocator,
    WeightArenaError,
    adopt_parameters_into_arena,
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


def test_shared_vmm_arena_hosts_weights_and_kv_regions_independently() -> None:
    from megainfer.runtime.cache import PagedKVCache

    probe = tensorplay.cuda.VMMArena(0, 4)
    chunk = int(probe.chunk_size)
    del probe
    arena = tensorplay.cuda.VMMArena(0, 4 * chunk)
    allocator = VMMWeightAllocator("cuda:0", chunk, arena=arena)
    with use_weight_allocator(allocator):
        weight = allocated_parameter(
            (8,), device="cuda:0", dtype=tensorplay.float32
        )
    weight.copy_(tensorplay.arange(8, dtype=tensorplay.float32))
    expected = weight.cpu().clone()
    cache = PagedKVCache(
        num_layers=1,
        num_pages=2,
        page_size=4,
        num_kv_heads=1,
        head_dim=2,
        dtype=tensorplay.float16,
        device="cuda:0",
        use_vmm=True,
        vmm_arena=arena,
    )
    assert [info.name for info in arena.regions()] == [
        "weights",
        "kv_key",
        "kv_value",
    ]
    assert cache.vmm_arena is allocator.arena is arena
    weight_ptr = weight.data_ptr()
    key_ptr = cache.key.data_ptr()
    assert weight_ptr >= allocator.base
    assert key_ptr >= cache.vmm_arena.base

    # Releasing KV pages must leave the weights region mapped and intact.
    assert cache.unmap_vmm() is True
    assert not cache.is_vmm_mapped
    assert allocator.mapped_bytes > 0
    assert weight.data_ptr() == weight_ptr
    assert tensorplay.equal(weight.cpu(), expected)
    assert cache.map_vmm() is True
    assert cache.key.data_ptr() == key_ptr

    # Releasing weights likewise leaves the mapped KV region alone.
    assert allocator.unmap() is True
    assert allocator.mapped_bytes == 0
    assert cache.is_vmm_mapped
    assert cache.key.data_ptr() == key_ptr
    assert allocator.map() is True
    weight.copy_(expected)
    assert tensorplay.equal(weight.cpu(), expected)


def test_adopt_parameters_into_arena_preserves_values_and_identity() -> None:
    import tensorplay.nn as nn

    class Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(16, 8, device="cuda:0")
            self.proj = nn.Linear(8, 4, device="cuda:0")
            # Two slots may share one parameter object (e.g. tied weights).
            self.alias = self.proj.weight

    probe = tensorplay.cuda.VMMArena(0, 4)
    chunk = int(probe.chunk_size)
    del probe
    allocator = VMMWeightAllocator("cuda:0", 2 * chunk)
    model = Tiny()
    with tensorplay.no_grad():
        model.embed.weight.copy_(
            tensorplay.arange(
                128, dtype=tensorplay.float32, device="cuda:0"
            ).reshape(16, 8)
        )
        model.proj.weight.copy_(
            tensorplay.arange(
                32, dtype=tensorplay.float32, device="cuda:0"
            ).reshape(4, 8)
        )
    old_embed = model.embed.weight.detach().cpu().clone()
    old_proj = model.proj.weight.detach().cpu().clone()
    old_alias = model.alias
    assert not allocator.contains(model.embed.weight)
    assert not allocator.contains(model.proj.weight)

    # Embedding weight, Linear weight, and Linear bias are distinct
    # parameters; the tied alias must share the adopted projection weight.
    adopted = adopt_parameters_into_arena(model, allocator)
    assert adopted == 3
    assert allocator.tensor_count == 3
    assert model.embed.weight is not old_alias
    assert model.alias is model.proj.weight
    assert model.proj.weight is not old_alias
    assert allocator.contains(model.embed.weight)
    assert allocator.contains(model.proj.weight)
    assert allocator.contains(model.proj.bias)
    assert tensorplay.equal(model.embed.weight.cpu(), old_embed)
    assert tensorplay.equal(model.proj.weight.cpu(), old_proj)

    pointers = {
        name: parameter.data_ptr()
        for name, parameter in model.named_parameters()
    }
    assert adopt_parameters_into_arena(model, allocator) == 0
    assert {
        name: parameter.data_ptr()
        for name, parameter in model.named_parameters()
    } == pointers
    assert allocator.unmap() is True
    assert allocator.map() is True
    assert {
        name: parameter.data_ptr()
        for name, parameter in model.named_parameters()
    } == pointers
