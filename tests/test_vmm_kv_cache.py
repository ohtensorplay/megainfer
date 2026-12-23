from __future__ import annotations

import hashlib
import time

import pytest
import tensorplay

from megainfer.runtime.cache import KVCacheError, KVCacheManager, PagedKVCache
from megainfer.runtime.kv_offload import (
    HostKVTier,
    TensorCopier,
    TieredKVOffload,
)
from megainfer.runtime.radix_cache import RadixKey

PAGE = 4
TOKENS = tuple(range(8))
IDENTITY = "megainfer-vmm-kv-test"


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
    reason="VMM-backed KV cache requires TensorPlay CUDA VMM support",
)


def _identity_digest() -> bytes:
    return hashlib.blake2b(IDENTITY.encode(), digest_size=32).digest()


def _arena(pages: int = 8) -> PagedKVCache:
    return PagedKVCache(
        num_layers=2,
        num_pages=pages,
        page_size=PAGE,
        num_kv_heads=1,
        head_dim=2,
        dtype=tensorplay.float16,
        device="cuda:0",
        use_vmm=True,
    )


def _host(pages: int = 8) -> HostKVTier:
    return HostKVTier(
        identity_digest=_identity_digest(),
        rows=2,
        page_size=PAGE,
        num_kv_heads=1,
        head_dim=2,
        dtype=tensorplay.float16,
        capacity_bytes=pages * 64,
        copier=TensorCopier(asynchronous=False),
        pin_memory=False,
    )


def _offload(host: HostKVTier) -> TieredKVOffload:
    return TieredKVOffload(identity=IDENTITY, host=host)


def _manager(
    offload: TieredKVOffload | None,
    cache: PagedKVCache,
    *,
    pages: int = 8,
) -> KVCacheManager:
    return KVCacheManager(
        num_pages=pages,
        page_size=PAGE,
        max_sequences=4,
        max_model_len=32,
        device="cuda:0",
        enable_prefix_cache=True,
        offload=offload,
        offload_key=cache.key if offload is not None else None,
        offload_value=cache.value if offload is not None else None,
        kv_vmm=cache,
    )


def _fill(cache: PagedKVCache, page: int, value: float) -> None:
    for row in range(2):
        cache.key[row, page].fill_(value)
        cache.value[row, page].fill_(value + 10)


def _page_value(tensor: tensorplay.Tensor, page: int) -> float:
    return float(tensor[0, page, 0, 0, 0].item())


def test_vmm_paged_cache_regions_keep_addresses_across_remap() -> None:
    cache = _arena()
    assert cache.uses_vmm
    assert cache.is_vmm_mapped
    assert cache.vmm_mapped_bytes >= cache.nbytes
    key_ptr = cache.key.data_ptr()
    value_ptr = cache.value.data_ptr()

    _fill(cache, 1, 3.0)
    key_page = cache.key[0, 1].cpu().clone()
    assert _page_value(cache.key, 1) == 3.0
    assert _page_value(cache.value, 1) == 13.0

    assert cache.unmap_vmm() is True
    assert cache.unmap_vmm() is False
    assert not cache.is_vmm_mapped
    assert cache.vmm_mapped_bytes == 0
    assert cache.key.data_ptr() == key_ptr
    assert cache.value.data_ptr() == value_ptr

    assert cache.map_vmm() is True
    assert cache.map_vmm() is False
    assert cache.is_vmm_mapped
    assert cache.vmm_mapped_bytes >= cache.nbytes
    assert cache.key.data_ptr() == key_ptr
    assert cache.value.data_ptr() == value_ptr

    cache.key[0, 1].copy_(key_page)
    assert tensorplay.equal(cache.key[0, 1].cpu(), key_page)

    with pytest.raises(KVCacheError, match="CUDA device"):
        PagedKVCache(
            num_layers=1,
            num_pages=2,
            page_size=2,
            num_kv_heads=1,
            head_dim=2,
            dtype=tensorplay.float16,
            device="cpu",
            use_vmm=True,
        )


def test_vmm_paged_cache_quantized_inline_scale_views_survive_remap() -> None:
    from megainfer.runtime.kv_quant import KVQuantConfig, KVQuantMode, kv_scale_of

    quant = KVQuantConfig(tensorplay.uint8, mode=KVQuantMode.INT4_PER_TOKEN_HEAD)
    cache = PagedKVCache(
        num_layers=2,
        num_pages=4,
        page_size=8,
        num_kv_heads=4,
        head_dim=64,
        dtype=tensorplay.float16,
        device="cuda:0",
        quant=quant,
        use_vmm=True,
    )
    key, _ = cache.layer(0)
    scale = kv_scale_of(key)
    assert scale is not None
    scale.fill_(2.0)
    assert float(scale[0, 0, 0].item()) == 2.0
    key_ptr = cache.key.data_ptr()
    assert cache.unmap_vmm()
    assert cache.map_vmm()
    assert cache.key.data_ptr() == key_ptr
    key_again, _ = cache.layer(0)
    scale_again = kv_scale_of(key_again)
    assert scale_again is not None
    assert scale_again.data_ptr() == scale.data_ptr()


def test_manager_unmaps_vmm_kv_across_host_offload_roundtrip() -> None:
    cache = _arena()
    offload = _offload(_host())
    manager = _manager(offload, cache)
    key = RadixKey.from_tokens(TOKENS, page_size=PAGE)
    key_ptr = cache.key.data_ptr()
    value_ptr = cache.value.data_ptr()

    manager.admit("author")
    slots = manager.slot_mapping("author", 0, key.token_count)
    for page in sorted({slot // PAGE for slot in slots}):
        _fill(cache, page, float(page + 1))
    manager.publish_prefix("author", key, cached_tokens=key.token_count)
    manager.poll_offload(block=True, timeout_s=1.0)
    manager.release("author")
    assert manager.invalidate_prefix_cache() == 2

    deadline = time.monotonic() + 5.0
    while manager.free_pages != manager.total_pages:
        assert time.monotonic() < deadline
        manager.poll_offload()
        time.sleep(0.01)

    assert manager.unmap_kv() is True
    assert manager.unmap_kv() is False
    assert not cache.is_vmm_mapped
    assert cache.vmm_mapped_bytes == 0

    # The next admission maps the arena before reserving promotion pages.
    admission = manager.admit_with_prefix("reader", key)
    assert cache.is_vmm_mapped
    assert cache.key.data_ptr() == key_ptr
    assert cache.value.data_ptr() == value_ptr
    assert admission.cached_tokens == 0
    assert admission.pending_promotion
    outcomes = manager.poll_offload(block=True, timeout_s=1.0)
    assert len(outcomes) == 1 and outcomes[0].ready
    assert outcomes[0].cached_tokens == len(TOKENS)
    assert manager.shared_prefix_tokens("reader") == len(TOKENS)
    for index, page in enumerate(manager.page_ids("reader")):
        assert _page_value(cache.key, page) == float(index + 1)
        assert _page_value(cache.value, page) == float(index + 11)
    manager.release("reader")
    manager.assert_integrity()


def test_manager_refuses_unmap_while_pages_are_owned_then_remaps_on_ensure() -> None:
    cache = _arena()
    manager = _manager(None, cache)
    manager.admit("live")
    manager.slot_mapping("live", 0, PAGE)
    with pytest.raises(KVCacheError, match="owned"):
        manager.unmap_kv()
    manager.release("live")
    manager.assert_integrity()
    assert manager.unmap_kv() is True
    assert not cache.is_vmm_mapped

    manager.admit("next")
    manager.slot_mapping("next", 0, PAGE)
    assert cache.is_vmm_mapped
    manager.release("next")
    manager.assert_integrity()
