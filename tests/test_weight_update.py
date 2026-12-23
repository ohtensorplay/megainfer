from __future__ import annotations

import hashlib

import pytest
import tensorplay

from megainfer.runtime.cache import KVCacheError, KVCacheManager
from megainfer.runtime.collectives import RecordingCollectiveGroup
from megainfer.runtime.weight_identity import (
    ParameterDigest,
    combine_tp_digests,
    parameter_digest,
)


class _NamedParamsModel:
    def __init__(self, params: dict[str, tensorplay.Tensor]) -> None:
        self._params = params

    def named_parameters(self):
        return iter(self._params.items())


def test_parameter_digest_is_order_independent_and_value_sensitive() -> None:
    weight = tensorplay.arange(12, dtype=tensorplay.float32).reshape(3, 4)
    bias = tensorplay.tensor([1.0, 2.0, 3.0, 4.0])

    first = parameter_digest(
        _NamedParamsModel({"weight": weight, "bias": bias})
    )
    reordered = parameter_digest(
        _NamedParamsModel({"bias": bias, "weight": weight})
    )
    assert isinstance(first, ParameterDigest)
    assert len(first.digest) == 64
    assert first.tensor_count == 2
    assert first.total_bytes == 16 * 4
    assert reordered == first

    changed = parameter_digest(
        _NamedParamsModel({"weight": weight + 1.0, "bias": bias})
    )
    assert changed.digest != first.digest
    assert changed.total_bytes == first.total_bytes

    renamed = parameter_digest(
        _NamedParamsModel({"other": weight, "bias": bias})
    )
    assert renamed.digest != first.digest


def test_parameter_digest_handles_bfloat16_and_unsigned_dtypes() -> None:
    first = parameter_digest(
        _NamedParamsModel(
            {
                "bf16": tensorplay.ones((2, 2), dtype=tensorplay.bfloat16),
                "u8": tensorplay.arange(8, dtype=tensorplay.uint8),
            }
        )
    )
    second = parameter_digest(
        _NamedParamsModel(
            {
                "bf16": tensorplay.zeros((2, 2), dtype=tensorplay.bfloat16),
                "u8": tensorplay.arange(8, dtype=tensorplay.uint8),
            }
        )
    )
    assert len(first.digest) == 64
    assert first.digest != second.digest
    # 4 bf16 elements (8 bytes) + 8 u8 elements (8 bytes)
    assert first.total_bytes == 16


def test_parameter_digest_canonical_vector_matches_weight_fabric() -> None:
    bf16 = tensorplay.frombuffer(
        memoryview(bytes([1, 2, 3, 4])), dtype=tensorplay.bfloat16
    ).reshape((2,))
    u8 = tensorplay.frombuffer(memoryview(b"\x05"), dtype=tensorplay.uint8)
    digest = parameter_digest(_NamedParamsModel({"b": u8, "a": bf16}))
    # Shared canonical framing with megaRL's WeightSnapshot digest.
    assert (
        digest.digest
        == "754c800f9ee9c1eb08604172fab95e1aea94fbe8d430cb31adf2c7af3f51e526"
    )


def test_combine_tp_digests_is_ordered_and_rank_independent_shape() -> None:
    rank0 = hashlib.sha256(b"rank0").hexdigest()
    rank1 = hashlib.sha256(b"rank1").hexdigest()
    combined = combine_tp_digests([rank0, rank1])
    assert len(combined) == 64
    assert combined == combine_tp_digests([rank0, rank1])
    assert combined != combine_tp_digests([rank1, rank0])
    assert combined != combine_tp_digests([rank0, rank0])
    with pytest.raises(ValueError):
        combine_tp_digests([])
    with pytest.raises(ValueError):
        combine_tp_digests(["short"])


def test_recording_collective_gathers_custom_rank_digests() -> None:
    group = RecordingCollectiveGroup(
        rank=1,
        world_size=2,
        gather=lambda value, rank: [f"rank0-{value}", f"rank1-{value}"],
    )
    assert group.all_gather_object("x") == ["rank0-x", "rank1-x"]


def test_cache_invalidation_releases_prefix_pages_and_rejects_live_requests() -> None:
    manager = KVCacheManager(
        num_pages=6,
        page_size=2,
        max_sequences=4,
        max_model_len=16,
        device="cpu",
        enable_prefix_cache=True,
    )
    tokens = (1, 2, 3, 4, 5)
    manager.admit_with_prefix("req", tokens)
    manager.ensure_tokens("req", 4)
    manager.publish_prefix("req", tokens, cached_tokens=4)

    with pytest.raises(KVCacheError, match="requests are active"):
        manager.invalidate_prefix_cache()

    manager.release("req")
    assert manager.reclaimable_pages == 2
    released = manager.invalidate_prefix_cache()
    assert released == 2
    assert manager.reclaimable_pages == 0
    assert manager.available_pages == manager.total_pages
    assert manager.stats().prefix is not None
    assert manager.stats().prefix.cached_pages == 0

    # After invalidation the same tokens no longer hit the radix tree.
    follow_up = manager.admit_with_prefix("next", tokens)
    assert follow_up.cached_tokens == 0
    manager.release("next")
    manager.assert_integrity()


def test_cache_invalidation_is_a_noop_without_prefix_cache() -> None:
    manager = KVCacheManager(
        num_pages=4,
        page_size=2,
        max_sequences=2,
        max_model_len=8,
        device="cpu",
        enable_prefix_cache=False,
    )
    assert manager.invalidate_prefix_cache() == 0


def test_engine_update_weights_combines_tp_rank_digests(tmp_path, monkeypatch):
    from types import MethodType, SimpleNamespace

    from megainfer.runtime.engine import Engine

    checkpoint = tmp_path / "weights.safetensors"
    checkpoint.write_bytes(b"placeholder")

    class _FakeModel:
        def __init__(self, initial: float, delta: float) -> None:
            self.weight = tensorplay.tensor([initial], dtype=tensorplay.float32)
            self.delta = delta

        def named_parameters(self):
            return iter((("weight", self.weight),))

        def load_weights(self, path):
            assert path == checkpoint
            self.weight.copy_(self.weight + self.delta)
            return SimpleNamespace(total_bytes=4)

    class _FakeCache:
        def __init__(self) -> None:
            self.invalidations = 0

        def invalidate_prefix_cache(self) -> int:
            self.invalidations += 1
            return 3

    class _FakeVisionCache:
        def __init__(self) -> None:
            self.resets = 0

        def reset(self) -> None:
            self.resets += 1

    def make_engine(initial: float, delta: float):
        model = _FakeModel(initial, delta)
        cache = _FakeCache()
        vision = _FakeVisionCache()
        scheduler = SimpleNamespace(is_idle=True, cache_namespace="")
        engine = SimpleNamespace(
            model=model,
            cache_manager=cache,
            vision_cache=vision,
            scheduler=scheduler,
            tp_group=None,
            weight_version=0,
            weight_digest="startup",
            _weight_update_counter=0,
            _sleep_level=0,
            _sleep_kv_unmapped=False,
            _sleep_weights_unmapped=False,
            _weight_source_kind="disk",
            _weight_source_path=str(checkpoint),
        )
        for name in (
            "_require_awake",
            "_local_and_combined_digest",
            "_finish_weight_update",
        ):
            setattr(engine, name, MethodType(getattr(Engine, name), engine))
        return engine, model

    rank0, model0 = make_engine(1.0, 0.5)
    rank1, model1 = make_engine(10.0, 0.25)
    initial_local0 = parameter_digest(
        _NamedParamsModel(
            {"weight": tensorplay.tensor([1.0], dtype=tensorplay.float32)}
        )
    ).digest
    initial_local1 = parameter_digest(
        _NamedParamsModel(
            {"weight": tensorplay.tensor([10.0], dtype=tensorplay.float32)}
        )
    ).digest
    expected_local0 = parameter_digest(
        _NamedParamsModel(
            {"weight": tensorplay.tensor([1.5], dtype=tensorplay.float32)}
        )
    ).digest
    expected_local1 = parameter_digest(
        _NamedParamsModel(
            {"weight": tensorplay.tensor([10.25], dtype=tensorplay.float32)}
        )
    ).digest
    before_locals = {initial_local0, initial_local1}
    after_locals = {expected_local0, expected_local1}

    def gather(value, rank):
        if value in before_locals:
            return [initial_local0, initial_local1]
        if value in after_locals:
            return [expected_local0, expected_local1]
        raise AssertionError(f"unexpected local digest {value!r}")

    gathering = RecordingCollectiveGroup(rank=0, world_size=2, gather=gather)
    rank0.tp_group = gathering
    rank1.tp_group = gathering

    result0 = Engine.update_weights(rank0, str(checkpoint))
    result1 = Engine.update_weights(rank1, str(checkpoint))
    expected_before = combine_tp_digests([initial_local0, initial_local1])
    expected_combined = combine_tp_digests([expected_local0, expected_local1])
    assert result0["digest"] == result1["digest"] == expected_combined
    assert result0["before_digest"] == result1["before_digest"] == expected_before
    assert expected_combined not in (expected_local0, expected_local1)
    assert expected_combined != expected_before
    assert rank0.weight_digest == rank1.weight_digest == expected_combined
    assert rank0.weight_version == rank1.weight_version == 1
    assert rank0.scheduler.cache_namespace == f"weights:{expected_combined}"
    assert rank1.scheduler.cache_namespace == f"weights:{expected_combined}"
    assert rank0.cache_manager.invalidations == 1
    assert rank1.cache_manager.invalidations == 1
    assert rank0.vision_cache.resets == 1
    assert rank1.vision_cache.resets == 1
    assert result0["kv_pages_invalidated"] == 3
