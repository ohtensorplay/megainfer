"""Engine-level weight swap identity/cache-invalidation test on a tiny model."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import tensorplay
from tensorplay.serialization import load, save

from megainfer.kernels.ops import KernelPolicy
from megainfer.models.generic_causal_lm.config import GenericCausalLMConfig
from megainfer.models.generic_causal_lm.model import GenericCausalLM
from megainfer.runtime.cache import KVCacheManager
from megainfer.runtime.engine import Engine, EngineConfig, EngineError
from megainfer.runtime.weight_identity import parameter_digest

pytestmark = pytest.mark.skipif(
    not tensorplay.cuda.is_available(),
    reason="Engine weight update integration test requires CUDA",
)


def _write_tokenizer(root: Path) -> None:
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers

    vocab = {"<unk>": 0, **{chr(code): code for code in range(32, 127)}}
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split(
        pattern=Regex("(.)"), behavior="isolated"
    )
    tokenizer.save(str(root / "tokenizer.json"))
    (root / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<unk>", "pad_token": None}), encoding="utf-8"
    )
    (root / "chat_template.jinja").write_text(
        "{% for message in messages %}{{ message['content'] }}{% endfor %}",
        encoding="utf-8",
    )


def _write_tiny_checkpoint(root: Path, *, bump: float = 0.0) -> None:
    root.mkdir(parents=True, exist_ok=True)
    _write_tokenizer(root)
    (root / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "hidden_size": 16,
                "intermediate_size": 16,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "vocab_size": 128,
                "max_position_embeddings": 64,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
            }
        ),
        encoding="utf-8",
    )
    config = GenericCausalLMConfig(
        model_type="llama",
        vocab_size=128,
        hidden_size=16,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        rope_theta=10_000.0,
        tie_word_embeddings=False,
        qkv_bias=False,
        qk_norm=False,
        num_experts=0,
        experts_per_token=0,
        moe_intermediate_size=0,
        norm_topk_prob=False,
        decoder_sparse_step=1,
        mlp_only_layers=(),
    )
    tensorplay.manual_seed(1234)
    model = GenericCausalLM(
        config,
        device="cpu",
        dtype=tensorplay.float32,
        kernel_policy=KernelPolicy(use_triton=False),
    )
    sources: dict[str, tensorplay.Tensor] = {}
    for name, parameter in model.named_parameters():
        value = parameter.detach().clone()
        if bump and name == "model.embed_tokens.weight":
            value = value + bump
        if name == "model.layers.0.self_attn.qkv_proj.weight":
            attention = model.model.layers[0].self_attn
            offsets = {
                "q_proj": (0, attention.query_width),
                "k_proj": (
                    attention.query_width,
                    attention.query_width + attention.kv_width,
                ),
                "v_proj": (
                    attention.query_width + attention.kv_width,
                    attention.query_width + 2 * attention.kv_width,
                ),
            }
            for projection, (start, end) in offsets.items():
                sources[
                    f"model.layers.0.self_attn.{projection}.weight"
                ] = value[start:end]
            continue
        if name == "model.layers.0.mlp.gate_up_weight":
            intermediate = config.intermediate_size
            sources["model.layers.0.mlp.gate_proj.weight"] = value[:intermediate]
            sources["model.layers.0.mlp.up_proj.weight"] = value[intermediate:]
            continue
        source_name = "lm_head.weight" if name == "lm_head_weight" else name
        sources[source_name] = value
    save(sources, str(root / "model.safetensors"))


def _config(model_path: Path) -> EngineConfig:
    return EngineConfig(
        model_path=model_path,
        device="cuda",
        dtype="bfloat16",
        page_size=16,
        max_cache_tokens=64,
        max_model_len=64,
        max_num_sequences=2,
        max_num_batched_tokens=16,
        prefill_chunk_size=16,
        enable_cuda_graph=False,
        use_triton=False,
        cpu_intraop_threads=2,
        gpu_memory_utilization=0.2,
        min_runtime_memory_bytes=64 * 1024**2,
    )


def test_engine_update_weights_reports_live_digest_and_invalidates_kv(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_tiny_checkpoint(first)
    _write_tiny_checkpoint(second, bump=1.0)

    engine = Engine(_config(first))
    try:
        assert engine.weight_version == 0
        assert engine.descriptor()["weights"]["version"] == 0

        tokens = tuple(range(1, 34))
        engine.cache_manager.admit_with_prefix("warm", tokens)
        engine.cache_manager.ensure_tokens("warm", 32)
        engine.cache_manager.publish_prefix("warm", tokens, cached_tokens=32)
        engine.cache_manager.release("warm")
        assert engine.cache_manager.reclaimable_pages == 2
        before_digest = parameter_digest(engine.model).digest

        result = engine.update_weights(str(second))
        assert result["ok"] is True
        assert len(result["digest"]) == 64
        assert result["digest"] != before_digest
        assert result["before_digest"] == before_digest
        assert result["version"] == 1
        assert result["kv_pages_invalidated"] == 2
        assert engine.weight_version == 1
        assert engine.weight_digest == result["digest"]
        assert engine.scheduler.cache_namespace == f"weights:{result['digest']}"
        assert engine.descriptor()["weights"] == {
            "digest": result["digest"],
            "version": 1,
        }
        # Every cached prefix page was released back to the free pool.
        assert engine.cache_manager.reclaimable_pages == 0
        assert engine.cache_manager.available_pages == engine.cache_manager.total_pages
        engine.cache_manager.assert_integrity()

        with pytest.raises(EngineError, match="does not match expected digest"):
            engine.update_weights(str(second), expected_digest="0" * 64)
        assert engine.weight_version == 2
    finally:
        engine.tp_group.close()


def test_engine_vmm_kv_cache_configures_manager_and_remaps(tmp_path):
    try:
        from tensorplay.cuda import _lcuda

        vmm_supported = hasattr(_lcuda, "_VMMArena")
    except Exception:
        vmm_supported = False
    if not vmm_supported:
        pytest.skip("TensorPlay build does not expose CUDA VMMArena")
    root = tmp_path / "vmm"
    _write_tiny_checkpoint(root)
    engine = Engine(replace(_config(root), kv_vmm=True))
    try:
        assert engine.cache.uses_vmm
        assert engine.cache_manager.uses_vmm
        assert engine.cache.is_vmm_mapped
        key_ptr = engine.cache.key.data_ptr()
        value_ptr = engine.cache.value.data_ptr()
        assert engine.cache_manager.unmap_kv() is True
        assert not engine.cache.is_vmm_mapped
        assert engine.cache.vmm_mapped_bytes == 0
        assert engine.cache_manager.map_kv() is True
        assert engine.cache.is_vmm_mapped
        assert engine.cache.key.data_ptr() == key_ptr
        assert engine.cache.value.data_ptr() == value_ptr
        engine.cache_manager.assert_integrity()
    finally:
        engine.tp_group.close()


def test_engine_vmm_weight_arena_keeps_parameters_stable_across_update(tmp_path):
    try:
        from tensorplay.cuda import _lcuda

        vmm_supported = hasattr(_lcuda, "_VMMArena")
    except Exception:
        vmm_supported = False
    if not vmm_supported:
        pytest.skip("TensorPlay build does not expose CUDA VMMArena")
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_tiny_checkpoint(first)
    _write_tiny_checkpoint(second, bump=1.0)
    engine = Engine(replace(_config(first), weight_vmm=True))
    try:
        arena = engine.weight_arena
        assert arena is not None
        assert arena.region_name == "weights"
        params = list(engine.model.named_parameters())
        assert params
        assert all(arena.contains(parameter) for _, parameter in params)
        assert arena.tensor_count >= len(params)
        pointers = {
            name: parameter.data_ptr() for name, parameter in params
        }
        before = parameter_digest(engine.model).digest
        result = engine.update_weights(str(second))
        updated = list(engine.model.named_parameters())
        assert {
            name: parameter.data_ptr() for name, parameter in updated
        } == pointers
        assert all(arena.contains(parameter) for _, parameter in updated)
        assert result["digest"] != before
        assert result["before_digest"] == before
        assert engine.weight_version == 1
        assert engine.weight_digest == result["digest"]
    finally:
        engine.tp_group.close()


def test_engine_shared_vmm_arena_holds_weights_and_kv_regions(tmp_path):
    try:
        from tensorplay.cuda import _lcuda

        vmm_supported = hasattr(_lcuda, "_VMMArena")
    except Exception:
        vmm_supported = False
    if not vmm_supported:
        pytest.skip("TensorPlay build does not expose CUDA VMMArena")
    root = tmp_path / "shared"
    _write_tiny_checkpoint(root)
    engine = Engine(
        replace(_config(root), weight_vmm=True, kv_vmm=True)
    )
    try:
        assert engine.weight_arena is not None
        arena = engine.weight_arena.arena
        assert engine.cache.vmm_arena is arena
        names = [info.name for info in arena.regions()]
        assert names[:3] == ["weights", "kv_key", "kv_value"]
        assert engine.cache_manager.uses_vmm
        params = [
            parameter
            for _, parameter in engine.model.named_parameters()
        ]
        assert params and all(
            engine.weight_arena.contains(parameter)
            for parameter in params
        )
        pointer = params[0].data_ptr()
        digest = parameter_digest(engine.model).digest
        assert engine.cache_manager.unmap_kv() is True
        assert not engine.cache.is_vmm_mapped
        assert engine.weight_arena.mapped_bytes > 0
        assert params[0].data_ptr() == pointer
        assert parameter_digest(engine.model).digest == digest
        assert engine.cache_manager.map_kv() is True
        assert engine.cache.is_vmm_mapped
        assert engine.cache.key.data_ptr() >= arena.base
        engine.cache_manager.assert_integrity()
    finally:
        engine.tp_group.close()


def test_engine_update_weights_releases_shared_vmm_kv_pages(tmp_path):
    try:
        from tensorplay.cuda import _lcuda

        vmm_supported = hasattr(_lcuda, "_VMMArena")
    except Exception:
        vmm_supported = False
    if not vmm_supported:
        pytest.skip("TensorPlay build does not expose CUDA VMMArena")
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_tiny_checkpoint(first)
    _write_tiny_checkpoint(second, bump=1.0)
    engine = Engine(
        replace(_config(first), weight_vmm=True, kv_vmm=True)
    )
    try:
        assert engine.weight_arena is not None
        assert engine.cache_manager.uses_vmm
        tokens = tuple(range(1, 34))
        engine.cache_manager.admit_with_prefix("warm", tokens)
        engine.cache_manager.ensure_tokens("warm", 32)
        engine.cache_manager.publish_prefix(
            "warm", tokens, cached_tokens=32
        )
        engine.cache_manager.release("warm")
        assert engine.cache_manager.reclaimable_pages == 2
        assert engine.cache.is_vmm_mapped
        kv_pointer = engine.cache.key.data_ptr()
        weight_pointers = {
            name: parameter.data_ptr()
            for name, parameter in engine.model.named_parameters()
        }
        before = parameter_digest(engine.model).digest
        result = engine.update_weights(str(second))
        assert result["kv_vmm_unmapped"] is True
        assert result["kv_pages_invalidated"] == 2
        assert result["digest"] != before
        assert not engine.cache.is_vmm_mapped
        assert engine.cache.vmm_mapped_bytes == 0
        assert engine.cache.key.data_ptr() == kv_pointer
        assert engine.weight_arena.mapped_bytes > 0
        assert {
            name: parameter.data_ptr()
            for name, parameter in engine.model.named_parameters()
        } == weight_pointers

        admission = engine.cache_manager.admit_with_prefix("next", tokens)
        assert admission.cached_tokens == 0
        assert engine.cache.is_vmm_mapped
        assert engine.cache.key.data_ptr() == kv_pointer
        engine.cache_manager.release("next")
        engine.cache_manager.assert_integrity()
    finally:
        engine.tp_group.close()



def _raw_bytes(tensor: tensorplay.Tensor) -> bytes:
    flat = tensor.detach().to("cpu").contiguous().reshape(-1)
    return bytes(memoryview(flat.view(tensorplay.uint8).numpy()).cast("B"))


def test_engine_update_weights_from_tensors_and_sparse_deltas(tmp_path):
    try:
        from tensorplay.cuda import _lcuda

        vmm_supported = hasattr(_lcuda, "_VMMArena")
    except Exception:
        vmm_supported = False
    if not vmm_supported:
        pytest.skip("TensorPlay build does not expose CUDA VMMArena")
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_tiny_checkpoint(first)
    _write_tiny_checkpoint(second, bump=1.0)
    engine = Engine(replace(_config(first), weight_vmm=True))
    try:
        arena = engine.weight_arena
        assert arena is not None
        params = list(engine.model.named_parameters())
        pointers = {name: parameter.data_ptr() for name, parameter in params}
        before_digest = engine.weight_digest
        source = load(
            str(second / "model.safetensors"),
            map_location="cpu",
            mmap=True,
        )
        # Full in-memory source update goes through the regular loader.
        result = engine.update_weights_from_tensors(dict(source))
        assert result["source"] == "tensor"
        assert result["version"] == 1
        assert result["digest"] != before_digest
        assert result["partial"] is False
        assert {
            name: parameter.data_ptr() for name, parameter in params
        } == pointers
        assert all(arena.contains(parameter) for _, parameter in params)
        assert engine.weight_digest == result["digest"]

        # A partial source mapping updates only the named checkpoint tensor.
        target_name = "model.layers.0.mlp.down_proj.weight"
        parameters = dict(engine.model.named_parameters())
        original = parameters[target_name].detach().cpu()
        updated = tensorplay.zeros(
            tuple(original.shape), dtype=original.dtype
        )
        previous_embed = _raw_bytes(
            parameters["model.embed_tokens.weight"]
        )
        result = engine.update_weights_from_tensors(
            {
                "model.layers.0.mlp.down_proj.weight": updated,
            },
            partial=True,
        )
        assert result["partial"] is True
        assert result["source_tensors"] == 1
        assert result["version"] == 2
        assert _raw_bytes(parameters[target_name]) == _raw_bytes(updated)
        # Tensors not present in the partial map are untouched.
        assert (
            _raw_bytes(parameters["model.embed_tokens.weight"])
            == previous_embed
        )
        assert {
            name: parameter.data_ptr() for name, parameter in params
        } == pointers

        # Sparse byte-range deltas write directly into VMM-backed storage.
        raw = _raw_bytes(parameters[target_name])
        desired = bytearray(raw)
        desired[0] ^= 0x01
        result = engine.apply_weight_deltas(
            {
                target_name: [(0, bytes(desired[:1]))],
            }
        )
        assert result["source"] == "delta"
        assert result["changed_tensors"] == 1
        assert result["changed_bytes"] == 1
        assert result["version"] == 3
        assert _raw_bytes(parameters[target_name]) == bytes(desired)
        assert {
            name: parameter.data_ptr() for name, parameter in params
        } == pointers
        assert all(arena.contains(parameter) for _, parameter in params)

        # Validation happens before any byte is written.
        with pytest.raises(EngineError, match="unknown weight parameter"):
            engine.apply_weight_deltas({"not.a.parameter": [(0, b"x")]})
        with pytest.raises(EngineError, match="out of bounds"):
            engine.apply_weight_deltas(
                {target_name: [(10**9, b"xx")]}
            )
        assert engine.weight_version == 3
        # Fast path trusts a trainer-supplied digest instead of rescanning.
        result = engine.apply_weight_deltas(
            {target_name: [(0, bytes([desired[0] ^ 0x02]))]},
            expected_digest="a" * 64,
            compute_digest=False,
        )
        assert result["version"] == 4
        assert result["digest"] == "a" * 64
        assert result["computed_digest"] is False
        assert result["before_digest"] != result["digest"]
        # In-memory updates make weight pages non-reloadable from disk.
        with pytest.raises(EngineError, match="reloadable checkpoint"):
            engine.sleep(level=2)
    finally:
        engine.tp_group.close()


def test_engine_sleep_and_wake_release_and_restore_vmm_pages(tmp_path):
    try:
        from tensorplay.cuda import _lcuda

        vmm_supported = hasattr(_lcuda, "_VMMArena")
    except Exception:
        vmm_supported = False
    if not vmm_supported:
        pytest.skip("TensorPlay build does not expose CUDA VMMArena")
    root = tmp_path / "sleep"
    _write_tiny_checkpoint(root)
    engine = Engine(
        replace(
            _config(root),
            weight_vmm=True,
            kv_vmm=True,
        )
    )
    try:
        assert engine.weight_arena is not None
        assert engine.cache_manager.uses_vmm
        params = list(engine.model.named_parameters())
        pointers = {name: parameter.data_ptr() for name, parameter in params}
        weight_bytes = engine.weight_arena.mapped_bytes
        kv_bytes = engine.cache_manager.vmm_mapped_bytes
        assert weight_bytes > 0 and kv_bytes > 0
        digest_before = engine.weight_digest
        version_before = engine.weight_version

        sleeping = engine.sleep(level=1)
        assert sleeping["kv_unmapped"] is True
        assert sleeping["weights_unmapped"] is False
        assert sleeping["mapped_bytes_released"] == kv_bytes
        assert engine.is_asleep and engine.sleep_level == 1
        assert engine.cache_manager.vmm_mapped_bytes == 0
        assert engine.weight_arena.mapped_bytes == weight_bytes
        with pytest.raises(EngineError, match="asleep"):
            engine.add_request(
                [1, 2],
                max_new_tokens=1,
                request_id="blocked",
            )
        woken = engine.wake()
        assert woken["kv_remapped"] is True
        assert woken["weights_reloaded"] is False
        assert engine.cache_manager.vmm_mapped_bytes == kv_bytes
        assert engine.weight_digest == digest_before
        assert engine.weight_version == version_before
        assert {
            name: parameter.data_ptr() for name, parameter in params
        } == pointers

        kv_pointer = engine.cache.key.data_ptr()
        sleeping = engine.sleep(level=2)
        assert sleeping["level"] == 2
        assert sleeping["kv_unmapped"] is True
        assert sleeping["weights_unmapped"] is True
        assert sleeping["mapped_bytes_released"] == weight_bytes + kv_bytes
        assert engine.cache_manager.vmm_mapped_bytes == 0
        assert engine.weight_arena.mapped_bytes == 0
        with pytest.raises(EngineError, match="asleep"):
            list(engine.step())
        woken = engine.wake()
        assert woken["weights_remapped"] is True
        assert woken["weights_reloaded"] is True
        assert woken["kv_remapped"] is True
        assert woken["digest_changed"] is False
        assert woken["digest"] == digest_before
        assert woken["weight_version"] == version_before
        assert engine.weight_arena.mapped_bytes == weight_bytes
        assert engine.cache_manager.vmm_mapped_bytes == kv_bytes
        assert engine.cache.key.data_ptr() == kv_pointer
        assert {
            name: parameter.data_ptr() for name, parameter in params
        } == pointers
        assert all(
            engine.weight_arena.contains(parameter)
            for _, parameter in params
        )
        assert engine.cache_manager.assert_integrity() is None
    finally:
        engine.tp_group.close()


def test_engine_weight_update_trusted_digest_fast_path(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_tiny_checkpoint(first)
    _write_tiny_checkpoint(second, bump=1.0)
    engine = Engine(_config(first))
    try:
        initial_digest = engine.weight_digest
        with pytest.raises(EngineError, match="requires expected_digest"):
            engine.update_weights(str(second), compute_digest=False)
        expected = "b" * 64
        result = engine.update_weights(
            str(second),
            expected_digest=expected,
            compute_digest=False,
        )
        assert result["digest"] == expected
        assert result["before_digest"] == initial_digest
        assert result["computed_digest"] is False
        assert result["version"] == 1
        assert engine.weight_version == 1

        source = load(
            str(first / "model.safetensors"),
            map_location="cpu",
            mmap=True,
        )
        expected_tensor = "c" * 64
        result = engine.update_weights_from_tensors(
            dict(source),
            expected_digest=expected_tensor,
            compute_digest=False,
        )
        assert result["digest"] == expected_tensor
        assert result["before_digest"] == expected
        assert result["computed_digest"] is False
        assert result["version"] == 2
        with pytest.raises(EngineError, match="requires expected_digest"):
            engine.update_weights_from_tensors(
                dict(source), compute_digest=False
            )
    finally:
        engine.tp_group.close()
