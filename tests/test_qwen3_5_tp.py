"""Dense Qwen3.5 tensor-parallel geometry, sharding, and loading tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import tensorplay
from tensorplay.serialization import load, save

from megainfer.kernels.ops import KernelPolicy
from megainfer.models.qwen3_5.config import (
    Qwen35Config,
    Qwen35TextConfig,
    Qwen35VisionConfig,
)
from megainfer.models.qwen3_5.model import Qwen35ForConditionalGeneration
from megainfer.models.qwen3_5.tp import (
    Qwen35ShardError,
    Qwen35ShardGeometry,
    Qwen35TPSharder,
)
from megainfer.runtime.batch import BatchPhase, ExecutionBatch
from megainfer.runtime.cache import PagedKVCache
from megainfer.runtime.collectives import RecordingCollectiveGroup
from megainfer.runtime.hybrid_cache import GDNStateCache, HybridCache


def _payload() -> dict:
    return {
        "model_type": "qwen3_5",
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "image_token_id": 1,
        "video_token_id": 2,
        "vision_start_token_id": 3,
        "vision_end_token_id": 4,
        "tie_word_embeddings": False,
        "text_config": {
            "model_type": "qwen3_5_text",
            "vocab_size": 128,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6,
            "hidden_act": "silu",
            "attention_bias": False,
            "attn_output_gate": True,
            "tie_word_embeddings": False,
            "layer_types": [
                "linear_attention",
                "full_attention",
                "linear_attention",
                "full_attention",
            ],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 4,
            "linear_value_head_dim": 8,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "mamba_ssm_dtype": "float32",
            "rope_parameters": {
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
                "mrope_section": [1, 1, 0],
                "mrope_interleaved": True,
            },
        },
        "vision_config": {
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "in_channels": 3,
            "patch_size": 2,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "out_hidden_size": 32,
            "num_position_embeddings": 16,
            "hidden_act": "gelu_pytorch_tanh",
        },
    }


def _config() -> Qwen35Config:
    payload = _payload()
    text = Qwen35TextConfig.from_dict(payload["text_config"])
    vision = Qwen35VisionConfig.from_dict(payload["vision_config"])
    return Qwen35Config(
        model_type="qwen3_5",
        architecture="Qwen3_5ForConditionalGeneration",
        text_config=text,
        vision_config=vision,
        image_token_id=1,
        video_token_id=2,
        vision_start_token_id=3,
        vision_end_token_id=4,
        tie_word_embeddings=False,
    )


def _geometry() -> Qwen35ShardGeometry:
    return Qwen35ShardGeometry(
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        linear_num_key_heads=2,
        linear_key_head_dim=4,
        linear_num_value_heads=4,
        linear_value_head_dim=8,
        vocab_size=128,
    )


def _ten(shape):
    count = 1
    for dim in shape:
        count *= dim
    return tensorplay.arange(count, dtype=tensorplay.float32).reshape(shape)


def test_qwen35_tp_sharder_slices_attention_mlp_and_lm_head() -> None:
    geo = _geometry()
    r0 = Qwen35TPSharder(geo, 2, 0)
    r1 = Qwen35TPSharder(geo, 2, 1)

    q = _ten((64, 32))  # 2 * 4 heads * 8 dim
    q0 = r0.shard("model.language_model.layers.1.self_attn.q_proj.weight", q)
    q1 = r1.shard("model.language_model.layers.1.self_attn.q_proj.weight", q)
    assert q0.shape == (32, 32)
    assert tensorplay.equal(q0.cpu(), q[:32].cpu())
    assert tensorplay.equal(q1.cpu(), q[32:].cpu())

    k = _ten((16, 32))
    k1 = r1.shard("model.language_model.layers.1.self_attn.k_proj.weight", k)
    assert tensorplay.equal(k1.cpu(), k[8:].cpu())

    o = _ten((32, 32))
    o0 = r0.shard("model.language_model.layers.1.self_attn.o_proj.weight", o)
    o1 = r1.shard("model.language_model.layers.1.self_attn.o_proj.weight", o)
    assert tensorplay.equal(o0.cpu(), o[:, :16].cpu())
    assert tensorplay.equal(o1.cpu(), o[:, 16:].cpu())

    gate = _ten((64, 32))
    g1 = r1.shard("model.language_model.layers.0.mlp.gate_proj.weight", gate)
    assert tensorplay.equal(g1.cpu(), gate[32:].cpu())
    down = _ten((32, 64))
    d0 = r0.shard("model.language_model.layers.0.mlp.down_proj.weight", down)
    assert tensorplay.equal(d0.cpu(), down[:, :32].cpu())

    head = _ten((128, 32))
    h1 = r1.shard("lm_head.weight", head)
    assert tensorplay.equal(h1.cpu(), head[64:].cpu())
    # Embeddings, norms, and vision parameters are replicated.
    embed = _ten((128, 32))
    assert r1.shard(
        "model.language_model.embed_tokens.weight", embed
    ) is embed
    norm = _ten((32,))
    assert r0.shard(
        "model.language_model.layers.0.input_layernorm.weight", norm
    ) is norm
    vision = _ten((2, 3, 2, 2, 2))
    assert r1.shard("model.visual.patch_embed.proj.weight", vision) is vision


def test_qwen35_tp_sharder_slices_gdn_head_groups() -> None:
    geo = _geometry()
    r0 = Qwen35TPSharder(geo, 2, 0)
    r1 = Qwen35TPSharder(geo, 2, 1)
    # Global GDN widths: key 2*4=8, value 4*8=32, conv 2*8+32=48.
    qkv = _ten((48, 32))
    qkv0 = r0.shard(
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight", qkv
    )
    qkv1 = r1.shard(
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight", qkv
    )
    expected0 = tensorplay.cat((qkv[0:4], qkv[8:12], qkv[16:32]), dim=0)
    expected1 = tensorplay.cat((qkv[4:8], qkv[12:16], qkv[32:48]), dim=0)
    assert qkv0.shape == (24, 32)
    assert tensorplay.equal(qkv0.cpu(), expected0.cpu())
    assert tensorplay.equal(qkv1.cpu(), expected1.cpu())

    conv = _ten((48, 1, 4))
    conv1 = r1.shard(
        "model.language_model.layers.0.linear_attn.conv1d.weight", conv
    )
    expected_conv = tensorplay.cat(
        (conv[4:8], conv[12:16], conv[32:48]), dim=0
    )
    assert tensorplay.equal(conv1.cpu(), expected_conv.cpu())

    z = _ten((32, 32))
    z1 = r1.shard(
        "model.language_model.layers.0.linear_attn.in_proj_z.weight", z
    )
    assert tensorplay.equal(z1.cpu(), z[16:].cpu())

    ba = _ten((8, 32))  # b(4) + a(4)
    b1 = r1.shard(
        "model.language_model.layers.0.linear_attn.in_proj_b.weight", ba[:4]
    )
    assert tensorplay.equal(b1.cpu(), ba[2:4].cpu())
    a0 = r0.shard(
        "model.language_model.layers.0.linear_attn.in_proj_a.weight", ba[4:]
    )
    assert tensorplay.equal(a0.cpu(), ba[4:6].cpu())

    out = _ten((32, 32))
    out1 = r1.shard(
        "model.language_model.layers.0.linear_attn.out_proj.weight", out
    )
    assert tensorplay.equal(out1.cpu(), out[:, 16:].cpu())

    a_log = _ten((4,))
    assert tensorplay.equal(
        r1.shard(
            "model.language_model.layers.0.linear_attn.A_log", a_log
        ).cpu(),
        a_log[2:].cpu(),
    )


def test_qwen35_tp_sharder_rejects_bad_geometry() -> None:
    geo = Qwen35ShardGeometry(
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        linear_num_key_heads=2,
        linear_key_head_dim=4,
        linear_num_value_heads=4,
        linear_value_head_dim=8,
        vocab_size=128,
    )
    with pytest.raises(Qwen35ShardError, match="heads"):
        Qwen35TPSharder(geo, 3, 0)
    with pytest.raises(Qwen35ShardError):
        Qwen35TPSharder(geo, 2, 2)


def _write_tiny_checkpoint(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(
        json.dumps(_payload()), encoding="utf-8"
    )
    policy = KernelPolicy(use_triton=False)
    full = Qwen35ForConditionalGeneration(
        _config(),
        device="cpu",
        dtype=tensorplay.float32,
        kernel_policy=policy,
    )
    with tensorplay.no_grad():
        for name, parameter in full.named_parameters():
            shape = tuple(int(dim) for dim in parameter.shape)
            parameter.copy_(_ten(shape))
    text = full.config.text_config
    sources: dict[str, tensorplay.Tensor] = {}
    for name, parameter in full.named_parameters():
        value = parameter.detach()
        if name.endswith(".self_attn.qkv_proj_weight"):
            layer = int(name.split(".layers.")[1].split(".")[0])
            attention = full.model.language_model.layers[
                layer
            ].self_attn
            assert attention is not None
            qw = attention.query_width
            kw = attention.kv_width
            prefix = name[: -len("qkv_proj_weight")]
            sources[f"{prefix}q_proj.weight"] = value[: 2 * qw]
            sources[f"{prefix}k_proj.weight"] = value[2 * qw : 2 * qw + kw]
            sources[f"{prefix}v_proj.weight"] = value[2 * qw + kw :]
            continue
        if name.endswith(".linear_attn.in_proj_qkvz_weight"):
            layer = int(name.split(".layers.")[1].split(".")[0])
            gdn = full.model.language_model.layers[layer].linear_attn
            assert gdn is not None
            prefix = name[: -len("in_proj_qkvz_weight")]
            sources[f"{prefix}in_proj_qkv.weight"] = value[: gdn.conv_width]
            sources[f"{prefix}in_proj_z.weight"] = value[gdn.conv_width :]
            continue
        if name.endswith(".linear_attn.in_proj_ba_weight"):
            layer = int(name.split(".layers.")[1].split(".")[0])
            gdn = full.model.language_model.layers[layer].linear_attn
            assert gdn is not None
            prefix = name[: -len("in_proj_ba_weight")]
            heads = gdn.num_value_heads
            sources[f"{prefix}in_proj_b.weight"] = value[:heads]
            sources[f"{prefix}in_proj_a.weight"] = value[heads:]
            continue
        if name.endswith(".mlp.gate_up_weight"):
            prefix = name[: -len("gate_up_weight")]
            width = text.intermediate_size
            sources[f"{prefix}gate_proj.weight"] = value[:width]
            sources[f"{prefix}up_proj.weight"] = value[width:]
            continue
        source_name = name
        for target_suffix, source_suffix in (
            (".self_attn.o_proj_weight", ".self_attn.o_proj.weight"),
            (".linear_attn.conv1d_weight", ".linear_attn.conv1d.weight"),
            (".linear_attn.out_proj_weight", ".linear_attn.out_proj.weight"),
            (".mlp.down_proj_weight", ".mlp.down_proj.weight"),
        ):
            if source_name.endswith(target_suffix):
                source_name = (
                    source_name[: -len(target_suffix)] + source_suffix
                )
                break
        if source_name == "lm_head_weight":
            source_name = "lm_head.weight"
        sources[source_name] = value
    save(sources, str(root / "model.safetensors"))


def test_qwen35_tp2_rank_local_geometry_and_sharded_load(tmp_path: Path) -> None:
    _write_tiny_checkpoint(tmp_path)
    policy = KernelPolicy(use_triton=False)
    fakes = [
        RecordingCollectiveGroup(rank=rank, world_size=2) for rank in range(2)
    ]
    models = [
        Qwen35ForConditionalGeneration.from_pretrained(
            tmp_path,
            device="cpu",
            dtype=tensorplay.float32,
            kernel_policy=policy,
            tp_size=2,
            tp_rank=rank,
            collective=fakes[rank],
        )[0]
        for rank in range(2)
    ]
    rank0, rank1 = models
    for model, rank in zip(models, range(2)):
        text = model.config.text_config
        assert text.num_attention_heads == 2
        assert text.num_key_value_heads == 1
        assert text.intermediate_size == 32
        assert text.linear_num_key_heads == 1
        assert text.linear_num_value_heads == 2
        assert model.cache_num_kv_heads == 1
        assert model.cache_head_dim == 8
        assert model.cache_gdn_num_key_heads == 1
        assert model.cache_gdn_num_value_heads == 2
        assert model.lm_head_weight is not None
        assert tuple(model.lm_head_weight.shape) == (64, 32)
        assert model._all_reduce == fakes[rank].all_reduce
        assert rank in (0, 1)
        layer0 = model.model.language_model.layers[0]
        assert layer0.linear_attn is not None
        assert layer0.linear_attn.num_key_heads == 1
        assert layer0.linear_attn.num_value_heads == 2
        assert layer0.linear_attn.conv_width == 24
        assert layer0.mlp.gate_up_weight.shape == (64, 32)
        layer1 = model.model.language_model.layers[1]
        assert layer1.self_attn is not None
        assert layer1.self_attn.num_query_heads == 2
        assert layer1.self_attn.num_kv_heads == 1
        assert layer1.self_attn.qkv_proj_weight.shape == (48, 32)
        assert layer1.self_attn.o_proj_weight.shape == (32, 16)

    # Rank-local packed weights carry different contiguous slices.
    gdn0 = rank0.model.language_model.layers[0].linear_attn
    gdn1 = rank1.model.language_model.layers[0].linear_attn
    assert gdn0 is not None and gdn1 is not None
    assert not tensorplay.equal(
        gdn0.in_proj_qkvz_weight.cpu(),
        gdn1.in_proj_qkvz_weight.cpu(),
    )
    assert not tensorplay.equal(
        rank0.lm_head_weight.cpu(),
        rank1.lm_head_weight.cpu(),
    )

    # A rank's MLP output is reduced through its bound collective.
    hidden = tensorplay.zeros((2, 32), dtype=tensorplay.float32)
    rank1.model.language_model.layers[0].mlp(hidden)
    assert fakes[1].all_reduce_calls == [1]

    # In-place weight update keeps every parameter address stable.
    pointers = {
        name: parameter.data_ptr()
        for name, parameter in rank1.named_parameters()
    }
    report = rank1.load_weights(tmp_path)
    assert report.tensor_count > 0
    assert {
        name: parameter.data_ptr()
        for name, parameter in rank1.named_parameters()
    } == pointers

    with pytest.raises(ValueError, match="invalid tensor-parallel"):
        Qwen35ForConditionalGeneration(
            _config(),
            device="cpu",
            dtype=tensorplay.float32,
            kernel_policy=policy,
            tp_size=2,
            tp_rank=2,
        )


def test_qwen35_tp2_local_forward_runs_collectives_on_cpu(tmp_path: Path) -> None:
    _write_tiny_checkpoint(tmp_path)
    policy = KernelPolicy(use_triton=False)
    fake = RecordingCollectiveGroup(rank=1, world_size=2)
    model = Qwen35ForConditionalGeneration.from_pretrained(
        tmp_path,
        device="cpu",
        dtype=tensorplay.float32,
        kernel_policy=policy,
        tp_size=2,
        tp_rank=1,
        collective=fake,
    )[0]
    kv = PagedKVCache(
        num_layers=4,
        num_pages=4,
        page_size=4,
        num_kv_heads=1,
        head_dim=8,
        dtype=tensorplay.float32,
        device="cpu",
        layer_indices=(1, 3),
    )
    gdn = GDNStateCache(
        layer_indices=(0, 2),
        num_slots=1,
        conv_width=24,
        conv_kernel_dim=4,
        num_value_heads=2,
        key_head_dim=4,
        value_head_dim=8,
        dtype=tensorplay.float32,
        device="cpu",
    )
    cache = HybridCache(kv=kv, gdn=gdn)
    batch = ExecutionBatch(
        input_ids=tensorplay.tensor(
            [1, 5, 9], dtype=tensorplay.int64, device="cpu"
        ),
        positions=tensorplay.tensor(
            [0, 1, 2], dtype=tensorplay.int64, device="cpu"
        ),
        slot_mapping=tensorplay.tensor(
            [0, 1, 2], dtype=tensorplay.int64, device="cpu"
        ),
        block_tables=tensorplay.tensor(
            [[0]], dtype=tensorplay.int32, device="cpu"
        ),
        sequence_lengths=tensorplay.tensor(
            [3], dtype=tensorplay.int32, device="cpu"
        ),
        token_active=tensorplay.tensor(
            [True, True, True], dtype=tensorplay.bool, device="cpu"
        ),
        query_start_loc=(0, 3),
        query_lengths=(3,),
        context_lengths=(0,),
        phases=(BatchPhase.PREFILL,),
        sample_indices=tensorplay.tensor(
            [2], dtype=tensorplay.int64, device="cpu"
        ),
        page_size=4,
        gdn_state_indices=tensorplay.tensor(
            [[0, 0]], dtype=tensorplay.int32, device="cpu"
        ),
    )
    logits = model(batch, cache)
    assert tuple(logits.shape) == (1, 64)
    # Four dense MLP reductions, two attention/GDN output reductions, and
    # one LM-head vocabulary reduction.
    assert fake.all_reduce_calls == [1] * 9
    assert kv.key.numel() > 0
    assert gdn.geometry.num_value_heads == 2


def test_qwen35_load_weight_tensors_supports_sparse_and_full_updates(
    tmp_path: Path,
) -> None:
    _write_tiny_checkpoint(tmp_path)
    policy = KernelPolicy(use_triton=False)
    model = Qwen35ForConditionalGeneration.from_pretrained(
        tmp_path,
        device="cpu",
        dtype=tensorplay.float32,
        kernel_policy=policy,
    )[0]
    pointers = {
        name: parameter.data_ptr()
        for name, parameter in model.named_parameters()
    }
    tensors = load(
        str(tmp_path / "model.safetensors"),
        map_location="cpu",
        mmap=True,
    )
    embed_source = "model.language_model.embed_tokens.weight"
    updated = tensors[embed_source] + 3.0
    report = model.load_weight_tensors(
        {embed_source: updated}, partial=True
    )
    assert report.tensor_count == 1
    parameters = dict(model.named_parameters())
    assert tensorplay.equal(
        parameters[embed_source].detach().cpu(), updated.cpu()
    )
    assert {
        name: parameter.data_ptr()
        for name, parameter in model.named_parameters()
    } == pointers

    full_report = model.load_weight_tensors(dict(tensors))
    assert full_report.tensor_count > 1
    assert tensorplay.equal(
        parameters[embed_source].detach().cpu(),
        tensors[embed_source].cpu(),
    )
    assert {
        name: parameter.data_ptr()
        for name, parameter in model.named_parameters()
    } == pointers
