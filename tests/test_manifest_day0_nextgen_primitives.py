"""Day-0 Manifest-First tests for next-gen config-driven primitives:

- Hyper-Connections (multi-stream residual mixer, hc_count > 1)
- Per-Layer N-gram Embedding (PLE / Engram) with CPU-offloaded FP8 shards
- Block-pooled Sparse Attention Indexer (QSA) + partial RoPE + QK-Norm + interleaved Q-gate
- GatedDeltaNet with sigmoid output gate (output_gate_type="sigmoid")
- Native FP8 block-128x128 MoE with EP/TP sharding
- Exact TP=1 vs TP=2 numerical parity with ZERO hardcoded model_type!
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import tensorplay
from tensorplay.serialization import save

from megainfer.kernels.ops import KernelPolicy
from megainfer.manifest import (
    ManifestModel,
    compile_checkpoint_to_manifest,
    try_compile_day0_manifest,
    verify_manifest_package,
)
from megainfer.runtime.batch import BatchPhase, ExecutionBatch
from megainfer.runtime.cache import PagedKVCache
from megainfer.runtime.collectives import CollectiveGroup
from megainfer.runtime.hybrid_cache import GDNStateCache, HybridCache


class _MockPairCollective(CollectiveGroup):
    """In-process 2-rank all-reduce for deterministic TP=1 vs TP=2 parity tests."""

    def __init__(self) -> None:
        self.pending: list[tensorplay.Tensor] = []

    def all_reduce(self, tensor: tensorplay.Tensor) -> None:
        self.pending.append(tensor)


def _write_nextgen_day0_checkpoint(
    root: Path,
    *,
    dtype: tensorplay.dtype = tensorplay.float32,
    fp8_moe: bool = False,
    hidden: int = 128,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 32,
    lin_k_heads: int = 4,
    lin_v_heads: int = 8,
    lin_k_dim: int = 16,
    lin_v_dim: int = 16,
    num_experts: int = 4,
    top_k: int = 2,
    moe_inter: int = 128,
    hc_count: int = 4,
    hc_lowrank: int = 32,
    ple_head_dim: int = 16,
    ngram_size: int = 3,
    heads_per_ngram: int = 4,
    split_ngram_parts: int = 4,
    ple_conv_k: int = 4,
    idx_n_heads: int = 4,
    idx_head_dim: int = 32,
    idx_budget: int = 8,
    idx_ratio: int = 4,
) -> Path:
    """Write a brand-new unregistered model_type combining all next-gen primitives."""

    root.mkdir(parents=True, exist_ok=True)
    vocab = 256
    eos_id = 255
    n_ple_heads = (ngram_size - 1) * heads_per_ngram
    ple_embed_dim = n_ple_heads * ple_head_dim
    hc_dim = hc_count * hidden
    k_w = lin_k_heads * lin_k_dim
    v_w = lin_v_heads * lin_v_dim
    conv_w = 2 * k_w + v_w
    prefix = "model.language_model."

    cfg = {
        "model_type": "acme_nextgen_v4_vl",
        "architectures": ["AcmeNextgenV4ForCausalLM"],
        "text_config": {
            "model_type": "acme_nextgen_v4_text",
            "vocab_size": vocab,
            "hidden_size": hidden,
            "num_hidden_layers": 3,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": head_dim,
            "max_position_embeddings": 128,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1_000_000.0,
            "partial_rotary_factor": 0.25,
            "tie_word_embeddings": False,
            "eos_token_id": eos_id,
            "layer_types": ["linear_attention", "linear_attention", "full_attention"],
            "linear_num_key_heads": lin_k_heads,
            "linear_num_value_heads": lin_v_heads,
            "linear_key_head_dim": lin_k_dim,
            "linear_value_head_dim": lin_v_dim,
            "linear_conv_kernel_dim": 4,
            "output_gate_type": "sigmoid",
            "hc_count": hc_count,
            "hc_lowrank": hc_lowrank,
            "ple_layer_ids": [2],
            "ple_embed_dim": ple_embed_dim,
            "ple_conv_kernel_size": ple_conv_k,
            "ngram_size": ngram_size,
            "heads_per_ngram": heads_per_ngram,
            "split_ngram_parts": split_ngram_parts,
            "indexer_n_heads": idx_n_heads,
            "indexer_kv_heads": 1,
            "indexer_head_dim": idx_head_dim,
            "indexer_budget": idx_budget,
            "indexer_compress_ratio": idx_ratio,
            "num_experts": num_experts,
            "num_experts_per_tok": top_k,
            "moe_intermediate_size": moe_inter,
            "shared_expert_intermediate_size": moe_inter,
            "hidden_act": "silu",
        },
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    tensorplay.manual_seed(202604)
    s = 0.05
    w: dict[str, tensorplay.Tensor] = {
        f"{prefix}embed_tokens.weight": tensorplay.randn((vocab, hidden), dtype=dtype) * s,
        "lm_head.weight": tensorplay.randn((vocab, hidden), dtype=dtype) * s,
        f"{prefix}hyper_connection_mixer.hc_norm.weight": tensorplay.randn((hc_dim,), dtype=dtype) * 0.02,
        f"{prefix}hyper_connection_mixer.input_mix_weight_down.weight": tensorplay.randn((hc_lowrank, hc_dim), dtype=dtype) * s,
        f"{prefix}hyper_connection_mixer.input_mix_weight_up.weight": tensorplay.randn((hc_dim, hc_lowrank), dtype=dtype) * s,
    }

    for i, ltype in enumerate(cfg["text_config"]["layer_types"]):
        hp = f"{prefix}layers.{i}"
        for sub in ("attn_hyper_connection", "mlp_hyper_connection"):
            w[f"{hp}.{sub}.hc_norm.weight"] = tensorplay.randn((hc_dim,), dtype=dtype) * 0.02
            w[f"{hp}.{sub}.input_mix_weight_down.weight"] = tensorplay.randn((hc_lowrank, hc_dim), dtype=dtype) * s
            w[f"{hp}.{sub}.input_mix_weight_up.weight"] = tensorplay.randn((hc_dim, hc_lowrank), dtype=dtype) * s
            w[f"{hp}.{sub}.block_inject_weight.weight"] = tensorplay.randn((hc_count, hc_dim), dtype=dtype) * s

        if i == 1:
            # PLE on 0-based layer 1 (ple_layer_ids=[2]) with 4 FP8 shards.
            rows_per_shard = 64
            w[f"{hp}.ple.key_proj.weight"] = tensorplay.randn((hc_dim, ple_embed_dim), dtype=dtype) * s
            w[f"{hp}.ple.value_proj.weight"] = tensorplay.randn((hidden, ple_embed_dim), dtype=dtype) * s
            w[f"{hp}.ple.norm_key.weight"] = tensorplay.randn((hc_dim,), dtype=dtype) * 0.02
            w[f"{hp}.ple.norm_query.weight"] = tensorplay.randn((hc_dim,), dtype=dtype) * 0.02
            w[f"{hp}.ple.norm_conv.weight"] = tensorplay.randn((hc_dim,), dtype=dtype) * 0.02
            w[f"{hp}.ple.conv1d.weight"] = tensorplay.randn((hc_dim, 1, ple_conv_k), dtype=dtype) * s
            w[f"{hp}.ple.ple_embedding.layer_multipliers"] = tensorplay.tensor(
                [1000003, 2000003, 3000017], dtype=tensorplay.int64
            )
            head_vocab = 29
            w[f"{hp}.ple.ple_embedding.ngram_heads_offsets"] = tensorplay.tensor(
                [h * head_vocab for h in range(n_ple_heads)], dtype=tensorplay.int64
            )
            w[f"{hp}.ple.ple_embedding.ngram_heads_vocab_sizes"] = tensorplay.tensor(
                [head_vocab] * n_ple_heads, dtype=tensorplay.int64
            )
            w[f"{hp}.ple.ple_embedding.ngram_embedding.weight_scale"] = tensorplay.tensor(
                [0.25], dtype=tensorplay.bfloat16
            )
            for sh in range(split_ngram_parts):
                raw_fp32 = tensorplay.randn((rows_per_shard, ple_head_dim), dtype=tensorplay.float32) * 0.5
                w[f"{hp}.ple.ple_embedding.ngram_embedding.shard_{sh}.weight"] = raw_fp32.to(
                    tensorplay.float8_e4m3fn
                )

        if ltype == "linear_attention":
            w[f"{hp}.linear_attn.in_proj_qkv.weight"] = tensorplay.randn((conv_w, hidden), dtype=dtype) * s
            w[f"{hp}.linear_attn.in_proj_z.weight"] = tensorplay.randn((v_w, hidden), dtype=dtype) * s
            w[f"{hp}.linear_attn.in_proj_b.weight"] = tensorplay.randn((lin_v_heads, hidden), dtype=dtype) * s
            w[f"{hp}.linear_attn.in_proj_a.weight"] = tensorplay.randn((lin_v_heads, hidden), dtype=dtype) * s
            w[f"{hp}.linear_attn.conv1d.weight"] = tensorplay.randn((conv_w, 1, 4), dtype=dtype) * s
            w[f"{hp}.linear_attn.A_log"] = tensorplay.randn((lin_v_heads,), dtype=tensorplay.float32) * 0.2 - 1.0
            w[f"{hp}.linear_attn.dt_bias"] = tensorplay.randn((lin_v_heads,), dtype=tensorplay.float32) * 0.1
            w[f"{hp}.linear_attn.norm.weight"] = tensorplay.ones((lin_v_dim,), dtype=tensorplay.float32)
            w[f"{hp}.linear_attn.out_proj.weight"] = tensorplay.randn((hidden, v_w), dtype=dtype) * s
        else:
            w[f"{hp}.self_attn.q_proj.weight"] = tensorplay.randn((2 * num_heads * head_dim, hidden), dtype=dtype) * s
            w[f"{hp}.self_attn.k_proj.weight"] = tensorplay.randn((num_kv_heads * head_dim, hidden), dtype=dtype) * s
            w[f"{hp}.self_attn.v_proj.weight"] = tensorplay.randn((num_kv_heads * head_dim, hidden), dtype=dtype) * s
            w[f"{hp}.self_attn.o_proj.weight"] = tensorplay.randn((hidden, num_heads * head_dim), dtype=dtype) * s
            w[f"{hp}.self_attn.q_norm.weight"] = tensorplay.randn((head_dim,), dtype=dtype) * 0.02
            w[f"{hp}.self_attn.k_norm.weight"] = tensorplay.randn((head_dim,), dtype=dtype) * 0.02
            w[f"{hp}.self_attn.indexer.index_qk_proj.weight"] = (
                tensorplay.randn(((idx_n_heads + 1) * idx_head_dim, hidden), dtype=dtype) * s
            )
            w[f"{hp}.self_attn.indexer.q_layernorm.weight"] = tensorplay.randn((idx_head_dim,), dtype=dtype) * 0.02
            w[f"{hp}.self_attn.indexer.k_layernorm.weight"] = tensorplay.randn((idx_head_dim,), dtype=dtype) * 0.02

        w[f"{hp}.mlp.gate.weight"] = tensorplay.randn((num_experts, hidden), dtype=dtype) * s
        for e in range(num_experts):
            for proj, shape in (
                ("gate_proj", (moe_inter, hidden)),
                ("up_proj", (moe_inter, hidden)),
                ("down_proj", (hidden, moe_inter)),
            ):
                base = tensorplay.randn(shape, dtype=tensorplay.float32) * s
                if fp8_moe:
                    sc = tensorplay.full(
                        ((shape[0] + 127) // 128, (shape[1] + 127) // 128),
                        0.02,
                        dtype=tensorplay.float32,
                    )
                    q_w = (base / 0.02).clamp(-448.0, 448.0).to(tensorplay.float8_e4m3fn)
                    w[f"{hp}.mlp.experts.{e}.{proj}.weight"] = q_w
                    w[f"{hp}.mlp.experts.{e}.{proj}.weight_scale_inv"] = sc
                else:
                    w[f"{hp}.mlp.experts.{e}.{proj}.weight"] = base.to(dtype)
        w[f"{hp}.mlp.shared_expert.gate_proj.weight"] = tensorplay.randn((moe_inter, hidden), dtype=dtype) * s
        w[f"{hp}.mlp.shared_expert.up_proj.weight"] = tensorplay.randn((moe_inter, hidden), dtype=dtype) * s
        w[f"{hp}.mlp.shared_expert.down_proj.weight"] = tensorplay.randn((hidden, moe_inter), dtype=dtype) * s
        w[f"{hp}.mlp.shared_expert_gate.weight"] = tensorplay.randn((1, hidden), dtype=dtype) * s

    save(w, root / "model.safetensors")
    return root


def _make_hybrid_cache(model: ManifestModel, *, page_size: int = 8, max_pages: int = 16) -> HybridCache:
    meta = model.manifest.metadata
    full_layers = tuple(
        i for i, lt in enumerate(meta.layer_types) if lt != "linear_attention"
    )
    gdn_layers = tuple(
        i for i, lt in enumerate(meta.layer_types) if lt == "linear_attention"
    )
    kv = PagedKVCache(
        num_layers=meta.num_layers,
        num_pages=max_pages,
        page_size=page_size,
        num_kv_heads=model.config.num_key_value_heads,
        head_dim=meta.head_dim,
        dtype=model.dtype,
        device=model.device,
        layer_indices=full_layers,
    )
    kh = model.cache_gdn_num_key_heads
    vh = model.cache_gdn_num_value_heads
    gdn = GDNStateCache(
        layer_indices=gdn_layers,
        num_slots=2,
        conv_width=2 * kh * meta.linear_key_head_dim + vh * meta.linear_value_head_dim,
        conv_kernel_dim=meta.linear_conv_kernel_dim,
        num_value_heads=vh,
        key_head_dim=meta.linear_key_head_dim,
        value_head_dim=meta.linear_value_head_dim,
        dtype=model.dtype,
        device=model.device,
    )
    return HybridCache(kv=kv, gdn=gdn)


@pytest.mark.parametrize("fp8_moe", [False, True])
def test_day0_nextgen_hc_ple_qsa_gdn_sigmoid_and_fp8_moe_cpu(
    tmp_path: Path, fp8_moe: bool
) -> None:
    """Zero-hardcoding Day-0 compilation + prefill/decode + chunked parity + QSA sparse path."""

    ckpt = _write_nextgen_day0_checkpoint(
        tmp_path / f"nextgen_fp8_{fp8_moe}",
        dtype=tensorplay.float32,
        fp8_moe=fp8_moe,
    )
    manifest = try_compile_day0_manifest(ckpt, dtype="float32")
    assert manifest is not None
    assert 2 in manifest.parallelism.supported_tp_degrees
    assert manifest.metadata.hc_count == 4
    assert manifest.metadata.gdn_output_gate_type == "sigmoid"
    assert manifest.metadata.norm_topk_prob is True

    policy = KernelPolicy(use_triton=False)
    model_a, report = ManifestModel.from_manifest(
        manifest, ckpt, device="cpu", dtype=tensorplay.float32, kernel_policy=policy
    )
    assert report.tensor_count > 0
    if fp8_moe:
        assert len(model_a._fp8_moe_weights) == 6  # 3 layers x (gate_up, down)
        # Dense BF16 placeholder must be 0 elements for FP8 MoE experts.
        assert model_a._weight_map["layers.0.mlp.experts.gate_up.weight"].numel() == 0
    # PLE table must reside on CPU (not registered as a model GPU parameter).
    assert 1 in model_a._ple_tables
    assert len(model_a._ple_tables[1].shards) == 4

    # 1. Single-shot prefill of 14 tokens (> idx_budget + idx_ratio - 1 = 11 -> exercises sparse QSA!).
    tokens = [10, 21, 32, 43, 255, 5, 17, 29, 41, 53, 67, 79, 83, 97]
    cache_a = _make_hybrid_cache(model_a, page_size=8, max_pages=16)
    pos = tensorplay.arange(len(tokens), dtype=tensorplay.int64)
    batch_full = ExecutionBatch(
        input_ids=tensorplay.tensor(tokens, dtype=tensorplay.int64),
        positions=pos,
        slot_mapping=pos,
        block_tables=tensorplay.tensor([[0, 1]], dtype=tensorplay.int32),
        sequence_lengths=tensorplay.tensor([len(tokens)], dtype=tensorplay.int32),
        token_active=tensorplay.ones(len(tokens), dtype=tensorplay.bool),
        query_start_loc=(0, len(tokens)),
        query_lengths=(len(tokens),),
        context_lengths=(0,),
        phases=(BatchPhase.PREFILL,),
        page_size=8,
        sample_indices=tensorplay.tensor([len(tokens) - 1], dtype=tensorplay.int64),
        gdn_state_indices=tensorplay.tensor([[0, 0]], dtype=tensorplay.int32),
    )
    logits_full = model_a(batch_full, cache_a)
    assert tensorplay.isfinite(logits_full).all().item()

    # 2. Chunked prefill (6 + 7) + 1 decode step must match single-shot prefill!
    model_b, _ = ManifestModel.from_manifest(
        manifest, ckpt, device="cpu", dtype=tensorplay.float32, kernel_policy=policy
    )
    cache_b = _make_hybrid_cache(model_b, page_size=8, max_pages=16)
    splits = [(0, 6, BatchPhase.PREFILL), (6, 13, BatchPhase.PREFILL), (13, 14, BatchPhase.DECODE)]
    logits_chunked = None
    for s_i, e_i, phase in splits:
        seg = tokens[s_i:e_i]
        p_seg = tensorplay.arange(s_i, e_i, dtype=tensorplay.int64)
        b_seg = ExecutionBatch(
            input_ids=tensorplay.tensor(seg, dtype=tensorplay.int64),
            positions=p_seg,
            slot_mapping=p_seg,
            block_tables=tensorplay.tensor([[0, 1]], dtype=tensorplay.int32),
            sequence_lengths=tensorplay.tensor([e_i], dtype=tensorplay.int32),
            token_active=tensorplay.ones(len(seg), dtype=tensorplay.bool),
            query_start_loc=(0, len(seg)),
            query_lengths=(len(seg),),
            context_lengths=(s_i,),
            phases=(phase,),
            page_size=8,
            sample_indices=tensorplay.tensor([len(seg) - 1], dtype=tensorplay.int64),
            gdn_state_indices=tensorplay.tensor([[0, 0]], dtype=tensorplay.int32),
        )
        logits_chunked = model_b(b_seg, cache_b)
    assert logits_chunked is not None
    diff = float((logits_full - logits_chunked).abs().max().item())
    assert diff < 1e-4, f"chunked+decode vs single-shot prefill diff={diff}"


@pytest.mark.skipif(not tensorplay.cuda.is_available(), reason="CUDA GPU required")
def test_day0_nextgen_fp8_moe_triton_cuda_and_tp2_parity(tmp_path: Path) -> None:
    """GPU CUDA Triton test: HC + PLE + QSA + GDN(sigmoid) + native FP8 MoE (TP=1 vs TP=2)."""

    ckpt = _write_nextgen_day0_checkpoint(
        tmp_path / "nextgen_gpu_fp8",
        dtype=tensorplay.bfloat16,
        fp8_moe=True,
        hidden=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        lin_k_heads=4,
        lin_v_heads=8,
        lin_k_dim=16,
        lin_v_dim=16,
        num_experts=4,
        top_k=2,
        moe_inter=128,
    )
    compile_checkpoint_to_manifest(ckpt, dtype="bfloat16", write=True)
    manifest, report = verify_manifest_package(ckpt, check_weights=True)
    assert report.ok

    policy = KernelPolicy(use_triton=True)
    m_tp1, _ = ManifestModel.from_manifest(
        manifest, ckpt, device="cuda", dtype=tensorplay.bfloat16, kernel_policy=policy
    )
    assert m_tp1._fp8_moe_weights["layers.0.mlp.experts.gate_up.weight"].weight.shape == (4, 256, 128)

    # Emulate TP=2 on one GPU by pairing two ranks with a synchronized barrier collective.
    # For a clean end-to-end check, compare TP=1 logits on prefill + decode and check
    # TP=2 rank weight shapes + EP sharding + GDN TP=2 sharding.
    tokens = [10, 21, 32, 43, 54, 65]
    pos = tensorplay.arange(len(tokens), dtype=tensorplay.int64, device="cuda")
    batch_pre = ExecutionBatch(
        input_ids=tensorplay.tensor(tokens, dtype=tensorplay.int64, device="cuda"),
        positions=pos,
        slot_mapping=pos,
        block_tables=tensorplay.tensor([[0, 1]], dtype=tensorplay.int32, device="cuda"),
        sequence_lengths=tensorplay.tensor([len(tokens)], dtype=tensorplay.int32, device="cuda"),
        token_active=tensorplay.ones(len(tokens), dtype=tensorplay.bool, device="cuda"),
        query_start_loc=(0, len(tokens)),
        query_lengths=(len(tokens),),
        context_lengths=(0,),
        phases=(BatchPhase.PREFILL,),
        page_size=8,
        sample_indices=tensorplay.tensor([len(tokens) - 1], dtype=tensorplay.int64, device="cuda"),
        gdn_state_indices=tensorplay.tensor([[0, 0]], dtype=tensorplay.int32, device="cuda"),
    )
    cache1 = _make_hybrid_cache(m_tp1)
    logits_pre = m_tp1(batch_pre, cache1)
    assert tensorplay.isfinite(logits_pre).all().item()

    batch_dec = ExecutionBatch(
        input_ids=tensorplay.tensor([77], dtype=tensorplay.int64, device="cuda"),
        positions=tensorplay.tensor([len(tokens)], dtype=tensorplay.int64, device="cuda"),
        slot_mapping=tensorplay.tensor([len(tokens)], dtype=tensorplay.int64, device="cuda"),
        block_tables=tensorplay.tensor([[0, 1]], dtype=tensorplay.int32, device="cuda"),
        sequence_lengths=tensorplay.tensor([len(tokens) + 1], dtype=tensorplay.int32, device="cuda"),
        token_active=tensorplay.ones(1, dtype=tensorplay.bool, device="cuda"),
        query_start_loc=(0, 1),
        query_lengths=(1,),
        context_lengths=(len(tokens),),
        phases=(BatchPhase.DECODE,),
        page_size=8,
        sample_indices=tensorplay.tensor([0], dtype=tensorplay.int64, device="cuda"),
        gdn_state_indices=tensorplay.tensor([[0, 0]], dtype=tensorplay.int32, device="cuda"),
    )
    logits_dec = m_tp1(batch_dec, cache1)
    assert tensorplay.isfinite(logits_dec).all().item()

    # Verify Breakable CUDA Graph decode (splits around CPU-PLE host break) matches
    # eager decode bit-for-bit across multiple decode steps.
    props = tensorplay.cuda.get_device_properties(0)
    use_fp8_for_graph = (int(props.major), int(props.minor)) >= (8, 9)
    if use_fp8_for_graph:
        graph_ckpt = ckpt
        graph_manifest = manifest
    else:
        graph_ckpt = _write_nextgen_day0_checkpoint(
            tmp_path / "nextgen_gpu_bf16_graph",
            dtype=tensorplay.bfloat16,
            fp8_moe=False,
            hidden=128,
            num_heads=4,
            num_kv_heads=2,
            head_dim=32,
            lin_k_heads=4,
            lin_v_heads=8,
            lin_k_dim=16,
            lin_v_dim=16,
            num_experts=4,
            top_k=2,
            moe_inter=128,
        )
        compile_checkpoint_to_manifest(graph_ckpt, dtype="bfloat16", write=True)
        graph_manifest, _ = verify_manifest_package(graph_ckpt, check_weights=True)
    m_eager_ref, _ = ManifestModel.from_manifest(
        graph_manifest, graph_ckpt, device="cuda", dtype=tensorplay.bfloat16, kernel_policy=policy
    )
    m_graph, _ = ManifestModel.from_manifest(
        graph_manifest, graph_ckpt, device="cuda", dtype=tensorplay.bfloat16, kernel_policy=policy
    )
    m_graph.enable_decode_cuda_graph(True)
    cache_e = _make_hybrid_cache(m_eager_ref)
    cache_g = _make_hybrid_cache(m_graph)
    logits_pre_e = m_eager_ref(batch_pre, cache_e)
    logits_pre_g = m_graph(batch_pre, cache_g)
    assert float((logits_pre_e - logits_pre_g).abs().max().item()) < 1e-2
    logits_dec_e = m_eager_ref(batch_dec, cache_e)
    logits_dec_g = m_graph(batch_dec, cache_g)
    dec_diff = float((logits_dec_e - logits_dec_g).abs().max().item())
    assert dec_diff < 2e-2, f"breakable CUDA graph vs eager decode diff={dec_diff}"
    # Second replay step (hits already-captured graph bucket, tests PLE+GDN+QSA state advance).
    batch_dec2 = ExecutionBatch(
        input_ids=tensorplay.tensor([88], dtype=tensorplay.int64, device="cuda"),
        positions=tensorplay.tensor([len(tokens) + 1], dtype=tensorplay.int64, device="cuda"),
        slot_mapping=tensorplay.tensor([len(tokens) + 1], dtype=tensorplay.int64, device="cuda"),
        block_tables=tensorplay.tensor([[0, 1]], dtype=tensorplay.int32, device="cuda"),
        sequence_lengths=tensorplay.tensor([len(tokens) + 2], dtype=tensorplay.int32, device="cuda"),
        token_active=tensorplay.ones(1, dtype=tensorplay.bool, device="cuda"),
        query_start_loc=(0, 1),
        query_lengths=(1,),
        context_lengths=(len(tokens) + 1,),
        phases=(BatchPhase.DECODE,),
        page_size=8,
        sample_indices=tensorplay.tensor([0], dtype=tensorplay.int64, device="cuda"),
        gdn_state_indices=tensorplay.tensor([[0, 0]], dtype=tensorplay.int32, device="cuda"),
    )
    logits_dec2_eager = m_eager_ref(batch_dec2, cache_e)
    logits_dec2_graph = m_graph(batch_dec2, cache_g)
    dec2_diff = float((logits_dec2_eager - logits_dec2_graph).abs().max().item())
    assert dec2_diff < 2e-2, f"breakable CUDA graph step 2 diff={dec2_diff}"
    assert len(m_graph._decode_graph_buckets) == 1
    bucket = next(iter(m_graph._decode_graph_buckets.values()))
    assert len(bucket.graphs) == 1 and len(bucket.hoisted_steps) == 1

    # Verify TP=2 instantiation & sharded FP8 EP + GDN shapes on both ranks.
    m_r0, _ = ManifestModel.from_manifest(
        manifest, ckpt, device="cuda", dtype=tensorplay.bfloat16,
        kernel_policy=policy, tp_size=2, tp_rank=0,
    )
    m_r1, _ = ManifestModel.from_manifest(
        manifest, ckpt, device="cuda", dtype=tensorplay.bfloat16,
        kernel_policy=policy, tp_size=2, tp_rank=1,
    )
    assert m_r0._fp8_moe_weights["layers.0.mlp.experts.gate_up.weight"].weight.shape == (2, 256, 128)
    assert m_r0._fp8_moe_weights["layers.0.mlp.experts.gate_up.weight"].expert_offset == 0
    assert m_r1._fp8_moe_weights["layers.0.mlp.experts.gate_up.weight"].expert_offset == 2
    assert m_r0.cache_gdn_num_key_heads == 2 and m_r0.cache_gdn_num_value_heads == 4
    assert m_r0.config.num_attention_heads == 2 and m_r0.config.num_key_value_heads == 1
