"""Day-0 Manifest-First tests for universal next-gen capabilities:

- Recursive nested config unwrapping (``backbone_config -> text_config / vision_config``)
- Topology-driven prefix discovery across arbitrary wrapper depths
  (e.g. ``model.model.language_model.`` & ``model.model.visual.``)
- Non-causal / bidirectional attention in Manifest IR & Runtime
  (including hybrid GatedDeltaNet + non-causal Full Attention)
- Automatic header-driven discovery & compilation of generic readout heads:
  - Non-vocab linear heads (e.g. 255-class decision ``lm_head``, ``score``)
  - Single-slot and multi-slot Norm + 2-layer MLP heads (``slots=1, 2, 4``)
- Multi-output ``forward_outputs()`` & ``run_program()`` without redundant backbone runs
- Pure Reward/Reranker and Bidirectional Encoder checkpoints with ZERO hardcoded model_type
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import tensorplay
import tensorplay.nn.functional as F
from tensorplay.serialization import save

from megainfer.contracts.geometry import (
    CausalLMGeometry,
    detect_weight_prefix_and_container,
    unwrap_text_config,
)
from megainfer.contracts.multimodal import MultimodalGeometry
from megainfer.kernels.ops import KernelPolicy
from megainfer.manifest import (
    ManifestModel,
    ManifestRuntime,
    compile_checkpoint_to_manifest,
    try_compile_day0_manifest,
    verify_manifest_package,
)
from megainfer.runtime.batch import BatchPhase, ExecutionBatch


def _make_batch(
    tokens: list[int],
    *,
    sample_indices: list[int] | None = None,
    page_size: int = 8,
    gdn: bool = False,
) -> ExecutionBatch:
    t_len = len(tokens)
    pos = tensorplay.arange(t_len, dtype=tensorplay.int64)
    n_pages = (t_len + page_size - 1) // page_size
    sample = (
        tensorplay.tensor(sample_indices, dtype=tensorplay.int64)
        if sample_indices is not None
        else tensorplay.tensor([t_len - 1], dtype=tensorplay.int64)
    )
    return ExecutionBatch(
        input_ids=tensorplay.tensor(tokens, dtype=tensorplay.int64),
        positions=pos,
        slot_mapping=pos,
        block_tables=tensorplay.tensor([list(range(n_pages))], dtype=tensorplay.int32),
        sequence_lengths=tensorplay.tensor([t_len], dtype=tensorplay.int32),
        token_active=tensorplay.ones(t_len, dtype=tensorplay.bool),
        query_start_loc=(0, t_len),
        query_lengths=(t_len,),
        context_lengths=(0,),
        phases=(BatchPhase.PREFILL,),
        page_size=page_size,
        sample_indices=sample,
        gdn_state_indices=(
            tensorplay.tensor([[0, 0]], dtype=tensorplay.int32) if gdn else None
        ),
    )


def _write_decision_vlm_checkpoint(
    root: Path,
    *,
    model_type: str = "acme_decision_vlm",
    config_is_causal: bool | None = False,
    hidden: int = 64,
    inter: int = 128,
    vocab: int = 128,
    num_classes: int = 19,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 16,
    lin_k_heads: int = 2,
    lin_v_heads: int = 4,
    lin_k_dim: int = 16,
    lin_v_dim: int = 16,
    include_vision: bool = True,
) -> tuple[Path, dict[str, tensorplay.Tensor]]:
    """Write a nested-wrapper hybrid GDN + Full-Attn + 5-head checkpoint."""

    root.mkdir(parents=True, exist_ok=True)
    text_cfg: dict[str, object] = {
        "model_type": "acme_hybrid_text",
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": 2,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "attn_output_gate": True,
        "layer_types": ["linear_attention", "full_attention"],
        "linear_num_key_heads": lin_k_heads,
        "linear_num_value_heads": lin_v_heads,
        "linear_key_head_dim": lin_k_dim,
        "linear_value_head_dim": lin_v_dim,
        "linear_conv_kernel_dim": 4,
        "tie_word_embeddings": True,
        "use_cache": False,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
            "partial_rotary_factor": 0.5,
            "rope_theta": 1_000_000.0,
            "rope_type": "default",
        },
    }
    if config_is_causal is not None:
        text_cfg["is_causal"] = config_is_causal

    backbone_cfg: dict[str, object] = {
        "architectures": ["AcmeHybridVLMForConditionalGeneration"],
        "model_type": "acme_hybrid_vl",
        "tie_word_embeddings": True,
        "image_token_id": 120,
        "video_token_id": 121,
        "text_config": text_cfg,
    }
    if include_vision:
        backbone_cfg["vision_config"] = {
            "hidden_size": 32,
            "intermediate_size": 64,
            "depth": 2,
            "num_heads": 4,
            "patch_size": 8,
            "temporal_patch_size": 2,
            "num_position_embeddings": 16,  # 4x4 grid -> image_size=32
            "spatial_merge_size": 2,
            "hidden_act": "gelu_pytorch_tanh",
        }

    cfg = {
        "model_type": model_type,
        "architectures": ["AcmeDecisionModel"],
        "num_classes": num_classes,
        "backbone_config": backbone_cfg,
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    tensorplay.manual_seed(202612)
    s = 0.08
    dtype = tensorplay.float32
    prefix = "model.model.language_model."
    k_w = lin_k_heads * lin_k_dim
    v_w = lin_v_heads * lin_v_dim
    conv_w = 2 * k_w + v_w

    w: dict[str, tensorplay.Tensor] = {
        f"{prefix}embed_tokens.weight": tensorplay.randn((vocab, hidden), dtype=dtype) * s,
        f"{prefix}norm.weight": tensorplay.ones((hidden,), dtype=dtype),
        # Layer 0: GatedDeltaNet linear_attention
        f"{prefix}layers.0.input_layernorm.weight": tensorplay.ones((hidden,), dtype=dtype),
        f"{prefix}layers.0.post_attention_layernorm.weight": tensorplay.ones((hidden,), dtype=dtype),
        f"{prefix}layers.0.linear_attn.in_proj_qkv.weight": tensorplay.randn((conv_w, hidden), dtype=dtype) * s,
        f"{prefix}layers.0.linear_attn.in_proj_z.weight": tensorplay.randn((v_w, hidden), dtype=dtype) * s,
        f"{prefix}layers.0.linear_attn.in_proj_b.weight": tensorplay.randn((lin_v_heads, hidden), dtype=dtype) * s,
        f"{prefix}layers.0.linear_attn.in_proj_a.weight": tensorplay.randn((lin_v_heads, hidden), dtype=dtype) * s,
        f"{prefix}layers.0.linear_attn.conv1d.weight": tensorplay.randn((conv_w, 1, 4), dtype=dtype) * s,
        f"{prefix}layers.0.linear_attn.A_log": tensorplay.randn((lin_v_heads,), dtype=dtype) * 0.2 - 1.0,
        f"{prefix}layers.0.linear_attn.dt_bias": tensorplay.randn((lin_v_heads,), dtype=dtype) * 0.1,
        f"{prefix}layers.0.linear_attn.norm.weight": tensorplay.ones((lin_v_dim,), dtype=dtype),
        f"{prefix}layers.0.linear_attn.out_proj.weight": tensorplay.randn((hidden, v_w), dtype=dtype) * s,
        f"{prefix}layers.0.mlp.gate_proj.weight": tensorplay.randn((inter, hidden), dtype=dtype) * s,
        f"{prefix}layers.0.mlp.up_proj.weight": tensorplay.randn((inter, hidden), dtype=dtype) * s,
        f"{prefix}layers.0.mlp.down_proj.weight": tensorplay.randn((hidden, inter), dtype=dtype) * s,
        # Layer 1: Full attention with QK-Norm + output gate
        f"{prefix}layers.1.input_layernorm.weight": tensorplay.ones((hidden,), dtype=dtype),
        f"{prefix}layers.1.post_attention_layernorm.weight": tensorplay.ones((hidden,), dtype=dtype),
        f"{prefix}layers.1.self_attn.q_proj.weight": tensorplay.randn((2 * num_heads * head_dim, hidden), dtype=dtype) * s,
        f"{prefix}layers.1.self_attn.k_proj.weight": tensorplay.randn((num_kv_heads * head_dim, hidden), dtype=dtype) * s,
        f"{prefix}layers.1.self_attn.v_proj.weight": tensorplay.randn((num_kv_heads * head_dim, hidden), dtype=dtype) * s,
        f"{prefix}layers.1.self_attn.o_proj.weight": tensorplay.randn((hidden, num_heads * head_dim), dtype=dtype) * s,
        f"{prefix}layers.1.self_attn.q_norm.weight": tensorplay.ones((head_dim,), dtype=dtype),
        f"{prefix}layers.1.self_attn.k_norm.weight": tensorplay.ones((head_dim,), dtype=dtype),
        f"{prefix}layers.1.mlp.gate_proj.weight": tensorplay.randn((inter, hidden), dtype=dtype) * s,
        f"{prefix}layers.1.mlp.up_proj.weight": tensorplay.randn((inter, hidden), dtype=dtype) * s,
        f"{prefix}layers.1.mlp.down_proj.weight": tensorplay.randn((hidden, inter), dtype=dtype) * s,
        # Wrapper-level 5 readout heads (non-vocab lm_head + 4 scalar/confidence MLP heads)
        "model.lm_head.weight": tensorplay.randn((num_classes, hidden), dtype=dtype) * s,
        "model.bbox_head.norm.weight": tensorplay.ones((hidden,), dtype=dtype),
        "model.bbox_head.norm.bias": tensorplay.randn((hidden,), dtype=dtype) * 0.02,
        "model.bbox_head.in_proj.weight": tensorplay.randn((32, hidden), dtype=dtype) * s,
        "model.bbox_head.in_proj.bias": tensorplay.randn((32,), dtype=dtype) * 0.02,
        "model.bbox_head.out_proj.weight": tensorplay.randn((1, 32), dtype=dtype) * s,
        "model.bbox_head.out_proj.bias": tensorplay.randn((1,), dtype=dtype) * 0.02,
        "model.bbox_confidence_head.norm.weight": tensorplay.ones((hidden,), dtype=dtype),
        "model.bbox_confidence_head.norm.bias": tensorplay.randn((hidden,), dtype=dtype) * 0.02,
        "model.bbox_confidence_head.in_proj.weight": tensorplay.randn((24, 4 * hidden), dtype=dtype) * s,
        "model.bbox_confidence_head.in_proj.bias": tensorplay.randn((24,), dtype=dtype) * 0.02,
        "model.bbox_confidence_head.out_proj.weight": tensorplay.randn((1, 24), dtype=dtype) * s,
        "model.bbox_confidence_head.out_proj.bias": tensorplay.randn((1,), dtype=dtype) * 0.02,
        "model.temporal_head.norm.weight": tensorplay.ones((hidden,), dtype=dtype),
        "model.temporal_head.norm.bias": tensorplay.randn((hidden,), dtype=dtype) * 0.02,
        "model.temporal_head.in_proj.weight": tensorplay.randn((32, hidden), dtype=dtype) * s,
        "model.temporal_head.in_proj.bias": tensorplay.randn((32,), dtype=dtype) * 0.02,
        "model.temporal_head.out_proj.weight": tensorplay.randn((1, 32), dtype=dtype) * s,
        "model.temporal_head.out_proj.bias": tensorplay.randn((1,), dtype=dtype) * 0.02,
        "model.temporal_confidence_head.norm.weight": tensorplay.ones((hidden,), dtype=dtype),
        "model.temporal_confidence_head.norm.bias": tensorplay.randn((hidden,), dtype=dtype) * 0.02,
        "model.temporal_confidence_head.in_proj.weight": tensorplay.randn((24, 2 * hidden), dtype=dtype) * s,
        "model.temporal_confidence_head.in_proj.bias": tensorplay.randn((24,), dtype=dtype) * 0.02,
        "model.temporal_confidence_head.out_proj.weight": tensorplay.randn((1, 24), dtype=dtype) * s,
        "model.temporal_confidence_head.out_proj.bias": tensorplay.randn((1,), dtype=dtype) * 0.02,
    }
    if include_vision:
        # Full 5D Conv3d ViT + linear_fc1/linear_fc2 + merger.norm layout (Qwen3.5 / SenseNova style)
        v_h, v_inter = 32, 64
        w["model.model.visual.patch_embed.proj.weight"] = tensorplay.randn((v_h, 3, 2, 8, 8), dtype=dtype) * s
        w["model.model.visual.patch_embed.proj.bias"] = tensorplay.zeros((v_h,), dtype=dtype)
        w["model.model.visual.pos_embed.weight"] = tensorplay.randn((16, v_h), dtype=dtype) * s
        for vi in range(2):
            vb = f"model.model.visual.blocks.{vi}"
            w[f"{vb}.norm1.weight"] = tensorplay.ones((v_h,), dtype=dtype)
            w[f"{vb}.norm1.bias"] = tensorplay.zeros((v_h,), dtype=dtype)
            w[f"{vb}.norm2.weight"] = tensorplay.ones((v_h,), dtype=dtype)
            w[f"{vb}.norm2.bias"] = tensorplay.zeros((v_h,), dtype=dtype)
            w[f"{vb}.attn.qkv.weight"] = tensorplay.randn((3 * v_h, v_h), dtype=dtype) * s
            w[f"{vb}.attn.qkv.bias"] = tensorplay.zeros((3 * v_h,), dtype=dtype)
            w[f"{vb}.attn.proj.weight"] = tensorplay.randn((v_h, v_h), dtype=dtype) * s
            w[f"{vb}.attn.proj.bias"] = tensorplay.zeros((v_h,), dtype=dtype)
            w[f"{vb}.mlp.linear_fc1.weight"] = tensorplay.randn((v_inter, v_h), dtype=dtype) * s
            w[f"{vb}.mlp.linear_fc1.bias"] = tensorplay.zeros((v_inter,), dtype=dtype)
            w[f"{vb}.mlp.linear_fc2.weight"] = tensorplay.randn((v_h, v_inter), dtype=dtype) * s
            w[f"{vb}.mlp.linear_fc2.bias"] = tensorplay.zeros((v_h,), dtype=dtype)
        w["model.model.visual.merger.norm.weight"] = tensorplay.ones((v_h,), dtype=dtype)
        w["model.model.visual.merger.norm.bias"] = tensorplay.zeros((v_h,), dtype=dtype)
        w["model.model.visual.merger.linear_fc1.weight"] = tensorplay.randn((128, 128), dtype=dtype) * s
        w["model.model.visual.merger.linear_fc1.bias"] = tensorplay.zeros((128,), dtype=dtype)
        w["model.model.visual.merger.linear_fc2.weight"] = tensorplay.randn((hidden, 128), dtype=dtype) * s
        w["model.model.visual.merger.linear_fc2.bias"] = tensorplay.zeros((hidden,), dtype=dtype)

    save(w, root / "model.safetensors")
    return root, w


def _ref_scalar_head(
    states: tensorplay.Tensor,
    weights: dict[str, tensorplay.Tensor],
    prefix: str,
) -> tensorplay.Tensor:
    norm_w = weights[f"{prefix}.norm.weight"]
    norm_b = weights[f"{prefix}.norm.bias"]
    in_w = weights[f"{prefix}.in_proj.weight"]
    in_b = weights[f"{prefix}.in_proj.bias"]
    out_w = weights[f"{prefix}.out_proj.weight"]
    out_b = weights[f"{prefix}.out_proj.bias"]
    normed = F.layer_norm(states, (int(norm_w.shape[-1]),), norm_w, norm_b, 1e-5)
    feats = normed.reshape(-1, int(in_w.shape[1]))
    return F.linear(F.silu(F.linear(feats, in_w, in_b)), out_w, out_b)


def test_recursive_config_and_multimodal_wrapper_discovery(tmp_path: Path) -> None:
    ckpt, weights = _write_decision_vlm_checkpoint(
        tmp_path / "wrapped_vlm", include_vision=True
    )
    raw_cfg = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    unwrapped = unwrap_text_config(raw_cfg)
    assert unwrapped["hidden_size"] == 64
    assert unwrapped["num_hidden_layers"] == 2
    assert unwrapped["is_causal"] is False

    shapes = {k: tuple(v.shape) for k, v in weights.items()}
    prefix, container = detect_weight_prefix_and_container(shapes)
    assert (prefix, container) == ("model.model.language_model.", "layers")

    geom = CausalLMGeometry.from_path(ckpt)
    assert geom.weight_prefix == "model.model.language_model."
    assert geom.is_causal is False
    assert geom.tie_word_embeddings is False
    assert geom.lm_head_out_features == 19

    mm = MultimodalGeometry.from_checkpoint(ckpt)
    assert mm is not None
    assert mm.vision is not None
    assert mm.vision.vision_prefix == "model.model.visual."
    assert mm.vision.projector_prefix == "model.model.visual.merger."
    assert mm.vision.projector_type == "mlp_gelu"
    assert mm.vision.temporal_patch_size == 2
    assert mm.vision.image_size == 32
    assert mm.image_token_id == 120
    assert mm.video_token_id == 121
    assert mm.uses_mrope is True


def test_day0_non_causal_hybrid_gdn_multi_head_decision_parity(tmp_path: Path) -> None:
    """Zero-hardcoding Day-0 compilation, verification, bidirectional attention & 5-head parity."""

    ckpt, raw_weights = _write_decision_vlm_checkpoint(
        tmp_path / "decision_4b_mini",
        model_type="acme_decision_v2",
        config_is_causal=False,
        include_vision=True,
    )
    manifest = try_compile_day0_manifest(ckpt, dtype="float32")
    assert manifest is not None
    assert manifest.metadata.is_causal is False
    assert manifest.metadata.execution_mode == "readout"
    assert manifest.metadata.lm_head_out_features == 19
    assert manifest.metadata.tie_word_embeddings is False
    # Zero-KV-cache non-causal attention: only gdn_state declared, NO kv_cache!
    assert [s.name for s in manifest.states] == ["gdn_state"]
    assert any(c.op == "dense_attention" for c in manifest.program("encode").calls)
    assert not any(c.op == "paged_attention" for c in manifest.program("encode").calls)

    head_map = {h.name: h for h in manifest.readout_heads}
    assert set(head_map) == {
        "lm_head",
        "bbox_head",
        "bbox_confidence_head",
        "temporal_head",
        "temporal_confidence_head",
    }
    assert head_map["lm_head"].kind == "linear" and head_map["lm_head"].out_features == 19
    assert head_map["bbox_head"].kind == "mlp" and head_map["bbox_head"].slots == 1
    assert head_map["bbox_confidence_head"].slots == 4
    assert head_map["temporal_head"].slots == 1
    assert head_map["temporal_confidence_head"].slots == 2

    # Save -> reload -> cryptographic verify_manifest_package roundtrip.
    compile_checkpoint_to_manifest(ckpt, dtype="float32", write=True)
    verified, report = verify_manifest_package(ckpt, check_weights=True)
    assert report.ok
    assert verified.manifest_digest == manifest.manifest_digest

    # Load into standalone ManifestRuntime (auto-allocates HybridCache for GDN + Full-Attn).
    rt = ManifestRuntime.load(ckpt, device="cpu", dtype="float32", page_size=8, max_pages=16)

    tokens_a = [3, 11, 22, 33, 44, 55, 66, 77]
    tokens_b = [3, 11, 22, 33, 44, 55, 66, 99]  # perturb only the last token
    batch_a = _make_batch(tokens_a, sample_indices=[7], gdn=True)
    batch_b = _make_batch(tokens_b, sample_indices=[7], gdn=True)

    # 1. Verify bidirectional (non-causal) full attention attends to future tokens!
    out_a = rt.forward_outputs(batch_a, return_hidden=True, heads=("lm_head",))
    out_b = rt.forward_outputs(batch_b, return_hidden=True, heads=("lm_head",))
    hid_a = out_a["hidden"]
    hid_b = out_b["hidden"]
    assert hid_a.shape == (8, 64)
    token0_diff_noncausal = float((hid_a[0] - hid_b[0]).abs().max().item())
    assert token0_diff_noncausal > 1e-4, "non-causal full attention must attend to future tokens"

    # Contrast: same checkpoint compiled with is_causal=True keeps token 0 invariant!
    manifest_causal = try_compile_day0_manifest(ckpt, dtype="float32", is_causal=True)
    assert manifest_causal is not None and manifest_causal.metadata.is_causal is True
    m_causal, _ = ManifestModel.from_manifest(
        manifest_causal, ckpt, device="cpu", dtype=tensorplay.float32, kernel_policy=KernelPolicy(use_triton=False)
    )
    hc_a = m_causal.forward_outputs(batch_a, return_hidden=True, heads=("lm_head",))["hidden"]
    hc_b = m_causal.forward_outputs(batch_b, return_hidden=True, heads=("lm_head",))["hidden"]
    token0_diff_causal = float((hc_a[0] - hc_b[0]).abs().max().item())
    assert token0_diff_causal < 1e-6, "causal attention must not leak future tokens to position 0"

    # 2. Verify exact numerical parity on all 5 readout heads in a single backbone pass!
    bbox_pos = [1, 3, 4, 6]
    temp_pos = [2, 5]
    multi = rt.forward_outputs(
        batch_a,
        heads=(
            "lm_head",
            "bbox_head",
            "bbox_confidence_head",
            "temporal_head",
            "temporal_confidence_head",
        ),
        head_positions={
            "lm_head": [7],
            "bbox_head": bbox_pos,
            "bbox_confidence_head": bbox_pos,
            "temporal_head": temp_pos,
            "temporal_confidence_head": temp_pos,
        },
        return_hidden=True,
    )
    hid = multi["hidden"]
    ref_lm = F.linear(hid[7:8], raw_weights["model.lm_head.weight"])
    ref_bbox = _ref_scalar_head(hid.index_select(0, tensorplay.tensor(bbox_pos, dtype=tensorplay.int64)), raw_weights, "model.bbox_head")
    ref_bbox_conf = _ref_scalar_head(hid.index_select(0, tensorplay.tensor(bbox_pos, dtype=tensorplay.int64)), raw_weights, "model.bbox_confidence_head")
    ref_temp = _ref_scalar_head(hid.index_select(0, tensorplay.tensor(temp_pos, dtype=tensorplay.int64)), raw_weights, "model.temporal_head")
    ref_temp_conf = _ref_scalar_head(hid.index_select(0, tensorplay.tensor(temp_pos, dtype=tensorplay.int64)), raw_weights, "model.temporal_confidence_head")

    assert multi["lm_head"].shape == (1, 19)
    assert multi["bbox_head"].shape == (4, 1)
    assert multi["bbox_confidence_head"].shape == (1, 1)
    assert multi["temporal_head"].shape == (2, 1)
    assert multi["temporal_confidence_head"].shape == (1, 1)

    assert float((multi["lm_head"] - ref_lm).abs().max().item()) < 1e-5
    assert float((multi["bbox_head"] - ref_bbox).abs().max().item()) < 1e-5
    assert float((multi["bbox_confidence_head"] - ref_bbox_conf).abs().max().item()) < 1e-5
    assert float((multi["temporal_head"] - ref_temp).abs().max().item()) < 1e-5
    assert float((multi["temporal_confidence_head"] - ref_temp_conf).abs().max().item()) < 1e-5

    # 3. Backward-compatible model(batch) with cache=None returns primary logits [1, 19].
    direct_logits = rt.model(batch_a)
    assert direct_logits.shape == (1, 19)
    assert float((direct_logits - ref_lm).abs().max().item()) < 1e-5


def test_day0_sensenova_decision_config_without_explicit_is_causal_override(tmp_path: Path) -> None:
    """Replica of SenseNova-Decision-4B config where is_causal is omitted in JSON and passed at compile."""

    ckpt, _ = _write_decision_vlm_checkpoint(
        tmp_path / "sensenova_replica",
        model_type="sensenova_decision",
        config_is_causal=None,
        include_vision=True,
    )
    manifest = try_compile_day0_manifest(ckpt, dtype="float32", is_causal=False)
    assert manifest is not None
    assert manifest.metadata.is_causal is False
    assert manifest.metadata.execution_mode == "readout"
    assert manifest.metadata.lm_head_out_features == 19
    assert len(manifest.readout_heads) == 5

    model, _ = ManifestModel.from_manifest(
        manifest, ckpt, device="cpu", dtype=tensorplay.float32, kernel_policy=KernelPolicy(use_triton=False)
    )
    batch = _make_batch([1, 2, 3, 4, 5, 6], sample_indices=[5], gdn=True)
    res = model.forward_outputs(
        batch,
        heads=("bbox_head", "bbox_confidence_head"),
        head_positions={"*": [1, 2, 3, 4]},
    )
    assert res["bbox_head"].shape == (4, 1)
    assert res["bbox_confidence_head"].shape == (1, 1)
    assert tensorplay.isfinite(res["bbox_head"]).all().item()
    assert tensorplay.isfinite(res["bbox_confidence_head"]).all().item()


def test_day0_reward_model_and_pure_bidirectional_encoder(tmp_path: Path) -> None:
    """Zero-hardcoding Day-0 support for Reward/Reranker (score head) & pure Encoder (no head)."""

    hidden, inter, vocab = 64, 128, 128
    num_heads, num_kv_heads, head_dim = 4, 2, 16
    dtype = tensorplay.float32

    def _base_weights() -> dict[str, tensorplay.Tensor]:
        tensorplay.manual_seed(99)
        s = 0.08
        return {
            "model.embed_tokens.weight": tensorplay.randn((vocab, hidden), dtype=dtype) * s,
            "model.norm.weight": tensorplay.ones((hidden,), dtype=dtype),
            "model.layers.0.input_layernorm.weight": tensorplay.ones((hidden,), dtype=dtype),
            "model.layers.0.post_attention_layernorm.weight": tensorplay.ones((hidden,), dtype=dtype),
            "model.layers.0.self_attn.q_proj.weight": tensorplay.randn((num_heads * head_dim, hidden), dtype=dtype) * s,
            "model.layers.0.self_attn.k_proj.weight": tensorplay.randn((num_kv_heads * head_dim, hidden), dtype=dtype) * s,
            "model.layers.0.self_attn.v_proj.weight": tensorplay.randn((num_kv_heads * head_dim, hidden), dtype=dtype) * s,
            "model.layers.0.self_attn.o_proj.weight": tensorplay.randn((hidden, num_heads * head_dim), dtype=dtype) * s,
            "model.layers.0.mlp.gate_proj.weight": tensorplay.randn((inter, hidden), dtype=dtype) * s,
            "model.layers.0.mlp.up_proj.weight": tensorplay.randn((inter, hidden), dtype=dtype) * s,
            "model.layers.0.mlp.down_proj.weight": tensorplay.randn((hidden, inter), dtype=dtype) * s,
        }

    # Case A: Reward / Reranker with standalone score.weight [1, H] + bias, NO lm_head.
    rm_dir = tmp_path / "acme_reward"
    rm_dir.mkdir()
    rm_cfg = {
        "model_type": "acme_reward_v1",
        "architectures": ["AcmeForSequenceClassification"],
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": 1,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
        "is_causal": False,
    }
    (rm_dir / "config.json").write_text(json.dumps(rm_cfg), encoding="utf-8")
    rm_w = _base_weights()
    rm_w["score.weight"] = tensorplay.randn((1, hidden), dtype=dtype) * 0.1
    rm_w["score.bias"] = tensorplay.randn((1,), dtype=dtype) * 0.05
    save(rm_w, rm_dir / "model.safetensors")

    rm_manifest = try_compile_day0_manifest(rm_dir, dtype="float32")
    assert rm_manifest is not None
    assert rm_manifest.metadata.execution_mode == "readout"
    assert [h.name for h in rm_manifest.readout_heads] == ["score"]

    rm_model, _ = ManifestModel.from_manifest(
        rm_manifest, rm_dir, device="cpu", dtype=dtype, kernel_policy=KernelPolicy(use_triton=False)
    )
    batch = _make_batch([4, 9, 15, 21], sample_indices=[3])
    score_direct = rm_model(batch)
    out = rm_model.forward_outputs(batch, return_hidden=True)
    ref_score = F.linear(out["hidden"][3:4], rm_w["score.weight"], rm_w["score.bias"])
    assert score_direct.shape == (1, 1)
    assert float((score_direct - ref_score).abs().max().item()) < 1e-5
    assert float((out["score"] - ref_score).abs().max().item()) < 1e-5

    # Case B: Pure Bidirectional Encoder (NO lm_head, NO readout heads).
    enc_dir = tmp_path / "acme_encoder"
    enc_dir.mkdir()
    enc_cfg = {
        "model_type": "acme_encoder_v1",
        "architectures": ["AcmeEncoderModel"],
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": 1,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
        "use_bidirectional_attention": True,
    }
    (enc_dir / "config.json").write_text(json.dumps(enc_cfg), encoding="utf-8")
    save(_base_weights(), enc_dir / "model.safetensors")

    enc_manifest = try_compile_day0_manifest(enc_dir, dtype="float32")
    assert enc_manifest is not None
    assert enc_manifest.metadata.is_causal is False
    assert enc_manifest.metadata.execution_mode == "encode"
    assert enc_manifest.readout_heads == ()
    # Pure non-causal encoder declares ZERO state arenas (0 bytes of KV cache!)
    assert enc_manifest.states == ()
    assert "decode" not in {p.name for p in enc_manifest.programs}

    enc_model, _ = ManifestModel.from_manifest(
        enc_manifest, enc_dir, device="cpu", dtype=dtype, kernel_policy=KernelPolicy(use_triton=False)
    )
    assert enc_model.allocate_cache() is None
    pooled = enc_model(batch)
    full_hid = enc_model.run_program("encode", batch)["normed"]
    assert pooled.shape == (1, hidden)
    assert full_hid.shape == (4, hidden)
    assert float((pooled - full_hid[3:4]).abs().max().item()) < 1e-6

    # Unified Day-0 EmbeddingEngine runs unseen non-causal encoders with zero BERT coupling!
    from megainfer.runtime.embedding_engine import EmbeddingEngine, EmbeddingEngineConfig

    emb_engine = EmbeddingEngine(
        EmbeddingEngineConfig(model_path=str(enc_dir), device="cpu", dtype="float32")
    )
    assert emb_engine.descriptor()["task"] == "embed"
    vecs = emb_engine.encode([[4, 9, 15, 21], [7, 11]], dimensions=16, normalize=True)
    assert len(vecs) == 2 and len(vecs[0]) == 16 and len(vecs[1]) == 16
    norm0 = sum(v * v for v in vecs[0]) ** 0.5
    assert abs(norm0 - 1.0) < 1e-5


def test_5d_conv3d_vision_tower_and_topology_traits_cleanup(tmp_path: Path) -> None:
    """Verify 5D Conv3d ViT end-to-end loading/encoding and topology-derived runtime traits."""

    import io
    from PIL import Image
    from megainfer.adapters.registry import model_spec_from_config
    from megainfer.contracts.request import ImageInput
    from megainfer.manifest.multimodal import UniversalImageProcessor
    from megainfer.models.traits import resolve_model_traits

    ckpt, _ = _write_decision_vlm_checkpoint(
        tmp_path / "conv3d_vlm",
        model_type="unseen_conv3d_decision_v9",
        config_is_causal=False,
        include_vision=True,
    )
    raw_cfg = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    spec = model_spec_from_config(raw_cfg)
    assert 2 in spec.parallel.supported_tp_degrees
    traits = resolve_model_traits("unseen_conv3d_decision_v9", model_spec=spec)
    assert traits.speculative_graph_kind == "hybrid"

    manifest = try_compile_day0_manifest(ckpt, dtype="float32")
    assert manifest is not None
    model, _ = ManifestModel.from_manifest(
        manifest, ckpt, device="cpu", dtype=tensorplay.float32, kernel_policy=KernelPolicy(use_triton=False), load_multimodal=True
    )
    assert model.vision_tower is not None
    assert model.config.vision_config.temporal_patch_size == 2

    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=(42, 128, 200)).save(buf, format="PNG")
    proc = UniversalImageProcessor(model.config.vision_config)
    prep = proc.prepare((ImageInput.from_bytes(buf.getvalue(), "image/png"),))
    assert prep.pixel_values.shape == (16, 3 * 2 * 8 * 8)
    vis_embeds = model.encode_images(prep.pixel_values, prep.grid_thw)
    assert vis_embeds.shape == (4, 64)
    assert tensorplay.isfinite(vis_embeds).all().item()


@pytest.mark.skipif(not tensorplay.cuda.is_available(), reason="CUDA GPU required")
def test_day0_non_causal_hybrid_gdn_multi_head_cuda(tmp_path: Path) -> None:
    """CUDA GPU parity for Day-0 non-causal hybrid GDN + 5 readout heads."""

    ckpt, _ = _write_decision_vlm_checkpoint(
        tmp_path / "decision_cuda",
        model_type="acme_decision_gpu",
        config_is_causal=False,
        include_vision=True,
    )
    compile_checkpoint_to_manifest(ckpt, dtype="bfloat16", write=True)
    verified, report = verify_manifest_package(ckpt, check_weights=True)
    assert report.ok
    assert verified.metadata.is_causal is False

    rt_cpu = ManifestRuntime.load(ckpt, device="cpu", dtype="float32", page_size=8, max_pages=16)
    rt_gpu_fp32 = ManifestRuntime.load(ckpt, device="cuda", dtype="float32", page_size=8, max_pages=16)
    rt_gpu_bf16 = ManifestRuntime.load(ckpt, device="cuda", dtype="bfloat16", page_size=8, max_pages=16)

    tokens = [5, 13, 21, 34, 55, 89]
    pos_cpu = tensorplay.arange(len(tokens), dtype=tensorplay.int64)
    pos_gpu = pos_cpu.to("cuda")
    batch_cpu = _make_batch(tokens, sample_indices=[5], gdn=True)
    batch_gpu = ExecutionBatch(
        input_ids=tensorplay.tensor(tokens, dtype=tensorplay.int64, device="cuda"),
        positions=pos_gpu,
        slot_mapping=pos_gpu,
        block_tables=tensorplay.tensor([[0]], dtype=tensorplay.int32, device="cuda"),
        sequence_lengths=tensorplay.tensor([len(tokens)], dtype=tensorplay.int32, device="cuda"),
        token_active=tensorplay.ones(len(tokens), dtype=tensorplay.bool, device="cuda"),
        query_start_loc=(0, len(tokens)),
        query_lengths=(len(tokens),),
        context_lengths=(0,),
        phases=(BatchPhase.PREFILL,),
        page_size=8,
        sample_indices=tensorplay.tensor([5], dtype=tensorplay.int64, device="cuda"),
        gdn_state_indices=tensorplay.tensor([[0, 0]], dtype=tensorplay.int32, device="cuda"),
    )

    out_cpu = rt_cpu.forward_outputs(
        batch_cpu,
        heads=("lm_head", "bbox_head", "bbox_confidence_head", "temporal_head", "temporal_confidence_head"),
        head_positions={
            "lm_head": [5],
            "bbox_head": [1, 2, 3, 4],
            "bbox_confidence_head": [1, 2, 3, 4],
            "temporal_head": [1, 4],
            "temporal_confidence_head": [1, 4],
        },
    )
    out_gpu_fp32 = rt_gpu_fp32.forward_outputs(
        batch_gpu,
        heads=("lm_head", "bbox_head", "bbox_confidence_head", "temporal_head", "temporal_confidence_head"),
        head_positions={
            "lm_head": [5],
            "bbox_head": [1, 2, 3, 4],
            "bbox_confidence_head": [1, 2, 3, 4],
            "temporal_head": [1, 4],
            "temporal_confidence_head": [1, 4],
        },
    )
    out_gpu_bf16 = rt_gpu_bf16.forward_outputs(
        batch_gpu,
        heads=("lm_head", "bbox_head", "bbox_confidence_head", "temporal_head", "temporal_confidence_head"),
        head_positions={
            "lm_head": [5],
            "bbox_head": [1, 2, 3, 4],
            "bbox_confidence_head": [1, 2, 3, 4],
            "temporal_head": [1, 4],
            "temporal_confidence_head": [1, 4],
        },
    )
    for name in out_cpu:
        assert out_gpu_fp32[name].shape == out_cpu[name].shape
        assert tensorplay.isfinite(out_gpu_fp32[name]).all().item()
        diff_fp32 = float((out_gpu_fp32[name].cpu() - out_cpu[name]).abs().max().item())
        assert diff_fp32 < 1e-4, f"GPU FP32 vs CPU mismatch on head {name}: {diff_fp32}"
        assert out_gpu_bf16[name].shape == out_cpu[name].shape
        assert tensorplay.isfinite(out_gpu_bf16[name]).all().item()
        diff_bf16 = float((out_gpu_bf16[name].float().cpu() - out_cpu[name]).abs().max().item())
        assert diff_bf16 < 1e-1, f"GPU BF16 vs CPU mismatch on head {name}: {diff_bf16}"


def test_minicpm5_moe_geometry_and_day0_compile(tmp_path: Path) -> None:
    """Verify Dec-2026 openbmb/MiniCPM5-15B-A2.5B (minicpm5_moe) geometry & Day-0 compile."""

    ckpt = tmp_path / "minicpm5_15b_a2_5b_mini"
    ckpt.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["MiniCPM5MoEForCausalLM"],
        "model_type": "minicpm5_moe",
        "vocab_size": 128,
        "hidden_size": 32,
        "intermediate_size": 64,
        "moe_intermediate_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "max_position_embeddings": 524288,
        "rms_norm_eps": 1e-6,
        "rope_theta": 5_000_000,
        "tie_word_embeddings": False,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "first_k_dense_replace": 1,
        "routed_scaling_factor": 3.66,
        "use_gated_attention": True,
        "eos_token_id": [1, 120],
    }
    (ckpt / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    # 1. Config-only parsing must preserve MiniCPM5-MoE defaults without safetensors present
    geom_cfg = CausalLMGeometry.from_hf_config(ckpt / "config.json")
    assert geom_cfg.model_type == "minicpm5_moe"
    assert geom_cfg.attn_output_gate is True
    assert geom_cfg.moe_scoring_func == "sigmoid"
    assert geom_cfg.moe_use_score_bias is True
    assert geom_cfg.norm_topk_prob is True
    assert geom_cfg.first_k_dense_replace == 1
    assert geom_cfg.shared_expert_intermediate_size == 16
    assert abs(geom_cfg.routed_scaling_factor - 3.66) < 1e-6

    # 2. Full safetensors checkpoint + Day-0 manifest compile & runtime forward
    tensorplay.manual_seed(202612)

    def w(*shape: int) -> tensorplay.Tensor:
        return tensorplay.randn(shape, dtype=tensorplay.float32) * 0.02

    tensors: dict[str, tensorplay.Tensor] = {
        "model.embed_tokens.weight": w(128, 32),
        "model.norm.weight": tensorplay.ones((32,), dtype=tensorplay.float32),
        "lm_head.weight": w(128, 32),
        # Layer 0: dense MLP + gated GQA (q_proj has 2 * 4 * 16 = 128 rows)
        "model.layers.0.input_layernorm.weight": tensorplay.ones((32,), dtype=tensorplay.float32),
        "model.layers.0.post_attention_layernorm.weight": tensorplay.ones((32,), dtype=tensorplay.float32),
        "model.layers.0.self_attn.q_proj.weight": w(128, 32),
        "model.layers.0.self_attn.k_proj.weight": w(32, 32),
        "model.layers.0.self_attn.v_proj.weight": w(32, 32),
        "model.layers.0.self_attn.o_proj.weight": w(32, 64),
        "model.layers.0.mlp.gate_proj.weight": w(64, 32),
        "model.layers.0.mlp.up_proj.weight": w(64, 32),
        "model.layers.0.mlp.down_proj.weight": w(32, 64),
        # Layer 1: sparse MoE (4 routed + 1 shared_experts + e_score_correction_bias)
        "model.layers.1.input_layernorm.weight": tensorplay.ones((32,), dtype=tensorplay.float32),
        "model.layers.1.post_attention_layernorm.weight": tensorplay.ones((32,), dtype=tensorplay.float32),
        "model.layers.1.self_attn.q_proj.weight": w(128, 32),
        "model.layers.1.self_attn.k_proj.weight": w(32, 32),
        "model.layers.1.self_attn.v_proj.weight": w(32, 32),
        "model.layers.1.self_attn.o_proj.weight": w(32, 64),
        "model.layers.1.mlp.gate.weight": w(4, 32),
        "model.layers.1.mlp.gate.e_score_correction_bias": tensorplay.zeros((4,), dtype=tensorplay.float32),
        "model.layers.1.mlp.shared_experts.gate_proj.weight": w(16, 32),
        "model.layers.1.mlp.shared_experts.up_proj.weight": w(16, 32),
        "model.layers.1.mlp.shared_experts.down_proj.weight": w(32, 16),
    }
    for e in range(4):
        tensors[f"model.layers.1.mlp.experts.{e}.gate_proj.weight"] = w(16, 32)
        tensors[f"model.layers.1.mlp.experts.{e}.up_proj.weight"] = w(16, 32)
        tensors[f"model.layers.1.mlp.experts.{e}.down_proj.weight"] = w(32, 16)
    save(tensors, ckpt / "model.safetensors")

    manifest, _ = compile_checkpoint_to_manifest(ckpt, dtype="float32", write=True)
    assert manifest is not None
    assert manifest.metadata.attn_output_gate is True
    assert manifest.metadata.moe_scoring_func == "sigmoid"
    assert manifest.metadata.moe_use_score_bias is True
    assert manifest.metadata.norm_topk_prob is True

    rt = ManifestRuntime.load(ckpt, device="cpu", dtype="float32", page_size=8, max_pages=8)
    batch = _make_batch([2, 9, 14, 27], sample_indices=[3], gdn=False)
    logits = rt.model(batch)
    assert logits.shape == (1, 128)
    assert tensorplay.isfinite(logits).all().item()


