# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Anti-bloat, acyclic-DAG, and hardware-agnostic architecture CI gates."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import tensorplay as tp

MEGAINFER_ROOT = Path(__file__).resolve().parents[1]
MEGAINFER_SRC = MEGAINFER_ROOT / "src" / "megainfer"
MEGAMODEL_SRC = MEGAINFER_ROOT.parent / "megaTrain" / "packages" / "mega-model" / "src"
MEGAINFER_RECIPES_SRC = MEGAINFER_ROOT / "recipes" / "src"


def _top_level_imports(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    found: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".", 1)[0])
    return found


def _all_imports(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".", 1)[0])
    return found


def test_megainfer_acyclic_dag_and_zero_forbidden_imports() -> None:
    """megaInfer must never import megatrain, megarl, recipe packs, fastapi, uvicorn, or refs."""
    forbidden = {
        "megatrain",
        "megarl",
        "mega_recipes",
        "megainfer_recipes",
        "megarl_recipes",
        "fastapi",
        "uvicorn",
        "refs",
    }
    violations: list[str] = []
    for py in sorted(MEGAINFER_SRC.rglob("*.py")):
        bad = _all_imports(py) & forbidden
        if bad:
            violations.append(f"{py.relative_to(MEGAINFER_ROOT)}: {sorted(bad)}")
    assert not violations, f"Forbidden imports in megaInfer: {violations}"


def test_mega_model_package_has_zero_runtime_imports() -> None:
    """Isolated Layer 2 megaTrain/packages/mega-model must never import any Mega runtime or recipe."""
    if not MEGAMODEL_SRC.is_dir():
        return
    forbidden = {
        "megainfer",
        "megatrain",
        "megarl",
        "megainfer_recipes",
        "megarl_recipes",
        "fastapi",
        "uvicorn",
        "triton",
        "refs",
    }
    violations: list[str] = []
    for py in sorted(MEGAMODEL_SRC.rglob("*.py")):
        bad = _all_imports(py) & forbidden
        if bad:
            violations.append(f"{py.relative_to(MEGAMODEL_SRC)}: {sorted(bad)}")
    assert not violations, f"Runtime coupling in megaTrain/packages/mega-model: {violations}"


def test_megainfer_contracts_has_no_nn_module_zoo() -> None:
    """megainfer/contracts/ holds only inference-runtime schemas (no *_modules.py or diffusion_cache)."""
    contracts_dir = MEGAINFER_SRC / "contracts"
    module_zoo = sorted(p.name for p in contracts_dir.glob("*_modules.py"))
    assert not module_zoo, f"Model zoo files leaked into megainfer/contracts/: {module_zoo}"
    assert not (MEGAINFER_SRC / "diffusion_cache").exists()
    for removed in ("diffusion_engine.py", "embodied.py", "embodied_export.py", "physics.py", "cua.py"):
        assert not (MEGAINFER_SRC / "runtime" / removed).exists(), f"Domain engine still in megaInfer: {removed}"


def test_zero_layer1_top_level_triton_lockin() -> None:
    """Layer 1 runtime/manifest/providers/gateway/ops/contracts must not import triton at top level."""
    layer1_dirs = ("runtime", "manifest", "providers", "gateway", "contracts", "adapters", "models")
    violations: list[str] = []
    for sub in layer1_dirs:
        for py in sorted((MEGAINFER_SRC / sub).rglob("*.py")):
            if "triton" in _top_level_imports(py):
                violations.append(str(py.relative_to(MEGAINFER_ROOT)))
    for fname in ("ops.py", "bindings.py", "capabilities.py", "fallback.py", "artifacts.py"):
        py = MEGAINFER_SRC / "kernels" / fname
        if py.exists() and "triton" in _top_level_imports(py):
            violations.append(str(py.relative_to(MEGAINFER_ROOT)))
    assert not violations, f"Top-level triton lock-in detected: {violations}"


def test_megainfer_imports_without_triton_loaded() -> None:
    """Importing megainfer core, kernels.ops, providers, and runtime.graphs must not load triton."""
    code = (
        "import sys; "
        "import megainfer, megainfer.kernels.ops, megainfer.providers.registry, megainfer.runtime.graphs; "
        "assert 'triton' not in sys.modules, 'triton eagerly imported'; "
        "print('OK')"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert out.strip() == "OK"


def test_no_hardcoded_cudagraph_in_owned_runtime() -> None:
    """Runtime graph capture uses unified tensorplay.accelerator.Graph() instead of CUDAGraph()."""
    checked = [
        MEGAINFER_SRC / "runtime" / "graphs.py",
        MEGAINFER_SRC / "manifest" / "runtime.py",
    ]
    for py in checked:
        text = py.read_text(encoding="utf-8")
        assert "cuda.CUDAGraph" not in text, f"Hardcoded cuda.CUDAGraph in {py.name}"
        assert "cuda.graph(" not in text, f"Hardcoded cuda.graph() in {py.name}"
        assert "cuda.graph_pool_handle(" not in text, f"Hardcoded cuda.graph_pool_handle() in {py.name}"


def test_layer0_mega_ops_dispatch_and_provider_discovery() -> None:
    """Layer 0 tensorplay.ops.mega registrations surface in ProviderRegistry and kernels.ops."""
    from tensorplay.ops import mega as mega_ops

    from megainfer.kernels.ops import KernelPolicy, rms_norm, silu_and_mul
    from megainfer.providers.registry import DEFAULT_REGISTRY

    x = tp.randn((2, 8), dtype=tp.float32)
    w = tp.ones((8,), dtype=tp.float32)
    y = rms_norm(x, w, 1e-6, policy=KernelPolicy(use_triton=False))
    assert tuple(y.shape) == (2, 8)

    gu = tp.randn((2, 16), dtype=tp.float32)
    act = silu_and_mul(gu, policy=KernelPolicy(use_triton=False))
    assert tuple(act.shape) == (2, 8)

    # Custom backend registration surfaces dynamically in ProviderRegistry
    called = {"rms": 0}

    def _custom_rms(inp, weight=None, eps=1e-6, **_kwargs):
        called["rms"] += 1
        return inp

    mega_ops.register_mega_op("rms_norm", "npu", _custom_rms, overwrite=True)
    try:
        npu_provider = DEFAULT_REGISTRY.select(provider="npu")
        assert "tensorplay.ops.mega.rms_norm" in npu_provider.effective_backends()
    finally:
        mega_ops.unregister_mega_op("rms_norm", "npu")


def test_vlm_5d_conv3d_vision_tower_and_graph_runtime_embedding(tmp_path: Path) -> None:
    """5D Conv3d ViT attaches cleanly (never silently dropped) and embeds GraphRuntime."""
    import json

    from megainfer.manifest.compiler import compile_checkpoint_to_manifest
    from megainfer.manifest.runtime import ManifestModel

    ckpt = tmp_path / "vlm_conv3d"
    ckpt.mkdir()
    cfg = {
        "model_type": "qwen2_5_vl",
        "architectures": ["Qwen2_5_VLForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen2",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "vocab_size": 64,
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6,
        },
        "vision_config": {
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "patch_size": 4,
            "image_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "num_channels": 3,
        },
    }
    (ckpt / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    # Write minimal safetensors containing both LLM weights and 5D Conv3d ViT weights
    tp.save(
        {
            "model.embed_tokens.weight": tp.randn((64, 32), dtype=tp.float32) * 0.02,
            "model.layers.0.input_layernorm.weight": tp.ones((32,), dtype=tp.float32),
            "model.layers.0.self_attn.q_proj.weight": tp.randn((32, 32), dtype=tp.float32) * 0.02,
            "model.layers.0.self_attn.k_proj.weight": tp.randn((16, 32), dtype=tp.float32) * 0.02,
            "model.layers.0.self_attn.v_proj.weight": tp.randn((16, 32), dtype=tp.float32) * 0.02,
            "model.layers.0.self_attn.o_proj.weight": tp.randn((32, 32), dtype=tp.float32) * 0.02,
            "model.layers.0.post_attention_layernorm.weight": tp.ones((32,), dtype=tp.float32),
            "model.layers.0.mlp.gate_proj.weight": tp.randn((64, 32), dtype=tp.float32) * 0.02,
            "model.layers.0.mlp.up_proj.weight": tp.randn((64, 32), dtype=tp.float32) * 0.02,
            "model.layers.0.mlp.down_proj.weight": tp.randn((32, 64), dtype=tp.float32) * 0.02,
            "model.norm.weight": tp.ones((32,), dtype=tp.float32),
            "lm_head.weight": tp.randn((64, 32), dtype=tp.float32) * 0.02,
            # 5D Conv3d patch_embed [D=32, C=3, T_p=2, P=4, P=4] + mismatched pos_embed length
            "visual.patch_embed.proj.weight": tp.randn((32, 3, 2, 4, 4), dtype=tp.float32) * 0.02,
            "visual.pos_embed.weight": tp.randn((25, 32), dtype=tp.float32) * 0.02,
            "visual.merger.linear_1.weight": tp.randn((32, 128), dtype=tp.float32) * 0.02,
            "visual.merger.linear_2.weight": tp.randn((32, 32), dtype=tp.float32) * 0.02,
        },
        ckpt / "model.safetensors",
    )

    manifest, _ = compile_checkpoint_to_manifest(ckpt, dtype="float32")
    model, _report = ManifestModel.from_manifest(
        manifest,
        ckpt,
        device="cpu",
        dtype=tp.float32,
        load_multimodal=True,
        _already_verified=True,
    )
    assert model.vision_tower is not None, "5D Conv3d vision_tower must not be silently dropped"
    assert model.vision_graph_runtime is not None, "GraphRuntime must be embedded for vision_tower"

    # Encode packed patches + sleep/wake cycle
    packed = tp.randn((16, 3 * 2 * 4 * 4), dtype=tp.float32)
    grid = tp.tensor([[1, 4, 4]], dtype=tp.int64)
    out = model.encode_images(packed, grid)
    assert tuple(out.shape) == (4, 32)
    model.sleep_multimodal_towers(offload_weights=True)
    model.wake_multimodal_towers()
    out2 = model.encode_images(packed, grid)
    assert tuple(out2.shape) == (4, 32)


def test_all_12_canonical_backends_declared_and_wired() -> None:
    """ProviderRegistry declares all 12 TensorPlay backends (8 in-tree + 4 plugins)."""
    from megainfer.providers.registry import ALL_CANONICAL_BACKENDS, DEFAULT_REGISTRY

    expected = {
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
    }
    assert len(ALL_CANONICAL_BACKENDS) == 12
    assert set(ALL_CANONICAL_BACKENDS) == expected
    assert expected.issubset(set(DEFAULT_REGISTRY.available))
    for backend in ALL_CANONICAL_BACKENDS:
        prov = DEFAULT_REGISTRY.select(device=f"{backend}:0")
        assert prov.accelerator == backend
        assert prov.effective_backends()
    # Alias normalization checks.
    assert DEFAULT_REGISTRY.select(device="hip:0").accelerator == "rocm"
    assert DEFAULT_REGISTRY.select(provider="maca").accelerator == "metax"
    assert DEFAULT_REGISTRY.select(provider="iluvatar").accelerator == "corex"
    assert DEFAULT_REGISTRY.select(provider="cambricon").accelerator == "mlu"
