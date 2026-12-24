"""Verification-first validator for Kern-style model packages (GPU-free).

Validates a package BEFORE any device memory allocation or kernel execution:
1. Canonical ``manifest_digest`` integrity.
2. Unique names across weights, states, buffers, kernels, and programs.
3. Every ``ProgramCall`` resolves only declared buffers/inputs, weights,
   states, and pinned kernel names — no dangling references or uninitialized
   reads.
4. Every pinned kernel file under ``kernels/`` exists and matches its declared
   SHA-256 digest byte-for-byte.
5. Optional zero-allocation safetensors header check verifying that every
   declared source tensor key is present in the checkpoint shards.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from megainfer.contracts.model import (
    AttentionKind,
    FeedForwardKind,
    ModelSpec,
    ParallelConstraints,
    PositionKind,
    PositionSchema,
    StateComponentSpec,
    StateKind,
    WeightMappingRule,
)
from megainfer.manifest.schema import (
    MANIFEST_FILENAME,
    ManifestError,
    ModelPackageManifest,
    hash_file_sha256,
)


@dataclass(frozen=True, slots=True)
class ManifestVerificationReport:
    package_dir: str
    manifest_digest: str
    model_type: str
    architecture: str
    num_weights: int
    num_buffers: int
    num_programs: int
    num_kernels_verified: int
    safetensors_checked: bool
    missing_weight_sources: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.missing_weight_sources


def verify_manifest_package(
    package_path: str | Path,
    *,
    check_weights: bool = True,
) -> tuple[ModelPackageManifest, ManifestVerificationReport]:
    """Load and cryptographically verify a model package before execution."""

    path = Path(package_path)
    root = path if path.is_dir() else path.parent
    manifest_file = root / MANIFEST_FILENAME if path.is_dir() else path
    manifest = ModelPackageManifest.load(manifest_file)
    return verify_manifest(manifest, root, check_weights=check_weights)


def verify_manifest(
    manifest: ModelPackageManifest,
    package_root: str | Path,
    *,
    check_weights: bool = True,
) -> tuple[ModelPackageManifest, ManifestVerificationReport]:
    """Verify an in-memory or loaded manifest against ``package_root``."""

    root = Path(package_root)
    if not root.is_dir():
        root = root.parent

    if not manifest.manifest_digest:
        raise ManifestError("manifest is missing a sealed manifest_digest")
    if manifest.manifest_digest != manifest.computed_digest:
        raise ManifestError("manifest_digest mismatch")

    # 1. Unique symbol tables.
    weight_names = _unique_names((w.name for w in manifest.weights), "weight")
    state_names = _unique_names((s.name for s in manifest.states), "state")
    buffer_names = _unique_names((b.name for b in manifest.buffers), "buffer")
    kernel_names = _unique_names((k.name for k in manifest.kernels), "kernel")
    program_names = _unique_names((p.name for p in manifest.programs), "program")

    for w in manifest.weights:
        if w.transform == "alias" and w.alias_of not in weight_names:
            raise ManifestError(
                f"weight {w.name!r} aliases unknown weight {w.alias_of!r}"
            )

    # 2. Verify pinned kernel hashes on disk.
    for kernel in manifest.kernels:
        artifact_path = root / kernel.path
        if not artifact_path.is_file():
            raise ManifestError(
                f"pinned kernel artifact {kernel.name!r} missing at {artifact_path}"
            )
        actual_sha = hash_file_sha256(artifact_path)
        if actual_sha != kernel.sha256:
            raise ManifestError(
                f"kernel hash mismatch for {kernel.name!r}: "
                f"expected {kernel.sha256[:12]}, got {actual_sha[:12]}"
            )

    # 3. Verify every program's static dataflow (defined-before-use, valid refs).
    if manifest.metadata.execution_mode == "causal_lm" and manifest.metadata.is_causal:
        if "prefill" not in program_names or "decode" not in program_names:
            raise ManifestError(
                "manifest must declare both 'prefill' and 'decode' programs"
            )
    else:
        if not (program_names & {"encode", "prefill", "forward"}):
            raise ManifestError(
                "non-causal / readout manifest must declare at least one of "
                "'encode', 'prefill', or 'forward' programs"
            )

    _unique_names((h.name for h in manifest.readout_heads), "readout_head")
    for head in manifest.readout_heads:
        if head.program not in program_names:
            raise ManifestError(
                f"readout head {head.name!r} references unknown program {head.program!r}"
            )

    for program in manifest.programs:
        defined: set[str] = set(program.inputs)
        for inp in program.inputs:
            if inp not in buffer_names:
                raise ManifestError(
                    f"program {program.name!r} input {inp!r} is not a declared buffer"
                )
        for idx, call in enumerate(program.calls):
            for inp in call.inputs:
                if inp not in defined:
                    raise ManifestError(
                        f"program {program.name!r} call #{idx} ({call.op}) reads "
                        f"uninitialized or unknown buffer {inp!r}"
                    )
            for w in call.weights:
                if w not in weight_names:
                    raise ManifestError(
                        f"program {program.name!r} call #{idx} ({call.op}) references "
                        f"unknown weight {w!r}"
                    )
            for s in call.states:
                if s not in state_names:
                    raise ManifestError(
                        f"program {program.name!r} call #{idx} ({call.op}) references "
                        f"unknown state {s!r}"
                    )
            if call.kernel and call.kernel not in kernel_names:
                raise ManifestError(
                    f"program {program.name!r} call #{idx} ({call.op}) references "
                    f"unpinned kernel {call.kernel!r}"
                )
            for out in call.outputs:
                if out not in buffer_names:
                    raise ManifestError(
                        f"program {program.name!r} call #{idx} ({call.op}) writes "
                        f"undeclared buffer {out!r}"
                    )
                defined.add(out)
        for out in program.outputs:
            if out not in defined:
                raise ManifestError(
                    f"program {program.name!r} output {out!r} is never written"
                )

    # 4. Optional zero-allocation safetensors header verification.
    missing_sources: tuple[str, ...] = ()
    safetensors_checked = False
    if check_weights:
        from megainfer.adapters.inspector import read_safetensors_headers

        summary = read_safetensors_headers(root)
        if summary is not None:
            safetensors_checked = True
            present = set(summary.tensor_names)
            required = {
                src
                for w in manifest.weights
                if w.transform != "alias"
                for src in w.sources
            }

            def _is_present(src: str) -> bool:
                if src in present:
                    return True
                if src.endswith(".weight"):
                    return (
                        f"{src}_packed" in present
                        and f"{src}_scale" in present
                    )
                return False

            missing_sources = tuple(
                sorted(src for src in required if not _is_present(src))
            )
            if missing_sources:
                raise ManifestError(
                    f"checkpoint is missing {len(missing_sources)} source weights "
                    f"declared in manifest (first: {missing_sources[0]!r})"
                )

    report = ManifestVerificationReport(
        package_dir=str(root),
        manifest_digest=manifest.manifest_digest,
        model_type=manifest.metadata.model_type,
        architecture=manifest.metadata.architecture,
        num_weights=len(manifest.weights),
        num_buffers=len(manifest.buffers),
        num_programs=len(manifest.programs),
        num_kernels_verified=len(manifest.kernels),
        safetensors_checked=safetensors_checked,
        missing_weight_sources=missing_sources,
    )
    return manifest, report


def manifest_to_model_spec(manifest: ModelPackageManifest) -> ModelSpec:
    """Translate a verified :class:`ModelPackageManifest` into an Engine ``ModelSpec``.

    This allows any verified model package — including brand-new ``model_type``
    architectures never hardcoded in MegaInfer — to flow through ``Engine``,
    ``ExecutionPlan``, and ``Scheduler`` seamlessly.
    """

    from megainfer.contracts.model import GatedDeltaNetSpec, LayerSpec, LoopSpec

    meta = manifest.metadata
    # Infer dense intermediate size from gate_up / gate_proj weight if present.
    intermediate_size = meta.hidden_size * 2
    for w in manifest.weights:
        if w.name.endswith(".mlp.gate_up.weight") and len(w.shape) == 2:
            intermediate_size = w.shape[0] // 2
            break
        if w.name.endswith(".mlp.down_proj.weight") and len(w.shape) == 2:
            intermediate_size = w.shape[1]
            break

    mlp_only = frozenset(meta.mlp_only_layers)
    layers_list = []
    full_indices: list[int] = []
    gdn_indices: list[int] = []
    for i in range(meta.num_layers):
        layer_type = (
            meta.layer_types[i] if i < len(meta.layer_types) else "full_attention"
        )
        is_gdn = layer_type == "linear_attention" and meta.linear_num_value_heads > 0
        if is_gdn:
            gdn_indices.append(i)
        else:
            full_indices.append(i)
        layer_is_moe = (
            meta.num_experts > 0
            and i >= meta.first_k_dense_replace
            and i not in mlp_only
            and (i + 1) % max(1, meta.decoder_sparse_step) == 0
        )
        gdn_spec = (
            GatedDeltaNetSpec(
                num_key_heads=meta.linear_num_key_heads,
                num_value_heads=meta.linear_num_value_heads,
                key_head_dim=meta.linear_key_head_dim,
                value_head_dim=meta.linear_value_head_dim,
                conv_kernel_dim=meta.linear_conv_kernel_dim,
            )
            if is_gdn
            else None
        )
        layers_list.append(
            LayerSpec(
                index=i,
                attention=(
                    AttentionKind.GATED_DELTA_NET if is_gdn else AttentionKind.FULL
                ),
                feed_forward=(
                    FeedForwardKind.MOE if layer_is_moe else FeedForwardKind.DENSE
                ),
                hidden_size=meta.hidden_size,
                intermediate_size=(
                    meta.moe_intermediate_size
                    if layer_is_moe and meta.moe_intermediate_size > 0
                    else intermediate_size
                ),
                num_attention_heads=meta.num_attention_heads,
                num_key_value_heads=meta.num_key_value_heads,
                head_dim=meta.head_dim,
                num_experts=meta.num_experts if layer_is_moe else 0,
                experts_per_token=meta.experts_per_token if layer_is_moe else 0,
                gated_delta_net=gdn_spec,
                sliding_window=(
                    meta.sliding_window
                    if (
                        not is_gdn
                        and meta.sliding_window > 0
                        and layer_type == "sliding_attention"
                    )
                    else None
                ),
            )
        )
    layers = tuple(layers_list)
    state_list: list[StateComponentSpec] = []
    has_kv_state = any(s.name == "kv_cache" for s in manifest.states)
    if full_indices and has_kv_state:
        state_list.append(
            StateComponentSpec(
                kind=StateKind.PAGED_KV,
                layer_indices=tuple(full_indices),
                checkpoint_alignment=1,
            )
        )
    if gdn_indices:
        state_list.append(
            StateComponentSpec(
                kind=StateKind.GDN_CONV,
                layer_indices=tuple(gdn_indices),
                checkpoint_alignment=1,
            )
        )
        state_list.append(
            StateComponentSpec(
                kind=StateKind.GDN_RECURRENT,
                layer_indices=tuple(gdn_indices),
                checkpoint_alignment=1,
            )
        )
    kv_states = tuple(state_list)
    loop_spec = (
        LoopSpec(
            core_start=0,
            core_end=meta.num_layers,
            num_passes=meta.num_loops,
            gate_rank=1,
            is_varloop=False,
        )
        if meta.num_loops > 1
        else None
    )
    return ModelSpec(
        architecture=meta.architecture,
        model_type=meta.model_type,
        vocab_size=meta.vocab_size,
        hidden_size=meta.hidden_size,
        layers=layers,
        position=PositionSchema(
            kind=PositionKind.ROPE,
            max_positions=meta.max_position_embeddings,
            rope_theta=meta.rope_theta,
            head_dim=(
                meta.qk_rope_head_dim
                if meta.qk_rope_head_dim > 0
                else meta.head_dim
            ),
            partial_rotary_factor=meta.partial_rotary_factor,
            rotary_style=meta.rotary_style,
            rope_short_factor=meta.rope_short_factor,
            rope_long_factor=meta.rope_long_factor,
            rope_original_max_positions=(
                meta.rope_original_max_positions
                if (meta.rope_short_factor or meta.rope_long_factor)
                else 0
            ),
        ),
        state_schema=kv_states,
        weight_mapping=(
            WeightMappingRule(
                source_pattern=r"(?P<name>.+)",
                target_template=r"\g<name>",
            ),
        ),
        parallel=ParallelConstraints(
            supported_tp_degrees=manifest.parallelism.supported_tp_degrees,
            minimum_compute_capability=(8, 0),
        ),
        supported_dtypes=meta.supported_dtypes,
        tie_word_embeddings=meta.tie_word_embeddings,
        qk_norm=meta.qk_norm,
        qkv_bias=meta.qkv_bias,
        embedding_multiplier=meta.embedding_multiplier,
        residual_multiplier=meta.residual_multiplier,
        attention_multiplier=meta.attention_multiplier,
        logit_scale=meta.logit_scale,
        loop=loop_spec,
    )


def _unique_names(names, kind: str) -> set[str]:
    seen: set[str] = set()
    for name in names:
        if name in seen:
            raise ManifestError(f"duplicate {kind} name {name!r} in manifest")
        seen.add(name)
    return seen


__all__ = [
    "ManifestVerificationReport",
    "manifest_to_model_spec",
    "verify_manifest_package",
]
