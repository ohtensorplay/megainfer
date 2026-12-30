"""Kern-inspired model-agnostic package manifest schema (GPU-free).

Following the ``pegainfer-project/kern`` model-package paradigm, a model is
packaged as self-contained, verifiable data rather than hardcoded Python
topology inside the runtime:

* ``manifest.json`` — typed declaration of ``weights``, ``states``, ``buffers``,
  hash-pinned ``kernels``, ``ops``, ``programs`` (``prefill`` / ``decode``),
  and ``parallelism``;
* ``kernels/`` — optional target-specific kernel artifacts pinned by SHA-256;
* weights — standard HuggingFace ``.safetensors`` shards untouched.

Nothing in this module imports TensorPlay or external ML runtimes so cold
verification, inspection, and CLI packing stay completely GPU-free.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from mega_spec._canonical import canonical_digest, canonical_value

MANIFEST_FILENAME = "manifest.json"
MANIFEST_SCHEMA_VERSION = 1

SUPPORTED_OPS: frozenset[str] = frozenset(
    {
        "embedding",
        "scale",
        "rms_norm",
        "layer_norm",
        "fused_add_rms_norm",
        "linear",
        "qkv_rope_kv_write",
        "mla_rope_kv_write",
        "paged_attention",
        "dense_attention",
        "slice_last",
        "split_half",
        "silu_mul",
        "gelu_mul",
        "activation",
        "sigmoid_mul",
        "softcap",
        "moe_ffn",
        "short_conv1d",
        "gated_delta_net",
        "hc_init",
        "hc_mix",
        "hc_combine",
        "ple_ngram",
        "residual_add",
        "sample_gather",
        "gather_positions",
        "reshape_slots",
        "sigmoid",
        "all_reduce",
        "custom_kernel",
    }
)

SUPPORTED_TRANSFORMS: frozenset[str] = frozenset(
    {
        "identity",
        "concat_dim0",
        "stack_experts",
        "stack_experts_gate_up",
        "transpose_last2",
        "deinterleave_wqkv",
        "alias",
    }
)


class ManifestError(ValueError):
    """Raised when a model package manifest is malformed or fails verification."""


@dataclass(frozen=True, slots=True)
class ManifestMetadata:
    model_type: str
    architecture: str
    vocab_size: int
    hidden_size: int
    num_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    max_position_embeddings: int
    rope_theta: float = 10_000.0
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = False
    is_causal: bool = True
    execution_mode: str = "causal_lm"  # "causal_lm" | "readout" | "encode"
    lm_head_out_features: int = 0
    qk_norm: bool = False
    qk_l2_norm: bool = False
    attn_output_gate: bool = False
    attention_sinks: bool = False
    sliding_window: int = 0
    layer_types: tuple[str, ...] = ()
    linear_num_key_heads: int = 0
    linear_num_value_heads: int = 0
    linear_key_head_dim: int = 0
    linear_value_head_dim: int = 0
    linear_conv_kernel_dim: int = 4
    gdn_output_gate_type: str = "silu"
    hc_count: int = 1
    hc_lowrank: int = 0
    ple_layer_ids: tuple[int, ...] = ()
    ple_embed_dim: int = 0
    ple_conv_kernel_size: int = 0
    ngram_size: int = 0
    heads_per_ngram: int = 0
    split_ngram_parts: int = 0
    eos_token_id: int = 0
    indexer_n_heads: int = 0
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 0
    indexer_budget: int = 0
    indexer_compress_ratio: int = 0
    no_rope_layers: tuple[int, ...] = ()
    attn_temperature_tuning: bool = False
    attn_scale: float = 0.1
    floor_scale: float = 8192.0
    qkv_bias: bool = False
    o_proj_bias: bool = False
    hidden_act: str = "silu"
    swiglu_limit: float = 0.0
    swiglu_alpha: float = 1.702
    norm_type: str = "rms_norm"
    norm_bias: bool = False
    offset_rms_norm: bool = False
    post_norm_sandwich: bool = False
    mlp_gated: bool = True
    mlp_bias: bool = False
    parallel_attn_mlp: bool = False
    final_logit_softcapping: float = 0.0
    q_lora_rank: int = 0
    kv_lora_rank: int = 0
    qk_nope_head_dim: int = 0
    qk_rope_head_dim: int = 0
    v_head_dim: int = 0
    supported_dtypes: tuple[str, ...] = ("float16", "bfloat16")
    partial_rotary_factor: float = 1.0
    rotary_style: str = "neox"
    rope_type: str = "default"
    rope_factor: float = 1.0
    rope_low_freq_factor: float = 1.0
    rope_high_freq_factor: float = 4.0
    rope_beta_fast: float = 32.0
    rope_beta_slow: float = 1.0
    rope_mscale: float = 1.0
    rope_mscale_all_dim: float = 0.0
    rope_attention_factor: float = 0.0
    rope_short_factor: tuple[float, ...] = ()
    rope_long_factor: tuple[float, ...] = ()
    rope_original_max_positions: int = 0
    embedding_multiplier: float = 1.0
    residual_multiplier: float = 1.0
    attention_multiplier: float = 0.0
    logit_scale: float = 1.0
    num_experts: int = 0
    experts_per_token: int = 0
    num_expert_groups: int = 0
    moe_intermediate_size: int = 0
    norm_topk_prob: bool = False
    moe_scoring_func: str = "softmax"
    moe_use_score_bias: bool = False
    moe_router_bias: bool = False
    moe_expert_bias: bool = False
    routed_scaling_factor: float = 1.0
    shared_expert_intermediate_size: int = 0
    shared_expert_gate: bool = False
    first_k_dense_replace: int = 0
    decoder_sparse_step: int = 1
    mlp_only_layers: tuple[int, ...] = ()
    num_loops: int = 1
    skip_loop_final_norm: bool = False
    weight_prefix: str = "model."
    layer_container: str = "layers"

    def __post_init__(self) -> None:
        if not self.model_type or not self.architecture:
            raise ManifestError("manifest metadata requires model_type and architecture")
        if min(
            self.vocab_size,
            self.hidden_size,
            self.num_layers,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.max_position_embeddings,
        ) <= 0:
            raise ManifestError("manifest metadata dimensions must be positive")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ManifestError("num_attention_heads must be divisible by num_key_value_heads")
        if self.head_dim % 2:
            raise ManifestError("head_dim must be even for RoPE")


@dataclass(frozen=True, slots=True)
class WeightDecl:
    """One named parameter in the runtime, mapped from HF safetensors keys."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    sources: tuple[str, ...]
    transform: str = "identity"
    alias_of: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            raise ManifestError("weight name must be non-empty")
        if not self.shape or any(dim <= 0 for dim in self.shape):
            raise ManifestError(f"weight {self.name!r} has invalid shape {self.shape}")
        if self.transform not in SUPPORTED_TRANSFORMS:
            raise ManifestError(
                f"weight {self.name!r} uses unsupported transform {self.transform!r}"
            )
        if self.transform == "alias":
            if not self.alias_of:
                raise ManifestError(f"alias weight {self.name!r} requires alias_of")
        elif not self.sources:
            raise ManifestError(f"weight {self.name!r} requires at least one source key")


@dataclass(frozen=True, slots=True)
class StateDecl:
    """One persistent state arena (e.g., paged KV cache)."""

    name: str
    kind: str  # "paged_kv" | "recurrent"
    num_layers: int
    layer_indices: tuple[int, ...]
    num_kv_heads: int = 0
    head_dim: int = 0

    def __post_init__(self) -> None:
        if not self.name or self.kind not in {"paged_kv", "recurrent"}:
            raise ManifestError(f"invalid state declaration {self.name!r}/{self.kind!r}")
        if self.num_layers <= 0 or not self.layer_indices:
            raise ManifestError(f"state {self.name!r} must cover at least one layer")


@dataclass(frozen=True, slots=True)
class BufferDecl:
    """One typed activation / intermediate buffer slot with symbolic shape."""

    name: str
    shape: tuple[int | str, ...]
    dtype: str

    def __post_init__(self) -> None:
        if not self.name or not self.shape or not self.dtype:
            raise ManifestError(f"incomplete buffer declaration {self.name!r}")


@dataclass(frozen=True, slots=True)
class KernelArtifactDecl:
    """Hash-pinned kernel artifact shipped under ``kernels/``."""

    name: str
    path: str
    sha256: str
    target: str = "portable"
    entrypoint: str = "run"

    def __post_init__(self) -> None:
        if not self.name or not self.path:
            raise ManifestError("kernel artifact requires name and relative path")
        if len(self.sha256) != 64:
            raise ManifestError(
                f"kernel artifact {self.name!r} sha256 must be 64 hex chars"
            )
        if Path(self.path).is_absolute() or ".." in Path(self.path).parts:
            raise ManifestError(
                f"kernel artifact {self.name!r} path must stay inside package"
            )


@dataclass(frozen=True, slots=True)
class ProgramCall:
    """One statically typed op invocation inside a lowered execution program."""

    op: str
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    weights: tuple[str, ...] = ()
    states: tuple[str, ...] = ()
    attrs: tuple[tuple[str, Any], ...] = ()
    kernel: str = ""

    def __post_init__(self) -> None:
        if self.op not in SUPPORTED_OPS:
            raise ManifestError(f"unsupported manifest op {self.op!r}")
        if self.op == "custom_kernel" and not self.kernel:
            raise ManifestError("custom_kernel call requires a pinned kernel name")

    def attr_dict(self) -> dict[str, Any]:
        return dict(self.attrs)


@dataclass(frozen=True, slots=True)
class ProgramDecl:
    """Named forward pass program (e.g., ``prefill`` or ``decode``)."""

    name: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    calls: tuple[ProgramCall, ...]

    def __post_init__(self) -> None:
        if not self.name or not self.calls:
            raise ManifestError(f"program {self.name!r} must have at least one call")


@dataclass(frozen=True, slots=True)
class ReadoutHeadDecl:
    """Declarative readout head compiled into a verified named program."""

    name: str
    kind: str  # "linear" | "mlp"
    program: str
    out_features: int
    slots: int = 1
    activation: str = ""
    norm_type: str = ""

    def __post_init__(self) -> None:
        if not self.name or not self.program:
            raise ManifestError("readout head requires non-empty name and program")
        if self.kind not in {"linear", "mlp"}:
            raise ManifestError(
                f"readout head {self.name!r} has unsupported kind {self.kind!r}"
            )
        if self.out_features <= 0 or self.slots <= 0:
            raise ManifestError(
                f"readout head {self.name!r} requires positive out_features and slots"
            )


@dataclass(frozen=True, slots=True)
class ParallelismDecl:
    supported_tp_degrees: tuple[int, ...] = (1,)
    pp_stages: int = 1
    ep_size: int = 1

    def __post_init__(self) -> None:
        if not self.supported_tp_degrees or any(
            d <= 0 for d in self.supported_tp_degrees
        ):
            raise ManifestError("supported_tp_degrees must be positive")
        if min(self.pp_stages, self.ep_size) <= 0:
            raise ManifestError("pp_stages and ep_size must be positive")


@dataclass(frozen=True, slots=True)
class ModelPackageManifest:
    """Complete, verifiable manifest describing a self-contained model package."""

    metadata: ManifestMetadata
    weights: tuple[WeightDecl, ...]
    states: tuple[StateDecl, ...]
    buffers: tuple[BufferDecl, ...]
    programs: tuple[ProgramDecl, ...]
    kernels: tuple[KernelArtifactDecl, ...] = ()
    parallelism: ParallelismDecl = field(default_factory=ParallelismDecl)
    readout_heads: tuple[ReadoutHeadDecl, ...] = ()
    schema_version: int = MANIFEST_SCHEMA_VERSION
    manifest_digest: str = ""

    def __post_init__(self) -> None:
        if self.schema_version != MANIFEST_SCHEMA_VERSION:
            raise ManifestError(
                f"unsupported manifest schema_version {self.schema_version}"
            )
        if not self.weights or not self.programs:
            raise ManifestError("manifest requires weights and programs")
        if self.manifest_digest and self.manifest_digest != self.computed_digest:
            raise ManifestError(
                "manifest_digest does not match canonical manifest contents"
            )

    @classmethod
    def create(
        cls,
        *,
        metadata: ManifestMetadata,
        weights: tuple[WeightDecl, ...],
        states: tuple[StateDecl, ...],
        buffers: tuple[BufferDecl, ...],
        programs: tuple[ProgramDecl, ...],
        kernels: tuple[KernelArtifactDecl, ...] = (),
        parallelism: ParallelismDecl = ParallelismDecl(),
        readout_heads: tuple[ReadoutHeadDecl, ...] = (),
    ) -> ModelPackageManifest:
        provisional = cls(
            metadata=metadata,
            weights=weights,
            states=states,
            buffers=buffers,
            programs=programs,
            kernels=kernels,
            parallelism=parallelism,
            readout_heads=readout_heads,
        )
        return ModelPackageManifest(
            metadata=provisional.metadata,
            weights=provisional.weights,
            states=provisional.states,
            buffers=provisional.buffers,
            programs=provisional.programs,
            kernels=provisional.kernels,
            parallelism=provisional.parallelism,
            readout_heads=provisional.readout_heads,
            schema_version=provisional.schema_version,
            manifest_digest=provisional.computed_digest,
        )

    @property
    def computed_digest(self) -> str:
        return canonical_digest(self, omit=frozenset({"manifest_digest"}))

    def program(self, name: str) -> ProgramDecl:
        for prog in self.programs:
            if prog.name == name:
                return prog
        raise ManifestError(f"manifest defines no program named {name!r}")

    def to_dict(self) -> dict[str, Any]:
        raw = canonical_value(self)
        assert isinstance(raw, dict)
        return raw

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        if target.is_dir():
            target = target / MANIFEST_FILENAME
        target.write_text(self.to_json(), encoding="utf-8")
        return target

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ModelPackageManifest:
        if not isinstance(payload, Mapping):
            raise ManifestError("manifest payload must be a JSON object")
        meta_raw = payload.get("metadata")
        if not isinstance(meta_raw, Mapping):
            raise ManifestError("manifest requires a metadata object")
        metadata = ManifestMetadata(
            model_type=str(meta_raw["model_type"]),
            architecture=str(meta_raw["architecture"]),
            vocab_size=int(meta_raw["vocab_size"]),
            hidden_size=int(meta_raw["hidden_size"]),
            num_layers=int(meta_raw["num_layers"]),
            num_attention_heads=int(meta_raw["num_attention_heads"]),
            num_key_value_heads=int(meta_raw["num_key_value_heads"]),
            head_dim=int(meta_raw["head_dim"]),
            max_position_embeddings=int(meta_raw["max_position_embeddings"]),
            rope_theta=float(meta_raw.get("rope_theta", 10_000.0)),
            rms_norm_eps=float(meta_raw.get("rms_norm_eps", 1e-6)),
            tie_word_embeddings=bool(meta_raw.get("tie_word_embeddings", False)),
            is_causal=bool(meta_raw.get("is_causal", True)),
            execution_mode=str(meta_raw.get("execution_mode", "causal_lm")),
            lm_head_out_features=int(meta_raw.get("lm_head_out_features", 0)),
            qk_norm=bool(meta_raw.get("qk_norm", False)),
            qk_l2_norm=bool(meta_raw.get("qk_l2_norm", False)),
            attn_output_gate=bool(meta_raw.get("attn_output_gate", False)),
            attention_sinks=bool(meta_raw.get("attention_sinks", False)),
            sliding_window=int(meta_raw.get("sliding_window", 0)),
            layer_types=tuple(str(x) for x in meta_raw.get("layer_types", ())),
            linear_num_key_heads=int(meta_raw.get("linear_num_key_heads", 0)),
            linear_num_value_heads=int(meta_raw.get("linear_num_value_heads", 0)),
            linear_key_head_dim=int(meta_raw.get("linear_key_head_dim", 0)),
            linear_value_head_dim=int(meta_raw.get("linear_value_head_dim", 0)),
            linear_conv_kernel_dim=int(meta_raw.get("linear_conv_kernel_dim", 4)),
            gdn_output_gate_type=str(meta_raw.get("gdn_output_gate_type", "silu")),
            hc_count=max(1, int(meta_raw.get("hc_count", 1))),
            hc_lowrank=int(meta_raw.get("hc_lowrank", 0)),
            ple_layer_ids=tuple(int(x) for x in meta_raw.get("ple_layer_ids", ())),
            ple_embed_dim=int(meta_raw.get("ple_embed_dim", 0)),
            ple_conv_kernel_size=int(meta_raw.get("ple_conv_kernel_size", 0)),
            ngram_size=int(meta_raw.get("ngram_size", 0)),
            heads_per_ngram=int(meta_raw.get("heads_per_ngram", 0)),
            split_ngram_parts=int(meta_raw.get("split_ngram_parts", 0)),
            eos_token_id=int(meta_raw.get("eos_token_id", 0)),
            indexer_n_heads=int(meta_raw.get("indexer_n_heads", 0)),
            indexer_kv_heads=int(meta_raw.get("indexer_kv_heads", 1)),
            indexer_head_dim=int(meta_raw.get("indexer_head_dim", 0)),
            indexer_budget=int(meta_raw.get("indexer_budget", 0)),
            indexer_compress_ratio=int(meta_raw.get("indexer_compress_ratio", 0)),
            no_rope_layers=tuple(int(x) for x in meta_raw.get("no_rope_layers", ())),
            attn_temperature_tuning=bool(
                meta_raw.get("attn_temperature_tuning", False)
            ),
            attn_scale=float(meta_raw.get("attn_scale", 0.1)),
            floor_scale=float(meta_raw.get("floor_scale", 8192.0)),
            qkv_bias=bool(meta_raw.get("qkv_bias", False)),
            o_proj_bias=bool(meta_raw.get("o_proj_bias", False)),
            hidden_act=str(meta_raw.get("hidden_act", "silu")),
            swiglu_limit=float(meta_raw.get("swiglu_limit", 0.0)),
            swiglu_alpha=float(meta_raw.get("swiglu_alpha", 1.702)),
            norm_type=str(meta_raw.get("norm_type", "rms_norm")),
            norm_bias=bool(meta_raw.get("norm_bias", False)),
            offset_rms_norm=bool(meta_raw.get("offset_rms_norm", False)),
            post_norm_sandwich=bool(meta_raw.get("post_norm_sandwich", False)),
            mlp_gated=bool(meta_raw.get("mlp_gated", True)),
            mlp_bias=bool(meta_raw.get("mlp_bias", False)),
            parallel_attn_mlp=bool(meta_raw.get("parallel_attn_mlp", False)),
            final_logit_softcapping=float(
                meta_raw.get("final_logit_softcapping", 0.0)
            ),
            q_lora_rank=int(meta_raw.get("q_lora_rank", 0)),
            kv_lora_rank=int(meta_raw.get("kv_lora_rank", 0)),
            qk_nope_head_dim=int(meta_raw.get("qk_nope_head_dim", 0)),
            qk_rope_head_dim=int(meta_raw.get("qk_rope_head_dim", 0)),
            v_head_dim=int(meta_raw.get("v_head_dim", 0)),
            supported_dtypes=tuple(
                str(d) for d in meta_raw.get("supported_dtypes", ("float16", "bfloat16"))
            ),
            partial_rotary_factor=float(meta_raw.get("partial_rotary_factor", 1.0)),
            rotary_style=str(meta_raw.get("rotary_style", "neox")),
            rope_type=str(meta_raw.get("rope_type", "default")),
            rope_factor=float(meta_raw.get("rope_factor", 1.0)),
            rope_low_freq_factor=float(meta_raw.get("rope_low_freq_factor", 1.0)),
            rope_high_freq_factor=float(meta_raw.get("rope_high_freq_factor", 4.0)),
            rope_beta_fast=float(meta_raw.get("rope_beta_fast", 32.0)),
            rope_beta_slow=float(meta_raw.get("rope_beta_slow", 1.0)),
            rope_mscale=float(meta_raw.get("rope_mscale", 1.0)),
            rope_mscale_all_dim=float(meta_raw.get("rope_mscale_all_dim", 0.0)),
            rope_attention_factor=float(
                meta_raw.get("rope_attention_factor", 0.0)
            ),
            rope_short_factor=tuple(
                float(x) for x in meta_raw.get("rope_short_factor", ())
            ),
            rope_long_factor=tuple(
                float(x) for x in meta_raw.get("rope_long_factor", ())
            ),
            rope_original_max_positions=int(
                meta_raw.get("rope_original_max_positions", 0)
            ),
            embedding_multiplier=float(meta_raw.get("embedding_multiplier", 1.0)),
            residual_multiplier=float(meta_raw.get("residual_multiplier", 1.0)),
            attention_multiplier=float(meta_raw.get("attention_multiplier", 0.0)),
            logit_scale=float(meta_raw.get("logit_scale", 1.0)),
            num_experts=int(meta_raw.get("num_experts", 0)),
            experts_per_token=int(meta_raw.get("experts_per_token", 0)),
            num_expert_groups=int(meta_raw.get("num_expert_groups", 0)),
            moe_intermediate_size=int(meta_raw.get("moe_intermediate_size", 0)),
            norm_topk_prob=bool(meta_raw.get("norm_topk_prob", False)),
            moe_scoring_func=str(meta_raw.get("moe_scoring_func", "softmax")),
            moe_use_score_bias=bool(meta_raw.get("moe_use_score_bias", False)),
            moe_router_bias=bool(meta_raw.get("moe_router_bias", False)),
            moe_expert_bias=bool(meta_raw.get("moe_expert_bias", False)),
            routed_scaling_factor=float(
                meta_raw.get("routed_scaling_factor", 1.0)
            ),
            shared_expert_intermediate_size=int(
                meta_raw.get("shared_expert_intermediate_size", 0)
            ),
            shared_expert_gate=bool(meta_raw.get("shared_expert_gate", False)),
            first_k_dense_replace=int(meta_raw.get("first_k_dense_replace", 0)),
            decoder_sparse_step=int(meta_raw.get("decoder_sparse_step", 1)),
            mlp_only_layers=tuple(
                int(x) for x in meta_raw.get("mlp_only_layers", ())
            ),
            num_loops=int(meta_raw.get("num_loops", 1)),
            skip_loop_final_norm=bool(meta_raw.get("skip_loop_final_norm", False)),
            weight_prefix=str(meta_raw.get("weight_prefix", "model.")),
            layer_container=str(meta_raw.get("layer_container", "layers")),
        )
        weights = tuple(
            WeightDecl(
                name=str(item["name"]),
                shape=tuple(int(d) for d in item["shape"]),
                dtype=str(item["dtype"]),
                sources=tuple(str(s) for s in item.get("sources", ())),
                transform=str(item.get("transform", "identity")),
                alias_of=str(item.get("alias_of", "")),
            )
            for item in payload.get("weights", ())
        )
        states = tuple(
            StateDecl(
                name=str(item["name"]),
                kind=str(item["kind"]),
                num_layers=int(item["num_layers"]),
                layer_indices=tuple(int(i) for i in item["layer_indices"]),
                num_kv_heads=int(item.get("num_kv_heads", 0)),
                head_dim=int(item.get("head_dim", 0)),
            )
            for item in payload.get("states", ())
        )
        buffers = tuple(
            BufferDecl(
                name=str(item["name"]),
                shape=tuple(
                    int(d) if isinstance(d, int) else str(d) for d in item["shape"]
                ),
                dtype=str(item["dtype"]),
            )
            for item in payload.get("buffers", ())
        )
        kernels = tuple(
            KernelArtifactDecl(
                name=str(item["name"]),
                path=str(item["path"]),
                sha256=str(item["sha256"]),
                target=str(item.get("target", "portable")),
                entrypoint=str(item.get("entrypoint", "run")),
            )
            for item in payload.get("kernels", ())
        )
        programs = tuple(
            ProgramDecl(
                name=str(prog["name"]),
                inputs=tuple(str(x) for x in prog.get("inputs", ())),
                outputs=tuple(str(x) for x in prog.get("outputs", ())),
                calls=tuple(
                    ProgramCall(
                        op=str(call["op"]),
                        inputs=tuple(str(x) for x in call.get("inputs", ())),
                        outputs=tuple(str(x) for x in call.get("outputs", ())),
                        weights=tuple(str(x) for x in call.get("weights", ())),
                        states=tuple(str(x) for x in call.get("states", ())),
                        attrs=tuple(
                            (str(k), v)
                            for k, v in (
                                call.get("attrs", ()).items()
                                if isinstance(call.get("attrs"), Mapping)
                                else call.get("attrs", ())
                            )
                        ),
                        kernel=str(call.get("kernel", "")),
                    )
                    for call in prog.get("calls", ())
                ),
            )
            for prog in payload.get("programs", ())
        )
        par_raw = payload.get("parallelism", {})
        parallelism = ParallelismDecl(
            supported_tp_degrees=tuple(
                int(d) for d in par_raw.get("supported_tp_degrees", (1,))
            ),
            pp_stages=int(par_raw.get("pp_stages", 1)),
            ep_size=int(par_raw.get("ep_size", 1)),
        )
        readout_heads = tuple(
            ReadoutHeadDecl(
                name=str(item["name"]),
                kind=str(item["kind"]),
                program=str(item["program"]),
                out_features=int(item["out_features"]),
                slots=int(item.get("slots", 1)),
                activation=str(item.get("activation", "")),
                norm_type=str(item.get("norm_type", "")),
            )
            for item in payload.get("readout_heads", ())
        )
        return cls(
            metadata=metadata,
            weights=weights,
            states=states,
            buffers=buffers,
            programs=programs,
            kernels=kernels,
            parallelism=parallelism,
            readout_heads=readout_heads,
            schema_version=int(payload.get("schema_version", MANIFEST_SCHEMA_VERSION)),
            manifest_digest=str(payload.get("manifest_digest", "")),
        )

    @classmethod
    def load(cls, path: str | Path) -> ModelPackageManifest:
        target = Path(path)
        manifest_path = target / MANIFEST_FILENAME if target.is_dir() else target
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ManifestError(
                f"cannot read manifest from {manifest_path}: {exc}"
            ) from exc
        return cls.from_dict(payload)


def hash_file_sha256(path: str | Path) -> str:
    """Compute a deterministic SHA-256 hex digest for a kernel artifact file."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(1 << 16)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def has_manifest(model_path: str | Path) -> bool:
    """Return whether ``model_path`` is or contains a ``manifest.json`` package."""

    path = Path(model_path)
    if path.is_dir():
        return (path / MANIFEST_FILENAME).is_file()
    return path.name == MANIFEST_FILENAME and path.is_file()


__all__ = [
    "BufferDecl",
    "KernelArtifactDecl",
    "MANIFEST_FILENAME",
    "MANIFEST_SCHEMA_VERSION",
    "ManifestError",
    "ManifestMetadata",
    "ModelPackageManifest",
    "ParallelismDecl",
    "ProgramCall",
    "ProgramDecl",
    "ReadoutHeadDecl",
    "SUPPORTED_OPS",
    "SUPPORTED_TRANSFORMS",
    "StateDecl",
    "WeightDecl",
    "has_manifest",
    "hash_file_sha256",
]
