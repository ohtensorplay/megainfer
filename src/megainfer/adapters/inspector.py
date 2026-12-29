"""Zero-allocation HuggingFace checkpoint inspector and Day-0 onboarding helper.

Reads ``config.json`` and ``.safetensors`` file headers directly (no TensorPlay,
no third-party DL frameworks, no ``transformers``, and no tensor allocation) to report:

* whether MegaInfer natively supports a checkpoint today;
* its resolved :class:`~megainfer.contracts.model.ModelSpec` geometry, TP degrees,
  LoRA eligibility, KV footprint, and weight-key coverage;
* for incomplete or unsupported checkpoints, whether providing ``.safetensors``
  shards or running ``megainfer pack`` enables Day-0 Manifest compilation.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from megainfer.adapters.registry import load_model_spec
from mega_spec.geometry import unwrap_text_config
from megainfer.contracts.model import (
    AttentionKind,
    FeedForwardKind,
    ModelContractError,
    ModelSpec,
)
from megainfer.manifest.schema import has_manifest

_MAX_SAFETENSORS_HEADER_BYTES = 128 * 1024 * 1024
_SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}
_KV_SCALE_SUFFIXES = (".k_scale", ".v_scale", ".q_scale")


@dataclass(frozen=True, slots=True)
class SafetensorsHeaderSummary:
    shard_count: int
    tensor_count: int
    total_bytes: int
    dtypes: tuple[str, ...]
    tensor_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class WeightAudit:
    expected_count: int
    matched_count: int
    missing_keys: tuple[str, ...]
    unexpected_keys: tuple[str, ...]

    @property
    def complete(self) -> bool:
        return not self.missing_keys


@dataclass(frozen=True, slots=True)
class CheckpointInspection:
    """Structured cold-path audit of a HuggingFace-layout checkpoint directory."""

    model_path: str
    status: str  # "supported" | "generic_candidate" | "needs_adapter" | "invalid"
    model_type: str
    architecture: str
    error: str | None
    model_spec_digest: str | None
    num_layers: int | None
    hidden_size: int | None
    vocab_size: int | None
    max_positions: int | None
    supported_tp_degrees: tuple[int, ...]
    supports_lora: bool
    supports_training_generic: bool
    kv_bytes_per_token_bf16: int | None
    quantization_format: str | None
    detected_features: tuple[str, ...]
    weights: SafetensorsHeaderSummary | None
    weight_audit: WeightAudit | None
    onboarding_hint: str | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_path": self.model_path,
            "status": self.status,
            "model_type": self.model_type,
            "architecture": self.architecture,
            "error": self.error,
            "model_spec_digest": self.model_spec_digest,
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "vocab_size": self.vocab_size,
            "max_positions": self.max_positions,
            "supported_tp_degrees": list(self.supported_tp_degrees),
            "supports_lora": self.supports_lora,
            "supports_training_generic": self.supports_training_generic,
            "kv_bytes_per_token_bf16": self.kv_bytes_per_token_bf16,
            "quantization_format": self.quantization_format,
            "detected_features": list(self.detected_features),
            "weights": (
                None
                if self.weights is None
                else {
                    "shard_count": self.weights.shard_count,
                    "tensor_count": self.weights.tensor_count,
                    "total_bytes": self.weights.total_bytes,
                    "dtypes": list(self.weights.dtypes),
                }
            ),
            "weight_audit": (
                None
                if self.weight_audit is None
                else {
                    "complete": self.weight_audit.complete,
                    "expected_count": self.weight_audit.expected_count,
                    "matched_count": self.weight_audit.matched_count,
                    "missing_keys": list(self.weight_audit.missing_keys),
                    "unexpected_keys": list(self.weight_audit.unexpected_keys),
                }
            ),
            "onboarding_hint": self.onboarding_hint,
        }


def read_safetensors_headers(model_path: str | Path) -> SafetensorsHeaderSummary | None:
    """Read safetensors header metadata without loading any tensor payload."""

    root = Path(model_path)
    if not root.is_dir():
        return None
    index_path = root / "model.safetensors.index.json"
    shards: list[Path] = []
    if index_path.is_file():
        try:
            index_data = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            index_data = None
        if isinstance(index_data, dict) and isinstance(
            index_data.get("weight_map"), dict
        ):
            seen: set[str] = set()
            for filename in index_data["weight_map"].values():
                if isinstance(filename, str) and filename not in seen:
                    seen.add(filename)
                    candidate = root / filename
                    if candidate.is_file():
                        shards.append(candidate)
    if not shards:
        shards = sorted(
            p
            for p in root.glob("*.safetensors")
            if p.name != "mtp.safetensors" and not p.name.startswith("adapter_")
        )
    if not shards:
        # Native MEGA (.mega / *.mega.index.json) header fallback.
        mega_shards: list[Path] = []
        mega_indices = sorted(root.glob("*.mega.index.json"))
        if mega_indices:
            try:
                mega_index = json.loads(mega_indices[0].read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                mega_index = None
            if isinstance(mega_index, dict) and isinstance(
                mega_index.get("weight_map"), dict
            ):
                seen_m: set[str] = set()
                for filename in mega_index["weight_map"].values():
                    if isinstance(filename, str) and filename not in seen_m:
                        seen_m.add(filename)
                        candidate = root / filename
                        if candidate.is_file():
                            mega_shards.append(candidate)
        if not mega_shards:
            mega_shards = sorted(
                p
                for p in root.glob("*.mega")
                if p.name != "mtp.mega" and not p.name.startswith("adapter_")
            )
        if not mega_shards:
            return None
        try:
            from tensorplay.serialization import inspect_checkpoint
        except ImportError:
            return None
        names_m: list[str] = []
        dtypes_m: set[str] = set()
        total_bytes_m = 0
        for shard in mega_shards:
            try:
                desc = inspect_checkpoint(shard)
            except Exception:
                continue
            tensors = desc.get("tensors") if isinstance(desc, dict) else None
            if not isinstance(tensors, dict):
                continue
            for key, entry in tensors.items():
                if not isinstance(entry, dict):
                    continue
                names_m.append(str(key))
                dtype = str(entry.get("dtype", ""))
                if dtype:
                    dtypes_m.add(dtype)
                nbytes = entry.get("nbytes")
                if isinstance(nbytes, int) and nbytes >= 0:
                    total_bytes_m += nbytes
                else:
                    shape = entry.get("shape", ())
                    item_size = _SAFETENSORS_DTYPE_BYTES.get(dtype, 0)
                    if isinstance(shape, (list, tuple)) and item_size:
                        total_bytes_m += math.prod(int(dim) for dim in shape) * item_size
        if not names_m:
            return None
        return SafetensorsHeaderSummary(
            shard_count=len(mega_shards),
            tensor_count=len(names_m),
            total_bytes=total_bytes_m,
            dtypes=tuple(sorted(dtypes_m)),
            tensor_names=tuple(sorted(names_m)),
        )

    names: list[str] = []
    dtypes: set[str] = set()
    total_bytes = 0
    for shard in shards:
        with shard.open("rb") as handle:
            raw_len = handle.read(8)
            if len(raw_len) < 8:
                continue
            (header_len,) = struct.unpack("<Q", raw_len)
            if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
                continue
            header = json.loads(handle.read(header_len).decode("utf-8"))
        if not isinstance(header, dict):
            continue
        for key, entry in header.items():
            if key == "__metadata__" or not isinstance(entry, dict):
                continue
            names.append(str(key))
            dtype = str(entry.get("dtype", ""))
            if dtype:
                dtypes.add(dtype)
            offsets = entry.get("data_offsets")
            if (
                isinstance(offsets, list)
                and len(offsets) == 2
                and isinstance(offsets[0], int)
                and isinstance(offsets[1], int)
                and offsets[1] >= offsets[0]
            ):
                total_bytes += offsets[1] - offsets[0]
            else:
                shape = entry.get("shape", ())
                item_size = _SAFETENSORS_DTYPE_BYTES.get(dtype, 0)
                if isinstance(shape, list) and item_size:
                    total_bytes += math.prod(int(dim) for dim in shape) * item_size
    return SafetensorsHeaderSummary(
        shard_count=len(shards),
        tensor_count=len(names),
        total_bytes=total_bytes,
        dtypes=tuple(sorted(dtypes)),
        tensor_names=tuple(sorted(names)),
    )


def _detect_quantization(
    root: Path,
    config: dict[str, Any],
    tensor_names: tuple[str, ...],
) -> str | None:
    if (root / "hf_quant_config.json").is_file():
        return "hf_quant_config"
    qcfg = config.get("quantization_config")
    if isinstance(qcfg, dict):
        method = qcfg.get("quant_method") or qcfg.get("format") or "quantized"
        return str(method)
    if any(name.endswith(".qweight") for name in tensor_names):
        return "awq/gptq-packed"
    if any(name.endswith(".weight_packed") for name in tensor_names):
        return "compressed-tensors"
    return None


def _detect_features(
    config: dict[str, Any],
    tensor_names: tuple[str, ...],
) -> tuple[str, ...]:
    features: list[str] = []
    name_set = set(tensor_names)
    if bool(config.get("qk_norm", False)) or any(
        ".q_norm.weight" in name for name in tensor_names
    ):
        features.append("qk_norm")
    if any(
        name.endswith((".q_proj.bias", ".k_proj.bias", ".v_proj.bias"))
        for name in tensor_names
    ):
        features.append("qkv_bias")
    if any(".qkv_proj." in name for name in tensor_names):
        features.append("packed_qkv")
    if any(".gate_up_proj." in name for name in tensor_names):
        features.append("packed_gate_up")
    if config.get("num_experts") or config.get("num_local_experts"):
        features.append("moe")
    if config.get("sliding_window") is not None:
        features.append("sliding_window")
    if config.get("vision_config") is not None:
        features.append("vision")
    if config.get("audio_config") is not None:
        features.append("audio")
    if config.get("kv_lora_rank") is not None:
        features.append("mla")
    rope = config.get("rope_scaling") or config.get("rope_parameters")
    if isinstance(rope, dict):
        rope_type = rope.get("rope_type", rope.get("type"))
        if rope_type and rope_type not in {"default", "base"}:
            features.append(f"rope:{rope_type}")
    if "lm_head.weight" not in name_set and "model.embed_tokens.weight" in name_set:
        features.append("tied_embeddings")
    return tuple(sorted(set(features)))


def _expected_generic_dense_keys(
    *,
    num_layers: int,
    qkv_bias: bool,
    qk_norm: bool,
    tie_word_embeddings: bool,
) -> set[str]:
    expected = {"model.embed_tokens.weight", "model.norm.weight"}
    if not tie_word_embeddings:
        expected.add("lm_head.weight")
    for idx in range(num_layers):
        prefix = f"model.layers.{idx}"
        expected.update(
            {
                f"{prefix}.input_layernorm.weight",
                f"{prefix}.post_attention_layernorm.weight",
                f"{prefix}.self_attn.q_proj.weight",
                f"{prefix}.self_attn.k_proj.weight",
                f"{prefix}.self_attn.v_proj.weight",
                f"{prefix}.self_attn.o_proj.weight",
                f"{prefix}.mlp.gate_proj.weight",
                f"{prefix}.mlp.up_proj.weight",
                f"{prefix}.mlp.down_proj.weight",
            }
        )
        if qkv_bias:
            expected.update(
                {
                    f"{prefix}.self_attn.q_proj.bias",
                    f"{prefix}.self_attn.k_proj.bias",
                    f"{prefix}.self_attn.v_proj.bias",
                }
            )
        if qk_norm:
            expected.update(
                {
                    f"{prefix}.self_attn.q_norm.weight",
                    f"{prefix}.self_attn.k_norm.weight",
                }
            )
    return expected


def _audit_generic_dense_weights(
    tensor_names: tuple[str, ...],
    *,
    num_layers: int,
    qkv_bias: bool,
    qk_norm: bool,
    tie_word_embeddings: bool,
) -> WeightAudit:
    actual = {
        name
        for name in tensor_names
        if not name.endswith(_KV_SCALE_SUFFIXES)
    }
    expected = _expected_generic_dense_keys(
        num_layers=num_layers,
        qkv_bias=qkv_bias,
        qk_norm=qk_norm,
        tie_word_embeddings=tie_word_embeddings,
    )
    # Checkpoints with tie_word_embeddings=True may still materialize lm_head.weight.
    optional = {"lm_head.weight"} if tie_word_embeddings else set()
    missing = tuple(sorted(expected - actual))
    unexpected = tuple(sorted(actual - expected - optional))
    return WeightAudit(
        expected_count=len(expected),
        matched_count=len(expected & actual),
        missing_keys=missing,
        unexpected_keys=unexpected,
    )


def _kv_bytes_per_token_bf16(spec: ModelSpec) -> int:
    total = 0
    for layer in spec.layers:
        if layer.attention is AttentionKind.FULL:
            # 2 tensors (K and V) * kv_heads * head_dim * 2 bytes (bf16/fp16)
            passes = 1
            if (
                spec.loop is not None
                and spec.loop.core_start <= layer.index < spec.loop.core_end
            ):
                passes = spec.loop.num_passes
            total += passes * 2 * layer.num_key_value_heads * layer.head_dim * 2
    return total


def inspect_checkpoint(model_path: str | Path) -> CheckpointInspection:
    """Audit a HuggingFace checkpoint directory without allocating any tensors."""

    path = Path(model_path)
    root = path if path.is_dir() else path.parent
    config_path = path / "config.json" if path.is_dir() else path
    try:
        payload: Any = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return CheckpointInspection(
            model_path=str(path),
            status="invalid",
            model_type="",
            architecture="",
            error=f"cannot read config.json: {exc}",
            model_spec_digest=None,
            num_layers=None,
            hidden_size=None,
            vocab_size=None,
            max_positions=None,
            supported_tp_degrees=(),
            supports_lora=False,
            supports_training_generic=False,
            kv_bytes_per_token_bf16=None,
            quantization_format=None,
            detected_features=(),
            weights=None,
            weight_audit=None,
            onboarding_hint=None,
        )
    if not isinstance(payload, dict):
        return CheckpointInspection(
            model_path=str(path),
            status="invalid",
            model_type="",
            architecture="",
            error="config.json must be a JSON object",
            model_spec_digest=None,
            num_layers=None,
            hidden_size=None,
            vocab_size=None,
            max_positions=None,
            supported_tp_degrees=(),
            supports_lora=False,
            supports_training_generic=False,
            kv_bytes_per_token_bf16=None,
            quantization_format=None,
            detected_features=(),
            weights=None,
            weight_audit=None,
            onboarding_hint=None,
        )

    unwrapped = unwrap_text_config(payload)
    model_type = str(payload.get("model_type") or unwrapped.get("model_type") or "")
    architectures = payload.get("architectures") or unwrapped.get("architectures") or ()
    architecture = (
        str(architectures[0])
        if isinstance(architectures, (list, tuple)) and architectures
        else ""
    )
    weights = read_safetensors_headers(root)
    tensor_names = weights.tensor_names if weights is not None else ()
    quant_format = _detect_quantization(root, payload, tensor_names)
    features = _detect_features(payload, tensor_names)
    if has_manifest(path):
        features = tuple(sorted(set(features) | {"manifest_package"}))

    try:
        spec = load_model_spec(path)
    except ModelContractError as exc:
        return _classify_unsupported(
            path=path,
            payload=payload,
            model_type=model_type,
            architecture=architecture,
            error=str(exc),
            quant_format=quant_format,
            features=features,
            weights=weights,
        )

    is_dense_full_text = (
        bool(spec.layers)
        and all(
            layer.attention is AttentionKind.FULL
            and layer.feed_forward is FeedForwardKind.DENSE
            for layer in spec.layers
        )
        and "mla" not in features
        and "vision" not in features
        and "audio" not in features
    )
    has_standard_dense_layout = (
        weights is not None
        and "packed_qkv" not in features
        and "packed_gate_up" not in features
        and "model.layers.0.self_attn.q_proj.weight" in weights.tensor_names
        and "model.layers.0.mlp.gate_proj.weight" in weights.tensor_names
    )
    is_generic_dense = (
        is_dense_full_text
        and quant_format is None
        and (weights is None or has_standard_dense_layout)
    )
    weight_audit: WeightAudit | None = None
    if is_generic_dense and weights is not None:
        weight_audit = _audit_generic_dense_weights(
            weights.tensor_names,
            num_layers=len(spec.layers),
            qkv_bias=spec.qkv_bias,
            qk_norm=spec.qk_norm,
            tie_word_embeddings=spec.tie_word_embeddings,
        )

    return CheckpointInspection(
        model_path=str(path),
        status="supported",
        model_type=spec.model_type,
        architecture=spec.architecture,
        error=None,
        model_spec_digest=spec.digest,
        num_layers=len(spec.layers),
        hidden_size=spec.hidden_size,
        vocab_size=spec.vocab_size,
        max_positions=spec.position.max_positions,
        supported_tp_degrees=spec.parallel.supported_tp_degrees,
        supports_lora=(
            is_dense_full_text
            and spec.loop is None
            and quant_format is None
        ),
        supports_training_generic=(
            is_dense_full_text
            and quant_format is None
        ),
        kv_bytes_per_token_bf16=_kv_bytes_per_token_bf16(spec),
        quantization_format=quant_format,
        detected_features=features,
        weights=weights,
        weight_audit=weight_audit,
        onboarding_hint=None,
    )


def _classify_unsupported(
    *,
    path: Path,
    payload: dict[str, Any],
    model_type: str,
    architecture: str,
    error: str,
    quant_format: str | None,
    features: tuple[str, ...],
    weights: SafetensorsHeaderSummary | None,
) -> CheckpointInspection:
    num_layers = _opt_int(payload, "num_hidden_layers")
    hidden_size = _opt_int(payload, "hidden_size")
    vocab_size = _opt_int(payload, "vocab_size")
    max_positions = _opt_int(payload, "max_position_embeddings")

    blocking = {
        feat
        for feat in features
        if feat in {"vision", "audio", "mla", "moe", "packed_qkv", "packed_gate_up"}
        or feat.startswith("rope:")
    }
    has_required_dims = all(
        v is not None and v > 0
        for v in (
            num_layers,
            hidden_size,
            vocab_size,
            max_positions,
            _opt_int(payload, "num_attention_heads"),
            _opt_int(payload, "intermediate_size"),
        )
    )
    weight_audit: WeightAudit | None = None
    if has_required_dims and not blocking and quant_format is None and weights is not None:
        assert num_layers is not None
        tie = bool(payload.get("tie_word_embeddings", False)) or (
            "tied_embeddings" in features
        )
        weight_audit = _audit_generic_dense_weights(
            weights.tensor_names,
            num_layers=num_layers,
            qkv_bias="qkv_bias" in features,
            qk_norm="qk_norm" in features,
            tie_word_embeddings=tie,
        )

    is_candidate = (
        bool(model_type)
        and has_required_dims
        and not blocking
        and quant_format is None
        and (weight_audit is None or weight_audit.complete)
    )
    if is_candidate:
        hint = (
            "Provide .safetensors shards or run `megainfer pack` for Day-0 "
            "Manifest compilation and header verification."
        )
        status = "day0_candidate"
    else:
        reasons = sorted(blocking)
        if quant_format is not None:
            reasons.append(f"quantization:{quant_format}")
        if weight_audit is not None and not weight_audit.complete:
            reasons.append(f"missing_weights:{len(weight_audit.missing_keys)}")
        reason_text = ", ".join(reasons) if reasons else error
        hint = (
            "Requires a dedicated adapter/model or weight mapping "
            f"({reason_text})."
        )
        status = "needs_adapter"

    return CheckpointInspection(
        model_path=str(path),
        status=status,
        model_type=model_type,
        architecture=architecture,
        error=error,
        model_spec_digest=None,
        num_layers=num_layers,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        max_positions=max_positions,
        supported_tp_degrees=(),
        supports_lora=False,
        supports_training_generic=False,
        kv_bytes_per_token_bf16=None,
        quantization_format=quant_format,
        detected_features=features,
        weights=weights,
        weight_audit=weight_audit,
        onboarding_hint=hint,
    )


def _opt_int(payload: dict[str, Any], key: str) -> int | None:
    value = payload.get(key)
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def format_inspection_report(result: CheckpointInspection) -> str:
    """Format a human-readable onboarding / compatibility summary."""

    lines = [
        f"Checkpoint: {result.model_path}",
        f"Status:     {result.status}",
        f"ModelType:  {result.model_type or '<unknown>'} ({result.architecture or '<unknown>'})",
    ]
    if result.error:
        lines.append(f"Error:      {result.error}")
    if result.model_spec_digest:
        lines.append(f"SpecDigest: {result.model_spec_digest[:16]}")
    if result.num_layers is not None and result.hidden_size is not None:
        lines.append(
            f"Geometry:   layers={result.num_layers}, hidden={result.hidden_size}, "
            f"vocab={result.vocab_size}, max_pos={result.max_positions}"
        )
    if result.kv_bytes_per_token_bf16 is not None:
        lines.append(
            f"KV/token:   {result.kv_bytes_per_token_bf16} B (bf16/fp16) | "
            f"TP={list(result.supported_tp_degrees)} | "
            f"LoRA={'yes' if result.supports_lora else 'no'} | "
            f"megaTrain={'yes' if result.supports_training_generic else 'no'}"
        )
    if result.quantization_format:
        lines.append(f"Quant:      {result.quantization_format}")
    if result.detected_features:
        lines.append(f"Features:   {', '.join(result.detected_features)}")
    if result.weights is not None:
        mib = result.weights.total_bytes / (1024**2)
        lines.append(
            f"Weights:    {result.weights.tensor_count} tensors across "
            f"{result.weights.shard_count} shard(s), {mib:.1f} MiB, "
            f"dtypes={list(result.weights.dtypes)}"
        )
    if result.weight_audit is not None:
        audit = result.weight_audit
        lines.append(
            f"KeyAudit:   {'OK' if audit.complete else 'INCOMPLETE'} "
            f"({audit.matched_count}/{audit.expected_count} expected, "
            f"{len(audit.missing_keys)} missing, {len(audit.unexpected_keys)} unexpected)"
        )
        if audit.missing_keys:
            preview = ", ".join(audit.missing_keys[:5])
            lines.append(f"  missing:  {preview}")
    if result.onboarding_hint:
        lines.append(f"NextStep:   {result.onboarding_hint}")
    return "\n".join(lines)


__all__ = [
    "CheckpointInspection",
    "SafetensorsHeaderSummary",
    "WeightAudit",
    "format_inspection_report",
    "inspect_checkpoint",
    "read_safetensors_headers",
]
