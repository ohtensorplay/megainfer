"""Load PEFT LoRA adapters from a local safetensors checkpoint.

The loader follows vLLM's PEFT conventions (``refs/vllm/vllm/lora``): rank is
``alpha / r`` and MegaInfer packs q/k/v and gate/up into the native fused
projections.  Every logical module path (including the layer index) is kept
separate, so a real multi-layer adapter is bound per layer instead of being
collapsed into one bank shared by all layers.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tensorplay

from megainfer.contracts.lora import (
    LORA_TARGET_SLICES,
    LoRAAdapterSpec,
    LoRAContractError,
    LoRALayerWeights,
    parse_lora_tensor_name,
    resolve_lora_targets,
)
from megainfer.loading.safetensors import SafetensorsSource

_LAYER_RE = re.compile(r"layers\.(\d+)\.")


@dataclass(frozen=True, slots=True)
class LoadedLoRAAdapter:
    spec: LoRAAdapterSpec
    weights: dict[str, LoRALayerWeights]
    """Backward-compatible flat view, populated only for single-layer adapters."""

    layers: dict[int, dict[str, LoRALayerWeights]]
    """Per-layer packed weights: ``layer index -> native target -> weights``."""

    source_tensors: int
    source_bytes: int
    skipped_modules: tuple[str, ...]

    @property
    def layer_count(self) -> int:
        return len(self.layers)

    @property
    def rank_footprint(self) -> int:
        return max(
            (weight.rank for targets in self.layers.values() for weight in targets.values()),
            default=0,
        )


def _target_slices(target: str) -> tuple[str, ...]:
    if target not in LORA_TARGET_SLICES:
        raise LoRAContractError(f"unsupported LoRA target {target!r}")
    if target == "qkv_proj":
        return ("q_proj", "k_proj", "v_proj")
    if target == "gate_up_proj":
        return ("gate_proj", "up_proj")
    return (target,)


def _infer_missing_slice_out_dim(
    target: str,
    logical: str,
    pairs: dict[str, dict[str, Any]],
) -> int | None:
    """Infer out_features for an untrained PEFT slice when geometry is exact.

    * In ``qkv_proj``, ``k_proj`` and ``v_proj`` always share the same KV
      projection width, so standard PEFT ``["q_proj", "v_proj"]`` adapters can
      zero-pad ``k_proj`` (and ``["q_proj", "k_proj"]`` can zero-pad ``v_proj``).
    * In ``gate_up_proj``, ``gate_proj`` and ``up_proj`` always share
      ``intermediate_size``, so targeting only one zero-pads the partner.
    """

    partner_map = {
        ("qkv_proj", "k_proj"): "v_proj",
        ("qkv_proj", "v_proj"): "k_proj",
        ("gate_up_proj", "gate_proj"): "up_proj",
        ("gate_up_proj", "up_proj"): "gate_proj",
    }
    partner = partner_map.get((target, logical))
    if partner is None:
        return None
    partner_pair = pairs.get(partner)
    if partner_pair is None or "lora_b" not in partner_pair:
        return None
    b = partner_pair["lora_b"]
    return int(b.shape[0]) if b.ndim == 2 else None


def _pack_pairs(
    pairs: dict[str, dict[str, Any]],
    spec: LoRAAdapterSpec,
    targets: tuple[str, ...],
) -> dict[str, LoRALayerWeights]:
    """Pack the logical pairs of one module into native target banks."""
    weights: dict[str, LoRALayerWeights] = {}
    for target in targets:
        slices = _target_slices(target)
        # First validate every present slice and locate a template tensor for
        # dtype / device / in_features in case a sibling slice is untrained.
        template_a = None
        template_b = None
        validated: dict[str, tuple[Any, Any]] = {}
        for logical in slices:
            pair = pairs.get(logical)
            if pair is None:
                continue
            if "lora_a" not in pair or "lora_b" not in pair:
                raise LoRAContractError(
                    f"adapter has an incomplete {logical!r} LoRA pair "
                    f"for packed target {target!r}"
                )
            a, b = pair["lora_a"], pair["lora_b"]
            if a.ndim != 2 or b.ndim != 2:
                raise LoRAContractError(f"LoRA tensors for {logical!r} must be 2-D")
            if a.shape[0] != spec.r or b.shape[1] != spec.r:
                raise LoRAContractError(
                    f"LoRA rank for {logical!r} does not match adapter_config.json"
                )
            validated[logical] = (a, b)
            if template_a is None:
                template_a, template_b = a, b

        if template_a is None or template_b is None:
            raise LoRAContractError(
                f"adapter provides no LoRA pairs for packed target {target!r}"
            )

        in_features = tuple(template_a.shape)[1]
        parts: list[tuple[Any, Any]] = []
        for logical in slices:
            if logical in validated:
                parts.append(validated[logical])
                continue
            inferred_out = _infer_missing_slice_out_dim(target, logical, pairs)
            if inferred_out is None:
                raise LoRAContractError(
                    f"adapter is missing the {logical!r} LoRA pair "
                    f"required by packed target {target!r}"
                )
            zero_a = tensorplay.zeros(
                (spec.r, in_features),
                dtype=template_a.dtype,
                device=template_a.device,
            )
            zero_b = tensorplay.zeros(
                (inferred_out, spec.r),
                dtype=template_b.dtype,
                device=template_b.device,
            )
            parts.append((zero_a, zero_b))

        if any(tuple(a.shape)[1] != in_features for a, _ in parts):
            raise LoRAContractError(
                f"LoRA A input dimensions differ within packed target {target!r}"
            )
        out_sizes = [b.shape[0] for _, b in parts]
        packed_a = tensorplay.cat([a for a, _ in parts], dim=0)
        packed_b = tensorplay.zeros(
            (sum(out_sizes), spec.r * len(parts)),
            dtype=parts[0][1].dtype,
            device=parts[0][1].device,
        )
        row = 0
        for index, (_, b) in enumerate(parts):
            rows = slice(row, row + out_sizes[index])
            columns = slice(index * spec.r, (index + 1) * spec.r)
            packed_b[rows, columns] = b
            row += out_sizes[index]
        # vLLM folds alpha / rank (or alpha / sqrt(rank)) into B at load time.
        packed_b = packed_b * spec.scaling
        weights[target] = LoRALayerWeights(
            module_name=target,
            lora_a=packed_a.contiguous(),
            lora_b=packed_b.contiguous(),
            rank=spec.r * len(parts),
        )
    return weights


def load_lora_adapter(
    path: str | Path,
    *,
    max_lora_rank: int,
    dtype: Any = None,
    device: Any = None,
) -> LoadedLoRAAdapter:
    """Read one PEFT adapter and pack it per layer."""
    root = Path(path).expanduser()
    source = SafetensorsSource(root / "adapter_model.safetensors")
    spec = LoRAAdapterSpec.from_path(root, max_lora_rank=max_lora_rank)
    targets = resolve_lora_targets(spec)
    if not targets:
        raise LoRAContractError(
            "adapter targets no supported module; expected one of "
            "q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj, "
            "in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj"
        )

    # Full module path -> logical leaf -> A/B pair. Keeping the path prevents
    # layers from overwriting each other's tensors.
    grouped: dict[int, dict[str, dict[str, Any]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    skipped: set[str] = set()
    source_tensors = 0
    no_layer: dict[str, dict[str, Any]] = defaultdict(dict)
    for info, tensor in source.iter_tensors(device="cpu"):
        source_tensors += 1
        try:
            module_name, is_a = parse_lora_tensor_name(info.name)
        except LoRAContractError:
            skipped.add(info.name)
            continue
        logical = module_name.rsplit(".", 1)[-1]
        match = _LAYER_RE.search(module_name)
        slot = int(match.group(1)) if match else -1
        bucket = grouped[slot] if slot >= 0 else no_layer
        key = "lora_a" if is_a else "lora_b"
        if key in bucket[logical]:
            raise LoRAContractError(
                f"duplicate {key} tensor for LoRA module {module_name!r}"
            )
        bucket[logical][key] = tensor

    if no_layer:
        if grouped:
            raise LoRAContractError("adapter mixes layered and unlayered LoRA modules")
        grouped[0] = no_layer

    layers: dict[int, dict[str, LoRALayerWeights]] = {}
    seen_targets: set[str] = set()
    for index in sorted(grouped):
        layer_pairs = grouped[index]
        # Hybrid architectures (e.g. Qwen3.5 / Qwen3.8 mixing
        # linear_attention GatedDeltaNet and full_attention layers) carry
        # disjoint attention targets per layer; pack the targets present on
        # this layer while still requiring every declared target to appear
        # somewhere in the adapter.
        layer_targets = tuple(
            target
            for target in targets
            if any(logical in layer_pairs for logical in _target_slices(target))
        )
        if not layer_targets:
            raise LoRAContractError(
                f"layer {index} provides no LoRA pairs for declared targets {targets!r}"
            )
        packed = _pack_pairs(layer_pairs, spec, layer_targets)
        seen_targets.update(packed)
        for target, weight in packed.items():
            if dtype is not None:
                weight = LoRALayerWeights(
                    module_name=weight.module_name,
                    lora_a=weight.lora_a.to(dtype=dtype),
                    lora_b=weight.lora_b.to(dtype=dtype),
                    rank=weight.rank,
                )
            if device is not None:
                weight = LoRALayerWeights(
                    module_name=weight.module_name,
                    lora_a=weight.lora_a.to(device=device),
                    lora_b=weight.lora_b.to(device=device),
                    rank=weight.rank,
                )
            packed[target] = weight
        layers[index] = packed

    missing_targets = [target for target in targets if target not in seen_targets]
    if missing_targets:
        raise LoRAContractError(
            f"adapter provides no LoRA pairs for packed target {missing_targets[0]!r}"
        )

    used = {name for target in targets for name in _target_slices(target)}
    for logical in list(grouped.values()):
        for name in logical:
            if name not in used:
                skipped.add(name)
    flat = layers[0] if len(layers) == 1 else {}
    return LoadedLoRAAdapter(
        spec=spec,
        weights=flat,
        layers=layers,
        source_tensors=source_tensors,
        source_bytes=source.total_bytes,
        skipped_modules=tuple(sorted(skipped)),
    )


__all__ = ["LoadedLoRAAdapter", "load_lora_adapter"]
