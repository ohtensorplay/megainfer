"""Pure Manifest-First non-generative embedding executor (zero legacy BERT model)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import tensorplay

from megainfer.kernels.ops import KernelPolicy
from megainfer.manifest.compiler import try_compile_day0_manifest
from megainfer.manifest.schema import ManifestError, has_manifest
from megainfer.manifest.verify import verify_manifest_package
from megainfer.runtime.batch import BatchPhase, ExecutionBatch

_LOGGER = logging.getLogger("megainfer.embedding")


class EmbeddingEngineError(ValueError):
    """Raised when an embedding request or checkpoint violates the contract."""


class PoolingMode(str, Enum):
    CLS = "cls"
    MEAN = "mean"
    LAST = "last"


def resolve_pooling_config(
    root: Path,
    *,
    default_pooling: PoolingMode = PoolingMode.MEAN,
) -> tuple[PoolingMode, bool]:
    """Resolve Sentence-Transformers ``modules.json`` pooling & L2 normalization."""

    modules_path = root / "modules.json"
    pooling: PoolingMode = default_pooling
    normalize = True
    if modules_path.is_file():
        try:
            modules = json.loads(modules_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise EmbeddingEngineError(
                f"cannot read Sentence-Transformers modules from {modules_path}"
            ) from exc
        if not isinstance(modules, list):
            raise EmbeddingEngineError("modules.json must contain a list")
        for module in modules:
            if not isinstance(module, dict):
                continue
            module_type = str(module.get("type", ""))
            if module_type.endswith("models.Pooling"):
                path = root / str(module.get("path", ""))
                config = json.loads((path / "config.json").read_text(encoding="utf-8"))
                if not isinstance(config, dict):
                    raise EmbeddingEngineError("pooling config must be an object")
                selected = {
                    "pooling_mode_cls_token": PoolingMode.CLS,
                    "pooling_mode_mean_tokens": PoolingMode.MEAN,
                    "pooling_mode_last_tokens": PoolingMode.LAST,
                }
                modes = [
                    mode
                    for key, mode in selected.items()
                    if bool(config.get(key, False))
                ]
                if len(modes) != 1:
                    raise EmbeddingEngineError(
                        "pooling config must select exactly one of CLS/MEAN/LAST"
                    )
                pooling = modes[0]
            elif module_type.endswith("models.Normalize"):
                normalize = True
    return pooling, normalize


@dataclass(frozen=True, slots=True)
class EmbeddingDescriptor:
    architecture: str
    pooling_mode: PoolingMode
    normalize: bool
    embedding_size: int
    max_position_embeddings: int


@dataclass(frozen=True, slots=True)
class EmbeddingEngineConfig:
    model_path: str
    device: str = "cuda"
    dtype: str = "float16"
    max_batch_size: int = 64
    max_sequence_length: int | None = None

    def __post_init__(self) -> None:
        if self.dtype not in {"float16", "bfloat16", "float32"}:
            raise EmbeddingEngineError(f"unsupported embedding dtype {self.dtype!r}")
        if self.max_batch_size <= 0:
            raise EmbeddingEngineError("embedding max_batch_size must be positive")
        if self.max_sequence_length is not None and self.max_sequence_length <= 0:
            raise EmbeddingEngineError("embedding max_sequence_length must be positive")


class EmbeddingEngine:
    """Manifest-First non-generative embedding executor.

    Executes any Day-0 verified Manifest encoder checkpoint with packed
    variable-length batches, zero KV-cache allocation for non-causal models,
    CLS/MEAN/LAST pooling, Matryoshka dimension truncation, and L2 normalization.
    """

    def __init__(self, config: EmbeddingEngineConfig) -> None:
        from megainfer.manifest.runtime import ManifestModel

        self.config = config
        dtype = {
            "float16": tensorplay.float16,
            "bfloat16": tensorplay.bfloat16,
            "float32": tensorplay.float32,
        }[config.dtype]
        path = Path(config.model_path)
        root = path if path.is_dir() else path.parent
        try:
            if has_manifest(path):
                manifest, _ = verify_manifest_package(path, check_weights=True)
            else:
                manifest = try_compile_day0_manifest(path, dtype=config.dtype)
        except ManifestError as exc:
            raise EmbeddingEngineError(str(exc)) from exc
        if manifest is None:
            raise EmbeddingEngineError(
                f"embedding checkpoint at {path} is not a Day-0 compilable manifest package"
            )

        policy = KernelPolicy(use_triton=str(config.device).startswith("cuda"))
        self.model, self.weight_report = ManifestModel.from_manifest(
            manifest,
            root,
            device=config.device,
            dtype=dtype,
            kernel_policy=policy,
            load_multimodal=False,
            _already_verified=True,
        )
        meta = manifest.metadata
        default_pooling = PoolingMode.LAST if meta.is_causal else PoolingMode.MEAN
        pooling, normalize = resolve_pooling_config(root, default_pooling=default_pooling)
        self.model_config = EmbeddingDescriptor(
            architecture=meta.architecture,
            pooling_mode=pooling,
            normalize=normalize,
            embedding_size=meta.hidden_size,
            max_position_embeddings=meta.max_position_embeddings,
        )
        self.max_model_len = min(
            self.model_config.max_position_embeddings,
            config.max_sequence_length or self.model_config.max_position_embeddings,
        )
        _LOGGER.info(
            "embedding_engine_ready model=%s pooling=%s normalize=%s weights=%d max_len=%d",
            self.model_config.architecture,
            self.model_config.pooling_mode.value,
            self.model_config.normalize,
            self.weight_report.tensor_count,
            self.max_model_len,
        )

    def descriptor(self) -> dict[str, object]:
        return {
            "task": "embed",
            "model": self.model_config.architecture,
            "pooling": self.model_config.pooling_mode.value,
            "normalize": self.model_config.normalize,
            "embedding_size": self.model_config.embedding_size,
            "max_model_len": self.max_model_len,
            "max_batch_size": self.config.max_batch_size,
            "weight_tensors": self.weight_report.tensor_count,
            "weight_bytes": self.weight_report.total_bytes,
        }

    def encode(
        self,
        token_ids: list[list[int]],
        *,
        dimensions: int | None = None,
        normalize: bool | None = None,
        truncate_prompt_tokens: int | None = None,
        truncation_side: str = "right",
    ) -> list[list[float]]:
        if not token_ids:
            raise EmbeddingEngineError("input must contain at least one text")
        if dimensions is not None and not 0 < dimensions <= self.model_config.embedding_size:
            raise EmbeddingEngineError(
                f"dimensions must be in [1, {self.model_config.embedding_size}]"
            )
        if truncation_side not in {"left", "right"}:
            raise EmbeddingEngineError("truncation_side must be left or right")
        prepared: list[list[int]] = []
        for ids in token_ids:
            if not ids:
                raise EmbeddingEngineError("each input must contain at least one token")
            if any(token < 0 for token in ids):
                raise EmbeddingEngineError("token ids must be non-negative")
            limit = truncate_prompt_tokens or self.max_model_len
            if limit > self.max_model_len:
                raise EmbeddingEngineError(
                    f"truncate_prompt_tokens {limit} exceeds max_model_len "
                    f"{self.max_model_len}"
                )
            if len(ids) > limit:
                ids = ids[:limit] if truncation_side == "right" else ids[-limit:]
            prepared.append(ids)

        effective_normalize = (
            self.model_config.normalize if normalize is None else normalize
        )
        output: list[list[float]] = []
        chunk_size = self.config.max_batch_size
        for start in range(0, len(prepared), chunk_size):
            chunk = prepared[start : start + chunk_size]
            vectors = self._encode_manifest_chunk(
                chunk,
                dimensions=dimensions,
                normalize=effective_normalize,
            )
            output.extend([[float(value) for value in row] for row in vectors.tolist()])
        return output

    def _encode_manifest_chunk(
        self,
        chunk: list[list[int]],
        *,
        dimensions: int | None,
        normalize: bool,
    ) -> tensorplay.Tensor:
        device = self.model.device
        flat_ids: list[int] = []
        flat_pos: list[int] = []
        starts = [0]
        lengths: list[int] = []
        for seq in chunk:
            flat_ids.extend(seq)
            flat_pos.extend(range(len(seq)))
            lengths.append(len(seq))
            starts.append(starts[-1] + len(seq))
        total_tokens = len(flat_ids)
        page_size = 16
        max_pages_per_seq = max((ln + page_size - 1) // page_size for ln in lengths)
        block_tables_rows: list[list[int]] = []
        slot_mapping_vals: list[int] = []
        next_page = 0
        for ln in lengths:
            n_pages = (ln + page_size - 1) // page_size
            pages = list(range(next_page, next_page + n_pages))
            next_page += n_pages
            for idx in range(ln):
                slot_mapping_vals.append(
                    pages[idx // page_size] * page_size + (idx % page_size)
                )
            block_tables_rows.append(pages + [0] * (max_pages_per_seq - n_pages))
        has_gdn = any(s.name == "gdn_state" for s in self.model.manifest.states)
        batch = ExecutionBatch(
            input_ids=tensorplay.tensor(flat_ids, dtype=tensorplay.int64, device=device),
            positions=tensorplay.tensor(flat_pos, dtype=tensorplay.int64, device=device),
            slot_mapping=tensorplay.tensor(
                slot_mapping_vals, dtype=tensorplay.int64, device=device
            ),
            block_tables=tensorplay.tensor(
                block_tables_rows, dtype=tensorplay.int32, device=device
            ),
            sequence_lengths=tensorplay.tensor(
                lengths, dtype=tensorplay.int32, device=device
            ),
            token_active=tensorplay.ones(
                total_tokens, dtype=tensorplay.bool, device=device
            ),
            query_start_loc=tuple(starts),
            query_lengths=tuple(lengths),
            context_lengths=tuple(0 for _ in lengths),
            phases=tuple(BatchPhase.PREFILL for _ in lengths),
            page_size=page_size,
            sample_indices=tensorplay.tensor(
                [end - 1 for end in starts[1:]], dtype=tensorplay.int64, device=device
            ),
            gdn_state_indices=(
                tensorplay.tensor(
                    [[i, i] for i in range(len(lengths))],
                    dtype=tensorplay.int32,
                    device=device,
                )
                if has_gdn
                else None
            ),
        )
        with tensorplay.inference_mode():
            enc_out = self.model.run_program("encode", batch)
            hidden = next(iter(enc_out.values())).float()
            pooled_rows: list[tensorplay.Tensor] = []
            mode = self.model_config.pooling_mode
            for s_idx, e_idx in zip(starts[:-1], starts[1:], strict=True):
                seq_h = hidden[s_idx:e_idx]
                if mode is PoolingMode.CLS:
                    vec = seq_h[0]
                elif mode is PoolingMode.LAST:
                    vec = seq_h[-1]
                else:
                    vec = seq_h.mean(dim=0)
                pooled_rows.append(vec)
            vectors = tensorplay.stack(pooled_rows, dim=0)
            if dimensions is not None:
                vectors = vectors[:, :dimensions]
            if normalize:
                norms = (
                    vectors.square()
                    .sum(dim=-1, keepdim=True)
                    .sqrt()
                    .clamp(min=1e-12)
                )
                vectors = vectors / norms
            return vectors


__all__ = [
    "EmbeddingDescriptor",
    "EmbeddingEngine",
    "EmbeddingEngineConfig",
    "EmbeddingEngineError",
    "PoolingMode",
    "resolve_pooling_config",
]
