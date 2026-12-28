# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""SSOT chat-template, tokenization, and loss-mask contract across megaInfer/megaTrain/megaRL.

Pure Python stdlib on import (zero TensorPlay, Triton, FastAPI, or serving-runtime
dependencies). ``jinja2`` and ``tokenizers`` are imported lazily only when
rendering templates or encoding token ids.

Design goals (Kern train/infer parity):
1. Resolve HF-standard ``chat_template.jinja`` / ``chat_templates/*.jinja`` /
   ``chat_template.json`` / ``tokenizer_config.json`` Day-0 with no hardcoded
   model-family template registry.
2. Seal the resolved template + special tokens + thinking-normalization options
   into a canonical SHA-256 :class:`ChatTemplateSpec` digest written into
   training checkpoints and verified at serving cold-start.
3. Compute exact token-level ``loss_mask`` (assistant-only) by translating
   Jinja ``{% generation %}...{% endgeneration %}`` markers into character spans
   and projecting them onto a single full-string tokenization via
   ``encoding.offsets`` — guaranteeing bit-for-bit BPE merge parity with
   inference. Templates without ``{% generation %}`` tags fall back to
   incremental turn-prefix diffing.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from megainfer.contracts._canonical import canonical_json

CHAT_TEMPLATE_CONTRACT_VERSION = 1
CHAT_TEMPLATE_DIGEST_DOMAIN = "megainfer-chat-template-v1"

_GEN_START = "\x1e__MEGA_GEN_START__\x1f"
_GEN_END = "\x1e__MEGA_GEN_END__\x1f"
_GEN_START_RE = re.compile(r"\{%(-?)\s*generation\s*(-?)%\}")
_GEN_END_RE = re.compile(r"\{%(-?)\s*endgeneration\s*(-?)%\}")
_INLINE_THINK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.DOTALL)
_THINK_SPAN_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


class ChatContractError(ValueError):
    """Raised when a chat template, message payload, or manifest digest is invalid."""


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _extract_token_str(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        content = value.get("content")
        if isinstance(content, str):
            return content
    return ""


def _resolve_template_sources(
    root: Path, tokenizer_config: Mapping[str, Any]
) -> dict[str, str]:
    """Resolve chat templates following HF / MegaInfer precedence."""

    template_path = root / "chat_template.jinja"
    if template_path.is_file():
        return {"default": template_path.read_text(encoding="utf-8")}
    template_dir = root / "chat_templates"
    if template_dir.is_dir():
        sources = {
            path.stem: path.read_text(encoding="utf-8")
            for path in sorted(template_dir.glob("*.jinja"))
            if path.is_file()
        }
        if sources:
            return sources
    payload = tokenizer_config.get("chat_template")
    if not isinstance(payload, (str, Mapping)):
        json_path = root / "chat_template.json"
        if json_path.is_file():
            data = json.loads(json_path.read_text(encoding="utf-8"))
            if isinstance(data, Mapping):
                payload = data.get("chat_template")
    if isinstance(payload, str):
        return {"default": payload}
    if isinstance(payload, Mapping):
        sources = {
            str(name): value
            for name, value in payload.items()
            if isinstance(value, str)
        }
        if sources:
            return sources
    raise ChatContractError(f"no chat template found under {root}")


@dataclass(frozen=True, slots=True)
class ChatTemplateSpec:
    """Immutable, SHA-256 lockable chat-template contract."""

    template_source: str
    template_name: str = "default"
    bos_token: str = ""
    eos_token: str = ""
    add_bos_token: bool = False
    extract_inline_think: bool = True
    mask_thinking: bool = False
    contract_version: int = CHAT_TEMPLATE_CONTRACT_VERSION

    @property
    def has_generation_tags(self) -> bool:
        return bool(
            _GEN_START_RE.search(self.template_source)
            and _GEN_END_RE.search(self.template_source)
        )

    @property
    def uses_reasoning_content(self) -> bool:
        return "reasoning_content" in self.template_source

    @property
    def template_sha256(self) -> str:
        return _sha256_text(self.template_source)

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "template_name": self.template_name,
            "template_sha256": self.template_sha256,
            "bos_token": self.bos_token,
            "eos_token": self.eos_token,
            "add_bos_token": self.add_bos_token,
            "extract_inline_think": self.extract_inline_think,
            "mask_thinking": self.mask_thinking,
            "has_generation_tags": self.has_generation_tags,
            "uses_reasoning_content": self.uses_reasoning_content,
        }

    def digest(self) -> str:
        payload = f"{CHAT_TEMPLATE_DIGEST_DOMAIN}:{canonical_json(self.to_dict())}"
        return _sha256_text(payload)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: str | Path,
        *,
        template_name: str = "default",
        extract_inline_think: bool = True,
        mask_thinking: bool = False,
    ) -> ChatTemplateSpec:
        root = Path(checkpoint_dir)
        cfg_path = root / "tokenizer_config.json"
        tok_cfg: dict[str, Any] = (
            json.loads(cfg_path.read_text(encoding="utf-8"))
            if cfg_path.is_file()
            else {}
        )
        sources = _resolve_template_sources(root, tok_cfg)
        if template_name not in sources:
            available = sorted(sources)
            if template_name == "default" and available:
                template_name = available[0]
            else:
                raise ChatContractError(
                    f"template {template_name!r} not in {available}"
                )
        return cls(
            template_source=sources[template_name],
            template_name=template_name,
            bos_token=_extract_token_str(tok_cfg.get("bos_token")),
            eos_token=_extract_token_str(tok_cfg.get("eos_token")),
            add_bos_token=bool(tok_cfg.get("add_bos_token", False)),
            extract_inline_think=extract_inline_think,
            mask_thinking=mask_thinking,
        )


def chat_template_manifest_payload(spec: ChatTemplateSpec) -> dict[str, Any]:
    """Build a manifest block locking ``spec`` into a training checkpoint."""

    return {
        "domain": CHAT_TEMPLATE_DIGEST_DOMAIN,
        "digest": spec.digest(),
        "spec": spec.to_dict(),
    }


def verify_chat_template_manifest(
    manifest_payload: Mapping[str, Any],
    expected: ChatTemplateSpec,
) -> None:
    """Fail closed if a checkpoint/serving template drifts from ``expected``."""

    domain = manifest_payload.get("domain")
    if domain != CHAT_TEMPLATE_DIGEST_DOMAIN:
        raise ChatContractError(
            f"unexpected chat template manifest domain: {domain!r}"
        )
    got_digest = str(manifest_payload.get("digest", ""))
    want_digest = expected.digest()
    if got_digest != want_digest:
        raise ChatContractError(
            f"chat template digest mismatch: checkpoint={got_digest} expected={want_digest}"
        )


def _normalize_messages_for_template(
    messages: Sequence[Mapping[str, Any]],
    spec: ChatTemplateSpec,
) -> list[dict[str, Any]]:
    """Copy messages and hoist inline ``<think>...</think>`` when required.

    Templates such as Qwen3.5 / Qwen3.8 always emit
    ``<think>\\n{{ reasoning_content }}\\n</think>\\n\\n{{ content }}`` for
    assistant turns. Passing inline ``<think>...</think>`` inside ``content``
    without hoisting it to ``reasoning_content`` produces duplicated
    ``<think>`` blocks; hoisting avoids silent train/infer corruption.
    """

    normalized: list[dict[str, Any]] = []
    for msg in messages:
        copied = dict(msg)
        if (
            spec.extract_inline_think
            and spec.uses_reasoning_content
            and copied.get("role") == "assistant"
            and not copied.get("reasoning_content")
            and isinstance(copied.get("content"), str)
        ):
            match = _INLINE_THINK_RE.match(copied["content"])
            if match:
                copied["reasoning_content"] = match.group(1).strip()
                copied["content"] = match.group(2)
        normalized.append(copied)
    return normalized


def _compile_jinja_template(source: str) -> Any:
    try:
        from jinja2 import Environment
    except ImportError as exc:  # pragma: no cover
        raise ChatContractError(
            "jinja2 is required to render HF chat templates"
        ) from exc

    env = Environment(
        trim_blocks=False,
        lstrip_blocks=False,
        keep_trailing_newline=True,
    )

    def _raise_exception(message: str) -> None:
        raise ChatContractError(str(message))

    def _tojson(
        value: Any,
        ensure_ascii: bool = False,
        indent: int | None = None,
        separators: tuple[str, str] | None = None,
        sort_keys: bool = False,
    ) -> str:
        return json.dumps(
            value,
            ensure_ascii=ensure_ascii,
            indent=indent,
            separators=separators,
            sort_keys=sort_keys,
        )

    env.globals["raise_exception"] = _raise_exception
    env.filters["tojson"] = _tojson
    return env.from_string(source)


def _strip_sentinels_and_collect_spans(
    marked: str,
) -> tuple[str, tuple[tuple[int, int], ...]]:
    """Strip ``_GEN_START``/``_GEN_END`` sentinels and return clean char spans."""

    out: list[str] = []
    spans: list[tuple[int, int]] = []
    cursor = 0
    clean_len = 0
    open_start: int | None = None

    while cursor < len(marked):
        idx_s = marked.find(_GEN_START, cursor)
        idx_e = marked.find(_GEN_END, cursor)
        candidates = [i for i in (idx_s, idx_e) if i >= 0]
        if not candidates:
            chunk = marked[cursor:]
            out.append(chunk)
            clean_len += len(chunk)
            break
        nxt = min(candidates)
        if nxt > cursor:
            chunk = marked[cursor:nxt]
            out.append(chunk)
            clean_len += len(chunk)
        if nxt == idx_s:
            if open_start is None:
                open_start = clean_len
            cursor = nxt + len(_GEN_START)
        else:
            if open_start is not None and clean_len > open_start:
                spans.append((open_start, clean_len))
            open_start = None
            cursor = nxt + len(_GEN_END)

    if open_start is not None and clean_len > open_start:
        spans.append((open_start, clean_len))
    return "".join(out), tuple(spans)


def _subtract_spans(
    spans: Sequence[tuple[int, int]],
    exclusions: Sequence[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    """Remove ``exclusions`` intervals from ``spans``."""

    if not exclusions:
        return tuple(spans)
    result = list(spans)
    for ex_start, ex_end in exclusions:
        next_result: list[tuple[int, int]] = []
        for s, e in result:
            if ex_end <= s or ex_start >= e:
                next_result.append((s, e))
            else:
                if ex_start > s:
                    next_result.append((s, ex_start))
                if ex_end < e:
                    next_result.append((ex_end, e))
        result = next_result
    return tuple(result)


@dataclass(frozen=True, slots=True)
class RenderedChat:
    """Rendered conversation string plus exact trainable character spans."""

    text: str
    assistant_char_spans: tuple[tuple[int, int], ...]
    used_generation_tags: bool


@dataclass(frozen=True, slots=True)
class EncodedChat:
    """Tokenized conversation with exact assistant-only binary ``loss_mask``."""

    token_ids: list[int]
    loss_mask: list[int]
    text: str
    assistant_char_spans: tuple[tuple[int, int], ...]
    template_digest: str


class ChatTemplateEngine:
    """Day-0 Jinja chat-template renderer + exact token ``loss_mask`` encoder."""

    def __init__(
        self,
        spec: ChatTemplateSpec,
        *,
        tokenizer: Any | None = None,
    ) -> None:
        self.spec = spec
        self._tokenizer = tokenizer
        self._has_gen = spec.has_generation_tags
        if self._has_gen:
            marked_src = _GEN_START_RE.sub(
                lambda m: "{{" + m.group(1) + repr(_GEN_START) + m.group(2) + "}}",
                spec.template_source,
            )
            marked_src = _GEN_END_RE.sub(
                lambda m: "{{" + m.group(1) + repr(_GEN_END) + m.group(2) + "}}",
                marked_src,
            )
            self._compiled = _compile_jinja_template(marked_src)
        else:
            self._compiled = _compile_jinja_template(spec.template_source)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: str | Path,
        *,
        template_name: str = "default",
        extract_inline_think: bool = True,
        mask_thinking: bool = False,
        load_tokenizer: bool = True,
    ) -> ChatTemplateEngine:
        root = Path(checkpoint_dir)
        spec = ChatTemplateSpec.from_checkpoint(
            root,
            template_name=template_name,
            extract_inline_think=extract_inline_think,
            mask_thinking=mask_thinking,
        )
        tok = None
        if load_tokenizer:
            tok_path = root / "tokenizer.json"
            if not tok_path.is_file():
                raise ChatContractError(f"missing tokenizer.json under {root}")
            try:
                from tokenizers import Tokenizer
            except ImportError as exc:  # pragma: no cover
                raise ChatContractError(
                    "tokenizers package is required to encode chat samples"
                ) from exc
            tok = Tokenizer.from_file(str(tok_path))
        return cls(spec, tokenizer=tok)

    def _render_raw(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        add_generation_prompt: bool,
        tools: Sequence[Mapping[str, Any]] | None = None,
        template_kwargs: Mapping[str, Any] | None = None,
    ) -> str:
        ctx: dict[str, Any] = {
            "messages": messages,
            "add_generation_prompt": add_generation_prompt,
            "bos_token": self.spec.bos_token,
            "eos_token": self.spec.eos_token,
        }
        if tools is not None:
            ctx["tools"] = list(tools)
        if template_kwargs:
            ctx.update(template_kwargs)
        return str(self._compiled.render(**ctx))

    def render(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        add_generation_prompt: bool = False,
        tools: Sequence[Mapping[str, Any]] | None = None,
        template_kwargs: Mapping[str, Any] | None = None,
    ) -> RenderedChat:
        """Render ``messages`` and return exact character spans for assistant loss."""

        norm_messages = _normalize_messages_for_template(messages, self.spec)
        if self._has_gen:
            marked = self._render_raw(
                norm_messages,
                add_generation_prompt=add_generation_prompt,
                tools=tools,
                template_kwargs=template_kwargs,
            )
            text, spans = _strip_sentinels_and_collect_spans(marked)
            if self.spec.mask_thinking and spans:
                exclusions = [m.span() for m in _THINK_SPAN_RE.finditer(text)]
                spans = _subtract_spans(spans, exclusions)
            return RenderedChat(
                text=text,
                assistant_char_spans=spans,
                used_generation_tags=True,
            )

        # Fallback for templates without {% generation %} tags: locate each
        # assistant turn via prefix diffing against the final rendered string.
        full_text = self._render_raw(
            norm_messages,
            add_generation_prompt=add_generation_prompt,
            tools=tools,
            template_kwargs=template_kwargs,
        )
        spans_list: list[tuple[int, int]] = []
        for idx, msg in enumerate(norm_messages):
            if msg.get("role") != "assistant":
                continue
            prefix_with_prompt = self._render_raw(
                norm_messages[:idx],
                add_generation_prompt=True,
                tools=tools,
                template_kwargs=template_kwargs,
            )
            up_to_turn = self._render_raw(
                norm_messages[: idx + 1],
                add_generation_prompt=False,
                tools=tools,
                template_kwargs=template_kwargs,
            )
            start = len(prefix_with_prompt)
            end = len(up_to_turn)
            if full_text.startswith(up_to_turn) and end > start:
                spans_list.append((start, end))
            else:
                # Robust suffix alignment when earlier turns change formatting
                # (e.g. history thinking truncation on last_query_index).
                content = str(msg.get("content") or "")
                if content:
                    search_from = spans_list[-1][1] if spans_list else 0
                    found = full_text.find(content, search_from)
                    if found >= 0:
                        spans_list.append((found, found + len(content)))
        spans = tuple(spans_list)
        if self.spec.mask_thinking and spans:
            exclusions = [m.span() for m in _THINK_SPAN_RE.finditer(full_text)]
            spans = _subtract_spans(spans, exclusions)
        return RenderedChat(
            text=full_text,
            assistant_char_spans=spans,
            used_generation_tags=False,
        )

    def encode(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        add_generation_prompt: bool = False,
        tools: Sequence[Mapping[str, Any]] | None = None,
        template_kwargs: Mapping[str, Any] | None = None,
        max_length: int | None = None,
    ) -> EncodedChat:
        """Tokenize rendered chat once and project assistant spans to ``loss_mask``."""

        if self._tokenizer is None:
            raise ChatContractError("ChatTemplateEngine has no tokenizer loaded")
        rendered = self.render(
            messages,
            add_generation_prompt=add_generation_prompt,
            tools=tools,
            template_kwargs=template_kwargs,
        )
        encoding = self._tokenizer.encode(rendered.text, add_special_tokens=False)
        token_ids = [int(t) for t in encoding.ids]
        offsets = encoding.offsets
        spans = rendered.assistant_char_spans

        loss_mask: list[int] = []
        span_idx = 0
        for tok_start, tok_end in offsets:
            while span_idx < len(spans) and spans[span_idx][1] <= tok_start:
                span_idx += 1
            if span_idx < len(spans) and tok_end > tok_start:
                s_start, s_end = spans[span_idx]
                in_span = tok_start >= s_start and tok_end <= s_end
                # Boundary-overlapping token (rare with special delimiters):
                # include if strictly more than half lies inside the span.
                if not in_span and tok_end > s_start and tok_start < s_end:
                    overlap = min(tok_end, s_end) - max(tok_start, s_start)
                    in_span = overlap * 2 >= (tok_end - tok_start)
                loss_mask.append(1 if in_span else 0)
            else:
                loss_mask.append(0)

        if max_length is not None and max_length > 0 and len(token_ids) > max_length:
            token_ids = token_ids[:max_length]
            loss_mask = loss_mask[:max_length]

        return EncodedChat(
            token_ids=token_ids,
            loss_mask=loss_mask,
            text=rendered.text,
            assistant_char_spans=spans,
            template_digest=self.spec.digest(),
        )


# ---------------------------------------------------------------------------
# Lightweight format adapters (no heavy datasets library required)
# ---------------------------------------------------------------------------

_SHAREGPT_ROLES = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "system": "system",
    "function_call": "assistant",
    "observation": "tool",
    "tool": "tool",
}


def alpaca_to_messages(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Convert an Alpaca-shaped dict (instruction/input/output) to chat messages."""

    instruction = str(record.get("instruction", "")).strip()
    extra_input = str(record.get("input", "")).strip()
    output = str(record.get("output", "")).strip()
    if not instruction:
        raise ChatContractError("alpaca record missing non-empty 'instruction'")
    user_text = f"{instruction}\n\n{extra_input}" if extra_input else instruction
    messages: list[dict[str, Any]] = []
    system = str(record.get("system", "")).strip()
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user_text})
    if output:
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": output}
        if record.get("reasoning_content"):
            assistant_msg["reasoning_content"] = str(record["reasoning_content"])
        messages.append(assistant_msg)
    return messages


def sharegpt_to_messages(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Convert a ShareGPT-shaped dict (``conversations``) to chat messages."""

    turns = record.get("conversations")
    if not isinstance(turns, Sequence) or not turns:
        raise ChatContractError("sharegpt record missing non-empty 'conversations'")
    messages: list[dict[str, Any]] = []
    system = str(record.get("system", "")).strip()
    if system:
        messages.append({"role": "system", "content": system})
    for turn in turns:
        if not isinstance(turn, Mapping):
            raise ChatContractError("sharegpt turn must be a mapping")
        raw_role = str(turn.get("from", turn.get("role", ""))).strip().lower()
        role = _SHAREGPT_ROLES.get(raw_role)
        if role is None:
            raise ChatContractError(f"unsupported ShareGPT role {raw_role!r}")
        content = turn.get("value", turn.get("content", ""))
        msg: dict[str, Any] = {"role": role, "content": content}
        if turn.get("reasoning_content"):
            msg["reasoning_content"] = str(turn["reasoning_content"])
        messages.append(msg)
    return messages


def normalize_chat_record(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Normalize OpenAI ``messages``, ShareGPT ``conversations``, or Alpaca records."""

    if "messages" in record and isinstance(record["messages"], Sequence):
        return [dict(m) for m in record["messages"]]
    if "conversations" in record:
        return sharegpt_to_messages(record)
    if "instruction" in record:
        return alpaca_to_messages(record)
    raise ChatContractError(
        "record must contain 'messages', 'conversations' (ShareGPT), or 'instruction' (Alpaca)"
    )


def iter_chat_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Stream JSON objects from a UTF-8 JSONL file (zero third-party deps)."""

    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, 1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ChatContractError(
                    f"invalid JSON at {path}:{line_no}: {exc}"
                ) from exc
            if not isinstance(obj, dict):
                raise ChatContractError(f"expected JSON object at {path}:{line_no}")
            yield obj


__all__ = [
    "CHAT_TEMPLATE_CONTRACT_VERSION",
    "CHAT_TEMPLATE_DIGEST_DOMAIN",
    "ChatContractError",
    "ChatTemplateEngine",
    "ChatTemplateSpec",
    "EncodedChat",
    "RenderedChat",
    "alpaca_to_messages",
    "chat_template_manifest_payload",
    "iter_chat_jsonl",
    "normalize_chat_record",
    "sharegpt_to_messages",
    "verify_chat_template_manifest",
]
