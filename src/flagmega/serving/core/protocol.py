# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tool-call / thinking parsing and chat message normalization."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from flagmega.serving.core.stream_splitter import StreamingOutputSplitter
from flagmega.serving.core.tool_scanner import _find_first_tag
from flagmega.serving.core.tool_schema import (
    ParsedAssistantOutput,
    ParsedToolCall,
    _coerce_xml_value,
    _normalize_json_tool_arguments,
    _parse_single_tool_call,
    normalize_tools,
    strict_json_loads,
)


def parse_assistant_output(
    raw_text: str,
    *,
    starts_in_thinking: bool = False,
    id_prefix: str = "toolu_",
    tools: Sequence[Mapping[str, Any]] | None = None,
) -> ParsedAssistantOutput:
    """Split raw decoded assistant text into thinking, visible text, and tool calls."""
    splitter = StreamingOutputSplitter(
        lambda _kind, _delta: None,
        starts_in_thinking=starts_in_thinking,
        id_prefix=id_prefix,
        tools=tools,
    )
    splitter.feed(raw_text)
    splitter.finish()
    return splitter.parsed()


def _flatten_content_blocks(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                if item.get("type") == "text":
                    parts.append(str(item.get("text") or ""))
                elif "content" in item:
                    parts.append(_flatten_content_blocks(item["content"]))
        return "\n".join(part for part in parts if part)
    return json.dumps(content, ensure_ascii=False, allow_nan=False)


def normalize_chat_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Normalize OpenAI/Ollama messages so Jinja chat templates always receive dict tool arguments."""
    normalized: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        entry = dict(msg)
        if "tool_calls" in entry and isinstance(entry["tool_calls"], Sequence):
            fixed_calls = []
            for call in entry["tool_calls"]:
                if not isinstance(call, Mapping):
                    continue
                call_copy = dict(call)
                fn = call_copy.get("function")
                if isinstance(fn, Mapping):
                    fn_copy = dict(fn)
                    fn_copy["arguments"] = _normalize_json_tool_arguments(fn_copy.get("arguments"))
                    call_copy["function"] = fn_copy
                fixed_calls.append(call_copy)
            entry["tool_calls"] = fixed_calls
        if entry.get("content") is None:
            entry["content"] = ""
        normalized.append(entry)
    return normalized


__all__ = [
    "ParsedAssistantOutput",
    "ParsedToolCall",
    "StreamingOutputSplitter",
    "_coerce_xml_value",
    "_find_first_tag",
    "_flatten_content_blocks",
    "_normalize_json_tool_arguments",
    "_parse_single_tool_call",
    "normalize_chat_messages",
    "normalize_tools",
    "parse_assistant_output",
    "strict_json_loads",
]
