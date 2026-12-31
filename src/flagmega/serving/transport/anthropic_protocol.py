# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Normalize Anthropic conversation blocks and format Messages results."""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from flagmega.serving.core.protocol import ParsedAssistantOutput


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


def _anthropic_assistant_message(content: Sequence[Any]) -> dict[str, Any]:
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for block in content:
        if isinstance(block, str):
            text_parts.append(block)
            continue
        if not isinstance(block, Mapping):
            continue
        btype = str(block.get("type") or "")
        if btype == "text":
            text_parts.append(str(block.get("text") or ""))
        elif btype == "thinking":
            thinking_parts.append(str(block.get("thinking") or ""))
        elif btype == "tool_use":
            raw_input = block.get("input")
            args = dict(raw_input) if isinstance(raw_input, Mapping) else {}
            tool_calls.append(
                {
                    "id": str(block.get("id") or f"toolu_{uuid.uuid4().hex[:20]}"),
                    "type": "function",
                    "function": {
                        "name": str(block.get("name") or ""),
                        "arguments": args,
                    },
                }
            )
    assistant_msg: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts)}
    if thinking_parts:
        assistant_msg["reasoning_content"] = "\n".join(thinking_parts)
    if tool_calls:
        assistant_msg["tool_calls"] = tool_calls
    return assistant_msg

def _anthropic_user_messages(role: str, content: Sequence[Any]) -> list[dict[str, Any]]:
    messages_out: list[dict[str, Any]] = []
    user_text_parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            user_text_parts.append(block)
            continue
        if not isinstance(block, Mapping):
            continue
        btype = str(block.get("type") or "")
        if btype == "tool_result":
            tool_text = _flatten_content_blocks(block.get("content"))
            if block.get("is_error"):
                tool_text = f"Error: {tool_text}" if tool_text else "Error"
            tool_msg: dict[str, Any] = {"role": "tool", "content": tool_text}
            if block.get("tool_use_id"):
                tool_msg["tool_call_id"] = str(block["tool_use_id"])
            messages_out.append(tool_msg)
        elif btype == "text":
            user_text_parts.append(str(block.get("text") or ""))
    if user_text_parts:
        messages_out.append({"role": role, "content": "\n".join(user_text_parts)})
    return messages_out

def anthropic_to_chat_messages(
    system: Any,
    messages: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Convert Anthropic Messages API system + messages into Jinja-compatible chat messages."""
    result: list[dict[str, Any]] = []
    sys_text = _flatten_content_blocks(system).strip()
    if sys_text:
        result.append({"role": "system", "content": sys_text})

    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or "user")
        content = msg.get("content")
        if isinstance(content, str) or content is None:
            result.append({"role": role, "content": "" if content is None else content})
        elif not isinstance(content, Sequence):
            result.append({"role": role, "content": _flatten_content_blocks(content)})
        elif role == "assistant":
            result.append(_anthropic_assistant_message(content))
        else:
            result.extend(_anthropic_user_messages(role, content))
    return result

def anthropic_stop_reason(done_reason: str, has_tool_calls: bool) -> str:
    if has_tool_calls:
        return "tool_use"
    if done_reason == "length":
        return "max_tokens"
    if done_reason == "stop":
        return "stop_sequence"
    return "end_turn"

def anthropic_usage(input_tokens: int, output_tokens: int, cached_tokens: int = 0) -> dict[str, int]:
    usage = {"input_tokens": int(input_tokens - cached_tokens), "output_tokens": int(output_tokens)}
    if cached_tokens:
        usage["cache_read_input_tokens"] = int(cached_tokens)
    return usage

def anthropic_message_response(
    msg_id: str,
    model: str,
    parsed: ParsedAssistantOutput,
    *,
    done_reason: str,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
) -> dict[str, Any]:
    """Build a complete Anthropic Messages API non-streaming response."""
    blocks: list[dict[str, Any]] = []
    if parsed.thinking:
        blocks.append({"type": "thinking", "thinking": parsed.thinking})
    if parsed.content or not parsed.tool_calls:
        blocks.append({"type": "text", "text": parsed.content})
    for call in parsed.tool_calls:
        blocks.append(call.to_anthropic())
    return {
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": anthropic_stop_reason(done_reason, bool(parsed.tool_calls)),
        "stop_sequence": None,
        "usage": anthropic_usage(input_tokens, output_tokens, cached_tokens),
    }

def anthropic_error_payload(error_type: str, message: str) -> dict[str, Any]:
    return {
        "type": "error",
        "error": {
            "type": error_type,
            "message": message,
        },
    }
