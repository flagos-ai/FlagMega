# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Encode Anthropic streaming responses."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flagmega.serving.transport.server import _OllamaRequestHandler

import json
from http import HTTPStatus
from typing import Any

from flagmega.serving.lifecycle.manager import (
    CompletionOutput,
    ContextLengthExceededError,
    ModelNotFoundError,
)
from flagmega.serving.transport.anthropic_protocol import (
    anthropic_error_payload,
    anthropic_stop_reason,
    anthropic_usage,
)


class _AnthropicStreamWriter:
    """Emit Anthropic Messages API SSE events incrementally for thinking, text, and tool_use blocks."""

    def __init__(self, handler: _OllamaRequestHandler, *, msg_id: str, model: str) -> None:

        self._handler = handler
        self._msg_id = msg_id
        self._model = model
        self.started = False
        self._block_index = -1
        self._active_kind: str | None = None
        self._emitted_blocks = 0

    def _ensure_started(self, *, model: str | None = None, input_tokens: int = 0, cached_tokens: int = 0) -> None:
        if self.started:
            return
        self._handler._start_stream("text/event-stream")
        self.started = True
        self._handler._write_sse_event("message_start", {
            "type": "message_start",
            "message": {
                "id": self._msg_id,
                "type": "message",
                "role": "assistant",
                "model": self._model or model or "",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": anthropic_usage(input_tokens, 0, cached_tokens),
            },
        })

    def _close_active_block(self) -> None:
        if self._active_kind is None:
            return
        self._handler._write_sse_event("content_block_stop", {
            "type": "content_block_stop",
            "index": self._block_index,
        })
        self._active_kind = None

    def emit_delta(self, kind: str, delta: str) -> None:
        if not delta:
            return
        self._ensure_started()
        if self._active_kind != kind:
            self._close_active_block()
            self._block_index += 1
            self._active_kind = kind
            self._emitted_blocks += 1
            block = (
                {"type": "thinking", "thinking": ""}
                if kind == "thinking"
                else {"type": "text", "text": ""}
            )
            self._handler._write_sse_event("content_block_start", {
                "type": "content_block_start",
                "index": self._block_index,
                "content_block": block,
            })
        delta_payload = (
            {"type": "thinking_delta", "thinking": delta}
            if kind == "thinking"
            else {"type": "text_delta", "text": delta}
        )
        self._handler._write_sse_event("content_block_delta", {
            "type": "content_block_delta",
            "index": self._block_index,
            "delta": delta_payload,
        })

    def finish(self, output: CompletionOutput) -> None:
        metrics = output.result.metrics
        self._ensure_started(
            model=output.model, input_tokens=metrics.prompt_tokens, cached_tokens=metrics.cached_tokens,
        )
        self._close_active_block()
        for call in output.tool_calls:
            self._block_index += 1
            self._emitted_blocks += 1
            self._handler._write_sse_event("content_block_start", {
                "type": "content_block_start",
                "index": self._block_index,
                "content_block": {
                    "type": "tool_use",
                    "id": call.id,
                    "name": call.name,
                    "input": {},
                },
            })
            self._handler._write_sse_event("content_block_delta", {
                "type": "content_block_delta",
                "index": self._block_index,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": json.dumps(call.arguments, ensure_ascii=False, allow_nan=False),
                },
            })
            self._handler._write_sse_event("content_block_stop", {
                "type": "content_block_stop",
                "index": self._block_index,
            })
        if self._emitted_blocks == 0:
            self._block_index += 1
            self._handler._write_sse_event("content_block_start", {
                "type": "content_block_start",
                "index": self._block_index,
                "content_block": {"type": "text", "text": ""},
            })
            self._handler._write_sse_event("content_block_stop", {
                "type": "content_block_stop",
                "index": self._block_index,
            })
        self._handler._write_sse_event("message_delta", {
            "type": "message_delta",
            "delta": {
                "stop_reason": anthropic_stop_reason(output.done_reason, bool(output.tool_calls)),
                "stop_sequence": None,
            },
            "usage": anthropic_usage(metrics.prompt_tokens, metrics.output_tokens, metrics.cached_tokens),
        })
        self._handler._write_sse_event("message_stop", {"type": "message_stop"})

def _format_anthropic_error(error: Exception, status: HTTPStatus) -> dict[str, Any]:
    if isinstance(error, ContextLengthExceededError):
        return anthropic_error_payload(
            "invalid_request_error",
            f"prompt is too long: {error.prompt_tokens} tokens > {error.max_tokens} maximum",
        )
    message = str(error)
    lowered = message.lower()
    if "context capacity" in lowered or "context length" in lowered:
        return anthropic_error_payload("invalid_request_error", f"prompt is too long: {message}")
    if isinstance(error, ModelNotFoundError):
        err_type = "not_found_error"
    elif status == HTTPStatus.BAD_REQUEST:
        err_type = "invalid_request_error"
    else:
        err_type = "api_error"
    return anthropic_error_payload(err_type, message)
