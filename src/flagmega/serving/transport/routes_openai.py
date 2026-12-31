# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Handle OpenAI models, chat and completions requests."""

from __future__ import annotations

import time
import uuid
from collections.abc import Mapping
from http import HTTPStatus
from typing import Any

from flagmega.serving.lifecycle.manager import (
    CompletionOutput,
    ServingRequestError,
)
from flagmega.serving.transport.response_format import (
    _openai_chat_response,
    _openai_finish_reason,
    _openai_to_ollama_options,
)


class OpenAIRoutes:
    """Handle OpenAI models, chat and completions requests."""

    def _handle_openai_models(self) -> None:
        now = int(time.time())
        data = [
            {"id": item["name"], "object": "model", "created": now, "owned_by": "flagmega"}
            for item in self.manager.list_tags()
        ]
        self._send_json(HTTPStatus.OK, {"object": "list", "data": data})

    def _handle_openai_chat(self, payload: Mapping[str, Any]) -> None:
        model = str(payload.get("model") or "").strip()
        if not model:
            raise ServingRequestError("model is required")
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ServingRequestError("messages must be a non-empty list")
        tools = payload.get("tools")
        if tools is not None and not isinstance(tools, list):
            raise ServingRequestError("tools must be a list")
        stream = bool(payload.get("stream", False))
        options = _openai_to_ollama_options(payload)
        req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        if not stream:
            result = self.manager.chat(
                model, messages, tools=tools, options=options, tool_id_prefix="call_",
            )
            assert isinstance(result, CompletionOutput)
            self._send_json(HTTPStatus.OK, _openai_chat_response(req_id, created, result))
            return

        stream_started = False

        def on_delta(kind: str, delta: str) -> None:
            nonlocal stream_started
            if not stream_started:
                self._start_stream("text/event-stream")
                stream_started = True
            delta_obj = (
                {"role": "assistant", "reasoning_content": delta}
                if kind == "thinking"
                else {"role": "assistant", "content": delta}
            )
            self._write_sse({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
            })

        try:
            result = self.manager.chat(
                model, messages, tools=tools, options=options, on_delta=on_delta, tool_id_prefix="call_",
            )
            assert isinstance(result, CompletionOutput)
            if not stream_started:
                self._start_stream("text/event-stream")
                stream_started = True
            if result.tool_calls:
                self._write_sse({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": result.model,
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [
                                {"index": idx, **call.to_openai()}
                                for idx, call in enumerate(result.tool_calls)
                            ],
                        },
                        "finish_reason": None,
                    }],
                })
            finish = _openai_finish_reason(result)
            self._write_sse({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": result.model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
            })
            self._write_sse("[DONE]")
        except Exception as error:
            self._handle_error(error, stream_started=stream_started)

    def _handle_openai_completions(self, payload: Mapping[str, Any]) -> None:
        model = str(payload.get("model") or "").strip()
        if not model:
            raise ServingRequestError("model is required")
        prompt = payload.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise ServingRequestError("prompt must be a non-empty string")
        stream = bool(payload.get("stream", False))
        options = _openai_to_ollama_options(payload)
        req_id = f"cmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        if not stream:
            result = self.manager.generate(model, prompt, raw=True, options=options)
            assert isinstance(result, CompletionOutput)
            finish = "stop" if result.done_reason in {"eos", "stop"} else result.done_reason
            metrics = result.result.metrics
            self._send_json(HTTPStatus.OK, {
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": result.model,
                "choices": [{"text": result.text, "index": 0, "finish_reason": finish}],
                "usage": {
                    "prompt_tokens": metrics.prompt_tokens,
                    "completion_tokens": metrics.output_tokens,
                    "total_tokens": metrics.prompt_tokens + metrics.output_tokens,
                },
            })
            return

        stream_started = False

        def on_chunk(text: str) -> None:
            nonlocal stream_started
            if not stream_started:
                self._start_stream("text/event-stream")
                stream_started = True
            self._write_sse({
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model,
                "choices": [{"text": text, "index": 0, "finish_reason": None}],
            })

        try:
            result = self.manager.generate(model, prompt, raw=True, options=options, on_chunk=on_chunk)
            assert isinstance(result, CompletionOutput)
            if not stream_started:
                self._start_stream("text/event-stream")
                stream_started = True
            finish = "stop" if result.done_reason in {"eos", "stop"} else result.done_reason
            self._write_sse({
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": result.model,
                "choices": [{"text": "", "index": 0, "finish_reason": finish}],
            })
            self._write_sse("[DONE]")
        except Exception as error:
            self._handle_error(error, stream_started=stream_started)
