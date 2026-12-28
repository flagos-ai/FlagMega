# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Handle Anthropic token counting and Messages requests."""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from http import HTTPStatus
from typing import Any

from flagmega.serving.core.protocol import (
    ParsedAssistantOutput,
)
from flagmega.serving.lifecycle.manager import (
    CompletionOutput,
    ServingRequestError,
)
from flagmega.serving.transport.anthropic_protocol import (
    anthropic_message_response,
    anthropic_to_chat_messages,
)
from flagmega.serving.transport.response_format import _anthropic_template_kwargs, _anthropic_to_ollama_options


class AnthropicRoutes:
    """Handle Anthropic token counting and Messages requests."""

    def _anthropic_fallback_model(self) -> str:
        default_model = getattr(self.server, "default_model", None)
        return str(default_model) if default_model else "__any__"

    def _handle_anthropic_count_tokens(self, payload: Mapping[str, Any]) -> None:
        model = str(payload.get("model") or "").strip()
        messages = payload.get("messages")
        if not isinstance(messages, list):
            raise ServingRequestError("messages must be a list")
        tools = payload.get("tools")
        if tools is not None and not isinstance(tools, list):
            raise ServingRequestError("tools must be a list")
        chat_messages = anthropic_to_chat_messages(payload.get("system"), messages)
        template_kwargs = _anthropic_template_kwargs(payload)
        count = self.manager.count_chat_tokens(
            model,
            chat_messages,
            tools=tools,
            template_kwargs=template_kwargs,
            fallback_model=self._anthropic_fallback_model(),
        )
        self._send_json(HTTPStatus.OK, {"input_tokens": count})

    def _handle_anthropic_messages(self, payload: Mapping[str, Any]) -> None:
        from flagmega.serving.transport.anthropic_stream import _AnthropicStreamWriter

        model = str(payload.get("model") or "").strip()
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ServingRequestError("messages must be a non-empty list")
        tools = payload.get("tools")
        if tools is not None and not isinstance(tools, list):
            raise ServingRequestError("tools must be a list")
        chat_messages = anthropic_to_chat_messages(payload.get("system"), messages)
        options = _anthropic_to_ollama_options(payload)
        template_kwargs = _anthropic_template_kwargs(payload)
        stream = bool(payload.get("stream", False))
        msg_id = f"msg_{uuid.uuid4().hex[:20]}"
        fallback_model = self._anthropic_fallback_model()

        if not stream:
            result = self.manager.chat(
                model,
                chat_messages,
                tools=tools,
                template_kwargs=template_kwargs,
                options=options,
                fallback_model=fallback_model,
                tool_id_prefix="toolu_",
            )
            assert isinstance(result, CompletionOutput)
            parsed = ParsedAssistantOutput(
                content=result.text,
                thinking=result.thinking,
                tool_calls=result.tool_calls,
            )
            metrics = result.result.metrics
            self._send_json(
                HTTPStatus.OK,
                anthropic_message_response(
                    msg_id,
                    model or result.model,
                    parsed,
                    done_reason=result.done_reason,
                    input_tokens=metrics.prompt_tokens,
                    output_tokens=metrics.output_tokens,
                    cached_tokens=metrics.cached_tokens,
                ),
            )
            return

        writer = _AnthropicStreamWriter(self, msg_id=msg_id, model=model)
        try:
            result = self.manager.chat(
                model,
                chat_messages,
                tools=tools,
                template_kwargs=template_kwargs,
                options=options,
                on_delta=writer.emit_delta,
                fallback_model=fallback_model,
                tool_id_prefix="toolu_",
            )
            assert isinstance(result, CompletionOutput)
            writer.finish(result)
        except Exception as error:
            self._handle_error(error, stream_started=writer.started)
