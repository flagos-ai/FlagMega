# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Translate protocol requests into generation options and response data."""

from __future__ import annotations

from collections.abc import Mapping
from http import HTTPStatus
from typing import Any

from flagmega.serving.lifecycle.manager import (
    CompletionOutput,
    ModelNotFoundError,
    utc_now_iso,
)


def _format_error_payload(error: Exception, status: HTTPStatus, *, route: str) -> dict[str, Any]:
    """Format an OpenAI-compatible structured error payload for /v1/* endpoints."""
    message = str(error)
    lowered = message.lower()
    if isinstance(error, ModelNotFoundError):
        err_type, code, param = "invalid_request_error", "model_not_found", "model"
    elif "context capacity" in lowered or "context length" in lowered:
        err_type = "invalid_request_error"
        code = "context_length_exceeded"
        param = "prompt" if route.endswith("/completions") and "/chat/" not in route else "messages"
    elif status == HTTPStatus.BAD_REQUEST:
        err_type, code, param = "invalid_request_error", "invalid_request", None
    else:
        err_type, code, param = "server_error", "internal_error", None
    return {
        "error": {
            "message": message,
            "type": err_type,
            "param": param,
            "code": code,
        }
    }

def _ollama_generate_final(output: CompletionOutput, *, include_text: bool) -> dict[str, Any]:
    return {
        "model": output.model,
        "created_at": utc_now_iso(),
        "response": output.text if include_text else "",
        "context": list(output.context),
        **output.ollama_metrics(),
    }

def _ollama_chat_final(output: CompletionOutput, *, include_text: bool) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": output.text if include_text else ""}
    if include_text and output.thinking:
        message["thinking"] = output.thinking
    if output.tool_calls:
        message["tool_calls"] = [call.to_ollama() for call in output.tool_calls]
    return {
        "model": output.model,
        "created_at": utc_now_iso(),
        "message": message,
        **output.ollama_metrics(),
    }

def _openai_to_ollama_options(payload: Mapping[str, Any]) -> dict[str, Any]:
    options: dict[str, Any] = {}
    for src, dst in (
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("top_k", "top_k"),
        ("seed", "seed"),
        ("max_tokens", "num_predict"),
        ("max_completion_tokens", "num_predict"),
        ("stop", "stop"),
    ):
        if payload.get(src) is not None:
            options[dst] = payload[src]
    return options

def _anthropic_to_ollama_options(payload: Mapping[str, Any]) -> dict[str, Any]:
    options: dict[str, Any] = {"num_predict": int(payload.get("max_tokens") or 4096)}
    for src, dst in (
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("top_k", "top_k"),
        ("stop_sequences", "stop"),
    ):
        if payload.get(src) is not None:
            options[dst] = payload[src]
    return options

def _anthropic_template_kwargs(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    thinking = payload.get("thinking")
    if isinstance(thinking, Mapping):
        ttype = str(thinking.get("type") or "").casefold()
        if ttype == "disabled":
            return {"enable_thinking": False}
        if ttype == "enabled":
            return {"enable_thinking": True}
    return None

def _openai_finish_reason(output: CompletionOutput) -> str:
    if output.tool_calls:
        return "tool_calls"
    return "stop" if output.done_reason in {"eos", "stop"} else output.done_reason

def _openai_chat_response(req_id: str, created: int, output: CompletionOutput) -> dict[str, Any]:
    finish = _openai_finish_reason(output)
    metrics = output.result.metrics
    message: dict[str, Any] = {
        "role": "assistant",
        "content": output.text if (output.text or not output.tool_calls) else None,
    }
    if output.thinking:
        message["reasoning_content"] = output.thinking
    if output.tool_calls:
        message["tool_calls"] = [call.to_openai() for call in output.tool_calls]
    return {
        "id": req_id,
        "object": "chat.completion",
        "created": created,
        "model": output.model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish,
        }],
        "usage": {
            "prompt_tokens": metrics.prompt_tokens,
            "completion_tokens": metrics.output_tokens,
            "total_tokens": metrics.prompt_tokens + metrics.output_tokens,
        },
    }
