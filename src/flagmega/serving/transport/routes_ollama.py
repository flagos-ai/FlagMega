# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Handle Ollama model management and generation requests."""

from __future__ import annotations

from collections.abc import Mapping
from http import HTTPStatus
from typing import Any

from flagmega.serving.lifecycle.manager import (
    ServingRequestError,
    utc_now_iso,
)
from flagmega.serving.transport.response_format import _ollama_chat_final, _ollama_generate_final


class OllamaRoutes:
    """Handle Ollama model management and generation requests."""

    def _handle_show(self, payload: Mapping[str, Any]) -> None:
        model = str(payload.get("model") or payload.get("name") or "").strip()
        if not model:
            raise ServingRequestError("model is required")
        self._send_json(HTTPStatus.OK, self.manager.show_model(model))

    def _handle_pull(self, payload: Mapping[str, Any]) -> None:
        model = str(payload.get("model") or payload.get("name") or "").strip()
        if not model:
            raise ServingRequestError("model is required")
        stream = bool(payload.get("stream", True))
        kwargs = {
            "name": payload.get("alias"),
            "hardware": payload.get("hardware"),
            "hub": payload.get("hub"),
            "revision": payload.get("revision"),
            "token": payload.get("token"),
            "checkpoint": payload.get("checkpoint"),
        }
        if not stream:
            record = self.manager.pull(model, **kwargs)
            self._send_json(HTTPStatus.OK, {
                "status": "success",
                "model": record.name,
                "target": record.target,
                "hardware": record.hardware,
                "variant": record.variant,
                "digest": record.digest,
            })
            return

        self._start_stream()

        def emit_progress(status: str, digest: str | None, total: int | None, completed: int | None) -> None:
            event: dict[str, Any] = {"status": status}
            if digest:
                event["digest"] = digest
            if total is not None:
                event["total"] = total
            if completed is not None:
                event["completed"] = completed
            self._write_ndjson(event)

        try:
            self.manager.pull(model, progress=emit_progress, **kwargs)
        except Exception as error:
            self._handle_error(error, stream_started=True)

    def _handle_generate(self, payload: Mapping[str, Any]) -> None:
        model = str(payload.get("model") or "").strip()
        if not model:
            raise ServingRequestError("model is required")
        prompt = payload.get("prompt", "")
        if not isinstance(prompt, str):
            raise ServingRequestError("prompt must be a string")
        stream = bool(payload.get("stream", True))
        system = payload.get("system")
        raw = bool(payload.get("raw", False))
        options = payload.get("options")
        keep_alive = payload.get("keep_alive")
        auto_pull = payload.get("auto_pull")

        if not stream:
            result = self.manager.generate(
                model, prompt, system=system, raw=raw, options=options,
                keep_alive=keep_alive, allow_auto_pull=auto_pull,
            )
            if isinstance(result, dict):
                self._send_json(HTTPStatus.OK, result)
                return
            self._send_json(HTTPStatus.OK, _ollama_generate_final(result, include_text=True))
            return

        stream_started = False

        def on_chunk(text: str) -> None:
            nonlocal stream_started
            if not stream_started:
                self._start_stream()
                stream_started = True
            self._write_ndjson({"model": model, "created_at": utc_now_iso(), "response": text, "done": False})

        try:
            result = self.manager.generate(
                model, prompt, system=system, raw=raw, options=options,
                keep_alive=keep_alive, on_chunk=on_chunk, allow_auto_pull=auto_pull,
            )
            if not stream_started:
                self._start_stream()
                stream_started = True
            if isinstance(result, dict):
                self._write_ndjson(result)
            else:
                self._write_ndjson(_ollama_generate_final(result, include_text=False))
        except Exception as error:
            self._handle_error(error, stream_started=stream_started)

    def _handle_chat(self, payload: Mapping[str, Any]) -> None:
        model = str(payload.get("model") or "").strip()
        if not model:
            raise ServingRequestError("model is required")
        messages = payload.get("messages", [])
        if not isinstance(messages, list):
            raise ServingRequestError("messages must be a list")
        tools = payload.get("tools")
        if tools is not None and not isinstance(tools, list):
            raise ServingRequestError("tools must be a list")
        template_kwargs = {"enable_thinking": payload["think"]} if isinstance(payload.get("think"), bool) else None
        stream = bool(payload.get("stream", True))
        options = payload.get("options")
        keep_alive = payload.get("keep_alive")
        auto_pull = payload.get("auto_pull")

        if not stream:
            result = self.manager.chat(
                model,
                messages,
                tools=tools,
                template_kwargs=template_kwargs,
                options=options,
                keep_alive=keep_alive,
                allow_auto_pull=auto_pull,
            )
            if isinstance(result, dict):
                self._send_json(HTTPStatus.OK, result)
                return
            self._send_json(HTTPStatus.OK, _ollama_chat_final(result, include_text=True))
            return

        stream_started = False

        def on_delta(kind: str, delta: str) -> None:
            nonlocal stream_started
            if not stream_started:
                self._start_stream()
                stream_started = True
            msg: dict[str, Any] = (
                {"role": "assistant", "content": "", "thinking": delta}
                if kind == "thinking"
                else {"role": "assistant", "content": delta}
            )
            self._write_ndjson({
                "model": model,
                "created_at": utc_now_iso(),
                "message": msg,
                "done": False,
            })

        try:
            result = self.manager.chat(
                model,
                messages,
                tools=tools,
                template_kwargs=template_kwargs,
                options=options,
                keep_alive=keep_alive,
                on_delta=on_delta,
                allow_auto_pull=auto_pull,
            )
            if not stream_started:
                self._start_stream()
                stream_started = True
            if isinstance(result, dict):
                self._write_ndjson(result)
            else:
                self._write_ndjson(_ollama_chat_final(result, include_text=False))
        except Exception as error:
            self._handle_error(error, stream_started=stream_started)
