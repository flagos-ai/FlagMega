# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ollama-compatible HTTP API server and `flagmega serve` CLI entry point."""

from __future__ import annotations

import json
import os
import urllib.parse
from collections.abc import Mapping
from contextlib import suppress
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from flagmega._version import __version__
from flagmega.cli_schema import CLI_SCHEMA as CLI_SCHEMA
from flagmega.serving.core.protocol import strict_json_loads
from flagmega.serving.lifecycle.manager import (
    ModelManager,
    ModelNotFoundError,
    ServingRequestError,
)
from flagmega.serving.transport.response_format import _format_error_payload
from flagmega.serving.transport.routes_anthropic import AnthropicRoutes
from flagmega.serving.transport.routes_ollama import OllamaRoutes
from flagmega.serving.transport.routes_openai import OpenAIRoutes
from flagmega.serving.transport.server_cli import add_serve_subparser as add_serve_subparser
from flagmega.serving.transport.server_cli import run_serve_command as run_serve_command

DEFAULT_HOST = "127.0.0.1"

DEFAULT_PORT = 11434

def _default_host_port() -> tuple[str, int]:
    raw = os.environ.get("FLAGMEGA_SERVE_HOST") or os.environ.get("OLLAMA_HOST")
    env_port = os.environ.get("FLAGMEGA_SERVE_PORT")
    host = DEFAULT_HOST
    port = DEFAULT_PORT
    if raw:
        candidate = raw if "://" in raw else f"http://{raw}"
        parsed = urllib.parse.urlsplit(candidate)
        if parsed.hostname:
            host = parsed.hostname
        if parsed.port:
            port = parsed.port
    if env_port:
        with suppress(ValueError):
            port = int(env_port)
    return host, port

class OllamaServer(ThreadingHTTPServer):
    """Threaded HTTP server carrying a shared ModelManager instance."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        manager: ModelManager,
        *,
        default_model: str | None = None,
    ) -> None:
        self.manager = manager
        self.default_model = default_model
        super().__init__(server_address, _OllamaRequestHandler)

class _OllamaRequestHandler(OllamaRoutes, OpenAIRoutes, AnthropicRoutes, BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    @property
    def manager(self) -> ModelManager:
        return self.server.manager  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if os.environ.get("FLAGMEGA_SERVE_QUIET") == "1":
            return
        super().log_message(format, *args)

    def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
        body = (json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def _send_text(self, status: int, text: str) -> None:
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def _start_stream(self, content_type: str = "application/x-ndjson") -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

    def _write_ndjson(self, payload: Mapping[str, Any]) -> None:
        line = (json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        self.wfile.write(line)
        self.wfile.flush()

    def _write_sse(self, data: str | Mapping[str, Any]) -> None:
        serialized = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, allow_nan=False)
        self.wfile.write(f"data: {serialized}\n\n".encode())
        self.wfile.flush()

    def _write_sse_event(self, event: str, data: Mapping[str, Any]) -> None:
        serialized = json.dumps(data, ensure_ascii=False, allow_nan=False)
        self.wfile.write(f"event: {event}\ndata: {serialized}\n\n".encode())
        self.wfile.flush()

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return {}
        try:
            length = int(raw_len)
        except ValueError as error:
            raise ServingRequestError("Invalid Content-Length header.") from error
        if length <= 0:
            return {}
        body = self.rfile.read(length)
        try:
            parsed = strict_json_loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as error:
            raise ServingRequestError(f"Invalid JSON request body: {error}") from error
        if not isinstance(parsed, dict):
            raise ServingRequestError("Request body must be a JSON object.")
        return parsed

    def _handle_error(self, error: Exception, *, stream_started: bool = False) -> None:
        from flagmega.serving.transport.anthropic_stream import _format_anthropic_error

        if isinstance(error, ModelNotFoundError):
            status = HTTPStatus.NOT_FOUND
        elif isinstance(error, (ServingRequestError, ValueError)):
            status = HTTPStatus.BAD_REQUEST
        else:
            status = HTTPStatus.INTERNAL_SERVER_ERROR
        route = self._route_path()
        is_anthropic = route.startswith("/v1/messages")
        is_openai = route.startswith("/v1/") and not is_anthropic
        if is_anthropic:
            payload = _format_anthropic_error(error, status)
        elif is_openai:
            payload = _format_error_payload(error, status, route=route)
        else:
            payload = {"error": str(error)}
        if stream_started:
            with suppress(OSError):
                if is_anthropic:
                    self._write_sse_event("error", payload)
                elif is_openai:
                    self._write_sse(payload)
                else:
                    self._write_ndjson(payload)
            return
        self._send_json(status, payload)

    def _route_path(self) -> str:
        return urllib.parse.urlsplit(self.path).path.rstrip("/") or "/"

    def do_HEAD(self) -> None:  # noqa: N802
        if self._route_path() in {"/", "/api/version", "/api/tags", "/api/ps", "/api/hardware"}:
            self.send_response(HTTPStatus.OK)
            self.send_header("Connection", "close")
            self.end_headers()
            return
        self.send_response(HTTPStatus.NOT_FOUND)
        self.send_header("Connection", "close")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = self._route_path()
        try:
            if path == "/":
                self._send_text(HTTPStatus.OK, "FlagMega is running")
            elif path == "/api/version":
                self._send_json(HTTPStatus.OK, {"version": __version__})
            elif path == "/api/hardware":
                self._send_json(HTTPStatus.OK, self.manager.config.hardware.to_dict())
            elif path == "/api/tags":
                self._send_json(HTTPStatus.OK, {"models": self.manager.list_tags()})
            elif path == "/api/ps":
                self._send_json(HTTPStatus.OK, {"models": self.manager.list_running()})
            elif path == "/v1/models":
                self._handle_openai_models()
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown endpoint {path!r}"})
        except Exception as error:
            self._handle_error(error)

    def do_DELETE(self) -> None:  # noqa: N802
        path = self._route_path()
        try:
            if path == "/api/delete":
                payload = self._read_json_body()
                model = str(payload.get("model") or payload.get("name") or "").strip()
                if not model:
                    raise ServingRequestError("model is required")
                self.manager.delete(model)
                self._send_json(HTTPStatus.OK, {"status": "deleted", "model": model})
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown endpoint {path!r}"})
        except Exception as error:
            self._handle_error(error)

    def do_POST(self) -> None:  # noqa: N802
        path = self._route_path()
        handlers = {
            "/api/show": self._handle_show,
            "/api/pull": self._handle_pull,
            "/api/generate": self._handle_generate,
            "/api/chat": self._handle_chat,
            "/v1/chat/completions": self._handle_openai_chat,
            "/v1/completions": self._handle_openai_completions,
            "/v1/messages": self._handle_anthropic_messages,
            "/v1/messages/count_tokens": self._handle_anthropic_count_tokens,
        }
        handler = handlers.get(path)
        if handler is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown endpoint {path!r}"})
            return
        try:
            handler(self._read_json_body())
        except Exception as error:
            self._handle_error(error)


__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "OllamaServer",
    "add_serve_subparser",
    "run_serve_command",
]
