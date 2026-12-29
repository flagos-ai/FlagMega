# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared streaming/batch state machine for thinking, visible text, and tool calls."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from flagmega.serving.core import tool_scanner as _scanner_mod
from flagmega.serving.core.tool_scanner import (
    _CONTROL_TOKENS,
    _THINK_CLOSE,
    _THINK_OPEN,
    _TOOL_CLOSE,
    _TOOL_OPEN,
    _TOOL_SCAN_OVERLAP,
    _TOOL_TAGS,
    _XML_BETWEEN_TAGS,
    _XML_PARAM_TAGS,
    _ToolChunkScanner,
    _trailing_tag_prefix_len,
)
from flagmega.serving.core.tool_schema import (
    ParsedAssistantOutput,
    ParsedToolCall,
    _build_tool_param_schemas,
    _is_relaxed_json_tool_call,
    _parse_single_tool_call,
)


class StreamingOutputSplitter:
    """Shared state machine splitting raw model text into thinking, text, and tool calls."""

    _THINKING_TAGS = (_THINK_CLOSE, _TOOL_OPEN, *_CONTROL_TOKENS)
    _TOOL_TAGS = _TOOL_TAGS
    _XML_BETWEEN_TAGS = _XML_BETWEEN_TAGS
    _XML_PARAM_TAGS = _XML_PARAM_TAGS
    _TOOL_SCAN_OVERLAP = _TOOL_SCAN_OVERLAP
    _TEXT_TAGS = (_THINK_OPEN, _TOOL_OPEN, *_CONTROL_TOKENS)

    def __init__(
        self,
        emit: Callable[[str, str], None],
        *,
        starts_in_thinking: bool = False,
        id_prefix: str = "toolu_",
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        self._emit = emit
        self._id_prefix = id_prefix
        self._param_schemas = _build_tool_param_schemas(tools)
        self._state = "thinking" if starts_in_thinking else "text"
        self._strip_leading_think = bool(starts_in_thinking)
        self._buf = ""
        self._scanner = _ToolChunkScanner()
        # Buffered segments after a candidate <tool_call>...</tool_call> inside a thinking
        # block, held until </think> (keep verbatim as thinking) or output end (recover tools).
        self._pending: list[tuple[str, str, ParsedToolCall | None]] = []
        self._thinking_blocks: list[list[str]] = [[]]
        self._visible_parts: list[str] = []
        self._tool_calls: list[ParsedToolCall] = []

    @property
    def tool_calls(self) -> tuple[ParsedToolCall, ...]:
        return tuple(self._tool_calls)

    def parsed(self) -> ParsedAssistantOutput:
        """Return the structured batch representation matching emitted stream deltas."""
        thinking = "\n".join(
            part for block in self._thinking_blocks if (part := "".join(block).strip())
        )
        visible = "".join(self._visible_parts).strip()
        return ParsedAssistantOutput(
            content=visible,
            thinking=thinking,
            tool_calls=tuple(self._tool_calls),
        )

    def feed(self, chunk: str) -> None:
        if not chunk or self._state == "done":
            return
        self._buf += chunk
        self._drain(final=False)

    def finish(self) -> None:
        self._drain(final=True)

    def _record_emit(self, kind: str, delta: str) -> None:
        if not delta:
            return
        if kind == "thinking":
            self._thinking_blocks[-1].append(delta)
        else:
            self._visible_parts.append(delta)
        self._emit(kind, delta)

    def _emit_thinking(self, text: str) -> None:
        if not text:
            return
        if self._pending:
            self._pending.append(("raw", text, None))
        else:
            self._record_emit("thinking", text)

    def _flush_pending_as_thinking(self) -> None:
        if not self._pending:
            return
        pending = self._pending
        self._pending = []
        for _, raw, _ in pending:
            if raw:
                self._record_emit("thinking", raw)

    def _resolve_pending_at_end(self) -> bool:
        if not self._pending:
            return False
        has_tool = any(kind == "tool" and call is not None for kind, _, call in self._pending)
        pending = self._pending
        self._pending = []
        if not has_tool:
            for _, raw, _ in pending:
                if raw:
                    self._record_emit("thinking", raw)
            return False
        for kind, raw, call in pending:
            if kind == "tool" and call is not None:
                self._tool_calls.append(call)
            elif raw:
                self._record_emit("thinking", raw)
        return True

    def _close_thinking(self) -> None:
        self._flush_pending_as_thinking()
        self._state = "text"
        if self._thinking_blocks[-1]:
            self._thinking_blocks.append([])

    def _drain_thinking(self, *, final: bool) -> bool:
        if self._strip_leading_think:
            if self._buf.startswith(_THINK_OPEN):
                self._buf = self._buf[len(_THINK_OPEN):]
                self._strip_leading_think = False
                return True
            if not final and _THINK_OPEN.startswith(self._buf):
                return False
            self._strip_leading_think = False

        tags = self._THINKING_TAGS
        match = _scanner_mod._find_first_tag(self._buf, tags)
        if match is not None:
            pos, tag = match
            if pos > 0:
                self._emit_thinking(self._buf[:pos])
            if tag == _THINK_CLOSE:
                self._buf = self._buf[pos + len(_THINK_CLOSE):]
                self._close_thinking()
                return True
            if tag == _TOOL_OPEN:
                self._buf = self._buf[pos + len(_TOOL_OPEN):]
                self._scanner.reset()
                self._state = "thinking_tool"
                return True
            self._resolve_pending_at_end()
            self._buf = ""
            self._state = "done"
            return False
        if final:
            self._emit_thinking(self._buf)
            self._resolve_pending_at_end()
            self._buf = ""
            self._state = "done"
            return False
        hold = _trailing_tag_prefix_len(self._buf, tags)
        safe = len(self._buf) - hold
        if safe > 0:
            self._emit_thinking(self._buf[:safe])
            self._buf = self._buf[safe:]
        return False

    def _drain_thinking_tool(self, *, final: bool) -> bool:
        chunk = self._buf
        self._buf = ""
        status, hit = self._scanner.process(chunk)
        if status == "invalid":
            full = "".join(self._scanner.chunks) + chunk
            self._scanner.reset()
            self._emit_thinking(_TOOL_OPEN)
            self._buf = full
            self._state = "thinking"
            return True

        if hit is not None:
            body, tag, remainder = hit
            self._scanner.reset()
            if tag == _TOOL_CLOSE:
                parsed = _parse_single_tool_call(
                    body, id_prefix=self._id_prefix, param_schemas=self._param_schemas,
                )
                if parsed is not None:
                    self._pending.append(("tool", _TOOL_OPEN + body + _TOOL_CLOSE, parsed))
                    self._buf = remainder
                    self._state = "thinking"
                    return True
                if _is_relaxed_json_tool_call(body):
                    self._emit_thinking(_TOOL_OPEN + body + _TOOL_CLOSE)
                    self._buf = remainder
                    self._state = "thinking"
                    return True
                close_think = body.find(_THINK_CLOSE)
                inner_tool = body.find(_TOOL_OPEN)
                if inner_tool != -1 and (close_think == -1 or inner_tool < close_think):
                    self._emit_thinking(_TOOL_OPEN + body[:inner_tool])
                    self._buf = body[inner_tool:] + _TOOL_CLOSE + remainder
                    self._state = "thinking"
                    return True
                if close_think != -1:
                    self._emit_thinking(_TOOL_OPEN + body[:close_think])
                    self._close_thinking()
                    self._buf = body[close_think + len(_THINK_CLOSE):] + _TOOL_CLOSE + remainder
                    return True
                self._emit_thinking(_TOOL_OPEN + body + _TOOL_CLOSE)
                self._buf = remainder
                self._state = "thinking"
                return True
            return self._finish_unclosed_thinking_tool(body, tag + remainder)

        if final:
            body = "".join(self._scanner.chunks)
            self._scanner.reset()
            return self._finish_unclosed_thinking_tool(body, "")
        return False

    def _finish_unclosed_thinking_tool(self, body: str, tail: str) -> bool:
        close_think = body.find(_THINK_CLOSE)
        if close_think != -1:
            self._emit_thinking(_TOOL_OPEN + body[:close_think])
            self._close_thinking()
            self._buf = body[close_think + len(_THINK_CLOSE):] + tail
            return True
        recovered = self._resolve_pending_at_end()
        if not recovered:
            self._emit_thinking(_TOOL_OPEN + body)
        self._buf = ""
        self._state = "done"
        return False

    def _drain_tool(self, *, final: bool) -> bool:
        chunk = self._buf
        self._buf = ""
        status, hit = self._scanner.process(chunk)
        if status == "invalid":
            full = "".join(self._scanner.chunks) + chunk
            self._scanner.reset()
            self._record_emit("text", _TOOL_OPEN)
            self._buf = full
            self._state = "text"
            return True

        if hit is not None:
            body, tag, remainder = hit
            confirmed = self._scanner.opener_confirmed
            self._scanner.reset()
            if tag == _TOOL_CLOSE:
                self._state = "text"
                parsed = _parse_single_tool_call(
                    body, id_prefix=self._id_prefix, param_schemas=self._param_schemas,
                )
                if parsed is not None:
                    self._tool_calls.append(parsed)
                    self._buf = remainder
                else:
                    inner_tool = body.find(_TOOL_OPEN)
                    if inner_tool != -1:
                        self._record_emit("text", _TOOL_OPEN + body[:inner_tool])
                        self._buf = body[inner_tool:] + _TOOL_CLOSE + remainder
                    else:
                        self._record_emit("text", _TOOL_OPEN + body + _TOOL_CLOSE)
                        self._buf = remainder
                return True
            if not confirmed:
                self._record_emit("text", _TOOL_OPEN + body)
            self._buf = ""
            self._state = "done"
            return False
        if final:
            body = "".join(self._scanner.chunks)
            confirmed = self._scanner.opener_confirmed
            self._scanner.reset()
            if not confirmed:
                self._record_emit("text", _TOOL_OPEN + body)
            self._buf = ""
            self._state = "done"
            return False
        return False

    def _drain_text(self, *, final: bool) -> bool:
        match = _scanner_mod._find_first_tag(self._buf, self._TEXT_TAGS)
        if match is not None:
            pos, tag = match
            if pos > 0:
                self._record_emit("text", self._buf[:pos])
            if tag == _THINK_OPEN:
                self._buf = self._buf[pos + len(_THINK_OPEN):]
                self._state = "thinking"
                return True
            if tag == _TOOL_OPEN:
                self._buf = self._buf[pos + len(_TOOL_OPEN):]
                self._scanner.reset()
                self._state = "tool"
                return True
            self._buf = ""
            self._state = "done"
            return False
        if final:
            self._record_emit("text", self._buf)
            self._buf = ""
            self._state = "done"
            return False
        hold = _trailing_tag_prefix_len(self._buf, self._TEXT_TAGS)
        safe = len(self._buf) - hold
        if safe > 0:
            self._record_emit("text", self._buf[:safe])
            self._buf = self._buf[safe:]
        return False

    def _drain(self, *, final: bool) -> None:
        while self._buf or (final and (self._state in {"thinking_tool", "tool"} or bool(self._pending))):
            if self._state == "done":
                self._buf = ""
                return
            if self._state == "thinking":
                if not self._drain_thinking(final=final):
                    return
            elif self._state == "thinking_tool":
                if not self._drain_thinking_tool(final=final):
                    return
            elif self._state == "tool":
                if not self._drain_tool(final=final):
                    return
            elif not self._drain_text(final=final):
                return
