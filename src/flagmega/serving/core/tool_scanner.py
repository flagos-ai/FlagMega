# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Incremental O(N) XML/JSON tool-call chunk scanner and tag helpers."""

from __future__ import annotations

from collections.abc import Sequence

_CONTROL_TOKENS = ("<|im_end|>", "<|im_start|>", "<|endoftext|>", "<|eot_id|>")
_XML_FN_PREFIX = "<function="
_XML_FN_CLOSE = "</function>"
_XML_PARAM_PREFIX = "<parameter="
_XML_PARAM_CLOSE = "</parameter>"
_JSON_WHITESPACE = " \t\r\n"
_JSON_DIGITS = "0123456789"
_JSON_NUM_CONT = ".eE+"
_JSON_BAREWORDS = ("true", "false", "null", "NaN", "Infinity")

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_TOOL_OPEN = "<tool_call>"
_TOOL_CLOSE = "</tool_call>"

_TOOL_TAGS = (_TOOL_CLOSE, *_CONTROL_TOKENS)
_XML_BETWEEN_TAGS = (_XML_PARAM_PREFIX, _XML_FN_CLOSE, *_CONTROL_TOKENS)
_XML_PARAM_TAGS = (_XML_PARAM_CLOSE, *_CONTROL_TOKENS)
_TOOL_SCAN_OVERLAP = max(len(tag) for tag in (*_TOOL_TAGS, _XML_PARAM_CLOSE)) - 1


def _trailing_tag_prefix_len(text: str, tags: Sequence[str]) -> int:
    hold = 0
    for tag in tags:
        max_len = min(len(text), len(tag) - 1)
        for length in range(max_len, 0, -1):
            if text.endswith(tag[:length]):
                hold = max(hold, length)
                break
    return hold


def _find_first_tag(text: str, tags: Sequence[str]) -> tuple[int, str] | None:
    found: tuple[int, str] | None = None
    for tag in tags:
        pos = text.find(tag)
        if pos != -1 and (found is None or pos < found[0]):
            found = (pos, tag)
    return found


def _scan_json_string_states(
    chunk: str,
    *,
    in_string: bool,
    escape: bool,
) -> list[bool]:
    """Return whether each character of ``chunk`` starts inside a JSON string literal."""
    states: list[bool] = []
    for ch in chunk:
        states.append(in_string)
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
    return states


def _find_first_json_delimiter(
    window: str,
    window_in_string: Sequence[bool],
) -> tuple[int, str] | None:
    """Find the first control token or ``</tool_call>`` outside a JSON string in one pass."""
    ctrl = _find_first_tag(window, _CONTROL_TOKENS)
    limit = ctrl[0] if ctrl is not None else len(window)
    offset = 0
    while offset < limit:
        pos = window.find(_TOOL_CLOSE, offset, limit)
        if pos == -1:
            break
        if not window_in_string[pos]:
            return pos, _TOOL_CLOSE
        offset = pos + len(_TOOL_CLOSE)
    return ctrl


class _ToolChunkScanner:
    """Stateful O(N) incremental scanner for XML and JSON tool-call bodies."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.chunks: list[str] = []
        self._tail = ""
        self._tail_in_string: list[bool] = []
        self._kind: str | None = None
        self.opener_confirmed = False
        self._xml_phase = ""
        self._xml_tag_buf = ""
        self._xml_name_len = 0
        self._xml_param_tail = ""
        self._json_phase = ""
        self._json_depth = 0
        self._json_bracket_depth = 0
        self._json_in_string = False
        self._json_escape = False
        self._json_in_number = False
        self._json_word = ""
        self._json_tag_buf = ""

    def _advance_xml_name_char(self, ch: str, *, forbid_slash: bool) -> str:
        if ch == ">":
            if self._xml_name_len == 0:
                return "invalid"
            self._xml_phase = "between_params" if forbid_slash else "in_param"
            self._xml_param_tail = ""
            return "ok"
        if ch == "<":
            self._xml_phase = "ctrl_only"
            self._xml_tag_buf = "<"
            return "ok"
        if ch.isspace() or (forbid_slash and ch == "/"):
            return "invalid"
        self._xml_name_len += 1
        return "ok"

    def _advance_xml_tag_char(self, ch: str) -> str:
        phase = self._xml_phase
        if phase == "fn_open":
            if not self._xml_tag_buf and ch.isspace():
                return "ok"
            self._xml_tag_buf += ch
            if self._xml_tag_buf == _XML_FN_PREFIX:
                self.opener_confirmed = True
                self._xml_tag_buf = ""
                self._xml_name_len = 0
                self._xml_phase = "fn_name"
                return "ok"
            return "ok" if _XML_FN_PREFIX.startswith(self._xml_tag_buf) else "invalid"
        if phase == "fn_name":
            return self._advance_xml_name_char(ch, forbid_slash=True)
        if phase == "param_name":
            return self._advance_xml_name_char(ch, forbid_slash=False)
        if phase == "between_params":
            if not self._xml_tag_buf and ch.isspace():
                return "ok"
            self._xml_tag_buf += ch
            if self._xml_tag_buf == _XML_PARAM_PREFIX:
                self._xml_tag_buf = ""
                self._xml_name_len = 0
                self._xml_phase = "param_name"
                return "ok"
            if self._xml_tag_buf == _XML_FN_CLOSE:
                self._xml_tag_buf = ""
                self._xml_phase = "after_fn"
                return "ok"
            if self._xml_tag_buf in _CONTROL_TOKENS:
                return "hit"
            return "ok" if any(t.startswith(self._xml_tag_buf) for t in _XML_BETWEEN_TAGS) else "invalid"
        if phase == "after_fn":
            if not self._xml_tag_buf and ch.isspace():
                return "ok"
            self._xml_tag_buf += ch
            if self._xml_tag_buf in _TOOL_TAGS:
                return "hit"
            return "ok" if any(t.startswith(self._xml_tag_buf) for t in _TOOL_TAGS) else "invalid"
        self._xml_tag_buf += ch
        if self._xml_tag_buf in _CONTROL_TOKENS:
            return "hit"
        return "ok" if any(t.startswith(self._xml_tag_buf) for t in _CONTROL_TOKENS) else "invalid"

    def _scan_xml_param_body(
        self,
        chunk: str,
        cursor: int,
        ctrl_state: list[tuple[int, str] | None],
    ) -> tuple[str, int, tuple[str, str, str] | None]:
        """Scan XML parameter body in O(N) for ``</parameter>`` or control tokens, ignoring ``</tool_call>``."""
        if cursor == 0:
            tail_len = len(self._xml_param_tail)
            window = self._xml_param_tail + chunk
            match = _find_first_tag(window, _XML_PARAM_TAGS)
            if match is None:
                self._xml_param_tail = window[-_TOOL_SCAN_OVERLAP:]
                return "pending", len(chunk), None
            pos, tag = match
            if tag != _XML_PARAM_CLOSE:
                full = "".join(self.chunks) + chunk
                abs_pos = len(full) - len(window) + pos
                return "hit", len(chunk), (full[:abs_pos], tag, full[abs_pos + len(tag):])
            self._xml_param_tail = ""
            self._xml_phase = "between_params"
            return "continue", pos + len(_XML_PARAM_CLOSE) - tail_len, None
        if not ctrl_state:
            ctrl_state.append(_find_first_tag(chunk, _CONTROL_TOKENS))
        ctrl = ctrl_state[0]
        limit = ctrl[0] if (ctrl is not None and ctrl[0] >= cursor) else len(chunk)
        ppos = chunk.find(_XML_PARAM_CLOSE, cursor, limit)
        if ppos != -1:
            self._xml_param_tail = ""
            self._xml_phase = "between_params"
            return "continue", ppos + len(_XML_PARAM_CLOSE), None
        if ctrl is not None and ctrl[0] >= cursor:
            full = "".join(self.chunks) + chunk
            abs_pos = len(full) - len(chunk) + ctrl[0]
            return "hit", len(chunk), (full[:abs_pos], ctrl[1], full[abs_pos + len(ctrl[1]):])
        self._xml_param_tail = chunk[cursor:][-_TOOL_SCAN_OVERLAP:]
        return "pending", len(chunk), None

    def _process_xml_chunk(self, chunk: str) -> tuple[str, tuple[str, str, str] | None]:
        cursor = 0
        chunk_len = len(chunk)
        ctrl_state: list[tuple[int, str] | None] = []
        while cursor < chunk_len:
            if self._xml_phase == "in_param":
                step, cursor, hit = self._scan_xml_param_body(chunk, cursor, ctrl_state)
                if step == "hit":
                    return "hit", hit
                if step == "pending":
                    break
                continue
            step = self._advance_xml_tag_char(chunk[cursor])
            if step == "invalid":
                return "invalid", None
            if step == "hit":
                tag = self._xml_tag_buf
                full = "".join(self.chunks) + chunk
                abs_end = len(full) - chunk_len + cursor + 1
                abs_start = abs_end - len(tag)
                return "hit", (full[:abs_start], tag, full[abs_end:])
            cursor += 1
        self.chunks.append(chunk)
        return "pending", None

    def _advance_json_string_char(self, ch: str) -> bool:
        if ord(ch) < 0x20:
            return False
        if self._json_escape:
            self._json_escape = False
        elif ch == "\\":
            self._json_escape = True
        elif ch == '"':
            self._json_in_string = False
        return True

    def _advance_json_punctuation(self, ch: str) -> bool:
        self._json_in_number = False
        if ch == "{":
            self._json_depth += 1
        elif ch == "}":
            self._json_depth -= 1
            if self._json_depth == 0:
                if self._json_bracket_depth != 0:
                    return False
                self._json_phase = "after_root"
        elif ch == "[":
            self._json_bracket_depth += 1
        elif ch == "]":
            if self._json_bracket_depth == 0:
                return False
            self._json_bracket_depth -= 1
        return True

    def _advance_json_confirmed_char(self, ch: str) -> bool:
        if self._json_in_string:
            return self._advance_json_string_char(ch)
        if self._json_word:
            if ch.isalpha():
                self._json_word += ch
                return any(w.startswith(self._json_word) for w in _JSON_BAREWORDS)
            if self._json_word not in _JSON_BAREWORDS:
                return False
            self._json_word = ""
        if ch in _JSON_WHITESPACE:
            self._json_in_number = False
            return True
        if ch == '"':
            if self._json_in_number:
                return False
            self._json_in_string = True
            return True
        if ch in "{}[]:,":
            return self._advance_json_punctuation(ch)
        if ch == "-" or ch in _JSON_DIGITS:
            self._json_in_number = True
            return True
        if ch in _JSON_NUM_CONT:
            return self._json_in_number
        if ch.isalpha():
            if self._json_in_number and ch != "I":
                return False
            self._json_in_number = False
            self._json_word = ch
            return any(w.startswith(ch) for w in _JSON_BAREWORDS)
        return False

    def _advance_json_char(self, ch: str) -> bool:
        phase = self._json_phase
        if not self._json_in_string and (
            self._json_tag_buf or (phase != "leading_lbrace" and ch == "<")
        ):
            self._json_tag_buf += ch
            return any(tag.startswith(self._json_tag_buf) for tag in _TOOL_TAGS)
        if phase == "confirmed":
            return self._advance_json_confirmed_char(ch)
        if phase == "after_root":
            return ch.isspace()
        if phase == "first_key":
            if not self._advance_json_string_char(ch):
                return False
            if not self._json_in_string:
                self._json_phase = "after_first_key"
            return True
        if phase == "leading_lbrace":
            if ch == "{":
                self._json_phase = "after_lbrace"
                self._json_depth = 1
                return True
            return ch.isspace()
        if ch in _JSON_WHITESPACE:
            return True
        if phase == "after_lbrace" and ch == '"':
            self._json_in_string = True
            self._json_phase = "first_key"
            return True
        if phase == "after_first_key" and ch == ":":
            self._json_phase = "confirmed"
            self.opener_confirmed = True
            return True
        return False

    def _process_json_chunk(self, chunk: str) -> tuple[str, tuple[str, str, str] | None]:
        char_in_string = _scan_json_string_states(
            chunk, in_string=self._json_in_string, escape=self._json_escape,
        )
        window = self._tail + chunk
        window_in_string = self._tail_in_string + char_in_string
        match = _find_first_json_delimiter(window, window_in_string)
        valid_len = len(chunk) if match is None else max(0, match[0] - len(self._tail))
        for ch in chunk[:valid_len]:
            if not self._advance_json_char(ch):
                return "invalid", None
        if match is not None:
            pos, tag = match
            overlap_in_tail = max(0, len(self._tail) - pos)
            if not self._json_in_string and len(self._json_tag_buf) != overlap_in_tail:
                return "invalid", None
            full = "".join(self.chunks) + chunk
            abs_pos = len(full) - len(window) + pos
            return "hit", (full[:abs_pos], tag, full[abs_pos + len(tag):])
        self.chunks.append(chunk)
        self._tail = window[-_TOOL_SCAN_OVERLAP:]
        self._tail_in_string = window_in_string[-_TOOL_SCAN_OVERLAP:]
        return "pending", None

    def process(self, chunk: str) -> tuple[str, tuple[str, str, str] | None]:
        """Validate tool-call opener/syntax and scan for delimiters in bounded memory."""
        if not chunk:
            return "pending", None
        if self._kind is None:
            stripped = chunk.lstrip()
            if not stripped:
                self.chunks.append(chunk)
                self._tail = (self._tail + chunk)[-_TOOL_SCAN_OVERLAP:]
                return "pending", None
            first = stripped[0]
            if first == "{":
                self._kind = "json"
                self._json_phase = "leading_lbrace"
                self._tail_in_string = [False] * len(self._tail)
            elif first == "<":
                self._kind = "xml"
                self._xml_phase = "fn_open"
            else:
                return "invalid", None
        if self._kind == "json":
            return self._process_json_chunk(chunk)
        return self._process_xml_chunk(chunk)
