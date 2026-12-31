# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Parse structural layout and target facts from textual Triton GPU IR."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from flagmega.errors import ArtifactError

TARGET_RE = re.compile(r'"?ttg\.target"?\s*=\s*"([^"]+)"')
WARPS_RE = re.compile(r'"ttg\.num-warps"\s*=\s*(\d+)')


def triton_target(target: str) -> str | None:
    """Map an artifact target name onto the Triton backend target string."""

    family, _, arch = target.partition("-")
    if family == "nvidia" and arch.startswith("sm") and arch[2:].isdigit():
        return f"cuda:{arch[2:]}"
    if family == "amd" and arch.startswith("gfx"):
        return f"hip:{arch}"
    if family == "ascend":
        return "npu"
    return None


def supports_ttgir(target: str) -> bool:
    """Whether this target uses Triton GPU IR for its compiled kernels."""

    return triton_target(target) != "npu"


@dataclass(frozen=True)
class ConvertLayoutOp:
    """One ``ttg.convert_layout`` operation in a pinned TTGIR dump."""

    in_layout: str
    out_layout: str
    line: int

    def to_data(self) -> dict[str, Any]:
        return {"from": self.in_layout, "to": self.out_layout, "line": self.line}


def _balanced(text: str, start: int, opener: str, closer: str) -> int:
    """Return the index just past the closer matching ``text[start]``."""

    depth = 0
    index = start
    while index < len(text):
        char = text[index]
        if char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                return index + 1
        index += 1
    raise ArtifactError(
        f"TTGIR contains an unbalanced {opener!r} at offset {start}; the dump is truncated."
    )


def _tensor_layout(type_text: str) -> str:
    """Return the layout suffix of a ``tensor<shape x dtype, layout>`` type."""

    inner = type_text[len("tensor<"):-1]
    depth = 0
    last_comma = -1
    for index, char in enumerate(inner):
        if char in "<{([":
            depth += 1
        elif char in ">})]":
            depth -= 1
        elif char == "," and depth == 0:
            last_comma = index
    layout = inner[last_comma + 1:] if last_comma >= 0 else ""
    return " ".join(layout.split())


def parse_convert_layouts(text: str) -> tuple[ConvertLayoutOp, ...]:
    """Parse every ``ttg.convert_layout`` of one TTGIR module, in source order.

    Layout attributes nest angle brackets and may span lines, so the types are
    read with balanced-bracket scanning instead of a regular expression.
    """

    ops: list[ConvertLayoutOp] = []
    position = 0
    marker = "ttg.convert_layout"
    while True:
        index = text.find(marker, position)
        if index < 0:
            return tuple(ops)
        position = index + len(marker)
        cursor = position
        while cursor < len(text) and text[cursor] in " \t\r\n":
            cursor += 1
        if cursor >= len(text) or text[cursor] != "%":
            continue
        while cursor < len(text) and text[cursor] not in " :\r\n":
            cursor += 1
        while cursor < len(text) and text[cursor] in " \t\r\n":
            cursor += 1
        if cursor < len(text) and text[cursor] == "{":
            cursor = _balanced(text, cursor, "{", "}")
            while cursor < len(text) and text[cursor] in " \t\r\n":
                cursor += 1
        if cursor >= len(text) or text[cursor] != ":":
            continue
        cursor += 1
        while cursor < len(text) and text[cursor] in " \t\r\n":
            cursor += 1
        if not text.startswith("tensor<", cursor):
            continue
        source_end = _balanced(text, cursor, "<", ">")
        source_layout = _tensor_layout(text[cursor:source_end])
        cursor = source_end
        while cursor < len(text) and text[cursor] in " \t\r\n":
            cursor += 1
        if not text.startswith("->", cursor):
            continue
        cursor += 2
        while cursor < len(text) and text[cursor] in " \t\r\n":
            cursor += 1
        if not text.startswith("tensor<", cursor):
            continue
        target_end = _balanced(text, cursor, "<", ">")
        target_layout = _tensor_layout(text[cursor:target_end])
        ops.append(
            ConvertLayoutOp(
                in_layout=source_layout,
                out_layout=target_layout,
                line=text.count("\n", 0, index) + 1,
            )
        )
        position = target_end


__all__ = [
    "TARGET_RE",
    "WARPS_RE",
    "ConvertLayoutOp",
    "parse_convert_layouts",
    "supports_ttgir",
    "triton_target",
]
