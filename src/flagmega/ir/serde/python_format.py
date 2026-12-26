# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonical executable Python serialization for FlagMega IR."""

from __future__ import annotations


def _call_expr(
    function: str,
    positional: tuple[str, ...] | list[str] = (),
    keywords: tuple[tuple[str, str], ...] | list[tuple[str, str]] = (),
) -> str:
    arguments = list(positional) + [f"{name}={expression}" for name, expression in keywords]
    if not arguments:
        return f"{function}()"
    if all("\n" not in argument for argument in arguments):
        compact = f"{function}({', '.join(arguments)})"
        if len(compact) <= 120:
            return compact
    lines = [f"{function}("]
    for argument in arguments:
        rendered = _indent(argument, 4).splitlines()
        rendered[-1] += ","
        lines.extend(rendered)
    lines.append(")")
    return "\n".join(lines)


def _tuple_expr(values: list[str] | tuple[str, ...]) -> str:
    return _sequence_expr(values, "(", ")", always_trailing_comma=True)


def _sequence_expr(
    values: list[str] | tuple[str, ...],
    opening: str,
    closing: str,
    *,
    always_trailing_comma: bool = False,
) -> str:
    if not values:
        return opening + closing
    if all("\n" not in value for value in values):
        compact = opening + ", ".join(values) + ("," if always_trailing_comma else "") + closing
        if len(compact) <= 100:
            return compact
    if len(values) == 1 and not always_trailing_comma and "\n" not in values[0]:
        return opening + values[0] + closing
    lines = [opening]
    for value in values:
        rendered = _indent(value, 4).splitlines()
        rendered[-1] += ","
        lines.extend(rendered)
    lines.append(closing)
    return "\n".join(lines)


def _indent(value: str, spaces: int) -> str:
    prefix = " " * spaces
    return "\n".join(prefix + line if line else line for line in value.splitlines())
