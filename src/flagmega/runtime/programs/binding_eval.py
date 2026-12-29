# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Backend-neutral program argument binding evaluation shared by Triton and C++."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from flagmega.errors import RuntimeContractError


def resolve_binding_value(
    binding: Mapping[str, Any],
    roots: Sequence[object] | Mapping[int, object],
    *,
    allow_linear: bool = False,
    error_prefix: str = "Program",
) -> tuple[str, object, int]:
    """Resolve one typed binding against ``roots`` into ``(kind, value, byte_offset)``.

    Both Triton (``project_arguments``) and C++ (``bind_slots``) consume the same
    ``argument`` / ``pointer`` / ``immediate`` / ``scalar_argument`` schema and only
    differ in how they materialize the resolved pointer or scalar value.
    """
    kind = binding.get("kind")
    if kind == "immediate":
        return "immediate", binding["value"], 0
    if kind not in {"argument", "pointer", "scalar_argument"}:
        raise RuntimeContractError(f"Unknown {error_prefix.lower()} binding kind {kind!r}.")

    source = binding.get("source")
    if isinstance(roots, Mapping):
        if source not in roots:
            raise RuntimeContractError(f"{error_prefix} binding root index is invalid.")
        value = roots[source]
    else:
        if type(source) is not int or not 0 <= source < len(roots):
            raise RuntimeContractError(f"{error_prefix} binding root index is invalid.")
        value = roots[source]

    if kind == "argument":
        return "argument", value, 0

    if kind == "scalar_argument":
        addend = binding.get("add", 0)
        if addend:
            if type(value) not in (int, float) or type(addend) not in (int, float):
                raise RuntimeContractError(f"{error_prefix} scalar arithmetic requires host immediate operands.")
            value = value + addend
        return "scalar_argument", value, 0

    offset = binding.get("byte_offset", 0)
    if allow_linear and "linear_source" in binding:
        offset += int(roots[binding["linear_source"]]) * int(binding["linear_stride_bytes"])
    return "pointer", value, offset


__all__ = ["resolve_binding_value"]
