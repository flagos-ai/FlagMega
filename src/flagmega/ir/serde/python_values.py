# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonical executable Python serialization for FlagMega IR."""

from __future__ import annotations

import pprint
from collections.abc import Callable, Mapping
from dataclasses import fields
from enum import Enum
from typing import Any
from weakref import ReferenceType, ref

from flagmega.ir.bufferization import MemSpan, PhysicalBuffer
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import (
    Effect,
    IRType,
)
from flagmega.ir.core.region import InlineRegion
from flagmega.ir.fusion.model import Fusion
from flagmega.ir.serde.python_context import (
    _FUSION_NAMES,
    _FUSION_SIGNATURE,
    _PYTHON_EXPR_FRAGMENTS,
    _TYPE_ALIAS_SIGNATURE,
)
from flagmega.ir.serde.python_format import _call_expr, _indent, _sequence_expr, _tuple_expr
from flagmega.ir.serde.python_types import _data_type_expr, _dimension_expr, _type_expr
from flagmega.ir.tir import TIRNode
from flagmega.ir.types import DType, MaskVectorType, PointerType, VectorType
from flagmega.ir.types.dim_expr import Dimension


def _effect_expr(value: Effect) -> str:
    return _call_expr("fm.effect", positional=(repr(value.kind.value), repr(value.resource)))


def _tir_expr(value: object) -> str:
    if isinstance(value, TIRNode):
        return _cached_python_expr(
            "tir",
            value,
            lambda: _tir_node_expr(value),
        )
    if isinstance(value, MemSpan):
        return _call_expr(
            "T.mem_span",
            positional=(_tir_expr(value.buffer),),
            keywords=(
                ("start", _dimension_expr(value.start)),
                ("size", _dimension_expr(value.size)),
            ),
        )
    if isinstance(value, PhysicalBuffer):
        keywords = [
            ("id", repr(value.id)),
            ("memory_space", repr(value.memory_space)),
            ("size", _dimension_expr(value.size)),
            ("alignment", repr(value.alignment)),
            ("start", _dimension_expr(value.start)),
            ("function", repr(value.function)),
            ("live_start", repr(value.live_start)),
            ("live_end", repr(value.live_end)),
            ("role", repr(value.role)),
        ]
        return _call_expr("T.physical_buffer", keywords=keywords)
    if isinstance(value, IRType):
        return _type_expr(value)
    if isinstance(value, (DType, VectorType, PointerType, MaskVectorType)):
        return _data_type_expr(value)
    if isinstance(value, Dimension):
        return _dimension_expr(value)
    if isinstance(value, MemoryEffect):
        return _memory_effect_expr(value)
    if isinstance(value, Mapping):
        return _literal_expr(value)
    if isinstance(value, tuple):
        return _tuple_expr([_tir_expr(item) for item in value])
    if isinstance(value, Enum):
        return f"T.{type(value).__name__}.{value.name}"
    return repr(value)


def _tir_node_expr(value: TIRNode) -> str:
    constructor = "return_" if value.kind == "return" else value.kind
    return _call_expr(
        f"T.{constructor}",
        keywords=tuple(
            (field.name, _tir_expr(getattr(value, field.name)))
            for field in fields(value)
        ),
    )


def _memory_effect_expr(value: MemoryEffect) -> str:
    if value.field_effects:
        return _call_expr("fm.MemoryEffect", keywords=(
            ("mode", f"fm.MemoryAccessMode.{value.mode.name}"),
            ("field_effects", _tuple_expr([_tuple_expr((repr(name), _memory_effect_expr(effect)))
                                          for name, effect in value.field_effects])),
        ))
    return _call_expr(
        "fm.MemoryEffect",
        keywords=(
            ("mode", f"fm.MemoryAccessMode.{value.mode.name}"),
            ("scope", f"fm.MemoryAccessScope.{value.scope.name}"),
            ("kind", f"fm.MemoryEffectKind.{value.kind.name}"),
            (
                "access_domain",
                _call_expr(
                    "fm.MemoryAccessDomain",
                    positional=(
                        f"fm.MemoryAccessDomainKind.{value.access_domain.kind.name}",
                        repr(value.access_domain.block_index),
                    ),
                ),
            ),
            (
                "access_partition",
                _call_expr(
                    "fm.MemoryAccessPartition",
                    positional=(
                        f"fm.MemoryAccessPartitionKind.{value.access_partition.kind.name}",
                        repr(value.access_partition.argument_index),
                    ),
                ),
            ),
            ("owner_access", f"fm.MemoryOwnerAccess.{value.owner_access.name}"),
        ),
    )


def _bank_field_program_expr(value: Any) -> str:
    # A program is replayed from its plain data form so an edited checkpoint
    # keeps one spelling of the transform instead of two.
    return _call_expr("fm.BankFieldProgram.from_data", positional=(repr(value.to_data()),))


def _bank_field_expr(value: Any) -> str:
    keywords: list[tuple[str, str]] = []
    if value.transform != "identity":
        keywords.append(("transform", repr(value.transform)))
    if value.program is not None:
        keywords.append(("program", _bank_field_program_expr(value.program)))
        keywords.append(("source_types", _tuple_expr([_type_expr(item) for item in value.source_types])))
    return _call_expr("fm.BankField", positional=(repr(value.name), _type_expr(value.type)),
                      keywords=tuple(keywords))


def _literal_expr(value: Any) -> str:
    if value is None or type(value) in (str, int, float, bool):
        return repr(value)
    if isinstance(value, InlineRegion):
        return _call_expr("fm.InlineRegion.from_data", positional=(_literal_expr(value.to_data()),))
    if isinstance(value, Fusion):
        return _FUSION_NAMES.get()[id(value)]
    if isinstance(value, IRType):
        return _type_expr(value)
    from flagmega.ir.schemas.parameter_bank import BankField, BankFieldProgram, ParameterBankSchema
    from flagmega.ir.types.dim_expr import Dimension
    from flagmega.ir.types.logical_expr import LogicalExpr
    if isinstance(value, LogicalExpr):
        # Replay from plain data so one predicate has a single spelling.
        return _call_expr("fm.logical_from_data", positional=(repr(value.to_data()),))
    if isinstance(value, Dimension):
        # Replay from plain data so one expression has a single spelling.
        return _call_expr("fm.dimension_from_data", positional=(repr(value.to_data()),))
    if isinstance(value, ParameterBankSchema):
        return _call_expr(
            "fm.ParameterBankSchema",
            positional=(repr(value.name), _tuple_expr([_bank_field_expr(field) for field in value.fields])),
        )
    if isinstance(value, BankField):
        return _bank_field_expr(value)
    if isinstance(value, BankFieldProgram):
        return _bank_field_program_expr(value)
    if isinstance(value, DType):
        return f"fm.DType.{value.name}"
    if isinstance(value, (VectorType, PointerType, MaskVectorType)):
        return _data_type_expr(value)
    if isinstance(value, Effect):
        return _effect_expr(value)
    if isinstance(value, Mapping):
        return _cached_python_expr(
            "literal_mapping",
            value,
            lambda: _mapping_literal_expr(value),
        )
    if isinstance(value, tuple):
        return _tuple_expr([_literal_expr(item) for item in value])
    if isinstance(value, list):
        return _sequence_expr([_literal_expr(item) for item in value], "[", "]")
    if isinstance(value, Enum):
        return repr(value.value)
    return pprint.pformat(value, width=100, sort_dicts=True)


def _mapping_literal_expr(value: Mapping[object, object]) -> str:
    if not value:
        return "{}"
    items = [(str(key), _literal_expr(item)) for key, item in sorted(value.items())]
    if all("\n" not in item for _, item in items):
        compact = "{" + ", ".join(f"{key!r}: {item}" for key, item in items) + "}"
        if len(compact) <= 100:
            return compact
    lines = ["{"]
    for key, item in items:
        rendered = _indent(f"{key!r}: {item}", 4).splitlines()
        rendered[-1] += ","
        lines.extend(rendered)
    lines.append("}")
    return "\n".join(lines)


def _cached_python_expr(
    kind: str,
    owner: object,
    render: Callable[[], str],
) -> str:
    """Reuse an immutable expression fragment across pass boundary views.

    The alias signature is identity based: structurally shared IR types reuse
    a fragment, while a reconstructed or agent-edited type forces a fresh
    rendering even when it happens to compare equal.  The weak owner and
    identity guard prevent both lifetime extension and stale ``id`` reuse.
    """

    key = (kind, id(owner), _TYPE_ALIAS_SIGNATURE.get(), _FUSION_SIGNATURE.get())
    cached = _PYTHON_EXPR_FRAGMENTS.get(key)
    if cached is not None and cached[0]() is owner:
        return cached[1]
    result = render()

    def discard(reference: ReferenceType[object]) -> None:
        current = _PYTHON_EXPR_FRAGMENTS.get(key)
        if current is not None and current[0] is reference:
            _PYTHON_EXPR_FRAGMENTS.pop(key, None)

    try:
        reference = ref(owner, discard)
    except TypeError:
        return result
    _PYTHON_EXPR_FRAGMENTS[key] = (reference, result)
    return result


def _plain_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain_value(item) for key, item in sorted(value.items())}
    if isinstance(value, tuple):
        return [_plain_value(item) for item in value]
    if isinstance(value, Enum):
        return value.value
    return value
