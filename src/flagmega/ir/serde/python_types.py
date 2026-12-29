# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonical executable Python serialization for FlagMega IR."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from weakref import ReferenceType, ref

from flagmega.ir.core.model import (
    AnyType,
    CallableType,
    DistributedType,
    InvalidType,
    IRModule,
    IRType,
    NoneType,
    RefType,
    TensorLayout,
    TensorType,
    TupleType,
)
from flagmega.ir.serde.python_context import (
    _TYPE_ALIASES,
    _TYPE_COUNT_FRAGMENTS,
    _TypeAliases,
)
from flagmega.ir.serde.python_format import _call_expr, _sequence_expr, _tuple_expr
from flagmega.ir.types import DType, MaskVectorType, PointerType, QuantizedTensorType
from flagmega.ir.types.dim_expr import DimConst, Dimension, DimExpr, DimVar, UnknownDim
from flagmega.ir.types.distributed_type import (
    SBP,
    BlockCyclicSplit,
    ContiguousSplit,
    Placement,
    SBPBroadCast,
    SBPExclusive,
    SBPPartial,
    SBPSplit,
    SplitStage,
)


def _type_expr(value: IRType, *, expand_alias: bool = False) -> str:
    if not expand_alias:
        alias = _TYPE_ALIASES.get().get(value)
        if alias is not None:
            return alias
    if isinstance(value, AnyType):
        return "fm.AnyType()"
    if isinstance(value, InvalidType):
        return _call_expr("fm.InvalidType", positional=(repr(value.reason),))
    if isinstance(value, NoneType):
        return "fm.NoneType()"
    if isinstance(value, QuantizedTensorType):
        return _call_expr(
            "fm.QuantizedTensorType.from_data",
            positional=(repr(value.to_data()),),
        )
    if isinstance(value, TensorType):
        keywords: list[tuple[str, str]] = []
        if value.layout != TensorLayout():
            keywords.append(("layout", _layout_expr(value.layout)))
        if value.device_domain is not None:
            keywords.append(("device_domain", repr(value.device_domain)))
        return _call_expr(
            "fm.tensor_type",
            positional=(
                _data_type_expr(value.dtype),
                _sequence_expr([_dimension_expr(item) for item in value.shape], "[", "]"),
            ),
            keywords=tuple(keywords),
        )
    if isinstance(value, TupleType):
        keywords = () if not value.is_variadic else (("is_variadic", "True"),)
        return _call_expr(
            "fm.TupleType",
            positional=(
                _tuple_expr([
                    _type_expr(item, expand_alias=expand_alias)
                    for item in value.fields
                ]),
            ),
            keywords=keywords,
        )
    if isinstance(value, CallableType):
        return _call_expr(
            "fm.CallableType",
            positional=(
                _type_expr(value.return_type, expand_alias=expand_alias),
                _tuple_expr([
                    _type_expr(item, expand_alias=expand_alias)
                    for item in value.parameters
                ]),
            ),
        )
    if isinstance(value, RefType):
        from flagmega.ir.serde.python_values import _literal_expr

        fields = _tuple_expr([
            _tuple_expr((
                repr(name),
                _type_expr(field, expand_alias=expand_alias),
            ))
            for name, field in value.fields
        ])
        return _call_expr("fm.RefType", positional=(repr(value.name), fields),
                          keywords=(("parameters", _literal_expr(value.parameters)),) if value.parameters else ())
    if isinstance(value, DistributedType):
        keywords = []
        if value.partial is not None:
            keywords.append(("partial", _sbp_expr(value.partial)))
        if value.exclusive is not None:
            keywords.append(("exclusive", _sbp_expr(value.exclusive)))
        return _call_expr(
            "fm.DistributedType",
            positional=(
                _type_expr(value.tensor, expand_alias=expand_alias),
                _tuple_expr([_sbp_expr(item) for item in value.axis_policies]),
                _placement_expr(value.placement),
            ),
            keywords=tuple(keywords),
        )
    raise TypeError(f"Cannot emit Python constructor for IR type {type(value).__name__}.")


def _collect_type_aliases(module: IRModule) -> dict[IRType, str]:
    """Return deterministic names for types used by two or more IR fields.

    Traversal stops at an :class:`IRType`, matching one call to ``_type_expr``.
    Nested tensor members are emitted as part of their owning type definition,
    so the alias table contains no unused transitive entries.
    """

    counts = {}
    for value, count in _type_count_fragment(module):
        counts[value] = counts.get(value, 0) + count
    return _TypeAliases({
        value: f"TYPE_{index:04d}"
        for index, value in enumerate(
            value for value, count in counts.items() if count >= 2
        )
    })


def _type_count_fragment(value: object) -> tuple[tuple[IRType, int], ...]:
    """Count type-expression roots with weak identity structural reuse.

    Compiler passes replace only the changed immutable nodes/metadata paths.
    Before/After dumps therefore share most dataclass and ``_FrozenMapping``
    objects.  Reusing their count fragments makes alias discovery proportional
    to the changed IR, while an independently loaded or edited checkpoint has
    distinct identities and is traversed in full.
    """

    if value is None or type(value) in (str, int, float, bool):
        return ()
    if isinstance(value, IRType):
        return ((value, 1),)
    cacheable = isinstance(value, Mapping) or (
        is_dataclass(value) and not isinstance(value, type)
    )
    identity = id(value)
    if cacheable:
        cached = _TYPE_COUNT_FRAGMENTS.get(identity)
        if cached is not None and cached[0]() is value:
            return cached[1]

    # Local fragments count immutable objects by identity. Structural equality
    # is applied once at the module root, avoiding recursive dataclass hashing
    # at every enclosing mapping/node/recipe and every repeated type use.
    counts: dict[int, tuple[IRType, int]] = {}

    def merge(items: tuple[tuple[IRType, int], ...]) -> None:
        for value_type, count in items:
            identity = id(value_type)
            previous = counts.get(identity)
            counts[identity] = (value_type, count + (0 if previous is None else previous[1]))

    if isinstance(value, Mapping):
        for item in value.values():
            merge(_type_count_fragment(item))
    elif isinstance(value, (tuple, list)):
        for item in value:
            merge(_type_count_fragment(item))
    elif is_dataclass(value) and not isinstance(value, type):
        for dc_field in fields(value):
            merge(_type_count_fragment(getattr(value, dc_field.name)))
    result = tuple(counts.values())
    if cacheable:
        def discard(
            reference: ReferenceType[object], *, key: int = identity
        ) -> None:
            current = _TYPE_COUNT_FRAGMENTS.get(key)
            if current is not None and current[0] is reference:
                _TYPE_COUNT_FRAGMENTS.pop(key, None)

        try:
            reference = ref(value, discard)
        except TypeError:  # pragma: no cover - cacheable builtins are excluded.
            return result
        _TYPE_COUNT_FRAGMENTS[identity] = (reference, result)
    return result


def _placement_expr(value: Placement) -> str:
    return _call_expr(
        "fm.Placement",
        positional=(
            _tuple_expr([repr(item) for item in value.hierarchy]),
            repr(value.name),
            repr(value.hierarchy_levels),
        ),
    )


def _sbp_expr(value: SBP) -> str:
    if isinstance(value, SBPBroadCast):
        return "fm.SBP.broadcast()"
    if isinstance(value, SBPExclusive):
        owner = (
            "None" if value.owner_coordinates is None else _tuple_expr([repr(item) for item in value.owner_coordinates])
        )
        return _call_expr(
            "fm.SBP.exclusive",
            positional=(_tuple_expr([repr(item) for item in value.axes]), owner),
        )
    if isinstance(value, SBPPartial):
        return _call_expr(
            "fm.SBP.partial",
            positional=(
                _tuple_expr([repr(item) for item in value.axes]),
                repr(value.reduce_op.value),
            ),
        )
    if isinstance(value, SBPSplit):
        return _call_expr(
            "fm.SBP.split",
            positional=tuple(_split_stage_expr(stage) for stage in value.stages),
        )
    raise TypeError(f"Cannot emit SBP constructor for {type(value).__name__}.")


def _split_stage_expr(value: SplitStage) -> str:
    axes = _tuple_expr([repr(item) for item in value.hierarchy_axes])
    distribution = value.distribution
    if isinstance(distribution, ContiguousSplit):
        granularity = "None" if distribution.granularity is None else _dimension_expr(distribution.granularity)
        return _call_expr("fm.SplitStage.contiguous", positional=(axes, granularity))
    if isinstance(distribution, BlockCyclicSplit):
        return _call_expr("fm.SplitStage.block_cyclic", positional=(axes, repr(distribution.block_size)))
    raise TypeError(f"Cannot emit split distribution {type(distribution).__name__}.")


def _dimension_expr(value: Dimension) -> str:
    if isinstance(value, DimConst):
        return repr(value.fixed)
    if isinstance(value, DimVar):
        keywords = []
        if value.minimum is not None:
            keywords.append(("minimum", repr(value.minimum)))
        if value.maximum is not None:
            keywords.append(("maximum", repr(value.maximum)))
        return _call_expr("fm.dim", positional=(repr(value.name),), keywords=keywords)
    if isinstance(value, UnknownDim):
        return "fm.unknown_dim()"
    if isinstance(value, DimExpr):
        return _call_expr(
            "fm.dim_expr",
            positional=(repr(value.op), *(_dimension_expr(operand) for operand in value.operands)),
        )
    raise TypeError(f"Cannot emit dimension constructor for {type(value).__name__}.")


def _data_type_expr(value) -> str:
    if isinstance(value, DType):
        return repr(value.value)
    if isinstance(value, PointerType):
        return _call_expr("fm.PointerType", positional=(_data_type_expr(value.elem_type),))
    if isinstance(value, MaskVectorType):
        return _call_expr(
            "fm.MaskVectorType",
            positional=(
                f"fm.MaskVectorStyle.{value.style.name}",
                repr(value.element_bits),
                repr(value.lanes),
            ),
        )
    return _call_expr(
        "fm.vector_type",
        positional=(repr(value.elem_type.value), _tuple_expr([repr(lane) for lane in value.lanes])),
    )


def _layout_expr(value: TensorLayout) -> str:
    return _call_expr(
        "fm.TensorLayout",
        keywords=(
            ("order", _tuple_expr([repr(item) for item in value.order])),
            ("strides", _tuple_expr([repr(item) for item in value.strides])),
            ("vector_lanes", _tuple_expr([repr(item) for item in value.vector_lanes])),
            ("tag", repr(value.tag)),
            *((("storage", f"fm.StorageLayout.from_data({value.storage.to_data()!r})"),)
              if value.storage is not None else ()),
        ),
    )
