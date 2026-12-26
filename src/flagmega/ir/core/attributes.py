# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonical immutable attributes and their serialized forms."""

import math
from collections.abc import Mapping
from enum import Enum
from typing import Any

from flagmega.errors import IRSchemaError


class _FrozenMapping(Mapping[str, Any]):
    """An internally recognizable immutable mapping.

    ``MappingProxyType`` prevents mutation but gives no safe way to distinguish
    a recursively frozen FlagMega value from an arbitrary proxy supplied by a
    caller.  This marker lets dataclass replacement reuse canonical metadata
    in O(1) while ordinary input mappings still receive a deep freeze.
    """

    __slots__ = ("__weakref__", "_data")

    def __init__(self, values: Mapping[str, Any]) -> None:
        self._data = dict(values)

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def get(self, key: str, default: Any = None) -> Any:
        """Read one attribute without the Mapping ABC's fallback.

        ``Mapping.get`` is a Python-level ``try``/``except`` around
        ``__getitem__``.  Attribute probes dominate rule matching -- every rule
        tests every node and every one of its inputs for fused ops -- so delegating to the underlying dict keeps the
        lookup in C.
        """

        return self._data.get(key, default)

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def __iter__(self):
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"_FrozenMapping({self._data!r})"


def _freeze_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(value, _FrozenMapping):
        return value
    return _FrozenMapping({
        str(key): _freeze(item)
        for key, item in sorted(value.items())
    })


def canonical_attributes(value: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the immutable canonical representation used by IR maps."""

    return _freeze_mapping(value)


def _freeze(value: Any) -> Any:
    from flagmega.ir.core.value_types import IRType, type_from_data

    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise IRSchemaError("IR attributes must not contain NaN or infinity.")
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, IRType):
        return value
    from flagmega.ir.core.region import InlineRegion
    from flagmega.ir.fusion.model import Fusion
    from flagmega.ir.schemas.parameter_bank import ParameterBankSchema
    from flagmega.ir.types.dim_expr import Dimension
    from flagmega.ir.types.logical_expr import LogicalExpr
    if isinstance(value, (ParameterBankSchema, Dimension, LogicalExpr)):
        # A dimension expression is an immutable value, like a type: keep it
        # as-is so an op can carry one as a semantic attribute.
        return value
    if isinstance(value, (Fusion, InlineRegion)):
        return value
    if isinstance(value, Mapping):
        if set(value) == {"$logical"}:
            from flagmega.ir.types.logical_expr import LogicalExpr
            return LogicalExpr.from_data(value["$logical"])
        if set(value) == {"$dimension"}:
            from flagmega.ir.types.dim_expr import Dimension
            return Dimension.from_data(value["$dimension"])
        if set(value) == {"$parameter_bank_schema"}:
            from flagmega.ir.schemas.parameter_bank import ParameterBankSchema
            return ParameterBankSchema.from_data(value["$parameter_bank_schema"])
        if set(value) == {"$inline_region"}:
            return InlineRegion.from_data(value["$inline_region"])
        if set(value) == {"$fusion"}:
            return Fusion.from_data(value["$fusion"])
        if set(value) == {"$ir_type"}:
            return type_from_data(value["$ir_type"])
        return _freeze_mapping(value)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    raise IRSchemaError(f"Unsupported IR attribute value {type(value).__name__}: {value!r}.")


def _to_data(value: Any) -> Any:
    from flagmega.ir.core.region import InlineRegion
    from flagmega.ir.core.value_types import IRType
    from flagmega.ir.fusion.model import Fusion
    from flagmega.ir.schemas.parameter_bank import ParameterBankSchema
    from flagmega.ir.types.dim_expr import Dimension
    from flagmega.ir.types.logical_expr import LogicalExpr
    if isinstance(value, LogicalExpr):
        return {"$logical": value.to_data()}
    if isinstance(value, Dimension):
        return {"$dimension": value.to_data()}
    if isinstance(value, ParameterBankSchema):
        return {"$parameter_bank_schema": value.to_data()}
    if isinstance(value, InlineRegion):
        return {"$inline_region": value.to_data()}
    if isinstance(value, Fusion):
        return {"$fusion": value.to_data()}
    if isinstance(value, IRType):
        return {"$ir_type": value.to_data()}
    if isinstance(value, Mapping):
        return {str(key): _to_data(item) for key, item in sorted(value.items())}
    if isinstance(value, tuple):
        return [_to_data(item) for item in value]
    if isinstance(value, Enum):
        return value.value
    return value
