# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonical executable Python serialization for FlagMega IR."""

from __future__ import annotations

from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from types import MappingProxyType
from weakref import ReferenceType, WeakValueDictionary

from flagmega.ir.core.model import (
    IRType,
)

_FUSION_NAMES: ContextVar[Mapping[int, str]] = ContextVar(
    "flagmega_python_fusions", default=MappingProxyType({})
)
_FUSION_SIGNATURE: ContextVar[tuple] = ContextVar("flagmega_python_fusion_signature", default=())


_TYPE_ALIASES: ContextVar[Mapping[IRType, str]] = ContextVar(
    "flagmega_python_ir_aliases", default=MappingProxyType({})
)
_TYPE_ALIAS_SIGNATURE: ContextVar[tuple[tuple[int, str], ...]] = ContextVar(
    "flagmega_python_ir_type_alias_signature", default=()
)
_TYPE_COUNT_FRAGMENTS: dict[
    int, tuple[ReferenceType[object], tuple[tuple[IRType, int], ...]]
] = {}
_PYTHON_EXPR_FRAGMENTS: dict[
    tuple[str, int, tuple[tuple[int, str], ...]],
    tuple[ReferenceType[object], str],
] = {}


@dataclass(frozen=True)
class _ExpressionSignature:
    values: tuple
    hash_value: int = field(init=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "hash_value", hash(self.values))

    def __hash__(self):
        return self.hash_value


_EXPRESSION_SIGNATURES = WeakValueDictionary()


class _TypeAliases(dict):
    """Structural alias equality with fast repeated identity lookups."""

    def __init__(self, values):
        super().__init__(values)
        self._by_identity = {id(value): (value, name) for value, name in self.items()}

    def get(self, value, default=None):
        cached = self._by_identity.get(id(value))
        if cached is not None and cached[0] is value:
            return default if cached[1] is None else cached[1]
        name = super().get(value)
        self._by_identity[id(value)] = (value, name)
        return default if name is None else name


def _expression_signature(values):
    # Python tuple hashing is linear and is not memoized. Putting the full
    # alias/fusion tables into every fragment key made serialization O(nodes *
    # aliases). Intern once per environment; every fragment key then hashes in
    # constant time while equality still compares the complete environment.
    cached = _EXPRESSION_SIGNATURES.get(values)
    if cached is None:
        cached = _ExpressionSignature(values)
        _EXPRESSION_SIGNATURES[values] = cached
    return cached
