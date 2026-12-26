# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Declare and bind named operator operands and attributes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import Enum
from typing import TYPE_CHECKING, Any

from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.memory_effect import memory_effect as normalize_memory_effect
from flagmega.ir.core.model import IRType, Node
from flagmega.ir.types.type_pattern import TypePattern, is_ir_type

if TYPE_CHECKING:
    from flagmega.ir.ops.core import OpDefinition


class ParameterKind(str, Enum):
    INPUT = "input"
    ATTRIBUTE = "attribute"


_MISSING = object()


class ParameterInfo:
    """Named op parameter, analogous to nncase ``ParameterInfo``.

    Indices are assigned from class declaration order by ``@op_definition``;
    op authors never maintain integer positions or min/max arity separately.
    """

    def __init__(
        self,
        kind: ParameterKind,
        *,
        name: str | None = None,
        type_pattern: TypePattern | None = None,
        parameter_kind: ParameterKind | str | None = None,
        default: object = _MISSING,
        variadic: bool = False,
        positional: bool = False,
        memory_effect: MemoryEffect | str | object = _MISSING,
    ) -> None:
        self.kind = ParameterKind(kind)
        # Python stores constructor properties in ``Node.attrs`` and call
        # operands in ``Node.inputs``.  nncase's ``ParameterKind`` is an
        # orthogonal semantic distinction: an operand can still be an
        # Attribute (for example a Dimension-valued layer id) and therefore
        # must terminate AutoDistributed instead of acquiring an SBP type.
        # Keep both facts instead of overloading the storage classification.
        self.parameter_kind = ParameterKind(
            self.kind if parameter_kind is None else parameter_kind
        )
        self._name = name
        self.type_pattern = type_pattern or is_ir_type()
        self.default = default
        self.variadic = bool(variadic)
        self.positional = bool(positional)
        self.memory_effect = normalize_memory_effect(
            MemoryEffect.READ
            if (
                memory_effect is _MISSING
                and self.kind is ParameterKind.INPUT
                and self.parameter_kind is ParameterKind.INPUT
            )
            else MemoryEffect.NONE
            if memory_effect is _MISSING
            else memory_effect
        )
        self.owner: type[OpDefinition] | None = None
        self.index: int | None = None
        self.input_index: int | None = None
        self._declared_name: str | None = None
        if self.kind != ParameterKind.INPUT and self.variadic:
            raise ValueError("Only input parameters can be variadic.")
        if (
            self.kind == ParameterKind.ATTRIBUTE
            and self.parameter_kind != ParameterKind.ATTRIBUTE
        ):
            raise ValueError("Node attributes must use ParameterKind.ATTRIBUTE.")
        if self.kind != ParameterKind.INPUT and self.memory_effect != MemoryEffect.NONE:
            raise ValueError("Only input parameters can carry memory effects.")
        if not isinstance(self.type_pattern, TypePattern):
            raise TypeError("ParameterInfo type_pattern must be a TypePattern.")

    def __set_name__(self, owner: type[object], name: str) -> None:
        self._declared_name = name

    @property
    def name(self) -> str:
        name = self._name or self._declared_name
        if name is None:
            raise RuntimeError("ParameterInfo has not been attached to an op class.")
        return name

    @property
    def required(self) -> bool:
        return self.default is _MISSING

    @property
    def pattern(self) -> TypePattern:
        """nncase-compatible alias for the parameter type contract."""

        return self.type_pattern

    def check_type(self, value_type: IRType) -> bool:
        return self.type_pattern.match_leaf(value_type)

    def require_type(self, value_type: IRType) -> IRType:
        owner = "<unbound>" if self.owner is None else self.owner.op_name
        return self.type_pattern.check(value_type, f"{owner}.{self.name}")

    def type_of(self, inputs: Sequence[Node]) -> IRType | tuple[IRType, ...]:
        """Read and validate operand types without restating a type check."""

        value = self.read(inputs)
        if self.variadic:
            return tuple(self.require_type(item.type) for item in value)
        return self.require_type(value.type)

    def bind(self, owner: type[OpDefinition], *, index: int, input_index: int | None) -> None:
        if self.owner is not None and self.owner is not owner:
            raise TypeError(f"ParameterInfo {self.name!r} cannot be shared by multiple op classes.")
        self.owner = owner
        self.index = index
        self.input_index = input_index

    def read(self, inputs: Sequence[Any], attrs: Mapping[str, Any] | None = None) -> Any:
        """Read this parameter without spelling a positional integer."""

        if self.kind == ParameterKind.ATTRIBUTE:
            if attrs is None:
                raise KeyError(f"Attribute values are required to read {self.name!r}.")
            if self.name in attrs:
                return attrs[self.name]
            if not self.required:
                return self.default
            raise KeyError(f"Required attribute {self.name!r} is missing.")
        if self.input_index is None:
            raise RuntimeError(f"Input ParameterInfo {self.name!r} has not been bound.")
        if self.variadic:
            return tuple(inputs[self.input_index:])
        try:
            return inputs[self.input_index]
        except IndexError as error:
            raise IndexError(f"Required input {self.name!r} is missing.") from error

    def __repr__(self) -> str:
        owner = "<unbound>" if self.owner is None else self.owner.op_name
        return f"ParameterInfo({owner}.{self.name}, kind={self.kind.value}, index={self.index})"


def input_parameter(
    type_pattern: TypePattern | None = None,
    *,
    name: str | None = None,
    parameter_kind: ParameterKind | str = ParameterKind.INPUT,
    memory_effect: MemoryEffect | str | object = _MISSING,
) -> ParameterInfo:
    return ParameterInfo(
        ParameterKind.INPUT,
        name=name,
        type_pattern=type_pattern,
        parameter_kind=parameter_kind,
        positional=True,
        memory_effect=memory_effect,
    )


def variadic_input_parameter(
    type_pattern: TypePattern | None = None,
    *,
    name: str | None = None,
    parameter_kind: ParameterKind | str = ParameterKind.INPUT,
    memory_effect: MemoryEffect | str | object = _MISSING,
) -> ParameterInfo:
    return ParameterInfo(
        ParameterKind.INPUT,
        name=name,
        type_pattern=type_pattern,
        parameter_kind=parameter_kind,
        variadic=True,
        positional=True,
        memory_effect=memory_effect,
    )


def attribute_parameter(
    name: str | None = None,
    *,
    default: object = _MISSING,
    positional: bool = False,
) -> ParameterInfo:
    return ParameterInfo(
        ParameterKind.ATTRIBUTE,
        name=name,
        default=default,
        positional=positional,
    )
