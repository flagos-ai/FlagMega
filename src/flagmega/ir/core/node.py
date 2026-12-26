# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SSA nodes, function signatures and effect declarations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from flagmega.errors import IRSchemaError
from flagmega.ir.core.attributes import _freeze_mapping, _to_data, canonical_attributes
from flagmega.ir.core.value_types import IRType, type_from_data
from flagmega.ir.schemas.execution_mesh import normalize_execution_mesh_metadata


class EffectKind(str, Enum):
    PURE = "pure"
    READ = "read"
    WRITE = "write"
    READ_WRITE = "read_write"


@dataclass(frozen=True)
class Effect:
    kind: EffectKind = EffectKind.PURE
    resource: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", EffectKind(self.kind))
        if self.kind != EffectKind.PURE and not self.resource:
            raise IRSchemaError(f"Effect {self.kind.value} requires a resource name.")
        if self.kind == EffectKind.PURE and self.resource is not None:
            raise IRSchemaError("A pure effect cannot name a resource.")

    @property
    def is_pure(self) -> bool:
        return self.kind == EffectKind.PURE

    def to_data(self) -> dict[str, object]:
        return {"kind": self.kind.value, "resource": self.resource}

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> Effect:
        return cls(EffectKind(str(data.get("kind", "pure"))), data.get("resource"))


PURE = Effect()


def effect(kind: EffectKind | str = EffectKind.PURE, resource: str | None = None) -> Effect:
    return Effect(EffectKind(kind), resource)


@dataclass(frozen=True)
class Node:
    id: str
    op: str
    inputs: tuple[str, ...]
    type: IRType
    effect: Effect = PURE
    attrs: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id or not self.op:
            raise IRSchemaError("IR nodes require non-empty id and op fields.")
        object.__setattr__(self, "inputs", tuple(str(value) for value in self.inputs))
        object.__setattr__(self, "attrs", canonical_attributes(self.attrs))
        object.__setattr__(self, "metadata", canonical_attributes(normalize_execution_mesh_metadata(self.metadata)))

    def to_data(self) -> dict[str, object]:
        return {
            "id": self.id,
            "op": self.op,
            "inputs": list(self.inputs),
            "type": self.type.to_data(),
            "effect": self.effect.to_data(),
            "attrs": _to_data(self.attrs),
            "metadata": _to_data(self.metadata),
        }

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> Node:
        return cls(
            id=str(data["id"]),
            op=str(data["op"]),
            inputs=tuple(str(value) for value in data.get("inputs", ())),
            type=type_from_data(data["type"]),
            effect=Effect.from_data(data.get("effect", {})),
            attrs=data.get("attrs", {}),
            metadata=data.get("metadata", {}),
        )


@dataclass(frozen=True)
class Function:
    name: str
    parameters: tuple[str, ...]
    outputs: tuple[str, ...]
    attrs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "parameters", tuple(str(value) for value in self.parameters))
        object.__setattr__(self, "outputs", tuple(str(value) for value in self.outputs))
        object.__setattr__(self, "attrs", _freeze_mapping(self.attrs))

    def to_data(self) -> dict[str, object]:
        return {
            "name": self.name,
            "parameters": list(self.parameters),
            "outputs": list(self.outputs),
            "attrs": _to_data(self.attrs),
        }

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> Function:
        from flagmega.ir.core.region import Region
        function_type = Region if data.get("attrs", {}).get("region_kind") == "for" else cls
        return function_type(
            str(data["name"]),
            tuple(str(value) for value in data.get("parameters", ())),
            tuple(str(value) for value in data.get("outputs", ())),
            data.get("attrs", {}),
        )
