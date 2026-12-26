# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""IR value types and their serialized forms."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any

from flagmega.errors import IRSchemaError
from flagmega.ir.types import (
    DataType,
    data_type,
    data_type_from_data,
    data_type_to_data,
)
from flagmega.ir.types.base import IRType
from flagmega.ir.types.dim_expr import Dimension, dim, simplify_dim
from flagmega.ir.types.distributed_type import (
    SBP,
    Placement,
    SBPBroadCast,
    SBPExclusive,
    SBPPartial,
    is_distributable,
    placement_from_data,
    sbp_from_data,
)
from flagmega.ir.types.quantized_type import QuantizedTensorType, StorageLayout


@dataclass(frozen=True)
class TensorLayout:
    """Logical-to-physical layout facts owned by the compiler."""

    order: tuple[int, ...] = ()
    strides: tuple[int | None, ...] = ()
    vector_lanes: tuple[int, ...] = ()
    tag: str = "dense"
    storage: StorageLayout | None = None

    def to_data(self) -> dict[str, object]:
        return {
            "order": list(self.order),
            "strides": list(self.strides),
            "vector_lanes": list(self.vector_lanes),
            "tag": self.tag,
            **({"storage": self.storage.to_data()} if self.storage is not None else {}),
        }

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> TensorLayout:
        return cls(
            order=tuple(int(value) for value in data.get("order", ())),
            strides=tuple(_optional_int(value) for value in data.get("strides", ())),
            vector_lanes=tuple(int(value) for value in data.get("vector_lanes", ())),
            tag=str(data.get("tag", "dense")),
            storage=StorageLayout.from_data(data["storage"]) if "storage" in data else None,
        )


@dataclass(frozen=True)
class AnyType(IRType):
    """Least-specific type used only before inference converges."""

    def to_data(self) -> dict[str, object]:
        return {"kind": "any"}


@dataclass(frozen=True)
class InvalidType(IRType):
    reason: str

    def to_data(self) -> dict[str, object]:
        return {"kind": "invalid", "reason": self.reason}


@dataclass(frozen=True)
class NoneType(IRType):
    def to_data(self) -> dict[str, object]:
        return {"kind": "none"}


@dataclass(frozen=True)
class TensorType(IRType):
    dtype: DataType
    shape: tuple[Dimension, ...]
    layout: TensorLayout = field(default_factory=TensorLayout)

    @cached_property
    def _structural_hash(self) -> int:
        return hash((self.dtype, self.shape, self.layout))

    def __hash__(self) -> int:
        return self._structural_hash

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", data_type(self.dtype))
        shape = tuple(simplify_dim(value) for value in self.shape)
        for dimension in shape:
            if dimension.is_fixed and dimension.fixed_value < 0:
                raise IRSchemaError(f"Tensor dimensions cannot be negative, got {dimension.fixed_value}.")
            if dimension.minimum is not None and dimension.minimum < 0:
                raise IRSchemaError(f"Tensor dimension {dimension} has a negative lower bound.")
        object.__setattr__(self, "shape", shape)

    @property
    def rank(self) -> int:
        return len(self.shape)

    def to_data(self) -> dict[str, object]:
        return {
            "kind": "tensor",
            "dtype": data_type_to_data(self.dtype),
            "shape": [value.to_data() for value in self.shape],
            "layout": self.layout.to_data(),
        }


@dataclass(frozen=True)
class TupleType(IRType):
    fields: tuple[IRType, ...]
    is_variadic: bool = False

    @cached_property
    def _structural_hash(self) -> int:
        return hash((self.fields, self.is_variadic))

    def __hash__(self) -> int:
        return self._structural_hash

    def to_data(self) -> dict[str, object]:
        return {
            "kind": "tuple",
            "fields": [field.to_data() for field in self.fields],
            "is_variadic": self.is_variadic,
        }


@dataclass(frozen=True)
class CallableType(IRType):
    return_type: IRType
    parameters: tuple[IRType, ...]

    def to_data(self) -> dict[str, object]:
        return {
            "kind": "callable",
            "return_type": self.return_type.to_data(),
            "parameters": [value.to_data() for value in self.parameters],
        }


@dataclass(frozen=True)
class RefType(IRType):
    """Reference to typed buffers and optional static schema parameters."""

    name: str
    fields: tuple[tuple[str, IRType], ...] = ()
    parameters: tuple[tuple[str, IRType | tuple[int, ...]], ...] = ()

    def __post_init__(self) -> None:
        if not self.name:
            raise IRSchemaError("Reference type requires a name.")
        object.__setattr__(self, "fields", tuple((str(name), value) for name, value in self.fields))
        parameters = []
        names = set()
        for name, value in self.parameters:
            if not isinstance(name, str) or not name or name in names:
                raise IRSchemaError("Reference parameters require unique names.")
            names.add(name)
            if not isinstance(value, IRType):
                if not isinstance(value, (tuple, list)) or any(type(item) is not int for item in value):
                    raise IRSchemaError("Reference parameters require typed values or integer tuples.")
                value = tuple(value)
            parameters.append((name, value))
        object.__setattr__(self, "parameters", tuple(sorted(parameters)))


    def to_data(self) -> dict[str, object]:
        return {
            "kind": "ref",
            "name": self.name,
            "fields": [{"name": name, "type": value.to_data()} for name, value in self.fields],
            **({"parameters": {name: value.to_data() if isinstance(value, IRType) else list(value)
                               for name, value in self.parameters}} if self.parameters else {}),
        }


@dataclass(frozen=True)
class DistributedType(IRType):
    tensor: TensorType
    axis_policies: tuple[SBP, ...]
    placement: Placement
    partial: SBPPartial | None = None
    exclusive: SBPExclusive | None = None

    @cached_property
    def _structural_hash(self) -> int:
        return hash((self.tensor, self.axis_policies, self.placement, self.partial, self.exclusive))

    def __hash__(self) -> int:
        return self._structural_hash

    def __post_init__(self) -> None:
        policies = tuple(self.axis_policies)
        if not isinstance(self.tensor, TensorType):
            raise IRSchemaError("DistributedType must wrap a TensorType.")
        if not isinstance(self.placement, Placement):
            raise IRSchemaError("DistributedType requires a Placement.")
        if not all(isinstance(policy, SBP) for policy in policies):
            raise IRSchemaError("DistributedType axis_policies must contain SBP values.")
        if not is_distributable(self.tensor, policies, self.placement):
            raise IRSchemaError("DistributedType policies are not distributable for the tensor and placement.")
        if self.partial is not None:
            if not isinstance(self.partial, SBPPartial):
                raise IRSchemaError("DistributedType partial must be SBPPartial or None.")
            if any(axis >= self.placement.rank for axis in self.partial.axes):
                raise IRSchemaError("DistributedType partial references an out-of-range placement axis.")
        if self.exclusive is not None:
            if not isinstance(self.exclusive, SBPExclusive):
                raise IRSchemaError("DistributedType exclusive must be SBPExclusive or None.")
            if any(axis >= self.placement.rank for axis in self.exclusive.axes):
                raise IRSchemaError("DistributedType exclusive references an out-of-range placement axis.")
            coordinates = self.exclusive.owner_coordinates
            if coordinates is not None and any(
                coordinate >= self.placement.hierarchy[axis]
                for axis, coordinate in zip(self.exclusive.axes, coordinates, strict=True)
            ):
                raise IRSchemaError("DistributedType exclusive owner coordinate is outside its mesh axis.")
            if self.partial is not None:
                raise IRSchemaError("DistributedType cannot be both exclusive and partial.")
            if any(not isinstance(policy, SBPBroadCast) for policy in policies):
                raise IRSchemaError(
                    "Exclusive DistributedType policies must be broadcast on every tensor axis."
                )
        object.__setattr__(self, "axis_policies", policies)

    @property
    def tensor_type(self) -> TensorType:
        return self.tensor

    @property
    def policies(self) -> tuple[SBP, ...]:
        """Compatibility spelling for early FlagMega checkpoints."""

        return self.axis_policies

    def to_data(self) -> dict[str, object]:
        return {
            "kind": "distributed",
            "tensor": self.tensor.to_data(),
            "axis_policies": [policy.to_data() for policy in self.axis_policies],
            "placement": self.placement.to_data(),
            "partial": None if self.partial is None else self.partial.to_data(),
            "exclusive": None if self.exclusive is None else self.exclusive.to_data(),
        }


def tensor_type(
    dtype: DataType | str,
    shape: Sequence[int | str | Dimension],
    *,
    layout: TensorLayout | None = None,
) -> TensorType:
    return TensorType(data_type(dtype), tuple(dim(value) for value in shape), layout or TensorLayout())


def logical_type(value: IRType) -> IRType:
    """Erase distribution while preserving tuple/reference structure."""

    if isinstance(value, DistributedType):
        return value.tensor
    if isinstance(value, TupleType):
        return TupleType(
            tuple(logical_type(field) for field in value.fields),
            value.is_variadic,
        )
    if isinstance(value, CallableType):
        return CallableType(
            logical_type(value.return_type),
            tuple(logical_type(parameter) for parameter in value.parameters),
        )
    if isinstance(value, RefType):
        return replace(value, fields=tuple((name, logical_type(field)) for name, field in value.fields))
    return value


def contains_distributed(value: IRType) -> bool:
    if isinstance(value, DistributedType):
        return True
    if isinstance(value, TupleType):
        return any(contains_distributed(field) for field in value.fields)
    if isinstance(value, CallableType):
        return contains_distributed(value.return_type) or any(
            contains_distributed(parameter) for parameter in value.parameters
        )
    if isinstance(value, RefType):
        return any(contains_distributed(field) for _, field in value.fields)
    return False


def type_from_data(data: Mapping[str, Any]) -> IRType:
    kind = data.get("kind")
    if kind == "any":
        return AnyType()
    if kind == "invalid":
        return InvalidType(str(data.get("reason", "")))
    if kind == "none":
        return NoneType()
    if kind == "quantized_tensor":
        return QuantizedTensorType.from_data(data)
    if kind == "tensor":
        return TensorType(
            data_type_from_data(data["dtype"]),
            tuple(Dimension.from_data(value) for value in data.get("shape", ())),
            TensorLayout.from_data(data.get("layout", {})),
        )
    if kind == "tuple":
        return TupleType(
            tuple(type_from_data(value) for value in data.get("fields", ())),
            bool(data.get("is_variadic", False)),
        )
    if kind == "callable":
        return CallableType(
            type_from_data(data["return_type"]),
            tuple(type_from_data(value) for value in data.get("parameters", ())),
        )
    if kind == "ref":
        return RefType(
            str(data["name"]),
            tuple((str(value["name"]), type_from_data(value["type"])) for value in data.get("fields", ())),
            tuple((name, type_from_data(value) if isinstance(value, Mapping) else value)
                  for name, value in data.get("parameters", {}).items()),
        )
    if kind == "distributed":
        tensor = type_from_data(data["tensor"])
        if not isinstance(tensor, TensorType):
            raise IRSchemaError("Distributed type must wrap a tensor type.")
        return DistributedType(
            tensor,
            tuple(sbp_from_data(value) for value in data.get("axis_policies", ())),
            placement_from_data(data["placement"]),
            None if data.get("partial") is None else _require_partial(sbp_from_data(data["partial"])),
            None if data.get("exclusive") is None else _require_exclusive(sbp_from_data(data["exclusive"])),
        )
    raise IRSchemaError(f"Unknown IR type kind {kind!r}.")


def _optional_int(value: object) -> int | None:
    return None if value is None else int(value)


def _require_partial(value: SBP) -> SBPPartial:
    if not isinstance(value, SBPPartial):
        raise IRSchemaError("DistributedType partial must decode to SBPPartial.")
    return value


def _require_exclusive(value: SBP) -> SBPExclusive:
    if not isinstance(value, SBPExclusive):
        raise IRSchemaError("DistributedType exclusive must decode to SBPExclusive.")
    return value
