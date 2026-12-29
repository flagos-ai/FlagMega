# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Logical shapes for vector storage before and after moving lanes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DistributedType, IRType, Node, TensorType, tensor_type
from flagmega.ir.types import DType, VectorType
from flagmega.ir.types.dim_expr import try_div_exactly
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.distributed_type import SBPSplit, local_shape, scale_split_units
from flagmega.ir.types.tensor_geometry import normalize_axes as normalize_axes
from flagmega.ir.types.tensor_geometry import pack_physical as pack_physical
from flagmega.ir.types.tensor_geometry import unpack_physical as unpack_physical


class Pack:
    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        source_type = inputs[0].type
        value_type = tensor_of(source_type)
        element_type = value_type.dtype.elem_type if isinstance(value_type.dtype, VectorType) else value_type.dtype
        if element_type == DType.BOOL:
            raise IRSchemaError("F.tensors.pack does not support BooleanType; use a target mask-vector op.")
        lanes = tuple(int(value) for value in attrs["lanes"])
        axes = _pack_axes(attrs, len(lanes), value_type.rank)
        shape = list(value_type.shape)
        for axis, lane_product in axis_lane_products(lanes, axes).items():
            packed_extent = try_div_exactly(shape[axis], lane_product)
            if packed_extent is None:
                raise IRSchemaError(
                    f"F.tensors.pack axis {axis} extent {shape[axis]} is not provably divisible "
                    f"by {lane_product}; pad it before packing.")
            shape[axis] = packed_extent
        if isinstance(value_type.dtype, VectorType):
            dtype = VectorType(value_type.dtype.elem_type, (*lanes, *value_type.dtype.lanes))
        else:
            dtype = VectorType(value_type.dtype, lanes)
        packed = tensor_type(dtype, shape, layout=value_type.layout)
        if not isinstance(source_type, DistributedType):
            return packed
        policies = list(source_type.axis_policies)
        local = local_shape(source_type)
        for axis, lane_product in axis_lane_products(lanes, axes).items():
            policy = policies[axis]
            if not isinstance(policy, SBPSplit):
                continue
            if try_div_exactly(local[axis], lane_product) is None:
                raise IRSchemaError(
                    f"F.tensors.pack axis {axis} split boundary cuts lane group "
                    f"{lane_product}."
                )
            scaled = scale_split_units(policy, 1, lane_product)
            if scaled is None:
                raise IRSchemaError(
                    f"F.tensors.pack cannot scale axis {axis} split policy by "
                    f"lane group {lane_product}."
                )
            policies[axis] = scaled
        return DistributedType(
            packed,
            tuple(policies),
            source_type.placement,
            source_type.partial,
            source_type.exclusive,
        )

class Unpack:
    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        source_type = inputs[0].type
        value_type = tensor_of(source_type)
        if not isinstance(value_type.dtype, VectorType):
            raise IRSchemaError("F.tensors.unpack expects a VectorType tensor.")
        axes = _unpack_axes(attrs, value_type)
        if len(axes) > len(value_type.dtype.lanes):
            raise IRSchemaError("F.tensors.unpack cannot consume more axes than the VectorType has lanes.")
        consumed = value_type.dtype.lanes[:len(axes)]
        shape = list(value_type.shape)
        for axis, lane in zip(axes, consumed, strict=True):
            shape[axis] = shape[axis] * lane
        remaining = value_type.dtype.lanes[len(axes):]
        dtype = value_type.dtype.elem_type if not remaining else VectorType(value_type.dtype.elem_type, remaining)
        unpacked = tensor_type(dtype, shape, layout=value_type.layout)
        if not isinstance(source_type, DistributedType):
            return unpacked
        policies = list(source_type.axis_policies)
        products: dict[int, int] = {}
        for axis, lane in zip(axes, consumed, strict=True):
            products[axis] = products.get(axis, 1) * lane
        for axis, lane_product in products.items():
            policy = policies[axis]
            if not isinstance(policy, SBPSplit):
                continue
            scaled = scale_split_units(policy, lane_product, 1)
            if scaled is None:  # pragma: no cover - multiplying positive units is exact.
                raise IRSchemaError(
                    f"F.tensors.unpack cannot scale axis {axis} split policy."
                )
            policies[axis] = scaled
        return DistributedType(
            unpacked,
            tuple(policies),
            source_type.placement,
            source_type.partial,
            source_type.exclusive,
        )

def axis_lane_products(lanes: Sequence[int], axes: Sequence[int]) -> dict[int, int]:
    products: dict[int, int] = {}
    for lane, axis in zip(lanes, axes, strict=True):
        products[axis] = products.get(axis, 1) * lane
    return products


def _pack_axes(attrs: Mapping[str, object], lane_count: int, rank: int) -> tuple[int, ...]:
    values = tuple(int(value) for value in attrs["axes"]) if "axes" in attrs else (int(attrs["axis"]),) * lane_count
    return normalize_axes(values, rank)


def _ints(value: object, name: str) -> tuple[int, ...]:
    if isinstance(value, int) and not isinstance(value, bool):
        return (value,)
    if not isinstance(value, (tuple, list)) or any(
        isinstance(item, bool) or not isinstance(item, int) for item in value
    ):
        raise IRSchemaError(f"F.tensors.pack {name} must be an integer sequence.")
    return tuple(value)


def _positive_ints(value: object, name: str) -> tuple[int, ...]:
    values = _ints(value, name)
    if not values or any(item <= 0 for item in values):
        raise IRSchemaError(f"F.tensors.pack {name} must contain positive integers.")
    return values


def _product(values: Sequence[int]) -> int:
    result = 1
    for value in values:
        result *= value
    return result


def _unpack_axes(attrs: Mapping[str, object], value_type: TensorType) -> tuple[int, ...]:
    assert isinstance(value_type.dtype, VectorType)
    if "axes" in attrs:
        values = tuple(int(value) for value in attrs["axes"])
    else:
        values = (int(attrs["axis"]),) * len(value_type.dtype.lanes)
    return normalize_axes(values, value_type.rank)
