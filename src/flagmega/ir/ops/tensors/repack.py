# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Change physical storage while preserving logical values."""

from collections.abc import Mapping
from dataclasses import replace

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import TensorLayout
from flagmega.ir.formats.weight_storage import (
    materialize_weight_storage,
    normalize_weight_storage,
    verify_weight_storage,
    weight_storage_type,
)
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    attribute_parameter,
    op_definition,
    tensor_nbytes,
    variadic_input_parameter,
)
from flagmega.ir.ops.tensors.bitcast import Bitcast
from flagmega.ir.types import data_type, data_type_from_data, data_type_to_data
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.quantized_type import QuantizedTensorType, StorageLayout
from flagmega.ir.types.type_pattern import is_tensor, is_type
from flagmega.ir.types.vector_storage import Pack, Unpack, _pack_axes, _unpack_axes


@op_definition("tensors.repack", namespace="tensors", functional_name="repack")
class Repack(OpDefinition):
    distribution_strategy = "type_inference"
    value = variadic_input_parameter(is_tensor() | is_type(
        lambda value: isinstance(value, QuantizedTensorType), "quantized tensor",
    ))
    layout = attribute_parameter(default=None)
    dtype = attribute_parameter(default=None)
    transform = attribute_parameter(default=None)
    options = attribute_parameter(default=None)
    lanes = attribute_parameter(default=None)
    axes = attribute_parameter(default=None)
    axis = attribute_parameter(default=None)
    const_evaluable = True
    numpy_materializable = True

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        layout, dtype, transform = (attrs[key] for key in ("layout", "dtype", "transform"))
        lanes, axes, axis = (attrs[key] for key in ("lanes", "axes", "axis"))
        vector = any(value is not None for value in (lanes, axes, axis))
        if sum((layout is not None, dtype is not None, transform is not None, vector)) != 1:
            raise IRSchemaError("Repack requires one destination storage layout, element type or weight format.")
        if transform is not None:
            return normalize_weight_storage({"transform": transform, "options": attrs["options"]})
        if attrs["options"] is not None:
            raise IRSchemaError("Repack options require a weight format.")
        if vector:
            if axes is not None and axis is not None:
                raise IRSchemaError("Repack accepts either axes or axis.")
            normalized = {}
            if lanes is not None:
                values = (lanes,) if type(lanes) is int else tuple(lanes)
                if not values or any(type(lane) is not int or lane <= 0 for lane in values):
                    raise IRSchemaError("Repack lane extents must be positive integers.")
                normalized["lanes"] = values
            if axes is not None:
                axes = (axes,) if type(axes) is int else tuple(axes)
                if not axes or any(type(item) is not int for item in axes) or (
                    lanes is not None and len(axes) != len(normalized["lanes"])
                ):
                    raise IRSchemaError("Repack axes must match the vector dimensions.")
                return {**normalized, "axes": axes}
            if axis is not None and type(axis) is not int:
                raise IRSchemaError("Repack axis must be an integer.")
            return {**normalized, "axis": -1 if axis is None else axis}
        if dtype is not None:
            if isinstance(dtype, dict):
                dtype = data_type_from_data(dtype)
            return {"dtype": data_type_to_data(data_type(dtype))}
        if isinstance(layout, Mapping):
            layout = StorageLayout.from_data(layout)
        if not isinstance(layout, StorageLayout):
            raise IRSchemaError("Repack requires a StorageLayout.")
        return {"layout": layout.to_data()}

    @classmethod
    def infer_type(cls, inputs, attrs):
        if "transform" in attrs:
            return weight_storage_type(inputs, attrs)
        if len(inputs) != 1:
            raise IRSchemaError("Repack requires one input for a layout or element type change.")
        if "dtype" in attrs:
            return Bitcast.infer_type(inputs, attrs)
        if "lanes" in attrs:
            return Pack.infer_type(inputs, attrs)
        if "axes" in attrs or "axis" in attrs:
            return Unpack.infer_type(inputs, attrs)
        source = inputs[0].type
        layout = StorageLayout.from_data(attrs["layout"])
        if isinstance(source, QuantizedTensorType):
            return replace(source, layout=layout)
        order = tuple(reversed(range(source.rank))) if layout.kind == "col_major" else ()
        return replace(source, layout=TensorLayout(order=order, vector_lanes=source.layout.vector_lanes,
                                                   tag=layout.kind, storage=layout))

    @classmethod
    def verify(cls, node, module):
        super().verify(node, module)
        if "transform" in node.attrs:
            verify_weight_storage(node, module)

    @classmethod
    def cost(cls, node):
        if node.attrs.get("transform") != "fp8_pow2":
            return super().cost(node)
        size = sum(tensor_nbytes(field) for field in node.type.fields)
        return OpCost(bytes_read=size, bytes_written=size, notes=("offline-fp8-requantization",))

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        if "transform" in node.attrs:
            return materialize_weight_storage(node, arguments, context)
        if "dtype" in node.attrs:
            return Bitcast.materialize_numpy(node, arguments, context)
        if "lanes" in node.attrs:
            source = tensor_of(context.types[node.inputs[0]])
            lanes = tuple(node.attrs["lanes"])
            axes = _pack_axes(node.attrs, len(lanes), source.rank)
            return context.pack(arguments[0], source.rank, lanes, axes, getattr(source.dtype, "lanes", ()))
        if "axes" in node.attrs or "axis" in node.attrs:
            from flagmega.ir.types.vector_storage import unpack_physical

            source = tensor_of(context.types[node.inputs[0]])
            return unpack_physical(arguments[0], source.rank, source.dtype.lanes, _unpack_axes(node.attrs, source))
        return arguments[0]
