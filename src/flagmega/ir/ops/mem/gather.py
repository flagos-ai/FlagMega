# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic indexed asynchronous cross-domain gather operator.

Unifies MoE expert offload, large embedding table offload, and host KV-cache
page-in into one typed dataflow operator on ``QueueKind.COPY``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from flagmega.errors import IRSchemaError
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import (
    PURE,
    DistributedType,
    Effect,
    IRType,
    Node,
    TensorType,
    tensor_type,
)
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
    tensor_nbytes,
)
from flagmega.ir.types import DType, QuantizedTensorType
from flagmega.ir.types.type_pattern import is_ir_type

_INDEX_DTYPES = frozenset({DType.INT32, DType.INT64})


def _require_nonempty_str(value: object, label: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise IRSchemaError(f"{label} must be a non-empty stripped string, got {value!r}.")
    return value


@op_definition(
    "mem.gather",
    namespace="mem",
    functional_name="gather",
    display_name="Mem.Gather",
)
class MemGather(OpDefinition):
    supports_broadcast_lifting = False
    standalone_task_domain = True
    cross_device_domain = True
    execution_queue_kind = "copy"

    table = input_parameter(is_ir_type(), memory_effect=MemoryEffect.READ)
    indices = input_parameter(is_ir_type(), memory_effect=MemoryEffect.READ)
    dst_device_domain = attribute_parameter(positional=True)
    axis = attribute_parameter(default=0)
    prefetch_depth = attribute_parameter(default=2)
    dst_memory_space = attribute_parameter(default=None)

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        dst_domain = _require_nonempty_str(attrs["dst_device_domain"], "mem.gather dst_device_domain")
        axis = attrs["axis"]
        if type(axis) is not int or axis < 0:
            raise IRSchemaError(f"mem.gather axis must be a non-negative int, got {axis!r}.")
        prefetch_depth = attrs["prefetch_depth"]
        if type(prefetch_depth) is not int or prefetch_depth < 1:
            raise IRSchemaError(f"mem.gather prefetch_depth must be a positive int, got {prefetch_depth!r}.")
        raw_space = attrs.get("dst_memory_space")
        dst_space = None if raw_space is None else _require_nonempty_str(raw_space, "mem.gather dst_memory_space")
        return {
            **attrs,
            "dst_device_domain": dst_domain,
            "axis": axis,
            "prefetch_depth": prefetch_depth,
            "dst_memory_space": dst_space,
        }

    @classmethod
    def infer_effect(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> Effect:
        del inputs, attrs
        return PURE

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        table_type = cls.table.type_of(inputs)
        indices_type = cls.indices.type_of(inputs)
        indices_tensor = indices_type.tensor if isinstance(indices_type, DistributedType) else indices_type
        if not isinstance(indices_tensor, TensorType) or indices_tensor.dtype not in _INDEX_DTYPES:
            raise IRSchemaError(
                f"mem.gather indices must be an int32/int64 tensor, got {indices_type!r}."
            )
        axis = int(attrs["axis"])
        dst_domain = str(attrs["dst_device_domain"])

        if isinstance(table_type, QuantizedTensorType):
            if axis >= table_type.rank:
                raise IRSchemaError(f"mem.gather axis {axis} out of range for rank {table_type.rank}.")
            out_shape = table_type.shape[:axis] + indices_tensor.shape + table_type.shape[axis + 1:]
            return QuantizedTensorType(
                table_type.logical_dtype,
                out_shape,
                table_type.encoding,
                layout=table_type.layout,
                placement=table_type.placement,
                device_domain=dst_domain,
            )

        table_tensor = table_type.tensor if isinstance(table_type, DistributedType) else table_type
        if not isinstance(table_tensor, TensorType):
            raise IRSchemaError(
                "mem.gather table must be a TensorType, QuantizedTensorType, or DistributedType, "
                f"got {table_type!r}."
            )
        if axis >= table_tensor.rank:
            raise IRSchemaError(f"mem.gather axis {axis} out of range for rank {table_tensor.rank}.")
        out_shape = table_tensor.shape[:axis] + indices_tensor.shape + table_tensor.shape[axis + 1:]
        return tensor_type(table_tensor.dtype, out_shape, device_domain=dst_domain)

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        nbytes = tensor_nbytes(node.type)
        if nbytes is None:
            return OpCost.symbolic(notes=("mem.gather",))
        return OpCost.exact(bytes_read=nbytes, bytes_written=nbytes, notes=("mem.gather",))


__all__ = ["MemGather"]
