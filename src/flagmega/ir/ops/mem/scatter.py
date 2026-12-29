# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic indexed asynchronous cross-domain scatter operator."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from flagmega.errors import IRSchemaError
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import (
    DistributedType,
    Effect,
    IRType,
    Node,
    TensorType,
    effect,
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


@op_definition(
    "mem.scatter",
    namespace="mem",
    functional_name="scatter",
    display_name="Mem.Scatter",
)
class MemScatter(OpDefinition):
    supports_broadcast_lifting = False
    standalone_task_domain = True
    cross_device_domain = True
    execution_queue_kind = "copy"

    table = input_parameter(is_ir_type(), memory_effect=MemoryEffect.READ_WRITE)
    indices = input_parameter(is_ir_type(), memory_effect=MemoryEffect.READ)
    values = input_parameter(is_ir_type(), memory_effect=MemoryEffect.READ)
    axis = attribute_parameter(default=0)

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        axis = attrs["axis"]
        if type(axis) is not int or axis < 0:
            raise IRSchemaError(f"mem.scatter axis must be a non-negative int, got {axis!r}.")
        return {**attrs, "axis": axis}

    @classmethod
    def infer_effect(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> Effect:
        del inputs, attrs
        return effect("read_write", "mem_scatter")

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        table_type = cls.table.type_of(inputs)
        indices_type = cls.indices.type_of(inputs)
        values_type = cls.values.type_of(inputs)
        indices_tensor = indices_type.tensor if isinstance(indices_type, DistributedType) else indices_type
        if not isinstance(indices_tensor, TensorType) or indices_tensor.dtype not in _INDEX_DTYPES:
            raise IRSchemaError(
                f"mem.scatter indices must be an int32/int64 tensor, got {indices_type!r}."
            )
        axis = int(attrs["axis"])
        table_base = table_type.tensor if isinstance(table_type, DistributedType) else table_type
        values_base = values_type.tensor if isinstance(values_type, DistributedType) else values_type
        if not isinstance(table_base, (TensorType, QuantizedTensorType)):
            raise IRSchemaError(f"mem.scatter table must be a tensor type, got {table_type!r}.")
        if not isinstance(values_base, (TensorType, QuantizedTensorType)):
            raise IRSchemaError(f"mem.scatter values must be a tensor type, got {values_type!r}.")
        if axis >= table_base.rank:
            raise IRSchemaError(f"mem.scatter axis {axis} out of range for rank {table_base.rank}.")
        expected_shape = table_base.shape[:axis] + indices_tensor.shape + table_base.shape[axis + 1:]
        if values_base.shape != expected_shape:
            raise IRSchemaError(
                f"mem.scatter values shape {values_base.shape} does not match expected {expected_shape}."
            )
        return table_type

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        nbytes = tensor_nbytes(node.type)
        if nbytes is None:
            return OpCost.symbolic(notes=("mem.scatter",))
        return OpCost.exact(bytes_read=nbytes, bytes_written=nbytes, notes=("mem.scatter",))


__all__ = ["MemScatter"]
