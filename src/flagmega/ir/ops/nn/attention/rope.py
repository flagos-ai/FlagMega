# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fused rotary position application over (rows, heads, head_dim) tensors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DistributedType, IRType, Node
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
    tensor_nbytes,
)
from flagmega.ir.ops.nn.norm.norm_common import is_float_dtype
from flagmega.ir.types.distributed_inference import all_broadcast, placement_of, tensor_of
from flagmega.ir.types.type_pattern import is_tensor


@op_definition(
    "nn.rope",
    namespace="nn",
    functional_name="rope",
    display_name="NN.Rope",
)
class Rope(OpDefinition):
    """Apply precomputed [cos, sin] rotary embeddings to (rows, heads, head_dim)."""
    distribution_strategy = "broadcast"

    standalone_task_domain = True
    value = input_parameter(is_tensor())
    table = input_parameter(is_tensor())
    interleaved = attribute_parameter(default=False)
    round_products = attribute_parameter(default=False)

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        if not isinstance(attrs["interleaved"], bool) or not isinstance(attrs["round_products"], bool):
            raise IRSchemaError("nn.rope interleaved and round_products must be bool.")
        return attrs

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        del attrs
        types = tuple(node.type for node in inputs)
        value, table = map(tensor_of, types)
        if value.rank != 3 or table.rank != 3:
            raise IRSchemaError("nn.rope requires rank-3 value (rows, heads, dim) and table (rows, 2, dim // 2).")
        if not is_float_dtype(value.dtype) or not is_float_dtype(table.dtype):
            raise IRSchemaError("nn.rope requires floating-point value and table tensors.")
        rows, heads, width = value.shape
        t_rows, pair, half = table.shape
        if not width.is_fixed or width.fixed_value % 2 != 0 or not heads.is_fixed:
            raise IRSchemaError("nn.rope requires fixed heads and fixed even head_dim.")
        if t_rows != rows or pair.fixed_value != 2 or not (0 < half.fixed_value <= width.fixed_value // 2):
            raise IRSchemaError(
                "nn.rope table shape must be (rows, 2, rotary_dim // 2) with 0 < rotary_dim <= head_dim."
            )
        if placement_of(*types) is not None and (
            not all(isinstance(item, DistributedType) and item.partial is None for item in types)
            or not all(all_broadcast(item) for item in types)
        ):
            raise IRSchemaError("nn.rope requires replicated broadcast operands when distributed.")
        return types[0]

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        size = tensor_nbytes(tensor_of(node.type))
        return OpCost(bytes_read=size, bytes_written=size, notes=("rope",))


__all__ = ["Rope"]
