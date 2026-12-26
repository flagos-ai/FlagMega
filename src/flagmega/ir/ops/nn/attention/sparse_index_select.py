# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Select sparse attention blocks by query and block-key similarity."""

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import tensor_type
from flagmega.ir.ops.core import (
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
    variadic_input_parameter,
)
from flagmega.ir.ops.tensors.quantize import dense_tensor
from flagmega.ir.types import DType

_FLOATS = {DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32}


@op_definition("nn.sparse_index_select", namespace="nn", functional_name="sparse_index_select")
class SparseIndexSelect(OpDefinition):
    query = input_parameter(dense_tensor)
    block_keys = input_parameter(dense_tensor)
    query_start_loc = variadic_input_parameter(dense_tensor)
    topk = attribute_parameter()

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        if type(attrs["topk"]) is not int or attrs["topk"] <= 0:
            raise IRSchemaError("Sparse index selection topk must be a positive integer.")
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        query, keys = (node.type for node in inputs[:2])
        if (query.rank not in {2, 3} or keys.rank not in {2, 3}
                or query.dtype not in _FLOATS or keys.dtype not in _FLOATS):
            raise IRSchemaError("Sparse selection expects floating-point queries and block keys.")
        if query.shape[-1] != keys.shape[-1]:
            raise IRSchemaError("Sparse selection query and key feature dimensions must match.")
        if len(inputs) != keys.rank:
            raise IRSchemaError("Batched block keys require exactly one query_start_loc operand.")
        if keys.rank == 3:
            offsets = inputs[2].type
            if offsets.rank != 1 or offsets.dtype not in (DType.INT32, DType.INT64):
                raise IRSchemaError("Sparse selection query_start_loc must be a vector of integer offsets.")
        blocks = keys.shape[-2]
        if blocks.maximum is not None and attrs["topk"] > blocks.maximum:
            raise IRSchemaError("Sparse selection topk exceeds the block count.")
        return tensor_type(DType.INT32, (*query.shape[:-1], attrs["topk"]))
