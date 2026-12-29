# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Multiply token features by the matrices of their selected experts."""

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import tensor_type
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, input_parameter, op_definition
from flagmega.ir.ops.tensors.quantize import dense_tensor, quantized_tensor
from flagmega.ir.types import DType, QuantizedTensorType, data_type

_FLOATS = {DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32}


@op_definition("nn.grouped_matmul", namespace="nn", functional_name="grouped_matmul")
class GroupedMatmul(OpDefinition):
    distribution_strategy = "broadcast"
    standalone_task_domain = True
    value = input_parameter(dense_tensor)
    weights = input_parameter(dense_tensor | quantized_tensor)
    expert_indices = input_parameter(dense_tensor)
    transpose_weight = attribute_parameter(default=True)
    dtype = attribute_parameter(default=None)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        if type(attrs["transpose_weight"]) is not bool:
            raise IRSchemaError("Grouped matmul transpose_weight must be boolean.")
        if attrs["dtype"] is not None:
            dtype = data_type(attrs["dtype"])
            if dtype not in _FLOATS:
                raise IRSchemaError("Grouped matmul requires a floating-point output dtype.")
            attrs["dtype"] = dtype.value
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        value, weights, indices = (parameter.type_of(inputs) for parameter in cls.input_parameters)
        weight_dtype = weights.logical_dtype if isinstance(weights, QuantizedTensorType) else weights.dtype
        if (value.rank not in {2, 3} or value.dtype not in _FLOATS or weights.rank != 3
                or weight_dtype not in (_FLOATS | {DType.FLOAT8_E4M3FN})):
            raise IRSchemaError("Grouped matmul expects floating-point token features and rank-three expert weights.")
        if indices.rank != 2 or indices.dtype not in (DType.INT32, DType.INT64):
            raise IRSchemaError("Expert indices must be an integer tensor [tokens, routes].")
        if value.shape[0] != indices.shape[0] or (value.rank == 3 and value.shape[1] != indices.shape[1]):
            raise IRSchemaError("Grouped matmul token and route dimensions must match its expert indices.")
        k_axis, n_axis = (2, 1) if attrs["transpose_weight"] else (1, 2)
        if value.shape[-1] != weights.shape[k_axis]:
            raise IRSchemaError("Grouped matmul reduction dimensions must match.")
        return tensor_type(attrs["dtype"] or value.dtype, (*indices.shape, weights.shape[n_axis]))
