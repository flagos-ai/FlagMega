# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FlagMega scalar and vector data types."""

from flagmega.ir.types.data_type import (
    DataType,
    DType,
    MaskVectorStyle,
    MaskVectorType,
    PointerType,
    VectorType,
    data_type,
    data_type_from_data,
    data_type_to_data,
    vector_type,
)
from flagmega.ir.types.dim_expr import dim_lower_bound, dim_upper_bound, is_bounded_rows
from flagmega.ir.types.quantized_type import (
    QuantEncoding,
    QuantizedTensorType,
    StorageLayout,
    quant_encoding,
    quantized_tensor_type,
    registered_quant_encodings,
)

__all__ = [
    "QuantEncoding",
    "QuantizedTensorType",
    "StorageLayout",
    "quant_encoding",
    "quantized_tensor_type",
    "registered_quant_encodings",
    "DType",
    "DataType",
    "MaskVectorStyle",
    "MaskVectorType",
    "PointerType",
    "VectorType",
    "data_type",
    "data_type_from_data",
    "data_type_to_data",
    "dim_lower_bound",
    "dim_upper_bound",
    "is_bounded_rows",
    "vector_type",
]
