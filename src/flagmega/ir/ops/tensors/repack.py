# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Change physical storage while preserving logical values."""

from collections.abc import Mapping
from dataclasses import replace

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import TensorLayout
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, input_parameter, op_definition
from flagmega.ir.ops.tensors.quantize import dense_tensor, quantized_tensor
from flagmega.ir.types.quantized_type import QuantizedTensorType, StorageLayout


@op_definition("tensors.repack", namespace="tensors", functional_name="repack")
class Repack(OpDefinition):
    value = input_parameter(dense_tensor | quantized_tensor)
    layout = attribute_parameter()

    @classmethod
    def normalize_attrs(cls, attributes):
        layout = super().normalize_attrs(attributes)["layout"]
        if isinstance(layout, Mapping):
            layout = StorageLayout.from_data(layout)
        if not isinstance(layout, StorageLayout):
            raise IRSchemaError("Repack requires a StorageLayout.")
        return {"layout": layout.to_data()}

    @classmethod
    def infer_type(cls, inputs, attrs):
        source = cls.value.type_of(inputs)
        layout = StorageLayout.from_data(attrs["layout"])
        if isinstance(source, QuantizedTensorType):
            return replace(source, layout=layout)
        order = tuple(reversed(range(source.rank))) if layout.kind == "col_major" else ()
        return replace(source, layout=TensorLayout(order=order, vector_lanes=source.layout.vector_lanes,
                                                   tag=layout.kind, storage=layout))
