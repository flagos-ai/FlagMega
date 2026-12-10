# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""One-token SwiGLU over selected native IQ4_XS expert rows."""

from flagmega.errors import IRSchemaError
from flagmega.ir.distributed_inference import all_broadcast, broadcast_ir_type, placement_of, tensor_of
from flagmega.ir.memory_effect import MemoryEffect
from flagmega.ir.model import DType, tensor_type
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, input_parameter, op_definition
from flagmega.ir.ops.math._block_scaled import ggml_q8_1_dequantize
from flagmega.ir.ops.math._quantized import BLOCK_BYTES, block_elements, native_linear
from flagmega.ir.type_pattern import has_rank, is_tensor


GATE_UP_CONTRACT = {
    "weight_encoding": "IQ4_XS",
    "activation_quantization": "ggml_q8_1_fp32",
    "activation": "silu",
    "output_dtype": "float32",
}


@op_definition("nn.routed_bank_gate_up", namespace="nn", functional_name="routed_bank_gate_up")
class RoutedBankGateUp(OpDefinition):
    value = input_parameter(is_tensor() & has_rank(2), memory_effect=MemoryEffect.CHIP_READ)
    router_expert_ids = input_parameter(is_tensor() & has_rank(2), memory_effect=MemoryEffect.CHIP_READ)
    gate_weight = input_parameter(is_tensor() & has_rank(3), memory_effect=MemoryEffect.CHIP_READ)
    up_weight = input_parameter(is_tensor() & has_rank(3), memory_effect=MemoryEffect.CHIP_READ)
    weight_encoding = attribute_parameter(default=GATE_UP_CONTRACT["weight_encoding"])
    activation_quantization = attribute_parameter(default=GATE_UP_CONTRACT["activation_quantization"])
    activation = attribute_parameter(default=GATE_UP_CONTRACT["activation"])
    output_dtype = attribute_parameter(default=GATE_UP_CONTRACT["output_dtype"])
    result_memory_effects = (MemoryEffect.CHIP_WRITE,)
    supports_broadcast_lifting = False
    const_evaluable = False

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        if attrs != GATE_UP_CONTRACT:
            raise IRSchemaError("Routed gate/up requires IQ4_XS, FP32 Q8_1, SiLU and FP32 output.")
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        types = tuple(node.type for node in inputs)
        value, ids, gate, up = map(tensor_of, types)
        tensors = (value, ids, gate, up)
        if not all(dim.is_fixed and dim.fixed_value > 0 for tensor in tensors for dim in tensor.shape):
            raise IRSchemaError("Routed gate/up requires positive static extents.")
        token, width = (dim.fixed_value for dim in value.shape)
        index_token, routes = (dim.fixed_value for dim in ids.shape)
        experts, rows, row_bytes = (dim.fixed_value for dim in gate.shape)
        encoding = attrs["weight_encoding"]
        block = block_elements(encoding)
        if (token != 1 or index_token != 1 or routes > experts
                or value.dtype != DType.FLOAT32 or ids.dtype not in {DType.INT32, DType.INT64}
                or gate.dtype != DType.UINT8 or gate != up
                or width % block or row_bytes != width // block * BLOCK_BYTES[encoding]):
            raise IRSchemaError("Routed gate/up requires one FP32 token, integer route IDs and matching IQ4_XS banks.")
        result = tensor_type("float32", (routes, rows))
        placement = placement_of(*types)
        if placement is None:
            return result
        if any(extent != 1 for extent in placement.hierarchy) or not all(map(all_broadcast, types)):
            raise IRSchemaError("Routed gate/up requires one complete buffer owner.")
        return broadcast_ir_type(result, placement)

    @classmethod
    def evaluate(cls, node, arguments, context):
        value, ids, gate, up = arguments
        torch = context.torch
        quantized = ggml_q8_1_dequantize(value, fp32=True)
        encoding = node.attrs["weight_encoding"]
        chosen = ids.reshape(-1).long()
        rows = gate.shape[1]
        gate, up = (native_linear(quantized, bank.index_select(0, chosen).flatten(0, 1), encoding).reshape(-1, rows)
                    for bank in (gate, up))
        return torch.nn.functional.silu(gate) * up
