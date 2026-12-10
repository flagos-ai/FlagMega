# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Selected native expert down projections followed by ordered weighted reduction."""

from flagmega.errors import IRSchemaError
from flagmega.ir.distributed_inference import all_broadcast, broadcast_ir_type, placement_of, tensor_of
from flagmega.ir.memory_effect import MemoryEffect
from flagmega.ir.model import DType, tensor_type
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, input_parameter, op_definition
from flagmega.ir.ops.math._block_scaled import block_scaled_linear
from flagmega.ir.ops.math._quantized import BLOCK_BYTES
from flagmega.ir.type_pattern import has_rank, is_tensor


ACTIVATION_QUANTIZATION = {"IQ4_XS": "ggml_q8_1_fp32", "Q5_K": "ggml_q8_1_ds4"}


@op_definition("nn.routed_bank_down", namespace="nn", functional_name="routed_bank_down")
class RoutedBankDown(OpDefinition):
    value = input_parameter(is_tensor() & has_rank(2), memory_effect=MemoryEffect.CHIP_READ)
    router_expert_ids = input_parameter(is_tensor() & has_rank(2), memory_effect=MemoryEffect.CHIP_READ)
    down_weight = input_parameter(is_tensor() & has_rank(3), memory_effect=MemoryEffect.CHIP_READ)
    router_expert_weights = input_parameter(is_tensor() & has_rank(2), memory_effect=MemoryEffect.CHIP_READ)
    weight_encoding = attribute_parameter(default="IQ4_XS")
    activation_quantization = attribute_parameter(default="ggml_q8_1_fp32")
    output_dtype = attribute_parameter(default="float32")
    result_memory_effects = (MemoryEffect.CHIP_WRITE,)
    supports_broadcast_lifting = False
    const_evaluable = False

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        mode = ACTIVATION_QUANTIZATION.get(attrs["weight_encoding"])
        if mode is None or mode != attrs["activation_quantization"] or attrs["output_dtype"] != "float32":
            raise IRSchemaError("Routed down requires native IQ4_XS or Q5_K with the corresponding Q8_1 mode and FP32 output.")
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        types = tuple(node.type for node in inputs)
        value, ids, bank, scores = map(tensor_of, types)
        if not all(dim.is_fixed and dim.fixed_value > 0 for tensor in (value, ids, bank, scores) for dim in tensor.shape):
            raise IRSchemaError("Routed down requires positive static extents.")
        routes, width = (dim.fixed_value for dim in value.shape)
        experts, rows, row_bytes = (dim.fixed_value for dim in bank.shape)
        if (value.dtype != DType.FLOAT32 or ids.dtype not in {DType.INT32, DType.INT64}
                or ids.shape != tensor_type(ids.dtype, (1, routes)).shape
                or scores.dtype != DType.FLOAT32 or scores.shape != ids.shape
                or bank.dtype != DType.UINT8 or routes > experts or width % 256
                or row_bytes != width // 256 * BLOCK_BYTES[attrs["weight_encoding"]]):
            raise IRSchemaError("Routed down requires FP32 activations and scores, integer route IDs, and a matching byte bank.")
        result = tensor_type("float32", (1, rows))
        placement = placement_of(*types)
        if placement is None:
            return result
        if any(extent != 1 for extent in placement.hierarchy) or not all(map(all_broadcast, types)):
            raise IRSchemaError("Routed down requires one complete buffer owner.")
        return broadcast_ir_type(result, placement)

    @classmethod
    def evaluate(cls, node, arguments, context):
        value, ids, bank, scores = arguments
        torch = context.torch
        selected = bank.index_select(0, ids.reshape(-1).long())
        scale = value.new_ones((bank.shape[1], value.shape[1] // 256))
        result = None
        for activation, weight, score in zip(value.split(1), selected, scores[0], strict=True):
            down = block_scaled_linear(
                activation, weight, scale, block_n=1, block_k=256, output_dtype=torch.float32,
                weight_encoding=node.attrs["weight_encoding"],
                activation_quantization=node.attrs["activation_quantization"],
            )
            weighted = down * score
            result = weighted if result is None else result + weighted
        return result
