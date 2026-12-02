# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Typed inputs, outputs and memory effects of the r000 native program cuts."""

from flagmega.errors import IRSchemaError
from flagmega.ir.memory_effect import MemoryEffect
from flagmega.ir.distributed_inference import all_broadcast, broadcast_ir_type
from flagmega.ir.model import DType, DistributedType, logical_type, tensor_type
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, input_parameter, op_definition
from flagmega.ir.type_pattern import is_tensor


PACKET_PROFILE = "llama-cuda-q8_1-input-sum/v1"
STAGE_SLOT_BYTES = 1_974_272
ENCODING_IDS = {"IQ3_S": 21, "IQ4_XS": 23, "Q6_K": 14}
BLOCK_BYTES = {"IQ3_S": 110, "IQ4_XS": 136, "Q6_K": 210}
STAGE_SHAPE = (8 * STAGE_SLOT_BYTES,)


def layer_formats(layer_id):
    if type(layer_id) is not int or not 0 <= layer_id < 40:
        raise IRSchemaError("Routed experts require a trunk layer ID in [0, 40).")
    return ("IQ4_XS" if layer_id == 39 else "IQ3_S",
            "Q6_K" if layer_id in (34, 38, 39) else "IQ4_XS")


def expert_extent(layer_id):
    gate_up, down = layer_formats(layer_id)
    return 2 * 512 * 8 * BLOCK_BYTES[gate_up] + 2048 * 2 * BLOCK_BYTES[down]


# An arena shape of None denotes a nonempty flat byte root. Its mapped/device
# ownership and extent relative to the descriptor are verified by the bank loader.
IDS = (DType.INT32, (1, 8), 4)
LAYERS = (DType.INT64, (40, 18), 8)
OFFSETS = (DType.INT64, (40, 256, 2), 8)
ARENA = (DType.UINT8, None, 128)
STAGE = (DType.UINT8, STAGE_SHAPE, 128)
HIDDEN_Q8 = (DType.UINT8, (1, 64, 36), 4)
ROUTE_Q8 = (DType.UINT8, (8, 16, 36), 4)
GATE_UP = (DType.FLOAT32, (2, 8, 512), 4)
PARTS = (DType.FLOAT32, (8, 2048), 4)


class _RoutedStage(OpDefinition):
    supports_broadcast_lifting = False
    const_evaluable = False
    result_memory_effects = (MemoryEffect.CHIP_WRITE,)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        if "layer_id" in attrs:
            gate_up, down = layer_formats(attrs["layer_id"])
            for role, expected in (("gate", gate_up), ("up", gate_up), ("down", down)):
                name = f"{role}_weight_encoding"
                if name in attrs and attrs[name] != expected:
                    raise IRSchemaError(f"{cls.op_name} requires {name}={expected} for this trunk layer.")
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        placement = None
        types = tuple(node.type for node in inputs)
        if any(isinstance(value, DistributedType) for value in types):
            placement = next(value.placement for value in types if isinstance(value, DistributedType))
            if (any(count != 1 for count in placement.hierarchy)
                    or not all(isinstance(value, DistributedType) and value.placement == placement
                               and all_broadcast(value) for value in types)):
                raise IRSchemaError(f"{cls.op_name} requires one complete buffer owner.")
        for parameter, (dtype, shape, _) in zip(cls.input_parameters, cls.operands, strict=True):
            value = logical_type(parameter.type_of(inputs))
            if shape is None:
                if (getattr(value, "rank", None) != 1 or not value.shape[0].is_fixed
                        or value.shape[0].fixed_value <= 0):
                    raise IRSchemaError(f"{cls.op_name} requires a nonempty static byte arena for {parameter.name}.")
                shape = value.shape
            if value != tensor_type(dtype, shape):
                raise IRSchemaError(f"{cls.op_name} requires contiguous scalar {dtype.value}{shape} for {parameter.name}.")
        result = tensor_type(*cls.result_spec[:2])
        return broadcast_ir_type(result, placement) if placement is not None else result

    @classmethod
    def evaluate(cls, node, arguments, context):
        from flagmega.evaluator.routed_experts import evaluate
        return evaluate(node, arguments, context)


def _read():
    return input_parameter(is_tensor(), memory_effect=MemoryEffect.CHIP_READ)


@op_definition("nn.routed_experts_hidden_q8", namespace="nn", functional_name="routed_experts_hidden_q8")
class RoutedExpertsHiddenQ8(_RoutedStage):
    hidden = _read()
    operands = ((DType.FLOAT32, (1, 2048), 4),)
    result_spec = HIDDEN_Q8


@op_definition("nn.routed_experts_gather", namespace="nn", functional_name="routed_experts_gather")
class RoutedExpertsGather(_RoutedStage):
    cold_mapped_base = _read()
    layer_desc = _read()
    expert_offsets = _read()
    ids = _read()
    layer_id = attribute_parameter()
    operands = (ARENA, LAYERS, OFFSETS, IDS)
    result_spec = STAGE


@op_definition("nn.routed_experts_gate_up", namespace="nn", functional_name="routed_experts_gate_up")
class RoutedExpertsGateUp(_RoutedStage):
    resident_base = _read()
    stage_base = _read()
    layer_desc = _read()
    expert_offsets = _read()
    ids = _read()
    packets = _read()
    # The loader verifies the 512 little-endian words against the pinned digest.
    iq3s_grid = _read()
    layer_id = attribute_parameter()
    gate_weight_encoding = attribute_parameter()
    up_weight_encoding = attribute_parameter()
    operands = (ARENA, STAGE, LAYERS, OFFSETS, IDS, HIDDEN_Q8, (DType.INT32, (512,), 4))
    result_spec = GATE_UP


@op_definition("nn.routed_experts_swiglu_q8", namespace="nn", functional_name="routed_experts_swiglu_q8")
class RoutedExpertsSwiGLUQ8(_RoutedStage):
    gate_up = _read()
    operands = (GATE_UP,)
    result_spec = ROUTE_Q8


@op_definition("nn.routed_experts_down", namespace="nn", functional_name="routed_experts_down")
class RoutedExpertsDown(_RoutedStage):
    resident_base = _read()
    stage_base = _read()
    layer_desc = _read()
    expert_offsets = _read()
    ids = _read()
    packets = _read()
    layer_id = attribute_parameter()
    down_weight_encoding = attribute_parameter()
    operands = (ARENA, STAGE, LAYERS, OFFSETS, IDS, ROUTE_Q8)
    result_spec = PARTS


@op_definition("nn.routed_experts_combine", namespace="nn", functional_name="routed_experts_combine")
class RoutedExpertsCombine(_RoutedStage):
    parts = _read()
    scores = _read()
    operands = (PARTS, (DType.FLOAT32, (1, 8), 4))
    result_spec = (DType.FLOAT32, (1, 2048), 4)


ROUTED_STAGES = {
    stage.op_name: stage for stage in (
        RoutedExpertsHiddenQ8, RoutedExpertsGather, RoutedExpertsGateUp,
        RoutedExpertsSwiGLUQ8, RoutedExpertsDown, RoutedExpertsCombine,
    )
}
