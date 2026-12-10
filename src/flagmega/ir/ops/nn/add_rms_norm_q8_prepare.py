# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fused residual RMSNorm and Q8_1 activation preparation."""

from math import isfinite

from flagmega.errors import IRSchemaError
from flagmega.ir.distributed_inference import all_broadcast, broadcast_ir_type, tensor_of
from flagmega.ir.model import DType, DistributedType, Effect, EffectKind, TupleType, tensor_type
from flagmega.ir.ops.core import attribute_parameter, input_parameter, op_definition
from flagmega.ir.ops.math._iq4_q8 import Q8Contract, bind_q8_attributes
from flagmega.ir.type_pattern import is_tensor
from flagmega.ir.types import VectorType

WIDTH = 5120
SUPPORTED_ROWS = range(1, 7)
SCALES = (tensor_type(DType.FLOAT32, (WIDTH,)),
          tensor_type(VectorType(DType.FLOAT32, (8,)), (WIDTH // 8,)))


def activation_types(rows):
    return (tensor_type(DType.BFLOAT16, (rows, WIDTH)),
            tensor_type(VectorType(DType.BFLOAT16, (8,)), (rows, WIDTH // 8)))


def activation_rows(ir_type):
    value = tensor_of(ir_type)
    if value.rank != 2 or not value.shape[0].is_fixed:
        return None
    rows = value.shape[0].fixed_value
    return rows if rows in SUPPORTED_ROWS and value in activation_types(rows) else None


def stats_type(rows):
    return tensor_type(DType.FLOAT32, (1, rows, 1))


def q8_type(rows):
    return tensor_type(DType.UINT8, (rows, WIDTH // 32, 36))


ACTIVATIONS = activation_types(1)
STATS = stats_type(1)
Q8 = q8_type(1)


def normalize_rms_q8_attrs(attrs):
    epsilon = float(attrs["epsilon"])
    if not isfinite(epsilon) or epsilon <= 0:
        raise IRSchemaError("RMSNorm Q8 preparation requires finite positive epsilon.")
    if (attrs["logical_k"], attrs["source_dtype"]) != (WIDTH, "bfloat16"):
        raise IRSchemaError("RMSNorm Q8 preparation requires D=5120 and BF16.")
    return {**attrs, "epsilon": epsilon}


def complete_operands(*types):
    distributed = [value for value in types if isinstance(value, DistributedType)]
    return not distributed or (
        len(distributed) == len(types)
        and all(all_broadcast(value) and value.placement.size == 1 for value in distributed)
        and len({value.placement for value in distributed}) == 1
    )


def q8_result(value):
    packed = q8_type(activation_rows(value))
    return broadcast_ir_type(packed, value.placement) if isinstance(value, DistributedType) else packed


def q8_effect(attrs):
    return Effect(EffectKind.READ_WRITE, "q8-activation:" + attrs["source_version_key"])


def normalized_bf16(value, stats, scale, epsilon):
    wide = value.reshape(-1, WIDTH).float()
    inv_rms = (stats.reshape(-1, 1) / WIDTH).clamp_min(0.0).add(epsilon).rsqrt()
    return (wide * inv_rms * scale.reshape(WIDTH).float() + 0.0).to(value.dtype)


@op_definition("nn.add_rms_norm_q8_prepare", namespace="nn", functional_name="add_rms_norm_q8_prepare",
               display_name="NN.AddRMSNormQ8Prepare")
@bind_q8_attributes
class AddRMSNormQ8Prepare(Q8Contract):
    supports_broadcast_lifting = False
    source = input_parameter(is_tensor())
    addend = input_parameter(is_tensor())
    scale = input_parameter(is_tensor())
    epsilon = attribute_parameter()
    inplace_output_parameters = (addend, None)

    @classmethod
    def normalize_attrs(cls, attributes):
        return normalize_rms_q8_attrs(super().normalize_attrs(attributes))

    @classmethod
    def infer_type(cls, inputs, attrs):
        source, addend, scale = (node.type for node in inputs)
        if (source != addend or activation_rows(addend) is None or tensor_of(scale) not in SCALES
                or not complete_operands(source, addend, scale)):
            raise IRSchemaError("Residual RMSNorm Q8 requires complete, contiguous BF16 activations and FP32 scale.")
        return TupleType((addend, q8_result(addend)))

    @classmethod
    def infer_effect(cls, inputs, attrs):
        return q8_effect(attrs)

    @classmethod
    def evaluate(cls, node, arguments, context):
        from flagmega.evaluator.iq4_q8 import evaluate_prepare

        source, addend, scale = arguments
        residual = (source + addend).to(addend.dtype)
        stats = residual.reshape(-1, WIDTH).float().square().sum(dim=1)
        norm = normalized_bf16(residual, stats, scale, node.attrs["epsilon"])
        return residual, evaluate_prepare(node, norm, context)


__all__ = ["AddRMSNormQ8Prepare"]
