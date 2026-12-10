# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Batch-one packed GDN state update with a Q8_1 output."""

import math
from types import SimpleNamespace

from flagmega.errors import IRSchemaError
from flagmega.ir.distributed_inference import all_broadcast, broadcast_type, placement_of, tensor_of
from flagmega.ir.memory_effect import MemoryEffect
from flagmega.ir.model import DType, TupleType, effect, tensor_type
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, input_parameter, op_definition, variadic_input_parameter
from flagmega.ir.type_pattern import is_ref, is_tensor
from flagmega.ir.types import VectorType

from .gdn_convolution import gated_delta_net_convolution
from .gdn_recurrent_core import gated_delta_net_recurrent_core

BF16_F32 = (DType.BFLOAT16, DType.FLOAT32)
STATE_VIEWS = {
    "convolution": (VectorType(DType.BFLOAT16, (8,)), (1, 1280, 3)),
    "recurrent": (VectorType(DType.FLOAT32, (4,)), (1, 48, 128, 32)),
}
CONV_WEIGHT_SHAPES = ((10240, 4), (10240, 1, 4))
GDN_ROWS = range(1, 7)


def tensor_views_for(rows):
    return {
        "qkv": (DType.BFLOAT16, (rows, 10240)),
        "z": (DType.BFLOAT16, (rows, 6144)),
        "projection_input": (DType.BFLOAT16, (rows, 5120)),
        "b_weight": (DType.UINT8, (48, 2720)),
        "a_weight": (DType.UINT8, (48, 2720)),
        "a_log": (BF16_F32, (48,)),
        "dt_bias": (BF16_F32, (48,)),
        "norm_weight": (BF16_F32, (128,)),
    }


def q8_view_for(rows):
    return DType.UINT8, (rows, 192, 36)


TENSOR_VIEWS = tensor_views_for(1)
Q8_VIEW = q8_view_for(1)
CONV_ATTRS = ("round_products", "round_before_activation", "accumulation_order")
RECURRENT_ATTRS = ("epsilon", "qk_norm_mode", "qk_norm_epsilon", "round_beta", "round_core",
                   "output_gate", "value_head_order")


@op_definition("nn.gdn_fused_q8", namespace="nn", functional_name="gdn_fused_q8",
               display_name="NN.GDNFusedQ8")
class GdnFusedQ8(OpDefinition):
    state = input_parameter(is_ref(), memory_effect=MemoryEffect.for_fields(
        convolution=MemoryEffect.READ_WRITE, recurrent=MemoryEffect.READ_WRITE))
    qkv = input_parameter(is_tensor())
    conv_weight = input_parameter(is_tensor())
    z = input_parameter(is_tensor())
    projection_input = input_parameter(is_tensor())
    b_weight = input_parameter(is_tensor())
    a_weight = input_parameter(is_tensor())
    a_log = input_parameter(is_tensor())
    dt_bias = input_parameter(is_tensor())
    norm_weight = input_parameter(is_tensor())
    state_out = variadic_input_parameter(is_ref(), memory_effect=MemoryEffect.for_fields(
        convolution=MemoryEffect.WRITE, recurrent=MemoryEffect.WRITE))

    round_products = attribute_parameter(default=True)
    round_before_activation = attribute_parameter(default=True)
    accumulation_order = attribute_parameter(default="current_first")
    epsilon = attribute_parameter(default=1e-6)
    qk_norm_mode = attribute_parameter(default="clamp")
    qk_norm_epsilon = attribute_parameter(default=1e-12)
    round_beta = attribute_parameter(default=True)
    round_core = attribute_parameter(default=False)
    output_gate = attribute_parameter(default="silu")
    value_head_order = attribute_parameter(default="tiled")

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        for name in ("round_products", "round_before_activation", "round_beta", "round_core"):
            if not isinstance(attrs[name], bool):
                raise IRSchemaError(f"Fused GDN {name} must be boolean.")
        for name, allowed in (
            ("accumulation_order", ("current_first", "chronological")),
            ("qk_norm_mode", ("clamp", "add")),
            ("output_gate", ("silu", "sigmoid")),
            ("value_head_order", ("tiled", "grouped")),
        ):
            if attrs[name] not in allowed:
                raise IRSchemaError(f"Unsupported fused GDN {name}.")
        for name in ("epsilon", "qk_norm_epsilon"):
            if not isinstance(attrs[name], (int, float)) or not math.isfinite(attrs[name]) or attrs[name] <= 0:
                raise IRSchemaError(f"Fused GDN {name} must be finite and positive.")
            attrs[name] = float(attrs[name])
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        state_type = cls.state.type_of(inputs)
        output_types = cls.state_out.type_of(inputs)
        if output_types not in ((), (state_type,)):
            raise IRSchemaError("GDN accepts at most one state_out with the same type as state.")
        expected_fields = tuple((name, tensor_type(*spec)) for name, spec in STATE_VIEWS.items())
        if state_type.fields != expected_fields:
            raise IRSchemaError("Fused GDN requires one layer of BF16 vec8 history and FP32 vec4 state.")

        types = {formal.name: formal.type_of(inputs) for formal in cls.input_parameters[1:-1]}
        placement = placement_of(*types.values())
        if placement is not None and (placement.hierarchy != (1,) or not all(map(all_broadcast, types.values()))):
            raise IRSchemaError("Fused GDN requires broadcast tensor operands on one chip.")
        qkv = tensor_of(types["qkv"])
        rows = qkv.shape[0].fixed_value if qkv.rank == 2 else None
        if rows not in GDN_ROWS:
            raise IRSchemaError("Fused GDN requires 1 to 6 static token rows.")
        for name, (dtype, shape) in tensor_views_for(rows).items():
            dtypes = dtype if isinstance(dtype, tuple) else (dtype,)
            if all(tensor_of(types[name]) != tensor_type(dt, shape) for dt in dtypes):
                raise IRSchemaError(f"Invalid fused GDN tensor {name}.")
        if all(tensor_of(types["conv_weight"]) != tensor_type(dtype, shape)
               for dtype in BF16_F32 for shape in CONV_WEIGHT_SHAPES):
            raise IRSchemaError("Fused GDN requires four convolution weights per channel.")
        result = tensor_type(*q8_view_for(rows))
        return TupleType((broadcast_type(result, placement) if placement else result, state_type))

    @classmethod
    def infer_effect(cls, inputs, attrs):
        return effect("read_write", "gated_delta_net_state")

    @classmethod
    def evaluate(cls, node, arguments, context):
        from flagmega.evaluator.iq4_q8 import evaluate_prepare
        from flagmega.ir.ops.math._iq4_q8 import Q8Contract

        state, qkv, weight, z, x, wb, wa, a_log, dt, gamma, *outputs = arguments
        state_out = outputs[0] if outputs else None
        qkv, _ = gated_delta_net_convolution(
            qkv=qkv, state=state, conv_weight=weight, conv_kernel_size=4, torch=context.torch, state_out=state_out,
            **{name: node.attrs[name] for name in CONV_ATTRS},
        )
        attrs = {name: node.attrs[name] for name in RECURRENT_ATTRS}
        attrs.update(num_key_heads=16, num_value_heads=48, key_head_dim=128, value_head_dim=128,
                     a_weight_encoding="IQ4_XS", b_weight_encoding="IQ4_XS")
        output, state = gated_delta_net_recurrent_core(
            state=state, qkv=qkv, z=z, projection_input=x, b_weight=wb, a_weight=wa,
            a_log=a_log, dt_bias=dt, norm_weight=gamma, attrs=attrs, torch=context.torch, state_out=state_out,
        )
        q8 = SimpleNamespace(attrs={"logical_k": 6144, "padded_k": 6144, "group_count": 192,
                                    "numerical_profile": Q8Contract.numerical_profile.default})
        return evaluate_prepare(q8, output, context), state
