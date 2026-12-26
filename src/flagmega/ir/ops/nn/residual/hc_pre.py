# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Grouped stream normalization and low-rank gating."""

from math import prod

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import NoneType, TupleType, tensor_type
from flagmega.ir.ops.core import (
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
    variadic_input_parameter,
)
from flagmega.ir.ops.nn.moe.routed_experts import ROUTED_ACC_SCALE, ordered_combine, routed_parts_shape
from flagmega.ir.ops.nn.residual.hc_pre_projections import Hc8UpCollapse as Hc8UpCollapse
from flagmega.ir.ops.nn.residual.hc_pre_projections import HcNormDownGate as HcNormDownGate
from flagmega.ir.ops.nn.residual.hc_pre_projections import HcUpCollapse as HcUpCollapse
from flagmega.ir.ops.nn.residual.hc_pre_rows import Hc8PreMix as Hc8PreMix
from flagmega.ir.ops.nn.residual.hc_pre_rows import HcInjectNormRows as HcInjectNormRows
from flagmega.ir.ops.nn.residual.hc_pre_rows import HcInjectRoutedRows as HcInjectRoutedRows
from flagmega.ir.ops.nn.residual.hc_pre_rows import HcUpCollapseRows as HcUpCollapseRows
from flagmega.ir.ops.nn.residual.hc_pre_types import _HC_COUNT as _HC_COUNT
from flagmega.ir.ops.nn.residual.hc_pre_types import _HC_DOWN_TILE as _HC_DOWN_TILE
from flagmega.ir.ops.nn.residual.hc_pre_types import _HC_PACKED as _HC_PACKED
from flagmega.ir.ops.nn.residual.hc_pre_types import _HC_RANK as _HC_RANK
from flagmega.ir.ops.nn.residual.hc_pre_types import _HC_UP_TILE as _HC_UP_TILE
from flagmega.ir.ops.nn.residual.hc_pre_types import _HC_WIDTH as _HC_WIDTH
from flagmega.ir.ops.nn.residual.hc_pre_types import _TILED_LAYOUTS as _TILED_LAYOUTS
from flagmega.ir.ops.nn.residual.hc_pre_types import _TILED_U8 as _TILED_U8
from flagmega.ir.ops.nn.residual.hc_pre_types import _broadcast_result as _broadcast_result
from flagmega.ir.ops.nn.residual.hc_pre_types import _f32_matrix, _finite, _normalize_residual_rounding, _positive_int
from flagmega.ir.ops.nn.residual.hc_pre_values import _decode_planar as _decode_planar
from flagmega.ir.ops.nn.residual.hc_pre_values import _numpy_bf16 as _numpy_bf16
from flagmega.ir.ops.nn.residual.hc_pre_values import _numpy_f32 as _numpy_f32
from flagmega.ir.ops.nn.residual.hc_pre_values import _numpy_sigmoid
from flagmega.ir.types import DType
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.type_pattern import has_rank, is_none, is_tensor


@op_definition("nn.hc_pre_norm", namespace="nn", functional_name="hc_pre_norm", display_name="NN.HcPreNorm")
class HcPreNorm(OpDefinition):
    @classmethod
    def construct_functional(cls, streams, residual, norm_weight, *injection, **kwargs):
        from flagmega.ir.ops.builtin.none import NoneValue

        return cls.construct(
            streams, NoneValue.construct() if residual is None else residual, norm_weight, *injection, **kwargs,
        )

    streams = input_parameter(is_tensor() & (has_rank(2) | has_rank(3)))
    residual = input_parameter((is_tensor() & (has_rank(2) | has_rank(3))) | is_none())
    norm_weight = input_parameter(is_tensor())
    injection = variadic_input_parameter(is_tensor() & has_rank(2))
    hc_count = attribute_parameter()
    epsilon = attribute_parameter()
    weight_bias = attribute_parameter(default=0.0)
    output_dtype = attribute_parameter(default="float32")
    round_residual_product = attribute_parameter(default=False)
    round_output_bf16 = attribute_parameter(default=False)
    emit_inv_rms = attribute_parameter(default=False)
    inplace_output_parameters = (streams, None)
    const_evaluable = True
    numpy_materializable = True

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = _finite(super().normalize_attrs(attributes), ("epsilon", "weight_bias"))
        _positive_int(attrs["hc_count"], "hc_count")
        if attrs["epsilon"] <= 0 or attrs["output_dtype"] not in (DType.FLOAT32, DType.BFLOAT16):
            raise IRSchemaError("HcPreNorm requires positive epsilon and FP32 or BF16 output.")
        attrs["output_dtype"] = DType(attrs["output_dtype"]).value
        if type(attrs["round_output_bf16"]) is not bool:
            raise IRSchemaError("HcPreNorm stream rounding must be boolean.")
        if not attrs["round_output_bf16"]:
            del attrs["round_output_bf16"]
        if type(attrs["emit_inv_rms"]) is not bool:
            raise IRSchemaError("HcPreNorm inverse RMS output flag must be boolean.")
        if not attrs["emit_inv_rms"]:
            del attrs["emit_inv_rms"]
        return _normalize_residual_rounding(attrs)

    @classmethod
    def infer_type(cls, inputs, attrs):
        streams = tensor_of(cls.streams.type_of(inputs))
        count = attrs["hc_count"]
        tokens, *features = streams.shape
        if (streams.dtype not in (DType.FLOAT32, DType.BFLOAT16) or not all(axis.is_fixed for axis in features)
                or (streams.rank == 3 and (features[0].fixed_value != count
                                           or tokens.minimum is None or tokens.minimum < 2))):
            raise IRSchemaError("HcPreNorm requires FP32 or BF16 streams with fixed feature dimensions.")
        residual_type = cls.residual.type_of(inputs)
        residual = not isinstance(residual_type, NoneType)
        width = prod(axis.fixed_value for axis in features)
        inj_types = cls.injection.type_of(inputs)
        if len(inj_types) not in (0, 1, 3, 4):
            raise IRSchemaError("HcPreNorm requires gates alone or with shared logits and routed values.")
        if len(inj_types) >= 3:
            logit, routed, *route_scores = map(tensor_of, inj_types[1:])
            if route_scores:
                matches = (routed.dtype in (DType.FLOAT32, DType.BFLOAT16)
                           and routed_parts_shape(routed, route_scores[0], parts_dtype=routed.dtype)
                           == tensor_type(DType.FLOAT32, (tokens, width // count)).shape)
            else:
                matches = (routed.dtype in (DType.FLOAT32, DType.INT32)
                           and routed == tensor_type(routed.dtype, (tokens, width // count)))
            if not matches or logit != tensor_type(DType.FLOAT32, (tokens, 1)):
                raise IRSchemaError("HcPreNorm routed injection requires matching logits and routed rows.")
        if inj_types:
            inj = tensor_of(inj_types[0])
            delta_dtypes = (DType.FLOAT32, DType.BFLOAT16) if len(inj_types) >= 3 else (DType.FLOAT32,)
            if (not residual or inj.dtype != DType.FLOAT32
                    or inj.shape[0] != tokens or inj.shape[1].value != count
                    or all(tensor_of(residual_type) != tensor_type(dtype, (tokens, width // count))
                           for dtype in delta_dtypes)):
                raise IRSchemaError("HcPreNorm hyper-injection requires FP32 value and injection rows.")
        elif residual and tensor_of(residual_type) != streams:
            raise IRSchemaError("HcPreNorm residual must match streams.")
        weight = tensor_of(cls.norm_weight.type_of(inputs))
        sizes = {width}
        if tokens.is_fixed:
            sizes.add(tokens.fixed_value * width)
        if (width < count or width % count or weight.dtype not in (DType.FLOAT32, DType.BFLOAT16)
                or not all(d.is_fixed for d in weight.shape)
                or prod(d.fixed_value for d in weight.shape) not in sizes):
            raise IRSchemaError("HcPreNorm weights must cover the packed stream width.")
        output = tensor_type("float32", (tokens, count)) if attrs.get("emit_inv_rms") else tensor_type(
            attrs["output_dtype"], (tokens, width),
        )
        return _broadcast_result(inputs, TupleType((streams, output)) if residual else output)

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        streams, residual, weight, *injection = arguments
        attrs, np = node.attrs, context.numpy
        native_bf16 = streams.dtype == np.uint16
        streams = _numpy_f32(streams, np)
        residual = None if residual is None else _numpy_f32(residual, np)
        if len(injection) >= 3:
            _, logit, routed, *route_scores = injection
            if route_scores:
                routed = ordered_combine(_numpy_f32(routed, np), route_scores[0], zero_start=routed.dtype == np.uint16)
            elif routed.dtype == np.int32:
                routed = routed.astype(np.float32) * (1.0 / ROUTED_ACC_SCALE)
            residual = (1.0 / (1.0 + np.exp(-logit))) * residual + routed
        if injection:
            updated = (
                streams.reshape(streams.shape[0], attrs["hc_count"], -1)
                + injection[0][:, :, None] * residual[:, None, :]
            ).reshape(streams.shape)
        else:
            updated = streams if residual is None else streams + residual
        if residual is not None and (native_bf16 or attrs.get("round_output_bf16")):
            updated = _numpy_bf16(updated, np)
            if not native_bf16:
                updated = _numpy_f32(updated, np)
        groups = _numpy_f32(updated, np).reshape(updated.shape[0], attrs["hc_count"], -1)
        variance = np.sum(groups * groups, axis=-1, keepdims=True) / groups.shape[-1]
        inverse = np.reciprocal(np.sqrt(variance + attrs["epsilon"]))
        if attrs.get("emit_inv_rms"):
            output = inverse.squeeze(-1)
            return output if residual is None else (updated, output)
        normalized = groups * inverse
        affine = _numpy_f32(weight, np).reshape(-1, groups.shape[1] * groups.shape[2]) + attrs["weight_bias"]
        output = normalized.reshape(updated.shape[0], -1) * affine
        if attrs["output_dtype"] == "bfloat16":
            output = _numpy_bf16(output, np)
        return output if residual is None else (updated, output)


@op_definition(
    "nn.hc_pre_down_gate", namespace="nn", functional_name="hc_pre_down_gate", display_name="NN.HcPreDownGate"
)
class HcPreDownGate(OpDefinition):
    down = input_parameter(is_tensor() & has_rank(2))
    up_rank = attribute_parameter()
    down_scale = attribute_parameter(default=0.25)
    inject_in_scale = attribute_parameter(default=0.25)
    inject_out_scale = attribute_parameter(default=2.0)
    const_evaluable = True
    numpy_materializable = True

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = _finite(super().normalize_attrs(attributes), ("down_scale", "inject_in_scale", "inject_out_scale"))
        _positive_int(attrs["up_rank"], "up_rank")
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        down = _f32_matrix(inputs[0].type)
        tokens, rank = down.shape
        up_rank = attrs["up_rank"]
        if rank.fixed_value < up_rank:
            raise IRSchemaError("HcPreDownGate up_rank exceeds the down projection rank.")
        up = tensor_type("float32", (tokens, up_rank))
        if rank.fixed_value > up_rank:
            inject = tensor_type("float32", (tokens, rank.fixed_value - up_rank))
            up = TupleType((up, inject))
        return _broadcast_result(inputs, up)

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        down, = arguments
        attrs = node.attrs
        up_rank = attrs["up_rank"]
        scaled = down[:, :up_rank] * attrs["down_scale"]
        up = scaled * _numpy_sigmoid(scaled, context.numpy)
        if down.shape[1] == up_rank:
            return up
        inject = _numpy_sigmoid(down[:, up_rank:] * attrs["inject_in_scale"], context.numpy)
        return up, inject * attrs["inject_out_scale"]


@op_definition("nn.hc_pre_collapse", namespace="nn", functional_name="hc_pre_collapse", display_name="NN.HcPreCollapse")
class HcPreCollapse(OpDefinition):
    norm_x = input_parameter(is_tensor() & has_rank(2))
    up = input_parameter(is_tensor() & has_rank(2))
    hc_count = attribute_parameter()
    stream_scale = attribute_parameter()
    const_evaluable = True
    numpy_materializable = True

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = _finite(super().normalize_attrs(attributes), ("stream_scale",))
        _positive_int(attrs["hc_count"], "hc_count")
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        norm = tensor_of(inputs[0].type)
        up = _f32_matrix(inputs[1].type)
        if norm.rank != 2 or norm.dtype not in (DType.FLOAT32, DType.BFLOAT16) or not norm.shape[1].is_fixed:
            raise IRSchemaError("HcPreCollapse requires FP32 or BF16 norm_x with fixed feature width.")
        tokens, extent = norm.shape
        width = extent.fixed_value
        count = attrs["hc_count"]
        if norm.shape != up.shape or width < count or width % count:
            raise IRSchemaError("HcPreCollapse requires matching inputs with one equal-width group per stream.")
        return _broadcast_result(inputs, tensor_type("float32", (tokens, width // count)))

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        norm, up = arguments
        norm = _numpy_f32(norm, context.numpy)
        shape = (norm.shape[0], node.attrs["hc_count"], -1)
        return (norm * _numpy_sigmoid(up, context.numpy)).reshape(shape).sum(axis=1) * node.attrs["stream_scale"]
