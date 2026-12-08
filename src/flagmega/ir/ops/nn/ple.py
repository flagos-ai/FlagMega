# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""PLE gating and stateful dilated depthwise convolution."""

from flagmega.errors import IRSchemaError
from flagmega.ir.distributed_inference import all_broadcast, placement_of, tensor_of
from flagmega.ir.model import DType, TupleType
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, input_parameter, op_definition
from flagmega.ir.type_pattern import has_rank, is_tensor


@op_definition("nn.ple_gate", namespace="nn", functional_name="ple_gate", display_name="NN.PLEGate")
class PleGate(OpDefinition):
    value = input_parameter(is_tensor() & has_rank(2))

    @classmethod
    def infer_type(cls, inputs, attrs):
        value = cls.value.type_of(inputs)
        if tensor_of(value).dtype not in {DType.BFLOAT16, DType.FLOAT32}:
            raise IRSchemaError("PLE gate requires BF16 or F32.")
        if placement_of(value) is not None and not all_broadcast(value):
            raise IRSchemaError("PLE gate requires replicated stream scores.")
        return value

    @classmethod
    def evaluate(cls, node, arguments, context):
        value = arguments[0]
        wide = value.float()
        root = wide.sign() * wide.abs().clamp_min(1e-6).sqrt()
        return root.to(value.dtype).sigmoid()



@op_definition("nn.ple_short_conv", namespace="nn", functional_name="ple_short_conv", display_name="NN.PLEShortConv")
class PleShortConv(OpDefinition):
    value = input_parameter(is_tensor() & has_rank(2))
    history = input_parameter(is_tensor() & has_rank(2))
    weight = input_parameter(is_tensor() & has_rank(3))
    dilation = attribute_parameter()

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        if type(attrs["dilation"]) is not int or attrs["dilation"] <= 0:
            raise IRSchemaError("PLE convolution dilation must be positive.")
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        types = tuple(param.type_of(inputs) for param in (cls.value, cls.history, cls.weight))
        if placement_of(*types) is not None and not all(all_broadcast(item) for item in types):
            raise IRSchemaError("PLE convolution requires replicated stream values, history and weights.")
        value, history, weight = (tensor_of(item) for item in types)
        if (value.dtype not in {DType.BFLOAT16, DType.FLOAT32}
                or history.dtype != value.dtype or weight.dtype != value.dtype):
            raise IRSchemaError("PLE convolution requires a common BF16 or F32 dtype.")
        if not all(d.is_fixed for tensor in (value, history, weight) for d in tensor.shape):
            raise IRSchemaError("PLE convolution requires static shapes.")
        width, one, taps = (d.fixed_value for d in weight.shape)
        if (tuple(d.fixed_value for d in value.shape) != (1, width)
                or tuple(d.fixed_value for d in history.shape) != ((taps - 1) * attrs["dilation"], width)
                or taps < 2 or one != 1):
            raise IRSchemaError("PLE convolution requires one token and a matching dilated history.")
        return TupleType((cls.value.type_of(inputs), cls.history.type_of(inputs)))

    @classmethod
    def evaluate(cls, node, arguments, context):
        torch = context.torch
        value, history, weight = arguments
        window = torch.cat((history, value), dim=0)
        tapped = window[::node.attrs["dilation"]].float().T
        weighted = (tapped * weight[:, 0].float()).sum(dim=-1).to(value.dtype)
        return torch.nn.functional.silu(weighted[None]), window[1:].contiguous()
