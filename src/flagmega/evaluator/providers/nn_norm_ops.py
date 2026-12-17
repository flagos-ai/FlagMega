# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for norm operators."""

from __future__ import annotations

from flagmega.evaluator.providers.tensor_helpers import norm_stats_value
from flagmega.ir.distributed_inference import tensor_of
from flagmega.ir.ops._compute_profile import require_host_reference
from flagmega.ir.ops.nn.norm._norm import (
    gate_activation_value,
    norm_apply_value,
    norm_apply_wide,
    repack_default_vector,
    unpack_default_vector,
)
from flagmega.ir.ops.nn.norm.rms_norm import rms_norm
from flagmega.ir.ops.tensors.pack import pack_physical
from flagmega.ir.ops.tensors.unpack import unpack_physical
from flagmega.ir.types import VectorType


def evaluate_bind_norm_stats(cls, node, arguments, context):
    del node, context
    return cls.stats.read(arguments)


def evaluate_gated_norm_apply(cls, node, arguments, context):
    value = cls.value.read(arguments)
    normalized = norm_apply_wide(
        value,
        cls.stats.read(arguments),
        cls.scale.read(arguments),
        cls.bias.read(arguments),
        axis=int(node.attrs["axis"]),
        epsilon=float(node.attrs["epsilon"]),
        use_mean=bool(node.attrs["use_mean"]),
        round_before_scale=bool(node.attrs.get("round_before_scale", False)),
    )
    gated = normalized * gate_activation_value(
        cls.gate.read(arguments), str(node.attrs.get("activation", "sigmoid")))
    return gated.to(dtype=context.torch_dtype(tensor_of(node.type).dtype))


def evaluate_layer_norm(cls, node, arguments, context):
    del context
    value = cls.value.read(arguments)
    stats = norm_stats_value(
        value,
        axis=int(node.attrs["axis"]),
        use_mean=bool(node.attrs["use_mean"]),
    )
    return norm_apply_value(
        value,
        stats,
        cls.scale.read(arguments),
        cls.bias.read(arguments),
        axis=int(node.attrs["axis"]),
        epsilon=float(node.attrs["epsilon"]),
        use_mean=bool(node.attrs["use_mean"]),
        round_before_scale=bool(node.attrs.get("round_before_scale", False)),
    )


def evaluate_norm_apply(cls, node, arguments, context):
    require_host_reference(node)
    input_type = tensor_of(context.types[cls.value.read(node.inputs)])
    scale_type = tensor_of(context.types[cls.scale.read(node.inputs)])
    bias_type = tensor_of(context.types[cls.bias.read(node.inputs)])
    value = unpack_default_vector(cls.value.read(arguments), input_type)
    if node.attrs.get("input_dtype") is not None:
        value = value.to(dtype=context.torch_dtype(node.attrs["input_dtype"]))
    scale = unpack_default_vector(cls.scale.read(arguments), scale_type)
    bias = unpack_default_vector(cls.bias.read(arguments), bias_type)
    output = norm_apply_value(
        value,
        cls.stats.read(arguments),
        scale,
        bias,
        axis=int(node.attrs["axis"]),
        epsilon=float(node.attrs["epsilon"]),
        use_mean=bool(node.attrs["use_mean"]),
        round_before_scale=bool(node.attrs.get("round_before_scale", False)),
    )
    output_type = tensor_of(node.type)
    dtype = output_type.dtype.elem_type if isinstance(output_type.dtype, VectorType) else output_type.dtype
    # norm_apply_value has already rounded to the input scalar dtype.
    # A final conversion must not remove that earlier semantic boundary.
    output = output.to(dtype=context.torch_dtype(dtype))
    return repack_default_vector(output, output_type)


def evaluate_rms_norm(cls, node, arguments, context):
    require_host_reference(node)
    return rms_norm(
        cls.value.read(arguments),
        cls.weight.read(arguments),
        epsilon=float(cls.epsilon.read(arguments, node.attrs)),
        weight_bias=float(cls.weight_bias.read(arguments, node.attrs)),
    )


def evaluate_vectorized_rms_norm(cls, node, arguments, context):
    value = cls.value.read(arguments)
    weight = cls.weight.read(arguments)
    value_type = tensor_of(context.types[cls.value.read(node.inputs)])
    weight_type = tensor_of(context.types[cls.weight.read(node.inputs)])
    assert isinstance(value_type.dtype, VectorType)
    assert isinstance(weight_type.dtype, VectorType)
    value_axes = tuple(node.attrs["value_axes"])
    weight_axes = tuple(node.attrs["weight_axes"])
    scalar_value = unpack_physical(value, value_type.rank, value_type.dtype.lanes, value_axes)
    scalar_weight = unpack_physical(weight, weight_type.rank, weight_type.dtype.lanes, weight_axes)
    extent = int(node.attrs["logical_extent"])
    normalized = rms_norm(
        scalar_value[..., :extent],
        scalar_weight[:extent],
        epsilon=float(node.attrs["epsilon"]),
        weight_bias=float(node.attrs["weight_bias"]),
    )
    padded = scalar_value.new_zeros(scalar_value.shape)
    padded[..., :extent] = normalized
    return pack_physical(padded, value_type.rank, value_type.dtype.lanes, value_axes)


HANDLERS = {
    "nn.bind_norm_stats": evaluate_bind_norm_stats,
    "nn.gated_norm_apply": evaluate_gated_norm_apply,
    "nn.layer_norm": evaluate_layer_norm,
    "nn.norm_apply": evaluate_norm_apply,
    "nn.rms_norm": evaluate_rms_norm,
    "nn.vectorized_rms_norm": evaluate_vectorized_rms_norm,
}
