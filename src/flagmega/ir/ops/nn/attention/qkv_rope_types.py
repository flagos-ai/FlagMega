# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qkv rope types."""

from __future__ import annotations

from dataclasses import replace

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DistributedType, IRType, Node, TensorType
from flagmega.ir.ops.nn.attention.rope import RoPE
from flagmega.ir.ops.nn.norm.norm_apply import NormApply
from flagmega.ir.ops.nn.norm.norm_common import normalize_axis
from flagmega.ir.ops.tensors.pack import Pack
from flagmega.ir.ops.tensors.unpack import Unpack
from flagmega.ir.types import VectorType
from flagmega.ir.types.distributed_inference import all_broadcast, tensor_of


def _infer_norm_apply(
    value: Node,
    stats: Node,
    scale: Node,
    bias: Node,
    *,
    axis: int,
    epsilon: float,
    use_mean: bool,
    prefix: str,
    compute_profile: str = "default",
) -> Node:
    norm_attrs = {"axis": axis, "epsilon": epsilon, "use_mean": use_mean}
    if compute_profile != "default":
        norm_attrs["compute_profile"] = compute_profile
    if isinstance(value.type, DistributedType):
        suffix = value.type.axis_policies[normalize_axis(axis, value.type.tensor.rank):]
        # Replicated parameters contain both the local and rotary partner slice.
        # Validate the local apply using its read-only suffix view.
        parameters = []
        for parameter in (scale, bias):
            if isinstance(parameter.type, DistributedType) and all_broadcast(parameter.type):
                parameter = replace(parameter, type=replace(parameter.type, axis_policies=suffix))
            parameters.append(parameter)
        scale, bias = parameters
    norm_type = NormApply.infer_type((value, stats, scale, bias), norm_attrs)
    return Node(
        f"__qkv_{prefix}_norm",
        "nn.norm_apply",
        (value.id, stats.id, scale.id, bias.id),
        norm_type,
        attrs=norm_attrs,
    )


def _infer_rope(value: Node, cos: Node, sin: Node, prefix: str, rotary_dim=None) -> Node:
    attrs = RoPE.normalize_attrs({"rotary_dim": rotary_dim})
    result_type = RoPE.infer_type((value, cos, sin), attrs)
    return Node(
        f"__qkv_{prefix}_rope",
        "nn.rope",
        (value.id, cos.id, sin.id),
        result_type,
        attrs=attrs,
    )


def _logical_attention_node(
    value: Node,
    lane: int,
    layout: tuple[str, str, str],
    label: str,
) -> Node:
    return _logical_vector_node(
        value,
        expected_lanes=(lane,),
        axes=(layout.index("dim"),),
        label=label,
    )


def _logical_norm_parameter_node(
    parameter: Node,
    logical_input: Node,
    axis: int,
    lane: int,
    layout: tuple[str, str, str],
    label: str,
) -> Node:
    input_tensor = tensor_of(logical_input.type)
    normalized_axis = normalize_axis(axis, input_tensor.rank)
    parameter_axis = layout.index("dim") - normalized_axis
    if parameter_axis < 0:
        raise IRSchemaError(
            f"QKVRoPEWithCache {label} vector axis is outside the normalized suffix."
        )
    return _logical_vector_node(
        parameter,
        expected_lanes=(lane,),
        axes=(parameter_axis,),
        label=label,
    )


def _logical_rope_parameter_node(
    parameter: Node,
    logical_input: Node,
    lane: int,
    layout: tuple[str, str, str],
    label: str,
) -> Node:
    input_rank = tensor_of(logical_input.type).rank
    parameter_rank = tensor_of(parameter.type).rank
    parameter_axis = layout.index("dim") - (input_rank - parameter_rank)
    if parameter_axis < 0 or parameter_axis >= parameter_rank:
        raise IRSchemaError(
            f"QKVRoPEWithCache {label} cannot represent the rotary dimension."
        )
    return _logical_vector_node(
        parameter,
        expected_lanes=(2, lane),
        axes=(parameter_axis, parameter_axis),
        label=label,
    )


def _logical_vector_node(
    value: Node,
    *,
    expected_lanes: tuple[int, ...],
    axes: tuple[int, ...],
    label: str,
) -> Node:
    value_type = tensor_of(value.type)
    if not isinstance(value_type.dtype, VectorType):
        return value
    if value_type.dtype.lanes != expected_lanes:
        raise IRSchemaError(
            f"QKVRoPEWithCache {label} vector lanes {value_type.dtype.lanes} "
            f"do not match cache lanes {expected_lanes}."
        )
    logical_type = Unpack.infer_type((value,), {"axes": axes})
    return Node(
        f"__qkv_logical_{label}",
        "tensors.unpack",
        (value.id,),
        logical_type,
        attrs={"axes": axes},
    )


def _transform_attention_layout_type(
    value_type: IRType,
    input_layout: tuple[str, str, str],
    output_layout: tuple[str, str, str],
    lane: int | None,
) -> IRType:
    permutation = tuple(input_layout.index(axis) for axis in output_layout)
    tensor = tensor_of(value_type)
    transformed = TensorType(
        tensor.dtype,
        tuple(tensor.shape[axis] for axis in permutation),
        tensor.layout,
    )
    transposed: IRType
    if not isinstance(value_type, DistributedType):
        transposed = transformed
    else:
        transposed = DistributedType(
            transformed,
            tuple(value_type.axis_policies[axis] for axis in permutation),
            value_type.placement,
            value_type.partial,
        )
    if lane is None:
        return transposed
    return Pack.infer_type(
        (Node("__qkv_layout", "builtin.var", (), transposed),),
        {"lanes": (lane,), "axes": (output_layout.index("dim"),)},
    )
