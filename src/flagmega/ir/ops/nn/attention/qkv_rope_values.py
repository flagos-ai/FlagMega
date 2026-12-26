# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qkv rope values."""

from __future__ import annotations

from flagmega.errors import EvaluationError
from flagmega.ir.core.model import IRType
from flagmega.ir.ops.nn.attention.rope import RoPE
from flagmega.ir.ops.nn.norm.norm_common import norm_apply_value, normalize_axis
from flagmega.ir.ops.tensors.pack import pack_physical
from flagmega.ir.ops.tensors.unpack import unpack_physical
from flagmega.ir.types import VectorType
from flagmega.ir.types.distributed_inference import tensor_of


def _logical_attention_value(
    value,
    value_type: IRType,
    lane: int,
    layout: tuple[str, str, str],
    label: str,
):
    return _logical_vector_value(
        value,
        value_type,
        expected_lanes=(lane,),
        axes=(layout.index("dim"),),
        label=label,
    )


def _logical_norm_parameter_value(
    value,
    value_type: IRType,
    input_rank: int,
    axis: int,
    lane: int,
    layout: tuple[str, str, str],
    label: str,
):
    parameter_axis = layout.index("dim") - normalize_axis(axis, input_rank)
    return _logical_vector_value(
        value,
        value_type,
        expected_lanes=(lane,),
        axes=(parameter_axis,),
        label=label,
    )


def _logical_rope_parameter_value(
    value,
    value_type: IRType,
    input_rank: int,
    lane: int,
    layout: tuple[str, str, str],
    label: str,
):
    parameter_rank = tensor_of(value_type).rank
    parameter_axis = layout.index("dim") - (input_rank - parameter_rank)
    return _logical_vector_value(
        value,
        value_type,
        expected_lanes=(2, lane),
        axes=(parameter_axis, parameter_axis),
        label=label,
    )


def _logical_vector_value(
    value,
    value_type: IRType,
    *,
    expected_lanes: tuple[int, ...],
    axes: tuple[int, ...],
    label: str,
):
    tensor = tensor_of(value_type)
    if not isinstance(tensor.dtype, VectorType):
        return value
    if tensor.dtype.lanes != expected_lanes:
        raise EvaluationError(
            f"QKVRoPEWithCache {label} vector lanes {tensor.dtype.lanes} "
            f"do not match cache lanes {expected_lanes}."
        )
    return unpack_physical(value, tensor.rank, tensor.dtype.lanes, axes)


def _physical_attention_value(
    value,
    input_layout: tuple[str, str, str],
    output_layout: tuple[str, str, str],
    lane: int | None,
):
    transposed = _permute_attention_value(value, input_layout, output_layout)
    if lane is None:
        return transposed
    return pack_physical(
        transposed,
        len(output_layout),
        (lane,),
        (output_layout.index("dim"),),
    )


def _normalize_and_rope_value(
    value,
    stats,
    scale,
    bias,
    cos,
    sin,
    *,
    axis: int,
    epsilon: float,
    use_mean: bool,
    torch,
    round_before_scale: bool = False,
    round_intermediates: bool = True,
    rotary_dim: int | None = None,
):
    output_dtype = value.dtype
    if not round_intermediates:
        value = value.float()
    normalized = norm_apply_value(
        value,
        stats,
        scale,
        bias,
        axis=axis,
        epsilon=epsilon,
        use_mean=use_mean,
        round_before_scale=round_before_scale,
    )
    result = RoPE.apply_rotary(normalized, cos, sin, rotary_dim, torch)
    return result.to(output_dtype)


def _permute_attention_value(
    value,
    input_layout: tuple[str, str, str],
    output_layout: tuple[str, str, str],
):
    permutation = tuple(input_layout.index(axis) for axis in output_layout)
    if permutation == (0, 1, 2):
        return value
    lane_axes = tuple(range(3, value.ndim))
    return value.permute(*permutation, *lane_axes).contiguous()
