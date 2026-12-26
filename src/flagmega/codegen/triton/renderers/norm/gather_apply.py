# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton gather apply."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_local_scalar_offset,
    emit_logical_coordinate,
    emit_storage_pointer,
)
from flagmega.codegen.triton.renderers.common import (
    _access_in_result_domain,
    _active_prefix_size,
    _bounded_vector_tile,
    _buffer,
    _norm_apply_stats_offsets,
    _pointer,
    _static_shape,
    _triton_dtype,
    _unflattened_coordinates,
)
from flagmega.codegen.triton.renderers.distributed.boxing import (
    _canonical_writer_active,
    _cross_chip_partial_source,
    _partial_group_axis_split,
    _partial_group_owner_expression_for_axes,
    _placement_abi,
)
from flagmega.codegen.triton.renderers.norm.norm_parameters import _norm_apply_parameter_offset
from flagmega.errors import CodegenError


def _gather_reduce_norm_apply_call(raw) -> dict[str, object]:
    partial_reduction = raw["parameters"].get("partial_reduction", "peer_sum")
    if not isinstance(partial_reduction, str) or partial_reduction not in {"peer_sum", "global_tree"}:
        raise CodegenError("GatherReduceNormApply partial_reduction must be peer_sum or global_tree.")
    partial = _buffer(raw, "inputs", "partial_stats")
    source = _buffer(raw, "inputs", "input")
    scale = _buffer(raw, "inputs", "scale")
    bias = _buffer(raw, "inputs", "bias")
    result = _buffer(raw, "outputs", "result")
    partial_abi = partial["abi"]
    source_abi = source["abi"]
    scale_abi = scale["abi"]
    bias_abi = bias["abi"]
    result_abi = result["abi"]
    if str(partial_abi.get("storage_kind")) != "compact_per_owner":
        raise CodegenError(
            "GatherReduceNormApply requires compact per-owner partial statistics."
        )
    if int(partial_abi.get("scalar_lane_count", 1)) != 1:
        raise CodegenError(
            "GatherReduceNormApply partial statistics must use scalar elements."
        )
    owner_stride = int(
        partial_abi.get("component_stride_scalar_elements", 0)
    )
    if owner_stride <= 0:
        raise CodegenError(
            "GatherReduceNormApply partial statistics require distinct owner storage."
        )
    distributed = partial_abi.get("distributed_type")
    if not isinstance(distributed, Mapping):
        raise CodegenError(
            "GatherReduceNormApply partial statistics have no distributed ABI."
        )
    partial_description = distributed.get("partial")
    placement = distributed.get("placement")
    if not isinstance(partial_description, Mapping) or not isinstance(
        placement, Mapping
    ):
        raise CodegenError(
            "GatherReduceNormApply requires a partial distribution and placement."
        )
    if str(partial_description.get("reduce_op")) != "sum":
        raise CodegenError(
            "GatherReduceNormApply only supports additive partial statistics."
        )
    partial_axes = tuple(
        int(value) for value in partial_description.get("axes", ())
    )
    hierarchy = tuple(int(value) for value in placement.get("hierarchy", ()))
    if (
        not partial_axes
        or len(set(partial_axes)) != len(partial_axes)
        or any(axis < 0 or axis >= len(hierarchy) for axis in partial_axes)
    ):
        raise CodegenError(
            "GatherReduceNormApply has invalid partial placement axes."
        )
    parameters = raw.get("parameters", {})
    reduction_width = int(parameters.get("reduction_width", 0))
    if reduction_width <= 0:
        raise CodegenError(
            "GatherReduceNormApply reduction_width must be positive."
        )
    attrs = raw.get("semantic_attrs", {})
    logical_shape = _static_shape(result_abi, "logical_shape")
    axis = int(attrs.get("axis", 0))
    axis = axis + len(logical_shape) if axis < 0 else axis
    if axis < 0 or axis >= len(logical_shape):
        raise CodegenError(
            f"GatherReduceNormApply axis {attrs.get('axis')!r} is outside "
            f"rank {len(logical_shape)}."
        )
    use_mean = bool(attrs.get("use_mean", False))
    lane_count = int(result_abi.get("scalar_lane_count", 1))
    lane_shape = tuple(result_abi.get("scalar_lane_shape", ()))
    for name, abi in (
        ("input", source_abi), ("scale", scale_abi), ("bias", bias_abi),
    ):
        if (
            int(abi.get("scalar_lane_count", 1)) != lane_count
            or tuple(abi.get("scalar_lane_shape", ())) != lane_shape
        ):
            raise CodegenError(
                "GatherReduceNormApply input/scale/bias/result vector lanes "
                f"must match; {name} differs from the result."
            )

    local_shape = _static_shape(result_abi, "local_capacity_shape")
    outer_shape = local_shape[:axis]
    inner_shape = local_shape[axis:]
    outer_coordinates = _unflattened_coordinates(
        outer_shape, "norm_outer_index"
    )
    physical_inner = (
        "norm_apply_inner_offsets"
        if lane_count == 1
        else f"((norm_apply_inner_offsets) // {lane_count})"
    )
    lane_coordinate = (
        None
        if lane_count == 1
        else f"((norm_apply_inner_offsets) % {lane_count})"
    )
    inner_coordinates = _unflattened_coordinates(inner_shape, physical_inner)
    local_coordinates = (*outer_coordinates, *inner_coordinates)
    logical_coordinates = tuple(
        emit_logical_coordinate(result_abi, index, local_coordinates)
        for index in range(len(local_shape))
    )
    outer_active = " & ".join(
        f"(({coordinate}) < ({emit_active_extent(result_abi, index)}))"
        for index, coordinate in enumerate(outer_coordinates)
    ) or "True"
    inner_active = " & ".join(
        f"(({coordinate}) < ({emit_active_extent(result_abi, axis + index)}))"
        for index, coordinate in enumerate(inner_coordinates)
    ) or "True"
    domain = {
        "local_coordinates": local_coordinates,
        "logical_coordinates": logical_coordinates,
    }
    stats_local_coordinates = (
        *outer_coordinates,
        *("0" for _ in inner_shape),
    )
    stats_logical_coordinates = tuple(
        emit_logical_coordinate(
            result_abi, index, stats_local_coordinates
        )
        for index in range(len(local_shape))
    )
    stats_offsets = _norm_apply_stats_offsets(
        partial_abi,
        result_abi,
        axis,
        stats_local_coordinates,
        stats_logical_coordinates,
        use_mean,
    )
    scalar_inner_capacity = prod(inner_shape, start=1) * lane_count
    _, levels = _placement_abi(partial_abi)
    chip_axes, local_axes = _partial_group_axis_split(hierarchy, levels, partial_axes)
    remote = {}
    if chip_axes:
        remote, local_axes, owners = _cross_chip_partial_source(
            partial_abi, chip_axes, axes=partial_axes, routed=False,
            logical_coordinates=stats_logical_coordinates,
            member_variable="norm_partial_lane", peer_variable="norm_partial_peer",
            window_byte_offset="norm_partial_byte_offset",
        )
        assert owners is not None
        partial_owner = f"(({owners[0]}) + ({owners[1]}))"
        remote["remote_local_base"] = emit_storage_pointer(
            partial_abi, str(partial["runtime_argument"])
        )
    else:
        partial_owner = _partial_group_owner_expression_for_axes(
            partial_abi, partial_axes, "norm_partial_lane"
        )
    call = {
        "norm_partial_reduction": partial_reduction,
        "global_reduction_width": 1 << (max(1, prod(
            (hierarchy[index] for index in partial_axes), start=1)) - 1).bit_length(),
        "source": _pointer(source),
        "scale": _pointer(scale),
        "bias": _pointer(bias),
        "result": _pointer(result),
        "partial_stats": emit_storage_pointer(
            partial_abi, str(partial["runtime_argument"])
        ),
        "partial_owner": partial_owner,
        "partial_owner_count": prod(
            (hierarchy[index] for index in local_axes), start=1
        ),
        "placement_owner_count": prod(hierarchy, start=1),
        "owner_stride": owner_stride,
        "reduction_width": reduction_width,
        "has_bias": bool(attrs.get("has_bias", True)),
        "axis": axis,
        "use_mean": use_mean,
        "local_outer_capacity": (_active_prefix_size(result_abi, axis) if raw.get("corex_dynamic")
                                 else prod(outer_shape, start=1)),
        "round_before_scale": bool(attrs.get("round_before_scale", False)),
        "local_inner_capacity": scalar_inner_capacity,
        "outer_active": outer_active,
        "active": inner_active,
        "writer_active": _canonical_writer_active(result_abi),
        "partial_stats_sum_offset": stats_offsets[0] if use_mean else None,
        "partial_stats_square_sum_offset": stats_offsets[-1],
        "source_offset": _access_in_result_domain(
            source_abi,
            result_abi,
            domain,
            lane_coordinate=lane_coordinate,
        ),
        "scale_offset": _norm_apply_parameter_offset(
            scale_abi,
            result_abi,
            axis,
            local_coordinates,
            logical_coordinates,
            lane_coordinate,
            "scale",
        ),
        "bias_offset": _norm_apply_parameter_offset(
            bias_abi,
            result_abi,
            axis,
            local_coordinates,
            logical_coordinates,
            lane_coordinate,
            "bias",
        ),
        "result_offset": emit_local_scalar_offset(
            result_abi,
            local_coordinates,
            lane_coordinate=lane_coordinate,
        ),
        "normalization_size": (
            prod(logical_shape[axis:], start=1) * lane_count
        ),
        "tile": _bounded_vector_tile(
            parameters["block_size"],
            scalar_inner_capacity,
            name="GatherReduceNormApply block_size",
        ),
        "epsilon": repr(float(attrs.get("epsilon", 0.0))),
        "input_type": _triton_dtype(str(attrs.get("input_dtype", source_abi["scalar_dtype"]))),
        "input_conversion_type": (_triton_dtype(str(attrs["input_dtype"])) if attrs.get("input_dtype") else None),
        "output_type": _triton_dtype(str(result_abi["scalar_dtype"])),
        **remote,
    }
    return call
