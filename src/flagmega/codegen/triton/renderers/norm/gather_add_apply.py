# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton gather add apply."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.codegen.triton.layout.physical_access import emit_local_scalar_offset, emit_storage_pointer
from flagmega.codegen.triton.renderers.common import (
    _access_in_result_domain,
    _bounded_vector_tile,
    _buffer,
    _contiguous_local_offset_in_domain,
    _pointer,
    _scalar_local_domain,
    _static_shape,
    _triton_dtype,
)
from flagmega.codegen.triton.renderers.distributed.boxing import (
    _distributed_unique_writer_active,
    _distributed_unique_writer_index,
    _group_owner_expression_for_axes,
    _mesh_group_member_expression_for_axes,
    _partial_group_owner_expression_for_axes,
)
from flagmega.codegen.triton.renderers.norm.norm_parameters import _norm_apply_parameter_offset
from flagmega.errors import CodegenError


def _gather_reduce_add_norm_apply_call(raw) -> dict[str, object]:
    partial = _buffer(raw, "inputs", "input")
    addend = _buffer(raw, "inputs", "addend")
    scale = _buffer(raw, "inputs", "scale")
    bias = _buffer(raw, "inputs", "bias")
    value_result = _buffer(raw, "outputs", "result_0")
    norm_result = _buffer(raw, "outputs", "result_1")
    stats_partials = _buffer(raw, "workspaces", "norm_stats_partials")
    partial_abi = partial["abi"]
    addend_abi = addend["abi"]
    scale_abi = scale["abi"]
    bias_abi = bias["abi"]
    value_abi = value_result["abi"]
    norm_abi = norm_result["abi"]
    stats_abi = stats_partials["abi"]
    if any(
        str(abi.get("coordinate_space")) != "canonical_global"
        for abi in (value_abi, norm_abi)
    ):
        raise CodegenError(
            "GatherReduceAddNormApply publishes canonical-global results; "
            "private output copies violate its CHIP_WRITE effect contract."
        )
    attrs = raw.get("semantic_attrs", {})
    parameters = raw.get("parameters", {})
    logical_shape = _static_shape(value_abi, "logical_shape")
    axis = int(attrs.get("axis", 0))
    axis = axis + len(logical_shape) if axis < 0 else axis
    if axis < 0 or axis >= len(logical_shape):
        raise CodegenError(
            f"GatherReduceAddNormApply axis {attrs.get('axis')!r} is outside "
            f"rank {len(logical_shape)}."
        )
    if str(partial_abi.get("storage_kind")) != "compact_per_owner":
        raise CodegenError(
            "GatherReduceAddNormApply requires compact per-owner partial input."
        )
    owner_stride = int(partial_abi.get("component_stride_scalar_elements", 0))
    if owner_stride <= 0:
        raise CodegenError(
            "GatherReduceAddNormApply partial input has no owner component stride."
        )
    distributed = partial_abi.get("distributed_type")
    if not isinstance(distributed, Mapping):
        raise CodegenError(
            "GatherReduceAddNormApply partial input has no distributed ABI."
        )
    partial_description = distributed.get("partial")
    placement = distributed.get("placement")
    if not isinstance(partial_description, Mapping) or not isinstance(placement, Mapping):
        raise CodegenError(
            "GatherReduceAddNormApply requires a partial distribution and placement."
        )
    if str(partial_description.get("reduce_op")) != "sum":
        raise CodegenError("GatherReduceAddNormApply only supports additive partials.")
    partial_axes = tuple(int(value) for value in parameters.get("partial_axes", ()))
    hierarchy = tuple(int(value) for value in placement.get("hierarchy", ()))
    if (
        partial_axes != tuple(int(value) for value in partial_description.get("axes", ()))
        or not partial_axes
        or tuple(sorted(set(partial_axes))) != partial_axes
        or any(index < 0 or index >= len(hierarchy) for index in partial_axes)
    ):
        raise CodegenError(
            "GatherReduceAddNormApply has inconsistent partial placement axes."
        )
    owner_count = int(parameters.get("owner_count", 0))
    partial_owner_count = int(parameters.get("partial_owner_count", 0))
    if owner_count != prod(hierarchy, start=1) or partial_owner_count != prod(
        (hierarchy[index] for index in partial_axes), start=1
    ):
        raise CodegenError(
            "GatherReduceAddNormApply owner counts disagree with its placement."
        )
    use_mean = bool(attrs.get("use_mean", False))
    stats_components = 2 if use_mean else 1
    # The statistics workspace carries one (components, owner) slab per leading
    # token: a flat (components, owner) buffer for M==1 (decode), or a prepended
    # row axis for M>1 (prefill), matching the kernel's apply_row loop. Both
    # phases loop over the FINER of the partial-input / value-output local
    # domains (by scalar capacity, selected below); equal total capacity need
    # not mean equal outer-row count (a split-input / split-output reduce
    # scatter), so size and validate the workspace from that selected domain,
    # not the output, or the row-indexed store runs off the workspace.
    _partial_local = _static_shape(partial_abi, "local_capacity_shape")
    _value_local = _static_shape(value_abi, "local_capacity_shape")
    _domain_local = (
        _partial_local
        if prod(_partial_local, start=1) <= prod(_value_local, start=1)
        else _value_local
    )
    workspace_rows = prod(_domain_local[:axis], start=1)
    expected_stats_shape = (
        (stats_components, owner_count)
        if workspace_rows == 1
        else (workspace_rows, stats_components, owner_count)
    )
    if (
        _static_shape(stats_abi, "logical_shape") != expected_stats_shape
        or str(stats_abi.get("scalar_dtype")) != "float32"
        or int(stats_abi.get("scalar_lane_count", 1)) != 1
    ):
        raise CodegenError(
            "GatherReduceAddNormApply statistics workspace must be float32 "
            f"{list(expected_stats_shape)}."
        )
    lane_count = int(partial_abi.get("scalar_lane_count", 1))
    lane_shape = tuple(partial_abi.get("scalar_lane_shape", ()))
    for name, abi in (
        ("addend", addend_abi),
        ("value result", value_abi),
        ("norm result", norm_abi),
    ):
        if (
            int(abi.get("scalar_lane_count", 1)) != lane_count
            or tuple(abi.get("scalar_lane_shape", ())) != lane_shape
        ):
            raise CodegenError(
                "GatherReduceAddNormApply partial/addend/results vector lanes "
                f"must match; {name} differs from the partial input."
            )
    for name, abi in (("scale", scale_abi), ("bias", bias_abi)):
        if (
            int(abi.get("scalar_lane_count", 1)) != lane_count
            or tuple(abi.get("scalar_lane_shape", ())) != lane_shape
        ):
            raise CodegenError(
                "GatherReduceAddNormApply scale/bias vector lanes must match "
                f"the result; {name} differs."
            )

    partial_local_shape = _static_shape(partial_abi, "local_capacity_shape")
    value_local_shape = _static_shape(value_abi, "local_capacity_shape")
    partial_scalar_capacity = prod(partial_local_shape, start=1) * lane_count
    value_scalar_capacity = prod(value_local_shape, start=1) * lane_count
    # A materialization may either gather a non-partial source split into a
    # broader result (attention projection), or scatter a fully partial source
    # into a sharded result (MLP down projection).  Assign work using the finer
    # of the two reviewed local domains; addressing below proves that every
    # other buffer can be represented in that domain.
    domain_abi = (
        partial_abi
        if partial_scalar_capacity <= value_scalar_capacity
        else value_abi
    )
    local_shape = _static_shape(domain_abi, "local_capacity_shape")
    # Normalization is over the suffix shape[axis:]; the dimensions before axis
    # are independent statistics rows (tokens). M==1 (decode) is one owner-local
    # row; M>1 (prefill) iterates an explicit token loop (apply_row), one RMS per
    # outer row, each reducing the WHOLE owner-local suffix (not just the last
    # axis). The row-aware domain splits leading rows from the flattened suffix.
    local_rows = prod(local_shape[:axis], start=1)
    row_coordinate = "apply_row" if local_rows != 1 else None
    gather_domain = _scalar_local_domain(
        domain_abi, "gather_local_offsets",
        row_coordinate=row_coordinate, reduction_axis=axis,
    )
    scalar_capacity = int(gather_domain["capacity"])
    lane_coordinate = gather_domain["lane_coordinate"]
    local_coordinates = gather_domain["local_coordinates"]
    logical_coordinates = gather_domain["logical_coordinates"]
    active = gather_domain["active"]
    domain = {
        "local_coordinates": local_coordinates,
        "logical_coordinates": logical_coordinates,
    }
    # These checks also prove that local output coordinates can be addressed
    # from the partial input iteration domain.
    addend_offset = _access_in_result_domain(
        addend_abi, domain_abi, domain, lane_coordinate=lane_coordinate
    )
    value_offset = _access_in_result_domain(
        value_abi, domain_abi, domain, lane_coordinate=lane_coordinate
    )
    norm_offset = _access_in_result_domain(
        norm_abi, domain_abi, domain, lane_coordinate=lane_coordinate
    )
    partial_offset = (
        emit_local_scalar_offset(
            partial_abi,
            local_coordinates,
            lane_coordinate=lane_coordinate,
        )
        if domain_abi is partial_abi
        else _contiguous_local_offset_in_domain(
            partial_abi,
            domain,
            lane_coordinate=lane_coordinate,
        )
    )
    domain_distributed = domain_abi["distributed_type"]
    domain_split_axes = {
        int(axis)
        for policy in domain_distributed["axis_policies"]
        if policy.get("kind") == "split"
        for stage in policy["stages"]
        for axis in stage["hierarchy_axes"]
    }
    # Divide distinct canonical element writes among otherwise redundant
    # partial owners. Axes already splitting the domain are excluded.
    partition_axes = tuple(
        axis for axis in partial_axes if axis not in domain_split_axes
    )
    work_partition_index, work_partition_count = (
        _mesh_group_member_expression_for_axes(domain_abi, partition_axes)
        if partition_axes else ("0", 1)
    )
    stats_writer_index, stats_owner_count = _distributed_unique_writer_index(
        domain_abi, allow_redundant_axes=partition_axes,
    )
    # A token's RMS reduces the square sums of every owner holding a DISTINCT
    # piece of that token's normalized suffix -- the work-partitioned gather
    # axes and any axes splitting the suffix shape[axis:] -- but NOT the axes
    # that split the OUTER (token) rows, whose owners hold different tokens, nor
    # the broadcast axes that merely replicate the same piece. A partial axis can
    # itself become the output token split (a reduce-scatter result); that axis
    # splits the domain, so it is excluded from partition_axes and must stay
    # preserved. Using partition_axes (partial axes NOT splitting the domain)
    # rather than every partial axis keeps that case correct. Each owner
    # publishes its square sum at its own full-mesh slot; the finalize reduces
    # the group sharing this CTA's token (outer) coordinate (mirrors the sibling
    # stats kernel's preserved/reduction-axis reduction).
    suffix_split_axes = {
        int(mesh_axis)
        for policy in domain_distributed["axis_policies"][axis:]
        if isinstance(policy, Mapping) and policy.get("kind") == "split"
        for stage in policy.get("stages", ())
        for mesh_axis in stage.get("hierarchy_axes", ())
    }
    stats_reduction_axes = tuple(
        sorted(set(partition_axes) | suffix_split_axes)
    )
    stats_reduction_count = prod(
        (hierarchy[index] for index in stats_reduction_axes), start=1
    )
    stats_partial_owner = _group_owner_expression_for_axes(
        domain_abi, stats_reduction_axes, "norm_owner_offsets", allow_empty=True,
    )
    return {
        "partial": emit_storage_pointer(
            partial_abi, str(partial["runtime_argument"])
        ),
        "addend": _pointer(addend),
        "scale": _pointer(scale),
        "bias": _pointer(bias),
        "value_result": _pointer(value_result),
        "norm_result": _pointer(norm_result),
        "stats_partials": _pointer(stats_partials),
        "owner_stride": owner_stride,
        "owner_count": owner_count,
        "partial_owner_count": partial_owner_count,
        "placement_owner_count": owner_count,
        "partial_owner": _partial_group_owner_expression_for_axes(
            partial_abi, partial_axes, "gather_partial_lane"
        ),
        "participant_active": _distributed_unique_writer_active(
            domain_abi, allow_redundant_axes=partition_axes,
        ),
        "work_partition_index": work_partition_index,
        "work_partition_count": work_partition_count,
        "stats_writer_index": stats_writer_index,
        "stats_owner_count": stats_reduction_count,
        "stats_partial_owner": stats_partial_owner,
        "local_capacity": scalar_capacity,
        "active": active,
        "partial_offset": partial_offset,
        "addend_offset": addend_offset,
        "value_offset": value_offset,
        "norm_offset": norm_offset,
        "scale_offset": _norm_apply_parameter_offset(
            scale_abi,
            value_abi,
            axis,
            local_coordinates,
            logical_coordinates,
            lane_coordinate,
            "scale",
        ),
        "bias_offset": _norm_apply_parameter_offset(
            bias_abi,
            value_abi,
            axis,
            local_coordinates,
            logical_coordinates,
            lane_coordinate,
            "bias",
        ),
        "normalization_size": prod(logical_shape[axis:], start=1) * lane_count,
        "tile": _bounded_vector_tile(
            parameters.get("tile"),
            (scalar_capacity + work_partition_count - 1) // work_partition_count,
            name="GatherReduceAddNormApply tile",
        ),
        "reduction_width": _bounded_vector_tile(
            parameters.get("reduction_width"),
            stats_owner_count,
            name="GatherReduceAddNormApply reduction_width",
        ),
        "partial_reduction_width": _bounded_vector_tile(
            parameters.get("partial_reduction_width"),
            partial_owner_count,
            name="GatherReduceAddNormApply partial_reduction_width",
        ),
        "epsilon": repr(float(attrs.get("epsilon", 0.0))),
        "use_mean": use_mean,
        "has_bias": bool(attrs.get("has_bias", True)),
        "local_m": local_rows,
        # Per-row block of the statistics workspace: one (components, owner_count)
        # slab per leading token. M==1 keeps the flat single-row layout.
        "row_stats_stride": (2 if use_mean else 1) * owner_count,
        "stats_square_base": owner_count if use_mean else 0,
        "round_before_scale": bool(attrs.get("round_before_scale", False)),
        "output_type": _triton_dtype(str(value_abi["scalar_dtype"])),
        "norm_output_type": _triton_dtype(str(norm_abi["scalar_dtype"])),
        "norm_input_type": _triton_dtype(str(attrs.get("input_dtype", value_abi["scalar_dtype"]))),
        "input_conversion_type": (_triton_dtype(str(attrs["input_dtype"])) if attrs.get("input_dtype") else None),
    }
