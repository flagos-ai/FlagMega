# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton gather add stats."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.codegen.triton.layout.physical_access import (
    emit_global_scalar_offset,
    emit_local_scalar_offset,
    emit_storage_pointer,
)
from flagmega.codegen.triton.renderers.common import (
    _access_in_result_domain,
    _active_prefix_size,
    _bounded_vector_tile,
    _buffer,
    _flatten_leading_logical_row,
    _logical_dimensions,
    _pointer,
    _scalar_local_domain,
    _static_shape,
    _triton_dtype,
)
from flagmega.codegen.triton.renderers.distributed.boxing import (
    _canonical_writer_active,
    _distributed_unique_writer_active,
    _group_owner_expression_for_axes,
    _mesh_group_member_expression_for_axes,
    _partial_group_owner_expression_for_axes,
    _split_hierarchy_axes,
)
from flagmega.errors import CodegenError


def _gather_reduce_add_norm_stats_call(raw) -> dict[str, object]:
    partial = _buffer(raw, "inputs", "input")
    residual = _buffer(raw, "inputs", "addend")
    result = _buffer(raw, "outputs", "result_0")
    stats = _buffer(raw, "outputs", "result_1")
    collective = _buffer(raw, "workspaces", "collective")
    stats_partials = _buffer(raw, "workspaces", "norm_stats_partials")
    partial_abi = partial["abi"]
    residual_abi = residual["abi"]
    result_abi = result["abi"]
    stats_abi = stats["abi"]
    # M==1 (decode) reduces one owner-local row; M>1 (prefill) iterates an
    # explicit row loop (gather_row), one RMS partial per (owner, row).
    partial_local_shape = _static_shape(partial_abi, "local_capacity_shape")
    local_m = prod(partial_local_shape[:-1], start=1)
    row_coordinate = "gather_row" if local_m != 1 else None
    # The partials workspace holds one RMS partial per (owner, global token):
    # the partial input is token-replicated, so its local_m rows span the full
    # token axis. The statistics OUTPUT, however, is token-sharded, with only
    # stats_local_m local tokens per owner. The finalize must therefore iterate
    # the OUTPUT's local tokens and, for each, read the partial at that token's
    # global index -- not reuse the partial's row count (which would wrap).
    stats_local_shape = _static_shape(stats_abi, "local_capacity_shape")
    stats_local_m = prod(stats_local_shape[:-1], start=1)
    # The finalize reads the partial for each OUTPUT token at its global index.
    # With multiple output rows the token comes from the gather_stats_row loop;
    # with a single-row (token-sharded) output there is no loop, so the one row
    # is local row 0 -- its logical coordinate still names the owned token.
    stats_finalize_row = "gather_stats_row" if stats_local_m != 1 else "0"
    stats_finalize_domain = _scalar_local_domain(
        stats_abi, "0", row_coordinate=stats_finalize_row
    )
    stats_partial_token = _flatten_leading_logical_row(
        tuple(axis.maximum for axis in _logical_dimensions(stats_abi)),
        stats_finalize_domain["logical_coordinates"],
    )
    if bool(raw.get("semantic_attrs", {}).get("use_mean", False)):
        raise CodegenError("GatherReduceAddNormStats sum_rms does not implement mean.")
    if str(partial_abi.get("storage_kind")) != "compact_per_owner":
        raise CodegenError(
            "GatherReduceAddNormStats requires its partial input to retain one "
            "compact component per placement owner."
        )
    owner_stride = int(partial_abi.get("component_stride_scalar_elements", 0))
    if owner_stride <= 0:
        raise CodegenError(
            "GatherReduceAddNormStats partial input has no owner component stride."
        )
    lane_count = int(partial_abi.get("scalar_lane_count", 1))
    lane_shape = tuple(partial_abi.get("scalar_lane_shape", ()))
    for name, abi in (("addend", residual_abi), ("result", result_abi)):
        if (
            int(abi.get("scalar_lane_count", 1)) != lane_count
            or tuple(abi.get("scalar_lane_shape", ())) != lane_shape
        ):
            raise CodegenError(
                "GatherReduceAddNormStats partial/addend/result vector lanes "
                f"must match; {name} differs from the partial input."
            )
    if int(stats_abi.get("scalar_lane_count", 1)) != 1:
        raise CodegenError(
            "GatherReduceAddNormStats statistics result must be scalar-valued."
        )
    # With row_coordinate the domain's capacity is one owner-local row; the row
    # loop (gather_row) supplies the leading coordinate. M==1 keeps the flat
    # whole-tensor domain (scalar_capacity == the single row).
    gather_domain = _scalar_local_domain(
        partial_abi, "gather_local_offsets", row_coordinate=row_coordinate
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
    partial_axes = tuple(int(value) for value in raw["parameters"]["partial_axes"])
    partial_owner_count = int(raw["parameters"]["partial_owner_count"])
    placement_owner_count = int(raw["parameters"]["owner_count"])
    work_partition_index, work_partition_count = (
        _mesh_group_member_expression_for_axes(partial_abi, partial_axes)
    )
    if work_partition_count != partial_owner_count:
        raise CodegenError(
            "GatherReduceAddNormStats partial owner count disagrees with its "
            "placement axes."
        )
    stats_distributed = stats_abi.get("distributed_type")
    if not isinstance(stats_distributed, Mapping):
        raise CodegenError(
            "GatherReduceAddNormStats statistics result has no DistributedType ABI."
        )
    stats_placement = stats_distributed.get("placement")
    partial_distributed = partial_abi.get("distributed_type")
    partial_placement = (
        None
        if not isinstance(partial_distributed, Mapping)
        else partial_distributed.get("placement")
    )
    if not isinstance(stats_placement, Mapping) or stats_placement != partial_placement:
        raise CodegenError(
            "GatherReduceAddNormStats value and statistics placements disagree."
        )
    hierarchy = tuple(int(value) for value in stats_placement.get("hierarchy", ()))
    stats_partial = stats_distributed.get("partial")
    stats_preserved_axes = (
        ()
        if not isinstance(stats_partial, Mapping)
        else tuple(int(value) for value in stats_partial.get("axes", ()))
    )
    stats_reduction_axes = tuple(
        axis for axis in range(len(hierarchy))
        if axis not in stats_preserved_axes and axis not in _split_hierarchy_axes(stats_distributed)
    )
    stats_reduction_count = prod(
        (hierarchy[axis] for axis in stats_reduction_axes), start=1
    )
    work_tile = _bounded_vector_tile(
        raw["parameters"]["tile"],
        (scalar_capacity + work_partition_count - 1) // work_partition_count,
        name="GatherReduceAddNormStats tile",
    )
    private_result = str(result_abi.get("storage_kind")) != "canonical_global"
    private_context = {}
    if private_result:
        result_domain = _scalar_local_domain(result_abi, "gather_result_offsets")
        result_lane = result_domain["lane_coordinate"]
        private_context = {
            "result_capacity": result_domain["capacity"],
            "result_active": result_domain["active"],
            "result_tile": _bounded_vector_tile(
                raw["parameters"]["tile"], result_domain["capacity"],
                name="GatherReduceAddNormStats private result tile",
            ),
            "finalize_collective_offset": emit_global_scalar_offset(
                collective["abi"], result_domain["logical_coordinates"], lane_coordinate=result_lane,
            ),
            "finalize_residual_offset": _access_in_result_domain(
                residual_abi, result_abi, result_domain, lane_coordinate=result_lane,
            ),
            "finalize_result_offset": emit_local_scalar_offset(
                result_abi, result_domain["local_coordinates"], lane_coordinate=result_lane,
            ),
        }
    return {
        "private_result": private_result,
        **private_context,
        "partial": emit_storage_pointer(
            partial_abi, str(partial["runtime_argument"])
        ),
        "residual": _pointer(residual),
        "result": _pointer(result),
        "collective": _pointer(collective),
        "stats_partials": _pointer(stats_partials),
        "stats": _pointer(stats),
        "owner_stride": owner_stride,
        "owner_count": placement_owner_count,
        "partial_owner_count": partial_owner_count,
        "placement_owner_count": placement_owner_count,
        "partial_owner": _partial_group_owner_expression_for_axes(
            partial_abi, partial_axes, "gather_partial_lane"
        ),
        "stats_source_owner": _partial_group_owner_expression_for_axes(
            partial_abi, partial_axes, "0"
        ),
        "stats_partial_owner": _group_owner_expression_for_axes(
            stats_abi, stats_reduction_axes, "gather_stats_lane", allow_empty=True
        ),
        "stats_reduction_count": stats_reduction_count,
        "stats_reduction_width": _bounded_vector_tile(
            raw["parameters"].get("partial_reduction_width"),
            stats_reduction_count,
            name="GatherReduceAddNormStats statistics reduction_width",
        ),
        "stats_store_active": _canonical_writer_active(stats_abi),
        "participant_active": _distributed_unique_writer_active(
            partial_abi, allow_redundant_axes=partial_axes
        ),
        "work_partition_index": work_partition_index,
        "work_partition_count": work_partition_count,
        "local_capacity": scalar_capacity,
        "local_m": local_m,
        "stats_local_m": stats_local_m,
        "active_m": _active_prefix_size(partial_abi, -1),
        "stats_active_m": _active_prefix_size(stats_abi, -1),
        "stats_partial_token": stats_partial_token,
        "stats_partials_store_offset": (
            "shard_index" if local_m == 1
            else f"shard_index * {local_m} + gather_row"
        ),
        "stats_partials_owner_stride": local_m,
        "active": active,
        "partial_offset": emit_local_scalar_offset(
            partial_abi,
            local_coordinates,
            lane_coordinate=lane_coordinate,
        ),
        "residual_offset": _access_in_result_domain(
            residual_abi,
            partial_abi,
            domain,
            lane_coordinate=lane_coordinate,
        ),
        "result_offset": None if private_result else _access_in_result_domain(
            result_abi, partial_abi, domain, lane_coordinate=lane_coordinate,
        ),
        "collective_offset": emit_global_scalar_offset(
            collective["abi"],
            logical_coordinates,
            lane_coordinate=lane_coordinate,
        ),
        # Write each statistics row into the OUTPUT's own (token-sharded) local
        # slot via its local-to-physical mapping. For stats_local_m==1 the single
        # local row 0 still belongs to a different global token on each owner, so
        # a global (0,0,0) destination would make every owner clobber stats[0]
        # and leave the other tokens unwritten -- stats_finalize_domain already
        # names local row 0 for that case (row_coordinate "0").
        "stats_offset": emit_local_scalar_offset(
            stats_abi,
            stats_finalize_domain["local_coordinates"],
            lane_coordinate=stats_finalize_domain["lane_coordinate"],
        ),
        "tile": work_tile,
        "partial_reduction_width": _bounded_vector_tile(
            raw["parameters"].get("partial_reduction_width"),
            int(raw["parameters"]["partial_owner_count"]),
            name="GatherReduceAddNormStats partial_reduction_width",
        ),
        "output_type": _triton_dtype(str(result_abi["scalar_dtype"])),
    }
