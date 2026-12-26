# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Norm call rendering for bufferized Triton."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_local_scalar_offset,
    emit_logical_coordinate,
)
from flagmega.codegen.triton.renderers.common import (
    _access_in_result_domain,
    _active_prefix_size,
    _bounded_vector_tile,
    _buffer,
    _logical_dimensions,
    _pointer,
    _scalar_local_domain,
    _static_shape,
    _triton_dtype,
    _unflattened_coordinates,
)
from flagmega.codegen.triton.renderers.distributed.boxing import _canonical_writer_active, _chip_local_owner_group
from flagmega.codegen.triton.renderers.norm.gather_add_apply import (
    _gather_reduce_add_norm_apply_call as _gather_reduce_add_norm_apply_call,
)
from flagmega.codegen.triton.renderers.norm.gather_add_stats import (
    _gather_reduce_add_norm_stats_call as _gather_reduce_add_norm_stats_call,
)
from flagmega.codegen.triton.renderers.norm.gather_apply import (
    _gather_reduce_norm_apply_call as _gather_reduce_norm_apply_call,
)
from flagmega.codegen.triton.renderers.norm.norm_apply import _gated_norm_apply_call as _gated_norm_apply_call
from flagmega.codegen.triton.renderers.norm.norm_apply import _norm_apply_call as _norm_apply_call
from flagmega.codegen.triton.renderers.norm.norm_apply import _norm_apply_context as _norm_apply_context
from flagmega.codegen.triton.renderers.norm.norm_apply import (
    _validate_corex_norm_apply_tiles as _validate_corex_norm_apply_tiles,
)
from flagmega.codegen.triton.renderers.norm.norm_parameters import (
    _norm_apply_parameter_offset as _norm_apply_parameter_offset,
)
from flagmega.codegen.triton.renderers.norm.norm_q8 import _sm120_norm_q8_call as _sm120_norm_q8_call
from flagmega.codegen.triton.renderers.norm.norm_stats import (
    _canonical_norm_stats_execution_active as _canonical_norm_stats_execution_active,
)
from flagmega.codegen.triton.renderers.norm.norm_stats import (
    _complete_norm_stats_placement as _complete_norm_stats_placement,
)
from flagmega.codegen.triton.renderers.norm.norm_stats import _norm_stats_call as _norm_stats_call
from flagmega.codegen.triton.renderers.norm.norm_stats import (
    _validate_corex_norm_stats_tiles as _validate_corex_norm_stats_tiles,
)
from flagmega.errors import CodegenError


def _rms_norm_call(raw) -> dict[str, object]:
    value = _buffer(raw, "inputs", "value")
    weight = _buffer(raw, "inputs", "weight")
    result = _buffer(raw, "outputs", "result")
    value_abi = value["abi"]
    weight_abi = weight["abi"]
    result_abi = result["abi"]
    logical_shape = _logical_dimensions(result_abi)
    value_logical_shape = _logical_dimensions(value_abi)
    weight_logical_shape = _logical_dimensions(weight_abi)
    if not logical_shape or value_logical_shape != logical_shape:
        raise CodegenError(
            "TIR RMSNorm value and result must have one identical, non-empty "
            "logical shape."
        )
    if not logical_shape[-1].is_fixed or weight_logical_shape != (logical_shape[-1],):
        raise CodegenError(
            "TIR RMSNorm weight must exactly match the normalized last axis: "
            f"expected {(logical_shape[-1],)}, got {weight_logical_shape}."
        )

    local_shape = _static_shape(result_abi, "local_capacity_shape")
    value_local_shape = _static_shape(value_abi, "local_capacity_shape")
    if value_local_shape != local_shape:
        raise CodegenError(
            "TIR RMSNorm value and result must expose the same local shard "
            "capacity; insert explicit Boxing before code generation."
        )
    lane_count = int(result_abi.get("scalar_lane_count", 1))
    lane_shape = tuple(result_abi.get("scalar_lane_shape", ()))
    if lane_count <= 0:
        raise CodegenError("TIR RMSNorm requires a positive scalar lane count.")
    for name, abi in (("value", value_abi), ("weight", weight_abi)):
        if (
            int(abi.get("scalar_lane_count", 1)) != lane_count
            or tuple(abi.get("scalar_lane_shape", ())) != lane_shape
        ):
            raise CodegenError(
                "TIR RMSNorm value/weight/result vector lanes must match; "
                f"{name} differs from the result."
            )

    outer_shape = local_shape[:-1]
    outer_coordinates = _unflattened_coordinates(
        outer_shape, "rms_outer_index"
    )
    physical_inner = (
        "rms_reduction_offsets"
        if lane_count == 1
        else f"((rms_reduction_offsets) // {lane_count})"
    )
    lane_coordinate = (
        None
        if lane_count == 1
        else f"((rms_reduction_offsets) % {lane_count})"
    )
    local_coordinates = (*outer_coordinates, physical_inner)
    logical_coordinates = tuple(
        emit_logical_coordinate(result_abi, axis, local_coordinates)
        for axis in range(len(local_shape))
    )
    source_active = " & ".join(
        f"(({coordinate}) < ({emit_active_extent(value_abi, axis)}))"
        for axis, coordinate in enumerate(local_coordinates)
    ) or "True"
    result_active = " & ".join(
        f"(({coordinate}) < ({emit_active_extent(result_abi, axis)}))"
        for axis, coordinate in enumerate(local_coordinates)
    ) or "True"
    domain = {
        "local_coordinates": local_coordinates,
        "logical_coordinates": logical_coordinates,
    }
    reduction_capacity = local_shape[-1] * lane_count
    return {
        "value": _pointer(value),
        "weight": _pointer(weight),
        "result": _pointer(result),
        "partial_stats": None,
        "lane_coordinate": lane_coordinate,
        "outer_capacity": prod(outer_shape, start=1),
        "reduction_capacity": reduction_capacity,
        "normalization_size": logical_shape[-1].fixed_value * lane_count,
        **({"active_outer": _active_prefix_size(result_abi, -1)} if result_abi.get("active_shape_data") else {}),
        "active": f"({source_active}) & ({result_active})",
        "writer_active": _canonical_writer_active(result_abi),
        "value_offset": _access_in_result_domain(
            value_abi,
            result_abi,
            domain,
            lane_coordinate=lane_coordinate,
        ),
        "weight_offset": _norm_apply_parameter_offset(
            weight_abi,
            result_abi,
            len(logical_shape) - 1,
            local_coordinates,
            logical_coordinates,
            lane_coordinate,
            "weight",
        ),
        "result_offset": emit_local_scalar_offset(
            result_abi,
            local_coordinates,
            lane_coordinate=lane_coordinate,
        ),
        "epsilon": repr(float(raw.get("semantic_attrs", {}).get("epsilon", 0.0))),
        "weight_bias": repr(float(raw.get("semantic_attrs", {}).get("weight_bias", 0.0))),
        "tile": _bounded_vector_tile(
            raw["parameters"]["block_size"],
            reduction_capacity,
            name="RMSNorm block_size",
        ),
        "output_type": _triton_dtype(str(result_abi["scalar_dtype"])),
    }


def _add_norm_stats_call(raw) -> dict[str, object]:
    if raw.get("variant") == "sm120_fast":
        return _sm120_norm_q8_call(raw)
    source = _buffer(raw, "inputs", "input")
    residual = _buffer(raw, "inputs", "addend")
    result = _buffer(raw, "outputs", "result_0")
    stats = _buffer(raw, "outputs", "result_1")
    workspaces = raw.get("workspaces", ())
    partials = (
        _buffer(raw, "workspaces", "norm_stats_partials")
        if workspaces
        else None
    )
    source_abi = source["abi"]
    residual_abi = residual["abi"]
    result_abi = result["abi"]
    stats_abi = stats["abi"]
    shape = tuple(axis.maximum for axis in _logical_dimensions(result_abi))
    lane_count = int(result_abi.get("scalar_lane_count", 1))
    lane_shape = tuple(result_abi.get("scalar_lane_shape", ()))
    if lane_count <= 0:
        raise CodegenError("AddNormStats requires a positive scalar lane count.")
    for name, abi in (("input", source_abi), ("addend", residual_abi)):
        if (
            int(abi.get("scalar_lane_count", 1)) != lane_count
            or tuple(abi.get("scalar_lane_shape", ())) != lane_shape
        ):
            raise CodegenError(
                "AddNormStats input/addend/result vector lanes must match; "
                f"{name} differs from the result."
            )
    if int(stats_abi.get("scalar_lane_count", 1)) != 1:
        raise CodegenError("AddNormStats statistics must use scalar elements.")
    variant = str(raw["parameters"].get("variant", ""))
    owner_count = int(raw["parameters"].get("owner_count", 1))
    if variant == "local_rows_rms":
        attrs = raw.get("semantic_attrs", {})
        axis = int(attrs.get("axis", -1)) % len(shape)
        if axis != len(shape) - 1 or bool(attrs.get("use_mean", False)):
            raise CodegenError("AddNormStats local_rows_rms requires last-axis RMS statistics.")
        local_shape = _static_shape(result_abi, "local_capacity_shape")
        stats_shape = _static_shape(stats_abi, "local_capacity_shape")
        if stats_shape != (1, *local_shape[:-1], 1):
            raise CodegenError("AddNormStats row statistics must preserve every local outer coordinate.")
        columns = local_shape[-1] * lane_count
        domain = _scalar_local_domain(result_abi, f"(add_stats_row * {columns} + add_stats_local_offsets)")
        rows = _unflattened_coordinates(local_shape[:-1], "add_stats_row")
        return {
            "source": _pointer(source), "residual": _pointer(residual),
            "result": _pointer(result), "stats": _pointer(stats), "partials": None,
            "rows": _active_prefix_size(result_abi, -1), "columns": columns, "mode": "local_rows_rms",
            "active": domain["active"],
            "source_offset": _access_in_result_domain(source_abi, result_abi, domain,
                                                       lane_coordinate=domain["lane_coordinate"]),
            "residual_offset": _access_in_result_domain(residual_abi, result_abi, domain,
                                                         lane_coordinate=domain["lane_coordinate"]),
            "result_offset": emit_local_scalar_offset(result_abi, domain["local_coordinates"],
                                                        lane_coordinate=domain["lane_coordinate"]),
            "stats_offset": emit_local_scalar_offset(stats_abi, ("0", *rows, "0")),
            "row_active": _canonical_writer_active(result_abi),
            "stats_writer_active": " & ".join((_canonical_writer_active(stats_abi), *(
                f"(({coordinate}) < ({emit_active_extent(result_abi, axis)}))"
                for axis, coordinate in enumerate(rows)))),
            "tile": _bounded_vector_tile(raw["parameters"]["tile"], columns, name="AddNormStats row tile"),
            "output_type": _triton_dtype(str(result_abi["scalar_dtype"])),
        }
    if variant == "local_partial_rms":
        attrs = raw.get("semantic_attrs", {})
        axis = int(attrs.get("axis", -1))
        axis = axis + len(shape) if axis < 0 else axis
        if axis != len(shape) - 1 or bool(attrs.get("use_mean", False)):
            raise CodegenError(
                "AddNormStats local_partial_rms requires an RMS reduction over "
                "the last logical axis."
            )
        if int(stats_abi.get("scalar_lane_count", 1)) != 1:
            raise CodegenError(
                "AddNormStats local partial statistics must use scalar elements."
            )
        stats_distributed = stats_abi.get("distributed_type")
        stats_partial = (
            stats_distributed.get("partial")
            if isinstance(stats_distributed, Mapping)
            else None
        )
        # The owner-local square sum is a Sum-partial only when the RMS reduction
        # axis is split across owners. When the whole normalized feature axis is
        # owner-local, NormStats materializes the statistics (partial is None):
        # the same local square sum is then already the complete per-token
        # statistic and is written straight to the output's own (token-sharded)
        # slot. Reject only a non-Sum partial, which this kernel cannot combine.
        if isinstance(stats_partial, Mapping) and stats_partial.get("reduce_op") != "sum":
            raise CodegenError(
                "AddNormStats local_partial_rms can only combine a Sum-partial "
                "statistics result."
            )
        # M==1 (decode) flattens one owner-local row; M>1 (prefill) iterates an
        # explicit row loop (add_stats_row) with one RMS partial statistic per
        # leading row.
        result_local_shape = _static_shape(result_abi, "local_capacity_shape")
        local_m = prod(result_local_shape[:-1], start=1)
        row_coordinate = "add_stats_row" if local_m != 1 else None
        domain = _scalar_local_domain(
            result_abi, "add_stats_local_offsets", row_coordinate=row_coordinate
        )
        local_capacity = int(domain["capacity"])
        # A token-sharded result pads its owner-local rows: a non-divisible token
        # count leaves inactive rows on some owners, and -- with fewer tokens than
        # token owners -- a single-capacity shard (local_m == 1) may own no token
        # at all. The per-element value stores are masked, but the once-per-row
        # statistics store is not, so an inactive row would publish its zero
        # square sum past the canonical statistics buffer. Gate that store on the
        # row's active extent too, indexing the loop row for M>1 and local row 0
        # for the single-capacity case.
        stats_row_active = " & ".join(
            f"(({coordinate}) < ({emit_active_extent(result_abi, index)}))"
            for index, coordinate in enumerate(
                _unflattened_coordinates(
                    result_local_shape[:-1],
                    "add_stats_row" if local_m != 1 else "0",
                )
            )
        ) or "True"
        for name, abi in (("input", source_abi), ("addend", residual_abi)):
            if (
                int(abi.get("scalar_lane_count", 1)) != lane_count
                or tuple(abi.get("scalar_lane_shape", ()))
                != tuple(result_abi.get("scalar_lane_shape", ()))
            ):
                raise CodegenError(
                    f"AddNormStats local partial {name} vector lanes differ "
                    "from its result."
                )
        lane_coordinate = domain["lane_coordinate"]
        stats_shape = _static_shape(stats_abi, "local_capacity_shape")
        if prod(stats_shape, start=1) != local_m:
            raise CodegenError(
                "AddNormStats local_partial_rms requires one local statistics "
                "element per result row."
            )
        stats_coordinates = (
            _unflattened_coordinates(stats_shape, "add_stats_row")
            if local_m != 1
            else ("0",) * len(stats_shape)
        )
        return {
            "source": _pointer(source),
            "residual": _pointer(residual),
            "result": _pointer(result),
            "stats": _pointer(stats),
            "partials": None,
            "mode": "local_partial_rms",
            "local_m": local_m,
            "active_m": _active_prefix_size(result_abi, -1),
            "local_capacity": local_capacity,
            "active": domain["active"],
            "source_offset": _access_in_result_domain(
                source_abi, result_abi, domain,
                lane_coordinate=lane_coordinate,
            ),
            "residual_offset": _access_in_result_domain(
                residual_abi, result_abi, domain,
                lane_coordinate=lane_coordinate,
            ),
            "result_offset": emit_local_scalar_offset(
                result_abi,
                domain["local_coordinates"],
                lane_coordinate=lane_coordinate,
            ),
            "stats_offset": emit_local_scalar_offset(
                stats_abi, stats_coordinates
            ),
            "stats_writer_active": _canonical_writer_active(stats_abi),
            "stats_row_active": stats_row_active,
            "tile": _bounded_vector_tile(
                raw["parameters"]["tile"],
                local_capacity,
                name="AddNormStats local partial tile",
            ),
            "output_type": _triton_dtype(str(result_abi["scalar_dtype"])),
            "elements": prod(shape),
            "owner_count": owner_count,
        }
    facts = raw.get("facts", {})
    if not isinstance(facts, Mapping):
        raise CodegenError("AddNormStats implementation facts must be a mapping.")
    participant_scope = str(facts.get("participant_scope", "all_programs"))
    if participant_scope not in {"all_programs", "single_program"}:
        raise CodegenError(
            "AddNormStats participant_scope must be all_programs or single_program."
        )
    attrs = raw.get("semantic_attrs", {})
    axis = int(attrs.get("axis", -1))
    axis = axis + len(shape) if axis < 0 else axis
    # One RMS statistic per OUTER row: the dimensions before `axis` are
    # independent normalization groups (tokens), while the suffix shape[axis:]
    # is reduced per row. elements // norm_size is the owner-local outer-row
    # count; a single-outer-row input keeps norm_size == elements.
    norm_size = prod(shape[axis:], start=1) * lane_count
    owner_index, local_owner_count = _chip_local_owner_group(result_abi, owner_count)
    return {
        "source": _pointer(source),
        "residual": _pointer(residual),
        "result": _pointer(result),
        "stats": _pointer(stats),
        "partials": None if partials is None else _pointer(partials),
        "elements": prod(shape) * lane_count,
        "norm_size": norm_size,
        "tile": int(raw["parameters"]["tile"]),
        "owner_count": local_owner_count,
        "owner_index": owner_index,
        "mode": "global_rms",
        "participant_active": (
            f"({owner_index} == 0)"
            if participant_scope == "single_program"
            else "True"
        ),
    }
