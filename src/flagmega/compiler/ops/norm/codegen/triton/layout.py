# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton norm parameters."""

from __future__ import annotations

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _logical_dimensions,
    _same_axis_mapping,
    _static_shape,
)
from flagmega.compiler.core.codegen.triton.layout.physical_access import (
    emit_global_scalar_offset,
    emit_local_scalar_offset,
)
from flagmega.errors import CodegenError


def _norm_apply_parameter_offset(
    parameter_abi,
    result_abi,
    axis,
    local_coordinates,
    logical_coordinates,
    lane_coordinate,
    name,
) -> str:
    result_shape = _logical_dimensions(result_abi)
    parameter_shape = _logical_dimensions(parameter_abi)
    # Parameters are end-aligned on the result shape. Rank-equal parameters cover the
    # normalized suffix exactly (start == axis, coordinates identical to the suffix form);
    # opt-in wider_parameters nodes may cover axes before the suffix, broadcasting
    # through unit dimensions.
    start = len(result_shape) - len(parameter_shape)
    if start < 0 or start > axis or any(
        actual != expected and not (actual.is_fixed and actual.fixed_value == 1)
        for actual, expected in zip(parameter_shape, result_shape[start:], strict=True)
    ):
        raise CodegenError(
            f"TIR NormApply {name} is not broadcastable to normalized suffix "
            f"{result_shape[axis:]}: got {parameter_shape}."
        )
    global_parameter_coordinates = tuple(
        "0" if (extent.is_fixed and extent.fixed_value == 1) else logical_coordinates[start + index]
        for index, extent in enumerate(parameter_shape)
    )
    if str(parameter_abi["coordinate_space"]) == "canonical_global":
        return emit_global_scalar_offset(
            parameter_abi,
            global_parameter_coordinates,
            lane_coordinate=lane_coordinate,
        )
    parameter_local = _static_shape(parameter_abi, "local_capacity_shape")
    result_local = _static_shape(result_abi, "local_capacity_shape")
    local_parameter_coordinates = tuple(
        "0" if (extent.is_fixed and extent.fixed_value == 1) else local_coordinates[start + index]
        for index, extent in enumerate(parameter_shape)
    )
    for index, extent in enumerate(parameter_shape):
        if extent.is_fixed and extent.fixed_value == 1:
            if parameter_local[index] != 1:
                raise CodegenError(
                    f"TIR NormApply broadcast {name} axis {index} has a "
                    "non-unit local extent."
                )
            continue
        result_axis = start + index
        if (
            parameter_local[index] != result_local[result_axis]
            or not _same_axis_mapping(
                parameter_abi, result_abi, (index,), (result_axis,)
            )
        ):
            raise CodegenError(
                f"NormApply {name} axis {index} is not locally aligned with "
                "the result; insert an explicit Boxing before code generation."
            )
    return emit_local_scalar_offset(
        parameter_abi,
        local_parameter_coordinates,
        lane_coordinate=lane_coordinate,
    )
