# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton norm stats bindings."""

from __future__ import annotations

from flagmega.codegen.triton.layout.local_domains import _same_axis_mapping
from flagmega.codegen.triton.layout.operand_bindings import _static_shape
from flagmega.codegen.triton.layout.physical_access import emit_global_scalar_offset, emit_local_scalar_offset
from flagmega.errors import CodegenError


def _norm_apply_stats_offsets(
    stats_abi,
    result_abi,
    axis,
    local_coordinates,
    logical_coordinates,
    use_mean,
) -> tuple[str, ...]:
    result_shape = _static_shape(result_abi, "logical_shape")
    stats_shape = _static_shape(stats_abi, "logical_shape")
    count = 2 if use_mean else 1
    expected = (count, *result_shape[:axis], *(1 for _ in result_shape[axis:]))
    if stats_shape != expected:
        raise CodegenError(
            "TIR NormApply statistics do not match its normalized suffix: "
            f"expected {expected}, got {stats_shape}."
        )
    suffix_zeros = ("0",) * (len(result_shape) - axis)
    if str(stats_abi["coordinate_space"]) == "canonical_global":
        return tuple(
            emit_global_scalar_offset(
                stats_abi,
                (str(component), *logical_coordinates[:axis], *suffix_zeros),
            )
            for component in range(count)
        )
    stats_local = _static_shape(stats_abi, "local_capacity_shape")
    expected_local = (
        count,
        *_static_shape(result_abi, "local_capacity_shape")[:axis],
        *(1 for _ in result_shape[axis:]),
    )
    if stats_local != expected_local or not _same_axis_mapping(
        stats_abi, result_abi, range(1, axis + 1), range(axis)
    ):
        raise CodegenError(
            "NormApply local statistics are not aligned with the result "
            "outer axes; insert an explicit Boxing before code generation."
        )
    return tuple(
        emit_local_scalar_offset(
            stats_abi,
            (str(component), *local_coordinates[:axis], *suffix_zeros),
        )
        for component in range(count)
    )
