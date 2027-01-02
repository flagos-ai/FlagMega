# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tiled row reduction field helpers for Triton codegen."""

from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_local_scalar_offset
from flagmega.compiler.core.codegen.triton.layout.reduction_domain import local_reduction_domain
from flagmega.errors import CodegenError


def encode_tiled_rows_reduction(raw, source, result, axes, domain):
    """Compute tiled row reduction offsets, simplifying contiguous 3D middle-axis reductions."""
    row_tile = int(raw["parameters"]["row_tile"])
    if row_tile <= 0 or row_tile & (row_tile - 1):
        raise CodegenError("A reduction row tile must be a positive power of two.")
    # Spend the existing element budget on independent rows when K is short.
    # Large K retains the original one-row reduction and register footprint.
    row_tile = min(row_tile, 1 << (max(domain["rows"], 1) - 1).bit_length(),
                   int(raw["parameters"]["elements_per_program"]) // domain["tile"])
    src_abi, budget = source["abi"], int(raw["parameters"]["elements_per_program"])
    td = local_reduction_domain(src_abi, axes, budget, row_index="_fm_row[:, None]",
                                reduction_index="_fm_offsets[None, :]", lane_wise=True)
    cd = local_reduction_domain(src_abi, axes, budget, row_index="_fm_row[None, :]",
                                reduction_index="_fm_offsets[:, None]", lane_wise=True)
    t_off, c_off = (
        emit_local_scalar_offset(src_abi, d["coordinates"], lane_coordinate=d.get("lane_coordinate"))
        for d in (td, cd)
    )
    tiled = {"row_tile": row_tile, "tiled_active": td["active"], "col_major_tiled_active": cd["active"],
             "tiled_source_offset": t_off, "col_major_tiled_source_offset": c_off}
    src_shape = tuple(src_abi["local_capacity_shape"])
    src_strides = tuple(src_abi["scalar_storage_strides"])
    res_strides = tuple(result["abi"]["scalar_storage_strides"])
    if (
        len(src_shape) == 3 and src_shape[0] == 1 and axes == (1,)
        and int(src_abi.get("scalar_lane_count", 1)) == 1
        and src_strides[2] == 1 and res_strides[-1] == 1
        and not src_abi.get("active_shape_data") and not result["abi"].get("active_shape_data")
    ):
        tiled.update({
            "col_major_tiled_source_offset": f"_fm_offsets[:, None] * {src_strides[1]} + _fm_row[None, :]",
            "col_major_tiled_active": "True",
            "direct_result_offset": "_fm_row",
            "direct_outer_active": "True",
            "unmasked_col_major": domain["rows"] % row_tile == 0 and domain["capacity"] == domain["tile"],
        })
    return tiled
