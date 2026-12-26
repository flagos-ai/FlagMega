# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton ascend fp8."""

from __future__ import annotations

from flagmega.codegen.triton.implementation import ascend_inline_f16_projection_geometry, ascend_wide_proj_geometry
from flagmega.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_global_scalar_offset,
    emit_local_scalar_offset,
    emit_logical_coordinate,
)
from flagmega.codegen.triton.renderers.common import _buffer, _static_shape
from flagmega.codegen.triton.renderers.quantized.block_fp8.native_fp8 import _configure_planar_vocab
from flagmega.errors import CodegenError


def _configure_ascend_block_fp8(
    raw,
    parameters,
    context,
    weight_abi,
    weight,
    value_abi,
    result_abi,
    result,
    value,
    value_domain,
    output_domain,
    global_n_size,
    global_k_size,
    local_m,
    encoding,
    row_bytes,
    result_local,
):
    if raw.get("platform") == "ascend" and parameters.get("wide_schedule") == "proj":
        context["tile_n"], tasks = ascend_wide_proj_geometry(
            context["local_n_capacity"],
            parameters,
            parameters["ascend_vector_cores"],
        )
        context["wide_schedule"] = "proj"
        context["persistent_ascend"] = parameters.get("persistent_ascend", False)
        context["wide_proj_full_tiles"] = context["local_n_capacity"] % context["tile_n"] == 0 and all(
            emit_active_extent(result_abi, axis) == str(extent) for axis, extent in enumerate(result_local)
        )
        if parameters.get("planar_q4_0") is True:
            layout = parameters.get("planar_q4_layout", "matrix")
            tile_k = parameters.get("planar_q4_tile_k", min(global_k_size & -global_k_size, 512))
            tile_n = context["tile_n"]
            if (
                encoding != "Q4_0"
                or weight_abi["storage"] not in ("rdata", "parameter")
                or context["local_n_capacity"] != global_n_size
                or tuple(weight_abi["scalar_storage_strides"]) != (row_bytes, 1)
                or type(tile_k) is not int
                or tile_k < 32
                or tile_k & (tile_k - 1)
                or global_k_size % tile_k
                or layout not in ("matrix", "row", "tiled_k_major", "tiled_transposed_f16_codes")
                or layout in ("tiled_k_major", "tiled_transposed_f16_codes")
                and global_n_size % tile_n
            ):
                raise CodegenError("Invalid Ascend planar Q4_0 projection ABI.")
            if layout == "tiled_transposed_f16_codes" and (
                not context["wide_proj_full_tiles"]
                or local_m != 1
                or weight_abi["pool_byte_offset"] % 2
                or value_abi["scalar_storage_strides"][-1] != 1
                or result_abi["scalar_storage_strides"][-1] != 1
            ):
                raise CodegenError("FP16-code Ascend projections require aligned, dense GEMV buffers.")
            context.update(
                planar_q4_layout=layout,
                planar_q4_tile_k=tile_k,
                planar_q4_expand_scales=parameters.get("planar_q4_expand_scales", False),
            )
            if splits := parameters.get("planar_q4_inline_splits"):
                from flagmega.codegen.triton.layout.physical_access import simplify_affine_index

                cores = parameters["ascend_vector_cores"]
                geometry = ascend_inline_f16_projection_geometry(global_n_size, global_k_size, cores)
                if (
                    layout != "tiled_transposed_f16_codes"
                    or result_abi["scalar_dtype"] != "float32"
                    or geometry != (tile_n, splits)
                ):
                    raise CodegenError("Invalid geometry for inline Split-K Ascend GEMV.")
                partials = _buffer(raw, "workspaces", "partials")
                abi = partials["abi"]
                tiles = global_n_size // tile_n
                if (
                    abi["scalar_dtype"] != "float32"
                    or _static_shape(abi, "logical_shape") != (tiles, splits, tile_n)
                    or tuple(abi["scalar_storage_strides"]) != (splits * tile_n, tile_n, 1)
                ):
                    raise CodegenError("Inline Split-K Ascend GEMV has an incompatible partials workspace.")

                def bound_pointer(buffer, dtype):
                    binding = buffer["abi"]
                    if "view_byte_offset" in binding or binding.get("pool_scope_stride_bytes", 0):
                        raise CodegenError("Inline Split-K Ascend GEMV requires static, chip-local buffers.")
                    return buffer["runtime_argument"], dtype, binding["pool_byte_offset"]

                if any(
                    simplify_affine_index(domain["owner_base_offset"]) != "0"
                    for domain in (value_domain, output_domain)
                ):
                    raise CodegenError("Inline Split-K Ascend GEMV requires complete owner-local rows.")
                context.update(
                    ascend_split_k_vocab={
                        "prepare": False,
                        "cores": tasks,
                        "tail": tiles,
                        "splits": splits,
                        "gemv_bindings": (
                            bound_pointer(value, value_abi["scalar_dtype"]),
                            bound_pointer(weight, "float16"),
                            bound_pointer(partials, "float32"),
                        ),
                        "reduce_bindings": (
                            bound_pointer(partials, "float32"),
                            bound_pointer(result, "float32"),
                        ),
                    },
                    ascend_vocab_phase="gemv",
                )
    # A single dense owner permits a row-base ABI for the persistent helper.
    if (
        raw.get("platform") == "ascend"
        and raw["variant"] == "simt"
        and (encoding in ("Q4_0", "Q8_0"))
        and (raw["parameters"].get("wide_schedule") == "vocab")
    ) and (
        local_m == 1
        and output_domain["capacity"] == global_n_size
        and (tuple(value_abi["scalar_storage_strides"])[-1] == value_domain["lane_count"])
        and (tuple(result_abi["scalar_storage_strides"])[-1] == output_domain["lane_count"])
        and (tuple(weight_abi["scalar_storage_strides"]) == (row_bytes, 1))
        and (weight_abi["pool_byte_offset"] % 2 == 0)
    ):
        if weight_abi["coordinate_space"] == "canonical_global":
            output_base = emit_logical_coordinate(result_abi, 1, ("0", "0"))
            weight_base = emit_global_scalar_offset(
                weight_abi,
                (f"({output_base}) * {output_domain['lane_count']}", "0"),
            )
        else:
            weight_base = emit_local_scalar_offset(weight_abi, ("0", "0"))
        context.update(
            wide_schedule="vocab",
            persistent_ascend=raw["parameters"].get("persistent_ascend", False),
            vocab_weight_base=weight_base,
            vocab_destination_base=output_domain["owner_base_offset"],
        )
    _configure_planar_vocab(raw, parameters, context, global_n_size, result_abi, output_domain)
