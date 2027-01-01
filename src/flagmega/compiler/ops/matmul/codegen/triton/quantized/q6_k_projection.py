# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Workspace and phase binding for single-row packed projections with prepared activations."""

from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _buffer, _pointer, _static_shape
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent
from flagmega.errors import CodegenError


def bind_projection_schedule(implementation, rule, tokens, parameters):
    if not tokens.is_fixed or tokens.fixed_value != 1:
        return None
    # The isolated call has one storage owner. Its phases specify their own grids.
    return implementation, 1, {
        **parameters,
        "kernel_scheme": implementation.contract["kernel_scheme"],
        "gemv_tile_n": rule.candidate.tile_n,
        "compute_num_warps": rule.candidate.num_warps,
    }


def encode_prepared_projection(raw, source, result, width, k):
    codes = _buffer(raw, "inputs", "rhs")
    prepared = _buffer(raw, "workspaces", "prepared_value")
    params = raw["parameters"]
    tile = params["gemv_tile_n"]
    weight_row_stride = codes["abi"]["scalar_storage_strides"][0]
    if (_static_shape(source["abi"], "local_capacity_shape") != (1, k)
            or _static_shape(result["abi"], "local_capacity_shape") != (1, width)
            or source["abi"]["scalar_storage_strides"][-1] != 1
            or result["abi"]["scalar_storage_strides"][-1] != 1
            or codes["abi"]["scalar_storage_strides"][-1] != 1 or weight_row_stride % 2):
        encoding = params["encoding"].upper()
        raise CodegenError(f"Packed {encoding} projection requires contiguous, complete singleton rows.")
    return {
        "width": width, "k": k, "tile": tile, "num_warps": params["compute_num_warps"],
        "source_ptr": _pointer(source), "weight_ptr": _pointer(codes),
        "weight_row_stride": weight_row_stride,
        "aligned_words": codes["abi"].get("alignment_bytes", 1) % 4 == 0 and weight_row_stride % 4 == 0,
        "prepared_ptr": _pointer(prepared), "output_ptr": _pointer(result),
        "native_phases": (
            ("prepare", (k // 128, 1, 1), 4, None),
            ("gemv", (-(-width // tile), 1, 1), params["compute_num_warps"], None),
        ),
    }


def encode_native_projection(raw, params, source, result, width, k):
    codes = _buffer(raw, "inputs", "rhs")
    weight_row_stride = codes["abi"]["scalar_storage_strides"][0]
    source_row_stride = source["abi"]["scalar_storage_strides"][0]
    tokens = emit_active_extent(result["abi"], 0)
    return {
        "width": width, "k": k, "tile": params["gemv_tile_n"],
        "num_warps": params["compute_num_warps"],
        "tokens": tokens,
        "direct_singleton": tokens == "1" and bool(params.get("direct_singleton")),
        "active_columns": emit_active_extent(result["abi"], 1),
        "encoding": params["encoding"],
        "mode": raw["semantic_attrs"].get("activation_quantization", "none"),
        "source_ptr": _pointer(source),
        "source_row_stride": source_row_stride,
        "weight_ptr": _pointer(codes),
        "weight_row_stride": weight_row_stride,
        "output_ptr": _pointer(result),
        "output_row_stride": result["abi"]["scalar_storage_strides"][0],
        "aligned_packed_rows": codes["abi"].get("alignment_bytes", 1) % 16 == 0 and weight_row_stride % 16 == 0,
        "wide_source": (source["abi"]["scalar_dtype"] == "float32"
                        and source["abi"].get("alignment_bytes", 1) % 16 == 0
                        and source_row_stride % 4 == 0),
        "schedule": params.get("dp4a_schedule", "pipelined_cs"),
    }
