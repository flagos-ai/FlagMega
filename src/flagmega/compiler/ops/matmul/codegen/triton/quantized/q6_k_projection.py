# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Workspace and phase binding for single-row packed projections with prepared activations."""

from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _buffer, _pointer, _static_shape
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
        "width": width, "k": k, "tile": tile,
        "source_ptr": _pointer(source), "weight_ptr": _pointer(codes),
        "weight_row_stride": weight_row_stride,
        "aligned_words": codes["abi"].get("alignment_bytes", 1) % 4 == 0 and weight_row_stride % 4 == 0,
        "prepared_ptr": _pointer(prepared), "output_ptr": _pointer(result),
        "native_phases": (
            ("prepare", (k // 128, 1, 1), 4, None),
            ("gemv", (-(-width // tile), 1, 1), params["compute_num_warps"], None),
        ),
    }
