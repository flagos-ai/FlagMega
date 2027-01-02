# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind narrow C220 Q4_0 projections with round-away Q8_1 activations."""

from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _buffer, _pointer, _static_shape
from flagmega.errors import CodegenError


def bind_narrow_q4_schedule(implementation, rule, tokens, parameters):
    candidate = rule.candidate
    if (
        not tokens.is_fixed or tokens.fixed_value != 1
        or (candidate.tile_m, candidate.tile_n, candidate.tile_k) != (1, 1, 32)
    ):
        return None
    return implementation, None, {
        **parameters,
        "kernel_scheme": "ascend_q4_narrow",
        "compute_num_warps": candidate.num_warps,
    }


def encode_narrow_q4(raw, source, result, width, k):
    weight = _buffer(raw, "inputs", "rhs")
    prepared = _buffer(raw, "workspaces", "prepared_value")
    row_bytes = (k // 32) * 18
    if (
        _static_shape(source["abi"], "local_capacity_shape") != (1, k)
        or _static_shape(result["abi"], "local_capacity_shape") != (1, width)
        or source["abi"]["scalar_storage_strides"][-1] != 1
        or result["abi"]["scalar_storage_strides"][-1] != 1
        or tuple(weight["abi"]["scalar_storage_strides"]) != (row_bytes, 1)
    ):
        raise CodegenError("Ascend narrow Q4_0 GEMV requires complete contiguous rows.")
    params = raw["parameters"]
    cores = int(params["vector_cores"])
    warps = int(params["compute_num_warps"])
    planar = params.get("planar_q4_0_layout") == "matrix"
    groups = k // 32
    tile_n = 2 if (planar and k <= 2048 and (groups & (groups - 1)) == 0 and width % 2 == 0) else 1
    gemv_grid = min(cores, -(-width // tile_n))
    phases = (
        (("gemv", (gemv_grid, 1, 1), warps, None),)
        if planar
        else (
            ("prepare", (min(cores, groups), 1, 1), warps, None),
            ("gemv", (min(cores, width), 1, 1), warps, None),
        )
    )
    return {
        "width": width,
        "k": k,
        "planar": planar,
        "tile_n": tile_n,
        "source_ptr": _pointer(source),
        "weight_ptr": _pointer(weight),
        "prepared_ptr": _pointer(prepared),
        "output_ptr": _pointer(result),
        "native_phases": phases,
    }
