# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind the Ascend packed Q4_0 vocabulary GEMV and its FP8 activation preparation."""

from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _buffer, _pointer, _static_shape
from flagmega.errors import CodegenError


def bind_q4_vocab_schedule(implementation, rule, tokens, parameters):
    if not tokens.is_fixed or tokens.fixed_value != 1:
        return None
    tile = rule.candidate.tile_n
    return implementation, None, {
        **parameters,
        "kernel_scheme": "ascend_q4_vocab",
        "vocab_tile": tile,
        "vocab_block_tile": rule.candidate.tile_k // 32,
        "compute_num_warps": rule.candidate.num_warps,
    }


def encode_q4_vocab(raw, source, result, width, k):
    codes = _buffer(raw, "inputs", "rhs")
    prepared = _buffer(raw, "workspaces", "prepared_value")
    row_bytes = k // 32 * 18
    if (
        _static_shape(source["abi"], "local_capacity_shape") != (1, k)
        or _static_shape(result["abi"], "local_capacity_shape") != (1, width)
        or source["abi"]["scalar_storage_strides"][-1] != 1
        or result["abi"]["scalar_storage_strides"][-1] != 1
        or tuple(codes["abi"]["scalar_storage_strides"]) != (row_bytes, 1)
    ):
        raise CodegenError("Ascend packed Q4_0 vocabulary GEMV requires complete contiguous rows.")
    params = raw["parameters"]
    vector_cores = int(params["vector_cores"])
    planar_layout = params.get("planar_q4_0_layout")
    if planar_layout == "tiled_k_major":
        tile = int(params["planar_q4_0_tile_n"])
        tile_k = min(k, 32 if tile >= 512 else (64 if tile == 256 else (128 if tile == 128 else 256)))
        tile_k = min(tile_k, k & -k)
        tiles = width // tile
        tail_n = 64 if tile >= 512 else (tile // 2 if tiles % vector_cores and tile >= 128 else 0)
        cores = min(vector_cores, tiles)
    elif planar_layout == "matrix":
        # Prefer single-wave 8-row tiles for narrow-N wide-K shapes (e.g. 260x8192) and 16-row tiles for N>=1024.
        if width <= 384 and k >= 4096:
            tile = 8
        elif width >= 1024:
            tile = 16
        else:
            tile = next((t for t in (16, 8, 4, 2, 1) if -(-width // t) >= vector_cores), 1)
        tile_k = min(k, k & -k, 1024 if tile <= 8 else 512)
        tail_n = 0
        cores = min(vector_cores, -(-width // tile))
    else:
        tile = params["vocab_tile"]
        tile_k = params["vocab_block_tile"] * 32
        tail_n = 0
        cores = min(vector_cores, -(-width // tile))
    warps = params["compute_num_warps"]
    phases = (
        (("gemv", (cores, 1, 1), warps, None),)
        if planar_layout is not None
        else (("prepare", (k // 32, 1, 1), warps, None), ("gemv", (cores, 1, 1), warps, None))
    )
    return {
        "width": width, "k": k, "tile": tile, "block_tile": params["vocab_block_tile"], "cores": cores,
        "planar_layout": planar_layout, "planar_tile_k": tile_k, "planar_tail_n": tail_n,
        "source_ptr": _pointer(source), "weight_ptr": _pointer(codes),
        "prepared_ptr": _pointer(prepared), "output_ptr": _pointer(result),
        "native_phases": phases,
    }
