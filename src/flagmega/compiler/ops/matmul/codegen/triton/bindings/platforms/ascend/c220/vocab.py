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
    params = raw["parameters"]
    fp16_codes = bool(params.get("planar_q4_0_fp16_codes", False))
    block_bytes = 34 if fp16_codes else 18
    row_bytes = k // 32 * block_bytes
    if (
        _static_shape(source["abi"], "local_capacity_shape") != (1, k)
        or _static_shape(result["abi"], "local_capacity_shape") != (1, width)
        or source["abi"]["scalar_storage_strides"][-1] != 1
        or result["abi"]["scalar_storage_strides"][-1] != 1
        or tuple(codes["abi"]["scalar_storage_strides"]) != (row_bytes, 1)
    ):
        raise CodegenError("Ascend packed Q4_0 vocabulary GEMV requires complete contiguous rows.")
    vector_cores = int(params["vector_cores"])
    planar_layout = params.get("planar_q4_0_layout")
    split_k = int(params.get("planar_q4_0_split_k", 1))
    warps = params["compute_num_warps"]
    if planar_layout == "tiled_k_major" and fp16_codes and split_k > 1:
        tile = int(params["planar_q4_0_tile_n"])
        tiles = width // tile
        partials = _buffer(raw, "workspaces", "split_k_partials")
        groups = k // 32
        groups_per_split = -(-groups // split_k)
        last_groups = groups - (split_k - 1) * groups_per_split
        group_tile = 2 if (tile <= 128 and groups_per_split % 2 == 0 and last_groups % 2 == 0) else 1
        prep_grid = min(vector_cores, groups)
        return {
            "width": width, "k": k, "tile": tile, "block_tile": params["vocab_block_tile"],
            "cores": tiles * split_k, "planar_layout": planar_layout,
            "planar_fp16_codes": True, "planar_split_k": split_k,
            "planar_group_tile": group_tile, "planar_stages": 1,
            "planar_tile_k": group_tile * 32, "planar_tail_n": 0, "planar_inline_prep": False,
            "source_ptr": _pointer(source), "weight_ptr": _pointer(codes),
            "prepared_ptr": _pointer(prepared), "partials_ptr": _pointer(partials),
            "output_ptr": _pointer(result),
            "native_phases": (
                ("prepare", (prep_grid, 1, 1), warps, None),
                ("gemv", (tiles * split_k, 1, 1), warps, None),
                ("reduce", (tiles, 1, 1), warps, None),
            ),
        }
    inline_prep = planar_layout is not None and k <= 512
    if planar_layout == "tiled_k_major":
        tile = int(params["planar_q4_0_tile_n"])
        if fp16_codes:
            max_tile_k = (512 // tile) * 32 if tile <= 512 else 32
            tile_k = min(k, k & -k, max(32, max_tile_k))
            stages = 1
        else:
            tile_k = min(k, k & -k, 32 if tile >= 256 else (64 if tile == 128 else 128))
            stages = 2
        tiles = width // tile
        tail_n = 64 if tile >= 512 else (tile // 2 if tiles % vector_cores and tile >= 128 else 0)
        cores = min(vector_cores, tiles)
    elif planar_layout == "matrix":
        if width <= 384 and k >= 4096:
            tile = 8
            tile_k = min(k, k & -k, 1024 if fp16_codes else 512)
            stages = 1 if fp16_codes else 2
        elif width >= 1024:
            tile = 16
            tile_k = min(k, k & -k, 256)
            stages = 1 if fp16_codes else 2
        else:
            tile = next((t for t in (16, 8, 4, 2, 1) if -(-width // t) >= vector_cores), 1)
            tile_k = min(k, k & -k, 512 if tile <= 8 else 256)
            stages = 1 if fp16_codes else 2
        tail_n = 0
        cores = min(vector_cores, -(-width // tile))
    else:
        tile = params["vocab_tile"]
        tile_k = params["vocab_block_tile"] * 32
        tail_n = 0
        stages = 2
        cores = min(vector_cores, -(-width // tile))
    prep_grid = min(vector_cores, k // 32) if planar_layout is not None else k // 32
    phases = (
        (("gemv", (cores, 1, 1), warps, None),)
        if inline_prep
        else (("prepare", (prep_grid, 1, 1), warps, None), ("gemv", (cores, 1, 1), warps, None))
    )
    return {
        "width": width, "k": k, "tile": tile, "block_tile": params["vocab_block_tile"], "cores": cores,
        "planar_layout": planar_layout, "planar_tile_k": tile_k, "planar_tail_n": tail_n,
        "planar_inline_prep": inline_prep, "planar_fp16_codes": fp16_codes,
        "planar_split_k": 1, "planar_group_tile": 1, "planar_stages": stages,
        "source_ptr": _pointer(source), "weight_ptr": _pointer(codes),
        "prepared_ptr": _pointer(prepared), "output_ptr": _pointer(result),
        "native_phases": phases,
    }
