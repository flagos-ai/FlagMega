# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind the Ascend packed Q4_0 vocabulary GEMV and its FP8 activation preparation."""

from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _buffer, _pointer, _static_shape
from flagmega.errors import CodegenError


def prep_fp8_schedule(k: int, vector_cores: int) -> tuple[int, int]:
    """Choose a low-grid 1-wave vectorized FP8 preparation grid and group tile."""
    groups = k // 32
    if groups >= 128:
        group_tile = 16
    elif groups >= 32:
        group_tile = 8
    else:
        raw = max(1, -(-groups // vector_cores))
        group_tile = min(8, 1 << (raw - 1).bit_length())
    return min(vector_cores, -(-groups // group_tile)), group_tile


def split_k_group_tile(groups: int, tile_n: int, split_k: int) -> int:
    """Choose the largest power-of-two K group tile whose splits partition groups cleanly."""
    candidates = (8, 4, 2, 1) if tile_n <= 64 else ((2, 1) if tile_n <= 128 else (1,))
    for group_tile in candidates:
        if groups % group_tile:
            continue
        tiles_per_split = -(-(groups // group_tile) // split_k)
        if tiles_per_split * group_tile * (split_k - 1) < groups:
            return group_tile
    return 1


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


def _encode_split_k_q4_vocab(raw, source, codes, prepared, result, width, k, vector_cores, warps):
    params = raw["parameters"]
    tile = int(params["planar_q4_0_tile_n"])
    split_k = int(params["planar_q4_0_split_k"])
    tiles = width // tile
    partials = _buffer(raw, "workspaces", "split_k_partials")
    groups = k // 32
    group_tile = split_k_group_tile(groups, tile, split_k)
    prep_grid, prep_group_tile = prep_fp8_schedule(k, vector_cores)
    gemv_opts = (
        None
        if tile >= 512 and split_k >= 10
        else {"num_stages": 2, "enable_ubuf_saving": tile <= 64 and group_tile >= 4}
    )
    gemv_phase = (
        ("gemv", (tiles * split_k, 1, 1), warps, None, {"phase_launch_options": gemv_opts})
        if gemv_opts is not None
        else ("gemv", (tiles * split_k, 1, 1), warps, None)
    )
    return {
        "width": width, "k": k, "tile": tile, "block_tile": params["vocab_block_tile"],
        "cores": tiles * split_k, "planar_layout": "tiled_k_major",
        "planar_fp16_codes": True, "planar_split_k": split_k,
        "planar_group_tile": group_tile, "planar_stages": 0 if gemv_opts is not None else 1,
        "planar_tile_k": group_tile * 32, "planar_tail_n": 0, "planar_inline_prep": False,
        "planar_prep_group_tile": prep_group_tile,
        "planar_prep_single_wave": prep_grid * prep_group_tile >= groups,
        "source_ptr": _pointer(source), "weight_ptr": _pointer(codes),
        "prepared_ptr": _pointer(prepared), "partials_ptr": _pointer(partials),
        "output_ptr": _pointer(result),
        "native_phases": (
            ("prepare", (prep_grid, 1, 1), warps, None),
            gemv_phase,
            ("reduce", (tiles, 1, 1), warps, None),
        ),
    }


def _select_tiled_vocab_schedule(params, fp16_codes, width, k, vector_cores):
    tile = int(params["planar_q4_0_tile_n"])
    if fp16_codes:
        max_tile_k = (512 // tile) * 32 if tile <= 512 else 32
        tile_k, stages, gemv_opts = min(k, k & -k, max(32, max_tile_k)), 1, None
    else:
        max_tile_k = 256 if tile <= 64 else (128 if tile == 128 else 64)
        tile_k, stages = min(k, k & -k, max_tile_k), 0
        gemv_opts = None if tile <= 64 and tile_k >= 256 else {"num_stages": 2}
    tiles = width // tile
    has_tail = tiles > vector_cores and tiles % vector_cores != 0
    tail_n = (64 if tile >= 512 else (tile // 2 if tile >= 128 else 0)) if has_tail else 0
    return tile, tile_k, tail_n, stages, min(vector_cores, tiles), gemv_opts


def _select_matrix_vocab_schedule(fp16_codes, width, k, vector_cores):
    if width <= 384 and k >= 4096:
        tile, tile_k, stages = 8, min(k, k & -k, 1024), 0
    elif width >= 1024:
        tile = 16
        tile_k = min(k, k & -k, 256 if fp16_codes else 512)
        stages = 1 if fp16_codes else 0
    else:
        tile = next((t for t in (16, 8, 4, 2, 1) if -(-width // t) >= vector_cores), 1)
        tile_k = min(k, k & -k, 512 if tile <= 8 else 256)
        stages = 1 if fp16_codes else 0
    return tile, tile_k, 0, stages, min(vector_cores, -(-width // tile)), None


def _select_vocab_gemv_schedule(params, planar_layout, fp16_codes, width, k, vector_cores):
    if planar_layout == "tiled_k_major":
        return _select_tiled_vocab_schedule(params, fp16_codes, width, k, vector_cores)
    if planar_layout == "matrix":
        return _select_matrix_vocab_schedule(fp16_codes, width, k, vector_cores)
    tile = params["vocab_tile"]
    return tile, params["vocab_block_tile"] * 32, 0, 2, min(vector_cores, -(-width // tile)), None


def encode_q4_vocab(raw, source, result, width, k):
    codes = _buffer(raw, "inputs", "rhs")
    prepared = _buffer(raw, "workspaces", "prepared_value")
    params = raw["parameters"]
    fp16_codes = bool(params.get("planar_q4_0_fp16_codes", False))
    row_bytes = k // 32 * (34 if fp16_codes else 18)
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
    warps = params["compute_num_warps"]
    if planar_layout == "tiled_k_major" and fp16_codes and int(params.get("planar_q4_0_split_k", 1)) > 1:
        return _encode_split_k_q4_vocab(raw, source, codes, prepared, result, width, k, vector_cores, warps)
    inline_prep = planar_layout is not None and k <= 512
    tile, tile_k, tail_n, stages, cores, gemv_opts = _select_vocab_gemv_schedule(
        params, planar_layout, fp16_codes, width, k, vector_cores
    )
    if planar_layout is not None:
        prep_grid, prep_group_tile = prep_fp8_schedule(k, vector_cores)
        prep_single_wave = prep_grid * prep_group_tile >= k // 32
    else:
        prep_grid, prep_group_tile, prep_single_wave = k // 32, 1, False
    gemv_phase = (
        ("gemv", (cores, 1, 1), warps, None, {"phase_launch_options": gemv_opts})
        if gemv_opts is not None
        else ("gemv", (cores, 1, 1), warps, None)
    )
    phases = (
        (gemv_phase,)
        if inline_prep
        else (("prepare", (prep_grid, 1, 1), warps, None), gemv_phase)
    )
    return {
        "width": width, "k": k, "tile": tile, "block_tile": params["vocab_block_tile"], "cores": cores,
        "planar_layout": planar_layout, "planar_tile_k": tile_k, "planar_tail_n": tail_n,
        "planar_inline_prep": inline_prep, "planar_fp16_codes": fp16_codes,
        "planar_split_k": 1, "planar_group_tile": 1, "planar_stages": stages,
        "planar_prep_group_tile": prep_group_tile, "planar_prep_single_wave": prep_single_wave,
        "source_ptr": _pointer(source), "weight_ptr": _pointer(codes),
        "prepared_ptr": _pointer(prepared), "output_ptr": _pointer(result),
        "native_phases": phases,
    }
