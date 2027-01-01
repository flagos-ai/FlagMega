# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend hardware geometry and launch parameter contracts."""



ASCEND_BYTE_EMBEDDING_TILE = 8192
ASCEND_GDN_CORE_ROWS_PER_LINE = 32 // 4


def ascend_small_block_tile_n(width: int, base_tile_n: int, vector_cores: int) -> int:
    """Choose the widest tile that provides work for every vector core."""
    return max((tile for tile in (base_tile_n, 16, 8, 4, 2, 1)
                if -(-width // tile) >= vector_cores), default=1)


def ascend_wide_proj_geometry(width: int, parameters, vector_cores: int) -> tuple[int, int]:
    tile = parameters.get("planar_q4_tile_n")
    if tile is None:
        tile = ascend_small_block_tile_n(width, parameters["tile_n"], vector_cores)
    tasks = -(-width // tile)
    if splits := parameters.get("planar_q4_inline_splits"):
        # CANN schedules logical vector programs in waves over the AIVs.
        return tile, tasks * splits
    if parameters.get("persistent_ascend"):
        tasks = min(tasks, vector_cores)
    return tile, tasks


def ascend_inline_f16_projection_geometry(n: int, k: int, cores: int) -> tuple[int, int] | None:
    """Choose a whole-tile AIV schedule for an underfilled FP16-code projection."""
    tile = 512
    tiles, tail = divmod(n, tile)
    groups = k // 32
    if tail or not 0 < tiles < cores or groups < 64:
        return None
    wave_splits, remainder = divmod(cores, tiles)
    # Fill one balanced wave when it gives each tile at least three AIVs.
    # Otherwise use short, equal K slices to keep several waves in flight.
    splits = wave_splits if wave_splits >= 3 and not remainder else groups // 8
    if tiles * splits < cores or (splits - 1) * (-(-groups // splits)) >= groups:
        return None
    return tile, splits


def ascend_split_k_vocab_geometry(width: int, k: int, tile: int, cores: int) -> tuple[int, int, int]:
    """Return the full output tiles, tail tiles and K slices per tail tile."""
    tiles = width // tile
    tail = tiles % cores
    groups = k // 32
    if not tail:
        return tiles, 0, 1
    # Fit the tail in one wave where possible and keep each slice substantial.
    limit = min(groups, 8, max(1, cores // tail))
    splits = 1 << (limit.bit_length() - 1)
    return tiles - tail, tail, splits


def ascend_gdn_v_split_geometry(heads: int, value_dim: int, cores: int) -> tuple[int, int, int, int] | None:
    """Return the split count, base split rows, extra lines, and padded state tile."""
    from math import lcm

    if not 1 < heads < cores:
        return None
    splits = lcm(cores, heads) // heads
    if not 1 < splits <= 4:
        return None
    # AIVs write directly into one FP32 head vector. Split only at 32-byte
    # boundaries so concurrent stores own separate lines.
    rows_per_line = ASCEND_GDN_CORE_ROWS_PER_LINE
    lines = -(-value_dim // rows_per_line)
    if lines < splits:
        return None
    base_lines, extra_lines = divmod(lines, splits)
    max_rows = (base_lines + bool(extra_lines)) * rows_per_line
    return splits, base_lines * rows_per_line, extra_lines, 1 << (max_rows - 1).bit_length()


def ascend_planar_q4_parameters(width: int, k: int, vector_cores: int, *, hardware=None) -> dict[str, object]:
    """Select N-contiguous tiles for wide projections and K-contiguous matrix tiles for tails."""
    from flagmega.contracts.schedule_solver import ScheduleProblem
    from flagmega.contracts.schedule_tuning import lookup_schedule_rule

    wide_min_tasks = (2 * vector_cores + 2) // 3
    tile_n = next(
        (tile for tile in (256, 128, 64, 32)
         if width % tile == 0 and width // tile >= (wide_min_tasks if tile >= 128 else vector_cores)),
        None,
    )
    if tile_n is not None and k % 256 == 0:
        tile_k = min(256, 16384 // tile_n)
        return {
            "planar_q4_0": True,
            "planar_q4_layout": "tiled_k_major",
            "planar_q4_tile_n": tile_n,
            "planar_q4_tile_k": tile_k,
            "planar_q4_expand_scales": tile_n < 128,
        }
    tile_k = min(k & -k, 512)
    parameters = {
        "planar_q4_0": True,
        "planar_q4_layout": "matrix",
        "planar_q4_tile_k": tile_k,
    }
    if k >= 2048 and k % 1024 == 0:
        if vector_cores == 48 and width >= 2 and width % 2 == 0:
            rule = lookup_schedule_rule(
                hardware or "ascend-910",
                ScheduleProblem("matmul", m=1, n=width, k=k, weight_encoding="q4_0"),
                variant="planar_q4_matrix",
            )
            if rule is not None:
                parameters.update(
                    planar_q4_tile_n=rule.candidate.tile_n,
                    planar_q4_tile_k=min(k & -k, rule.candidate.tile_k),
                    planar_q4_loop_stages=int(rule.extra_param("planar_q4_loop_stages", rule.candidate.num_stages)),
                )
                return parameters
        if width <= vector_cores and width % 2 == 0:
            parameters.update(planar_q4_tile_n=2, planar_q4_tile_k=min(k & -k, 2048), planar_q4_loop_stages=2)
        elif width < 8 * vector_cores and width >= 4 * vector_cores and k >= 4096:
            parameters.update(planar_q4_tile_n=8, planar_q4_tile_k=1024, planar_q4_loop_stages=1)
        elif width % 16 == 0 and width // 16 >= wide_min_tasks:
            parameters.update(planar_q4_tile_n=16, planar_q4_loop_stages=1)
    return parameters


def ascend_planar_q4_projection_schedule(
    width: int,
    k: int,
    vector_cores: int,
    *,
    hardware=None,
    planar_layout: str | None = None,
    planar_tile_n: int | None = None,
    f16_override=None,
    default_tile_n: int = 16,
) -> dict[str, object]:
    """Resolve active planar Q4_0 projection tile and layout parameters."""
    params = dict(ascend_planar_q4_parameters(width, k, vector_cores, hardware=hardware))
    if f16_override:
        params.update(f16_override)
    if planar_layout is not None:
        if planar_layout == "tiled_transposed_f16_codes":
            if planar_tile_n is None or width % planar_tile_n or 512 % planar_tile_n:
                return {}
            tile_k = (512 // planar_tile_n) * 32
            if tile_k < 32 or k % tile_k:
                return {}
            params = {
                "planar_q4_0": True,
                "planar_q4_layout": "tiled_transposed_f16_codes",
                "planar_q4_tile_n": planar_tile_n,
                "planar_q4_tile_k": tile_k,
                "planar_q4_expand_scales": False,
                "planar_q4_loop_stages": 1,
                "ascend_enable_ubuf_saving": True,
            }
        elif planar_layout in ("tiled_k_major", "tiled_transposed"):
            if planar_tile_n is None or width % planar_tile_n:
                return {}
            tile_k = min(k & -k, 256, 16384 // planar_tile_n)
            if tile_k < 32 or k % tile_k:
                return {}
            params = {
                "planar_q4_0": True,
                "planar_q4_layout": planar_layout,
                "planar_q4_tile_n": planar_tile_n,
                "planar_q4_tile_k": tile_k,
                "planar_q4_expand_scales": planar_tile_n < 128,
                "planar_q4_loop_stages": int(params.get("planar_q4_loop_stages", 2)),
            }
        elif planar_layout == "matrix":
            if params.get("planar_q4_layout") != "matrix":
                tile_k = min(k & -k, 512)
                if tile_k < 32 or k % tile_k:
                    return {}
                params = {
                    "planar_q4_0": True,
                    "planar_q4_layout": "matrix",
                    "planar_q4_tile_k": tile_k,
                    "planar_q4_loop_stages": 2,
                }
        else:
            return {}
    params.setdefault("planar_q4_tile_n", ascend_small_block_tile_n(width, default_tile_n, vector_cores))
    params.setdefault("planar_q4_loop_stages", 2)
    params["ascend_num_stages"] = int(params["planar_q4_loop_stages"])
    return params
