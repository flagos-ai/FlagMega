# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Launch geometry for SM120 prefill projections, including codegen refresh."""

from flagmega.ir import ceil_div
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

Q6_K_TILE = (128, 64, 64)
HC8_TILE = (64, 128, 64)
Q6_K_UNPACK_ROWS = 16
Q6_K_CAST_BLOCK = 2048


def prefill_projection_recipe(rows, width, tile, paired=False):
    tile_m, tile_n, _ = tile
    columns = tile_n // (2 if paired else 1)
    return TaskLaunchRecipe(ceil_div(rows, tile_m) * (-(-width // columns)), 1, "ordinary")


def q6_k_unpack_tasks(rows, width, k, paired):
    weights = width * (2 if paired else 1)
    return -(-weights // Q6_K_UNPACK_ROWS) * (k // 256) + -(-(rows * k) // Q6_K_CAST_BLOCK)
