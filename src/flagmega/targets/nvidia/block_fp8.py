# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Optional SM90 ordered FP8 scale-block cooperation."""

from flagmega.codegen.triton.implementation import TritonImplementation


Q6_K_DP4A = TritonImplementation(
    "tir.block_fp8.q6_k_dp4a",
    "block_fp8",
    "simt",
    {"tile_n": 16, "q6_k_dp4a": True},
    {"weight_encoding": "Q6_K"},
    facts={"required_codegen_backend": "triton"},
)

# Four warps own the eight K256 blocks of a decode projection stripe.
Q5_K_DP4A, Q5_K_DP4A_ROW4 = (
    TritonImplementation(
        f"tir.block_fp8.q5_k_dp4a{suffix}", "block_fp8", "simt",
        {"tile_n": 16, "q5_k_dp4a": True, "dp4a_tile_n": tile, "compute_num_warps": 4},
        {"weight_encoding": "Q5_K"},
        facts={"required_codegen_backend": "triton", "launch_geometry": {"maxnreg": (32, 40, 48, 64)}},
    )
    for suffix, tile in (("", 8), ("_row4", 4))
)


Q5_K_DP4A_WARP = tuple(
    TritonImplementation(
        f"tir.block_fp8.q5_k_dp4a_warp{suffix}", "block_fp8", "simt",
        {"tile_n": 16, "q5_k_dp4a_v2": True, "dp4a_tile_n": tile,
         "dp4a_warps": warps, "compute_num_warps": warps},
        {"weight_encoding": "Q5_K"},
        facts={"required_codegen_backend": "triton", "launch_geometry": {"maxnreg": (32, 40, 48, 56, 64)}},
    )
    for suffix, tile, warps in (("", 16, 8), ("_t32w8", 32, 8), ("_t16w4", 16, 4), ("_t8w4", 8, 4))
)


def block_fp8_cooperative_implementations():
    return (
        TritonImplementation(
            "tir.block_fp8.cooperative_wgmma",
            "block_fp8",
            "cooperative_wgmma",
            {"tile_n": 16, "block_k": 128, "compute_num_warps": 8, "scaled_accumulation": "fma"},
            {"requires_chip_projection_blocks": True},
            requires=("mma_v3", "fp8", "cooperative_grid", "grid_sync"),
            facts={"portable_triton": False, "internal_grid_barriers": 1, "source_memory_scope": "chip"},
        ),
    )
