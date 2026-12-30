# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Grouped NVFP4 MMA Triton kernel for MoE expert projection."""

from __future__ import annotations

import triton
import triton.language as tl

from flagmega.compiler.ops.moe.codegen.triton.kernels.portable.grouped_nvfp4 import (
    nvfp4_grouped_mma_tile as _nvfp4_grouped_mma_tile,
)


@triton.jit
def grouped_nvfp4_mma_kernel(
    source_ptr,
    output_ptr,
    slots_ptr,
    resident_base,
    stage_base,
    cold_base,
    indices_ptr,
    tokens,
    EXPERTS: tl.constexpr,
    ROUTES: tl.constexpr,
    ROUTE_TILE: tl.constexpr,
    N_GROUPS: tl.constexpr,
    N_TILES_PER_CTA: tl.constexpr,
    COMPONENT_OFFSET: tl.constexpr,
    SLOT_BYTES: tl.constexpr,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    SOURCE_IS_3D: tl.constexpr,
    SOURCE_TOK_STRIDE: tl.constexpr,
    SOURCE_ROUTE_STRIDE: tl.constexpr,
    OUTPUT_TOK_STRIDE: tl.constexpr,
    OUTPUT_ROUTE_STRIDE: tl.constexpr,
    OUTPUT_DTYPE: tl.constexpr,
):
    base_tid = tl.program_id(0) + tl.num_programs(0) * (tl.program_id(1) + tl.num_programs(1) * tl.program_id(2))
    stride = tl.num_programs(0) * tl.num_programs(1) * tl.num_programs(2)
    total_pairs = tokens * ROUTES
    scan_idx = tl.arange(0, 512)
    bm_idx = tl.arange(0, TILE_M)
    t0_r = tl.arange(0, ROUTE_TILE)
    t0_valid = t0_r < ROUTES
    t0_e = tl.load(indices_ptr + t0_r, t0_valid, other=-1)
    for task in tl.range(base_tid, EXPERTS * N_GROUPS, stride):
        expert = task // N_GROUPS
        pn = task % N_GROUPS
        col_base = pn * (N_TILES_PER_CTA * TILE_N)
        t0_hit = t0_valid & (t0_e == expert)
        t0_any = tl.sum(t0_hit.to(tl.int32)) > 0
        t0_route = tl.min(tl.where(t0_hit, t0_r, ROUTE_TILE), axis=0)
        pair_buf = tl.zeros((TILE_M,), tl.int32)
        n_found = 0
        first_pair = -1
        for scan_start in tl.range(0, total_pairs, 512):
            s_pos = scan_start + scan_idx
            s_valid = s_pos < total_pairs
            s_e = tl.load(indices_ptr + s_pos, s_valid, other=-1)
            s_m = s_valid & (s_e == expert)
            s_cnt = tl.sum(s_m.to(tl.int32))
            while s_cnt > 0:
                first = tl.min(tl.where(s_m, scan_idx, 512), axis=0)
                pair_id = scan_start + first
                s_m = s_m & (scan_idx != first)
                s_cnt -= 1
                if first_pair < 0:
                    first_pair = pair_id
                pair_buf = tl.where(bm_idx == n_found, pair_id, pair_buf)
                n_found += 1
                if n_found == TILE_M:
                    _nvfp4_grouped_mma_tile(
                        source_ptr, output_ptr, slots_ptr,
                        resident_base, stage_base, cold_base,
                        pair_buf, n_found, first_pair, t0_any, t0_route,
                        col_base, COMPONENT_OFFSET, SLOT_BYTES,
                        WIDTH, K, ROUTES,
                        TILE_M, TILE_N, TILE_K, N_TILES_PER_CTA, NUM_STAGES,
                        SOURCE_IS_3D, SOURCE_TOK_STRIDE, SOURCE_ROUTE_STRIDE,
                        OUTPUT_TOK_STRIDE, OUTPUT_ROUTE_STRIDE, OUTPUT_DTYPE,
                    )
                    n_found = 0
        if n_found > 0:
            _nvfp4_grouped_mma_tile(
                source_ptr, output_ptr, slots_ptr,
                resident_base, stage_base, cold_base,
                pair_buf, n_found, first_pair, t0_any, t0_route,
                col_base, COMPONENT_OFFSET, SLOT_BYTES,
                WIDTH, K, ROUTES,
                TILE_M, TILE_N, TILE_K, N_TILES_PER_CTA, NUM_STAGES,
                SOURCE_IS_3D, SOURCE_TOK_STRIDE, SOURCE_ROUTE_STRIDE,
                OUTPUT_TOK_STRIDE, OUTPUT_ROUTE_STRIDE, OUTPUT_DTYPE,
            )


__all__ = ["grouped_nvfp4_mma_kernel"]
