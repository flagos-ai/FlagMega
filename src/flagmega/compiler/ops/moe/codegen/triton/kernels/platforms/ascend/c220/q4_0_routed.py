# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend vector kernels for native and planar Q4_0 expert banks."""

import triton
import triton.language as tl

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.ascend.c220.extensions import extract_slice
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.ascend.c220.small_block_proj import planar_q4_source
from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.ascend.c220.q4_0_routed_planar import (
    _accumulate_planar_tile as _accumulate_planar_tile,
)
from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.ascend.c220.q4_0_routed_planar import (
    _block_products as _block_products,
)
from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.ascend.c220.q4_0_routed_planar import (
    _load_activations as _load_activations,
)
from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.ascend.c220.q4_0_routed_planar import (
    _planar_projection as _planar_projection,
)
from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.ascend.c220.q4_0_routed_planar import (
    _planar_weights as _planar_weights,
)
from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.ascend.c220.q4_0_routed_planar import (
    _prepare_planar_activation as _prepare_planar_activation,
)
from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.ascend.c220.q4_0_routed_planar import (
    _prepared_activation_tile as _prepared_activation_tile,
)
from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.ascend.c220.q4_0_routed_planar import (
    _prepared_gate_up_tile as _prepared_gate_up_tile,
)
from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.ascend.c220.q4_0_routed_planar import (
    _vector_products as _vector_products,
)
from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.ascend.c220.q4_0_routed_planar import (
    _weighted_planar_down_tile as _weighted_planar_down_tile,
)
from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.ascend.c220.q4_0_routed_planar import (
    q4_0_down as q4_0_down,
)
from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.ascend.c220.q4_0_routed_planar import (
    q4_0_gate_up as q4_0_gate_up,
)
from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.ascend.c220.q4_0_routed_planar import (
    q4_0_planar_down as q4_0_planar_down,
)
from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.ascend.c220.q4_0_routed_planar import (
    q4_0_planar_gate_up as q4_0_planar_gate_up,
)


@triton.jit
def _kmajor_activation_tile(lo, delta, bias, start, GROUPS: tl.constexpr):
    x_lo = extract_slice(lo, (start, 0), (GROUPS, 16), (1, 1))
    x_delta = extract_slice(delta, (start, 0), (GROUPS, 16), (1, 1))
    group_bias = extract_slice(bias, (start,), (GROUPS,), (1,))
    return x_lo, x_delta, group_bias

@triton.jit
def _kmajor_accumulate(acc, lo, delta, bias, bank, tile, start, score,
                      N: tl.constexpr, K: tl.constexpr, TILE_N: tl.constexpr, GROUPS: tl.constexpr):
    block = tile * (K // 32) + start
    rows = tl.arange(0, TILE_N)
    codes = tl.load(bank + block * (16 * TILE_N)
                    + tl.arange(0, GROUPS * 16)[:, None] * TILE_N + rows[None, :])
    scales = (bank + N * (K // 2)).to(tl.pointer_type(tl.float16))
    scale = tl.load(scales + block * TILE_N + tl.arange(0, GROUPS)[:, None] * TILE_N + rows[None, :])
    high = (codes.to(tl.int16) >> 4).reshape((GROUPS, 16, TILE_N))
    packed = codes.reshape((GROUPS, 16, TILE_N))
    products = tl.fma(packed.to(tl.float32), lo[:, :, None], high.to(tl.float32) * delta[:, :, None])
    return tl.fma(tl.sum(products, axis=1) + bias[:, None], scale.to(tl.float32) * score, acc)

@triton.jit
def _kmajor_gate_up_tile(lo, delta, bias, gate, up, tile, N: tl.constexpr, K: tl.constexpr,
                         TILE_N: tl.constexpr, GROUPS: tl.constexpr, STAGES: tl.constexpr):
    gate_acc = tl.zeros((GROUPS, TILE_N), tl.float32)
    up_acc = tl.zeros((GROUPS, TILE_N), tl.float32)
    for start in tl.range(0, K // 32, GROUPS, num_stages=STAGES):
        x_lo, x_delta, group_bias = _kmajor_activation_tile(lo, delta, bias, start, GROUPS)
        gate_acc = _kmajor_accumulate(gate_acc, x_lo, x_delta, group_bias, gate, tile, start, 1.0,
                                     N, K, TILE_N, GROUPS)
        up_acc = _kmajor_accumulate(up_acc, x_lo, x_delta, group_bias, up, tile, start, 1.0,
                                   N, K, TILE_N, GROUPS)
    g = tl.sum(gate_acc, axis=0)
    u = tl.sum(up_acc, axis=0)
    return (g / (1.0 + tl.exp(-g))) * u

@triton.jit
def q4_0_kmajor_gate_up(value, ids, gate, up, result, N: tl.constexpr, K: tl.constexpr,
                        ROUTES: tl.constexpr, TILE_N: tl.constexpr, TILE_K: tl.constexpr,
                        STAGES: tl.constexpr = 1):
    TILES: tl.constexpr = N // TILE_N
    GROUPS: tl.constexpr = TILE_K // 32
    pid = tl.program_id(0)
    grid = tl.num_programs(0)
    x_lo, x_hi = planar_q4_source(value, K)
    delta = x_hi - 16.0 * x_lo
    bias = -8.0 * tl.sum(x_lo + x_hi, axis=1)
    if grid >= ROUTES:
        route = pid % ROUTES
        expert = tl.load(ids + route).to(tl.int64)
        offset = expert * (N * (K // 32) * 18)
        step = grid // ROUTES + (route < grid % ROUTES)
        for tile in tl.range(pid // ROUTES, TILES, step):
            y = _kmajor_gate_up_tile(x_lo, delta, bias, gate + offset, up + offset, tile,
                                     N, K, TILE_N, GROUPS, STAGES)
            tl.store(result + route * N + tile * TILE_N + tl.arange(0, TILE_N), y)
    else:
        for task in tl.range(pid, ROUTES * TILES, grid):
            route = task // TILES
            tile = task % TILES
            expert = tl.load(ids + route).to(tl.int64)
            offset = expert * (N * (K // 32) * 18)
            y = _kmajor_gate_up_tile(x_lo, delta, bias, gate + offset, up + offset, tile,
                                     N, K, TILE_N, GROUPS, STAGES)
            tl.store(result + route * N + tile * TILE_N + tl.arange(0, TILE_N), y)

@triton.jit
def _kmajor_down_accumulate(acc, lo, delta, bias, bank, tile, score,
                             N: tl.constexpr, K: tl.constexpr, TILE_N: tl.constexpr,
                             GROUPS: tl.constexpr, STAGES: tl.constexpr):
    if GROUPS == K // 32:
        return _kmajor_accumulate(acc, lo, delta, bias, bank, tile, 0, score, N, K, TILE_N, GROUPS)
    for start in tl.range(0, K // 32, GROUPS, num_stages=STAGES):
        x_lo, x_delta, group_bias = _kmajor_activation_tile(lo, delta, bias, start, GROUPS)
        acc = _kmajor_accumulate(acc, x_lo, x_delta, group_bias, bank, tile, start, score, N, K, TILE_N, GROUPS)
    return acc

@triton.jit
def q4_0_kmajor_down(value, ids, bank, scores, result, N: tl.constexpr, K: tl.constexpr,
                     ROUTES: tl.constexpr, TILE_N: tl.constexpr, TILE_K: tl.constexpr,
                     STAGES: tl.constexpr = 1, ROUTE_GROUPS: tl.constexpr = 1):
    TILES: tl.constexpr = N // TILE_N
    GROUPS: tl.constexpr = TILE_K // 32
    ROUTE_CHUNK: tl.constexpr = triton.cdiv(ROUTES, ROUTE_GROUPS)
    PADDED_ROUTES: tl.constexpr = triton.next_power_of_2(ROUTE_CHUNK)
    K_BLOCKS: tl.constexpr = K // 32
    PADDED_BLOCKS: tl.constexpr = triton.next_power_of_2(K_BLOCKS)
    pid = tl.program_id(0)
    grid = tl.num_programs(0)
    # Each program retains its activation coefficients across its output tiles.
    # Bound the hoist for large or unusually wide banks to avoid exhausting UB.
    HOIST_ROUTES: tl.constexpr = PADDED_ROUTES * PADDED_BLOCKS * 32 <= 8192
    route_group = pid % ROUTE_GROUPS
    first_route = route_group * ROUTE_CHUNK
    if HOIST_ROUTES:
        route_offsets = first_route + tl.arange(0, PADDED_ROUTES)
        col = tl.arange(0, PADDED_BLOCKS * 32)
        x = tl.load(value + route_offsets[:, None] * K + col[None, :],
                    (route_offsets[:, None] < ROUTES) & (col[None, :] < K), 0.0).to(tl.float32)
        x = x.reshape((PADDED_ROUTES, PADDED_BLOCKS, 32))
        lo = extract_slice(x, (0, 0, 0), (PADDED_ROUTES, PADDED_BLOCKS, 16), (1, 1, 1))
        hi = extract_slice(x, (0, 0, 16), (PADDED_ROUTES, PADDED_BLOCKS, 16), (1, 1, 1))
        delta = hi - 16.0 * lo
        bias = -8.0 * tl.sum(lo + hi, axis=2)
    step = grid // ROUTE_GROUPS + (route_group < grid % ROUTE_GROUPS)
    for tile in tl.range(pid // ROUTE_GROUPS, TILES, step):
        acc = tl.zeros((GROUPS, TILE_N), tl.float32)
        for slot in tl.range(tl.minimum(ROUTES - first_route, ROUTE_CHUNK)):
            route = first_route + slot
            expert = tl.load(ids + route).to(tl.int64)
            score = tl.load(scores + route).to(tl.float32)
            if HOIST_ROUTES:
                x_lo = extract_slice(lo, (slot, 0, 0), (1, PADDED_BLOCKS, 16), (1, 1, 1)).reshape(
                    (PADDED_BLOCKS, 16))
                x_delta = extract_slice(delta, (slot, 0, 0), (1, PADDED_BLOCKS, 16), (1, 1, 1)).reshape(
                    (PADDED_BLOCKS, 16))
                group_bias = extract_slice(bias, (slot, 0), (1, PADDED_BLOCKS), (1, 1)).reshape((PADDED_BLOCKS,))
            else:
                x_lo, x_hi = planar_q4_source(value + route * K, K)
                x_delta = x_hi - 16.0 * x_lo
                group_bias = -8.0 * tl.sum(x_lo + x_hi, axis=1)
            expert_bank = bank + expert * (N * K_BLOCKS * 18)
            acc = _kmajor_down_accumulate(acc, x_lo, x_delta, group_bias, expert_bank, tile, score,
                                          N, K, TILE_N, GROUPS, STAGES)
        tl.store(result + route_group * N + tile * TILE_N + tl.arange(0, TILE_N), tl.sum(acc, axis=0))

@triton.jit
def q4_0_reduce_down_routes(partials, result, N: tl.constexpr, ROUTE_GROUPS: tl.constexpr,
                            TILE: tl.constexpr):
    cols = tl.program_id(0) * TILE + tl.arange(0, TILE)
    groups = tl.arange(0, triton.next_power_of_2(ROUTE_GROUPS))
    values = tl.load(partials + groups[:, None] * N + cols[None, :],
                     (groups[:, None] < ROUTE_GROUPS) & (cols[None, :] < N), 0.0)
    tl.store(result + cols, tl.sum(values, axis=0), cols < N)

@triton.jit
def _scheduled_activation(value, K: tl.constexpr, FP16_CODES: tl.constexpr):
    lo, hi = planar_q4_source(value, K)
    bias = -8.0 * tl.sum(lo + hi, axis=1)
    if FP16_CODES:
        delta = hi * 0.0625 - lo
        bias -= 16.0 * tl.sum(hi, axis=1)
    else:
        delta = hi - 16.0 * lo
    return lo, delta, bias

@triton.jit
def _scheduled_accumulate(acc, lo, delta, bias, bank, tile, start, score,
                          N: tl.constexpr, K: tl.constexpr, TILE_N: tl.constexpr,
                          GROUPS: tl.constexpr, FP16_CODES: tl.constexpr, FAST_U8: tl.constexpr):
    if not FP16_CODES and not FAST_U8:
        return _kmajor_accumulate(acc, lo, delta, bias, bank, tile, start, score, N, K, TILE_N, GROUPS)

    block = tile * (K // 32) + start
    rows = tl.arange(0, TILE_N)
    lanes = tl.arange(0, GROUPS * 16)
    offsets = block * (16 * TILE_N) + lanes[:, None] * TILE_N + rows[None, :]
    if FP16_CODES:
        code_ptr = bank.to(tl.pointer_type(tl.float16))
        scales = code_ptr + N * (K // 2)
        packed = tl.load(code_ptr + offsets)
        high = (packed.to(tl.uint16, bitcast=True) & 0xffc0).to(tl.float16, bitcast=True)
    else:
        scales = (bank + N * (K // 2)).to(tl.pointer_type(tl.float16))
        codes = tl.load(bank + offsets)
        packed = codes.to(tl.float16)
        high = (codes.to(tl.int16) >> 4).to(tl.float16)
    scale = tl.load(scales + block * TILE_N + tl.arange(0, GROUPS)[:, None] * TILE_N + rows[None, :])
    packed = packed.to(tl.float32).reshape((GROUPS, 16, TILE_N))
    high = high.to(tl.float32).reshape((GROUPS, 16, TILE_N))
    products = tl.fma(packed, lo[:, :, None], high * delta[:, :, None])
    return tl.fma(tl.sum(products, axis=1) + bias[:, None], scale.to(tl.float32) * score, acc)

@triton.jit
def q4_0_scheduled_gate_up(value, ids, gate, up, result, N: tl.constexpr, K: tl.constexpr,
                           ROUTES: tl.constexpr, TILE_N: tl.constexpr, TILE_K: tl.constexpr,
                           STAGES: tl.constexpr, K_SPLITS: tl.constexpr, FP16_CODES: tl.constexpr,
                           FAST_U8: tl.constexpr):
    TILES: tl.constexpr = N // TILE_N
    GROUPS: tl.constexpr = TILE_K // 32
    STEPS: tl.constexpr = K // TILE_K
    BANK_BYTES: tl.constexpr = N * (K // 32) * (34 if FP16_CODES else 18)
    lo, delta, bias = _scheduled_activation(value, K, FP16_CODES)
    for task in tl.range(tl.program_id(0), ROUTES * TILES * K_SPLITS, tl.num_programs(0)):
        tile = task // ROUTES % TILES
        route = task % ROUTES
        split = task // (ROUTES * TILES)
        expert = tl.load(ids + route).to(tl.int64)
        gate_bank = gate + expert * BANK_BYTES
        up_bank = up + expert * BANK_BYTES
        g_acc = tl.zeros((GROUPS, TILE_N), tl.float32)
        u_acc = tl.zeros((GROUPS, TILE_N), tl.float32)
        for step in tl.range(split * STEPS // K_SPLITS, (split + 1) * STEPS // K_SPLITS, num_stages=STAGES):
            start = step * GROUPS
            x_lo, x_delta, group_bias = _kmajor_activation_tile(lo, delta, bias, start, GROUPS)
            g_acc = _scheduled_accumulate(g_acc, x_lo, x_delta, group_bias, gate_bank, tile, start, 1.0,
                                         N, K, TILE_N, GROUPS, FP16_CODES, FAST_U8)
            u_acc = _scheduled_accumulate(u_acc, x_lo, x_delta, group_bias, up_bank, tile, start, 1.0,
                                         N, K, TILE_N, GROUPS, FP16_CODES, FAST_U8)
        g = tl.sum(g_acc, axis=0)
        u = tl.sum(u_acc, axis=0)
        rows = tile * TILE_N + tl.arange(0, TILE_N)
        if K_SPLITS == 1:
            tl.store(result + route * N + rows, (g / (1.0 + tl.exp(-g))) * u)
        else:
            partial = result + (split * ROUTES + route) * N + rows
            tl.store(partial, g)
            tl.store(partial + K_SPLITS * ROUTES * N, u)

@triton.jit
def q4_0_gate_up_reduce_silu(partials, result, ELEMENTS: tl.constexpr, K_SPLITS: tl.constexpr, TILE: tl.constexpr):
    offsets = tl.program_id(0) * TILE + tl.arange(0, TILE)
    splits = tl.arange(0, triton.next_power_of_2(K_SPLITS))
    lanes = splits[:, None] * ELEMENTS + offsets[None, :]
    mask = (splits[:, None] < K_SPLITS) & (offsets[None, :] < ELEMENTS)
    gate = tl.sum(tl.load(partials + lanes, mask, 0.0), axis=0)
    up = tl.sum(tl.load(partials + K_SPLITS * ELEMENTS + lanes, mask, 0.0), axis=0)
    tl.store(result + offsets, (gate / (1.0 + tl.exp(-gate))) * up, offsets < ELEMENTS)

@triton.jit
def _scheduled_down_lane_accumulate(acc, value, bank, tile, start, score, N: tl.constexpr,
                                    K: tl.constexpr, TILE_N: tl.constexpr, GROUPS: tl.constexpr,
                                    FP16_CODES: tl.constexpr):
    rows = tl.arange(0, TILE_N)
    lane = tl.arange(0, GROUPS * 16)
    block = tile * (K // 32) + start
    offsets = block * (16 * TILE_N) + lane[:, None] * TILE_N + rows[None, :]
    if FP16_CODES:
        code_ptr = bank.to(tl.pointer_type(tl.float16))
        packed = tl.load(code_ptr + offsets)
        high = (packed.to(tl.uint16, bitcast=True) & 0xffc0).to(tl.float16, bitcast=True)
        low = (packed - high).to(tl.float32) - 8.0
        high = high.to(tl.float32) * 0.0625 - 24.0
        scales = code_ptr + N * (K // 2)
    else:
        packed = tl.load(bank + offsets).to(tl.int16)
        low = ((packed & 15).to(tl.float16) - 8.0).to(tl.float32)
        high = ((packed >> 4).to(tl.float16) - 8.0).to(tl.float32)
        scales = (bank + N * (K // 2)).to(tl.pointer_type(tl.float16))
    k = (start + lane // 16) * 32 + lane % 16
    x_lo = tl.load(value + k).to(tl.float32)
    x_hi = tl.load(value + k + 16).to(tl.float32)
    scale = tl.load(scales + block * TILE_N + tl.arange(0, GROUPS)[:, None] * TILE_N + rows[None, :])
    products = tl.fma(low, x_lo[:, None], high * x_hi[:, None]).reshape((GROUPS, 16, TILE_N))
    return tl.fma(products, (scale.to(tl.float32) * score)[:, None, :],
                  acc.reshape((GROUPS, 16, TILE_N))).reshape((GROUPS * 16, TILE_N))

@triton.jit
def q4_0_scheduled_down(value, ids, bank, scores, result, N: tl.constexpr, K: tl.constexpr,
                        ROUTES: tl.constexpr, TILE_N: tl.constexpr, TILE_K: tl.constexpr,
                        STAGES: tl.constexpr, K_SPLITS: tl.constexpr, ROUTE_GROUPS: tl.constexpr,
                        FP16_CODES: tl.constexpr, FAST_U8: tl.constexpr,
                        DEFER_LANE_SUM: tl.constexpr = False):
    TILES: tl.constexpr = N // TILE_N
    GROUPS: tl.constexpr = TILE_K // 32
    STEPS: tl.constexpr = K // TILE_K
    BANK_BYTES: tl.constexpr = N * (K // 32) * (34 if FP16_CODES else 18)
    ACC_ROWS: tl.constexpr = GROUPS * (16 if DEFER_LANE_SUM else 1)
    for task in tl.range(tl.program_id(0), TILES * K_SPLITS * ROUTE_GROUPS, tl.num_programs(0)):
        tile = task // ROUTE_GROUPS % TILES
        route_group = task % ROUTE_GROUPS
        split = task // (TILES * ROUTE_GROUPS)
        if K_SPLITS == 1 and ROUTES % ROUTE_GROUPS != 0:
            first = route_group * ROUTES * STEPS // ROUTE_GROUPS
            end = (route_group + 1) * ROUTES * STEPS // ROUTE_GROUPS
            first_route = first // STEPS
            last_route = (end + STEPS - 1) // STEPS
        else:
            first_route = route_group * (ROUTES // ROUTE_GROUPS)
            last_route = first_route + ROUTES // ROUTE_GROUPS
        acc = tl.zeros((ACC_ROWS, TILE_N), tl.float32)
        for route in tl.range(first_route, last_route):
            expert = tl.load(ids + route).to(tl.int64)
            score = tl.load(scores + route).to(tl.float32)
            if not DEFER_LANE_SUM:
                lo, delta, bias = _scheduled_activation(value + route * K, K, FP16_CODES)
            expert_bank = bank + expert * BANK_BYTES
            if K_SPLITS == 1 and ROUTES % ROUTE_GROUPS != 0:
                begin_step = tl.maximum(0, first - route * STEPS)
                end_step = tl.minimum(STEPS, end - route * STEPS)
            else:
                begin_step = split * STEPS // K_SPLITS
                end_step = (split + 1) * STEPS // K_SPLITS
            for step in tl.range(begin_step, end_step, num_stages=STAGES):
                start = step * GROUPS
                if DEFER_LANE_SUM:
                    acc = _scheduled_down_lane_accumulate(acc, value + route * K, expert_bank, tile, start,
                                                           score, N, K, TILE_N, GROUPS, FP16_CODES)
                else:
                    x_lo, x_delta, group_bias = _kmajor_activation_tile(lo, delta, bias, start, GROUPS)
                    acc = _scheduled_accumulate(acc, x_lo, x_delta, group_bias, expert_bank, tile, start,
                                               score, N, K, TILE_N, GROUPS, FP16_CODES, FAST_U8)
        rows = tile * TILE_N + tl.arange(0, TILE_N)
        partial = split * ROUTE_GROUPS + route_group
        tl.store(result + partial * N + rows, tl.sum(acc, axis=0))

@triton.jit
def q4_0_down_route_partials(value, ids, bank, scores, partials, N: tl.constexpr, K: tl.constexpr,
                             ROUTES: tl.constexpr, TILE_N: tl.constexpr, TILE_K: tl.constexpr,
                             STAGES: tl.constexpr, FP16_CODES: tl.constexpr, CORES: tl.constexpr,
                             TILED_PARTIALS: tl.constexpr = False):
    GROUPS: tl.constexpr = TILE_K // 32
    TILES: tl.constexpr = N // TILE_N
    BANK_BYTES: tl.constexpr = N * (K // 32) * (34 if FP16_CODES else 18)
    pid = tl.program_id(0)
    route = pid % ROUTES
    expert = tl.load(ids + route).to(tl.int64)
    score = tl.load(scores + route).to(tl.float32)
    bank += expert * BANK_BYTES
    value += route * K
    step = CORES // ROUTES + (route < CORES % ROUTES)
    for tile in tl.range(pid // ROUTES, TILES, step):
        acc = tl.zeros((GROUPS * 16, TILE_N), tl.float32)
        for start in tl.range(0, K // 32, GROUPS, num_stages=STAGES):
            acc = _scheduled_down_lane_accumulate(acc, value, bank, tile, start, 1.0,
                                                   N, K, TILE_N, GROUPS, FP16_CODES)
        offset = (tile * ROUTES + route) * TILE_N if TILED_PARTIALS else route * N + tile * TILE_N
        tl.store(partials + offset + tl.arange(0, TILE_N), tl.sum(acc, axis=0) * score)

@triton.jit
def q4_0_reduce_down_tiles(partials, result, N: tl.constexpr, ROUTES: tl.constexpr, TILE_N: tl.constexpr):
    tile = tl.program_id(0)
    routes = tl.arange(0, triton.next_power_of_2(ROUTES))
    columns = tl.arange(0, TILE_N)
    values = tl.load(partials + (tile * ROUTES + routes[:, None]) * TILE_N + columns[None, :],
                     routes[:, None] < ROUTES, 0.0)
    tl.store(result + tile * TILE_N + columns, tl.sum(values, axis=0))
