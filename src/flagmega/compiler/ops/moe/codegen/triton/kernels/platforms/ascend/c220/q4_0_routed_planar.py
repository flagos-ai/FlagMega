# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Block and planar Q4_0 routed expert projection operations."""

import triton
import triton.language as tl

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.ascend.c220.extensions import extract_slice
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.ascend.c220.small_block_proj import planar_q4_source


@triton.jit
def _load_activations(value, start, K_BLOCKS: tl.constexpr, BLOCKS: tl.constexpr):
    k = start * 32 + tl.arange(0, BLOCKS * 32)
    return tl.load(value + k, k < K_BLOCKS * 32, other=0.0).reshape((BLOCKS, 32))

@triton.jit
def _block_products(bank, row_start, start, x, N: tl.constexpr, K_BLOCKS: tl.constexpr,
                    TILE_N: tl.constexpr, BLOCKS: tl.constexpr, ALIGNED: tl.constexpr):
    rows = row_start + tl.arange(0, TILE_N)
    blocks = start + tl.arange(0, BLOCKS)
    block_offsets = rows[:, None] * (K_BLOCKS * 18) + blocks[None, :] * 18
    payload = bank + block_offsets[:, :, None] + 2 + tl.arange(0, 16)[None, None, :]
    active = None if N % TILE_N == 0 and K_BLOCKS % BLOCKS == 0 else (rows[:, None] < N) & (blocks[None, :] < K_BLOCKS)
    packed = tl.load(payload) if active is None else tl.load(payload, active[:, :, None], other=0)
    if ALIGNED:
        scale_ptr = bank.to(tl.pointer_type(tl.float16)) + block_offsets // 2
        scale = tl.load(scale_ptr) if active is None else tl.load(scale_ptr, active, other=0.0)
    else:
        header_ptr = bank + block_offsets[:, :, None] + tl.arange(0, 2)[None, None, :]
        if active is None:
            header = tl.load(header_ptr).to(tl.int32)
        else:
            header = tl.load(header_ptr, active[:, :, None], other=0).to(tl.int32)
        shift = tl.arange(0, 2)[None, None, :] * 8
        scale = tl.sum(header << shift, axis=2).to(tl.int16).to(tl.float16, bitcast=True)
    low_x = extract_slice(x, (0, 0), (BLOCKS, 16), (1, 1))
    high_x = extract_slice(x, (0, 16), (BLOCKS, 16), (1, 1))
    packed = packed.to(tl.int16)
    low = ((packed & 15) - 8).to(tl.float32)
    high = (((packed >> 4) & 15) - 8).to(tl.float32)
    products = low * low_x[None, :, :] + high * high_x[None, :, :]
    return (products * scale[:, :, None].to(tl.float32)).reshape((TILE_N, BLOCKS * 16))

@triton.jit
def q4_0_gate_up(value, ids, gate, up, result, N: tl.constexpr, K: tl.constexpr, ROUTES: tl.constexpr,
                 TILE_N: tl.constexpr, BLK_BLOCKS: tl.constexpr, ALIGNED: tl.constexpr, HOIST_X: tl.constexpr,
                 STAGES: tl.constexpr = 1):
    K_BLOCKS: tl.constexpr = K // 32
    TILES: tl.constexpr = triton.cdiv(N, TILE_N)
    TOTAL_TASKS: tl.constexpr = ROUTES * TILES
    ACC_SIZE: tl.constexpr = BLK_BLOCKS * 16
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    if HOIST_X:
        PADDED_BLOCKS: tl.constexpr = triton.cdiv(K_BLOCKS, BLK_BLOCKS) * BLK_BLOCKS
        hoisted = _load_activations(value, 0, K_BLOCKS, PADDED_BLOCKS)
    for task_id in tl.range(pid, TOTAL_TASKS, num_progs):
        route = task_id // TILES
        row_start = (task_id - route * TILES) * TILE_N
        expert_id = tl.load(ids + route).to(tl.int64)
        offset = expert_id * (N * K_BLOCKS * 18)
        gate_part = tl.zeros((TILE_N, ACC_SIZE), tl.float32)
        up_part = tl.zeros((TILE_N, ACC_SIZE), tl.float32)
        for start in tl.range(0, K_BLOCKS, BLK_BLOCKS, num_stages=STAGES):
            if HOIST_X:
                x = extract_slice(hoisted, (start, 0), (BLK_BLOCKS, 32), (1, 1))
            else:
                x = _load_activations(value, start, K_BLOCKS, BLK_BLOCKS)
            gate_part += _block_products(gate + offset, row_start, start, x, N, K_BLOCKS, TILE_N, BLK_BLOCKS,
                                         ALIGNED)
            up_part += _block_products(up + offset, row_start, start, x, N, K_BLOCKS, TILE_N, BLK_BLOCKS,
                                       ALIGNED)
        g = tl.sum(gate_part, axis=1)
        u = tl.sum(up_part, axis=1)
        rows = row_start + tl.arange(0, TILE_N)
        tl.store(result + route * N + rows, (g / (1.0 + tl.exp(-g))) * u, rows < N)

@triton.jit
def q4_0_down(value, ids, bank, scores, result, N: tl.constexpr, K: tl.constexpr, ROUTES: tl.constexpr,
              TILE_N: tl.constexpr, BLK_BLOCKS: tl.constexpr, ALIGNED: tl.constexpr,
              STAGES: tl.constexpr = 1):
    K_BLOCKS: tl.constexpr = K // 32
    TOTAL_TASKS: tl.constexpr = triton.cdiv(N, TILE_N)
    ACC_SIZE: tl.constexpr = BLK_BLOCKS * 16
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for task_id in tl.range(pid, TOTAL_TASKS, num_progs):
        row_start = task_id * TILE_N
        output = tl.zeros((TILE_N,), tl.float32)
        for route in tl.range(0, ROUTES):
            expert_id = tl.load(ids + route).to(tl.int64)
            score = tl.load(scores + route)
            expert = bank + expert_id * (N * K_BLOCKS * 18)
            partial = tl.zeros((TILE_N, ACC_SIZE), tl.float32)
            for start in tl.range(0, K_BLOCKS, BLK_BLOCKS, num_stages=STAGES):
                x = _load_activations(value + route * K, start, K_BLOCKS, BLK_BLOCKS)
                partial += _block_products(expert, row_start, start, x, N, K_BLOCKS, TILE_N, BLK_BLOCKS,
                                           ALIGNED)
            output += tl.sum(partial, axis=1) * score
        rows = row_start + tl.arange(0, TILE_N)
        tl.store(result + rows, output, rows < N)

@triton.jit
def _planar_weights(bank, expert, rows, cols, blocks, N: tl.constexpr, K: tl.constexpr,
                    TILE_N: tl.constexpr, TILE_K: tl.constexpr, FP32_SCALES: tl.constexpr = False):
    bank += expert * (N * (K // 32) * 18)
    code_ptr = bank + rows[:, None] * (K // 2) + cols[None, :]
    scales = (bank + N * (K // 2)).to(tl.pointer_type(tl.float16))
    scale_ptr = scales + rows[:, None] * (K // 32) + blocks[None, :]
    if FP32_SCALES and N % TILE_N == 0 and K % TILE_K == 0:
        codes = tl.load(code_ptr)
        scales = tl.load(scale_ptr)
    else:
        codes = tl.load(code_ptr, (rows[:, None] < N) & (cols[None, :] < K // 2), 0)
        scales = tl.load(scale_ptr, (rows[:, None] < N) & (blocks[None, :] < K // 32), 0)
    if FP32_SCALES:
        scales = scales.to(tl.float32)
    scales = tl.broadcast_to(scales[:, :, None], (TILE_N, TILE_K // 32, 16)).reshape(
        (TILE_N, TILE_K // 2))
    return codes.to(tl.int16), scales

@triton.jit
def _vector_products(lo_x, hi_x, bank, expert, rows, cols, blocks, N: tl.constexpr, K: tl.constexpr,
                     TILE_N: tl.constexpr, TILE_K: tl.constexpr):
    codes, scales = _planar_weights(bank, expert, rows, cols, blocks, N, K, TILE_N, TILE_K)
    lo = ((codes & 15) - 8).to(tl.float32)
    hi = ((codes >> 4) - 8).to(tl.float32)
    return (lo * lo_x[None, :] + hi * hi_x[None, :]) * scales.to(tl.float32)

@triton.jit
def _planar_projection(value, bank, expert, rows, N: tl.constexpr, K: tl.constexpr,
                 TILE_N: tl.constexpr, TILE_K: tl.constexpr):
    accum = tl.zeros((TILE_N, TILE_K // 2), tl.float32)
    for t in range(triton.cdiv(K, TILE_K)):
        cols = t * (TILE_K // 2) + tl.arange(0, TILE_K // 2)
        blocks = t * (TILE_K // 32) + tl.arange(0, TILE_K // 32)
        k = t * TILE_K + tl.arange(0, TILE_K)
        x = tl.load(value + k, k < K, 0).reshape((TILE_K // 32, 32))
        x_lo = extract_slice(x, (0, 0), (TILE_K // 32, 16), (1, 1)).reshape((TILE_K // 2,))
        x_hi = extract_slice(x, (0, 16), (TILE_K // 32, 16), (1, 1)).reshape((TILE_K // 2,))
        accum += _vector_products(x_lo, x_hi, bank, expert, rows, cols, blocks, N, K, TILE_N, TILE_K)
    return tl.sum(accum, 1)

@triton.jit
def _prepare_planar_activation(value, K: tl.constexpr):
    lo, hi = planar_q4_source(value, K)
    # Packed code p is lo_code + 16 * hi_code. Factor the two centered
    # nibble products into p * lo + hi_code * delta + bias.
    return lo, hi - 16.0 * lo, -8.0 * (lo + hi)

@triton.jit
def _prepared_activation_tile(lo, delta, bias, start, TILE_K: tl.constexpr):
    GROUPS: tl.constexpr = TILE_K // 32
    start_group = start // 32
    lo = extract_slice(lo, (start_group, 0), (GROUPS, 16), (1, 1))
    delta = extract_slice(delta, (start_group, 0), (GROUPS, 16), (1, 1))
    bias = extract_slice(bias, (start_group, 0), (GROUPS, 16), (1, 1))
    return lo.reshape((TILE_K // 2,)), delta.reshape((TILE_K // 2,)), bias.reshape((TILE_K // 2,))

@triton.jit
def _accumulate_planar_tile(acc, lo, delta, bias, bank, expert, rows, start, N: tl.constexpr, K: tl.constexpr,
                            TILE_N: tl.constexpr, TILE_K: tl.constexpr):
    cols = start // 2 + tl.arange(0, TILE_K // 2)
    groups = start // 32 + tl.arange(0, TILE_K // 32)
    codes, scales = _planar_weights(bank, expert, rows, cols, groups, N, K, TILE_N, TILE_K, True)
    products = tl.fma((codes >> 4).to(tl.float32), delta[None, :], codes.to(tl.float32) * lo[None, :])
    return tl.fma(products + bias[None, :], scales.to(tl.float32), acc)

@triton.jit
def _prepared_gate_up_tile(lo, delta, bias, gate, up, expert, rows, N: tl.constexpr, K: tl.constexpr,
                           TILE_N: tl.constexpr, TILE_K: tl.constexpr, STAGES: tl.constexpr):
    g_acc = tl.zeros((TILE_N, TILE_K // 2), tl.float32)
    u_acc = tl.zeros((TILE_N, TILE_K // 2), tl.float32)
    for start in tl.range(0, K, TILE_K, num_stages=STAGES):
        xlo, xdelta, xbias = _prepared_activation_tile(lo, delta, bias, start, TILE_K)
        g_acc = _accumulate_planar_tile(g_acc, xlo, xdelta, xbias, gate, expert, rows, start,
                                        N, K, TILE_N, TILE_K)
        u_acc = _accumulate_planar_tile(u_acc, xlo, xdelta, xbias, up, expert, rows, start,
                                        N, K, TILE_N, TILE_K)
    g = tl.sum(g_acc, 1)
    u = tl.sum(u_acc, 1)
    return (g / (1.0 + tl.exp(-g))) * u

@triton.jit
def q4_0_planar_gate_up(value, ids, gate, up, result, N: tl.constexpr, K: tl.constexpr,
                        ROUTES: tl.constexpr, TILE_N: tl.constexpr, TILE_K: tl.constexpr,
                        PREPARE_X: tl.constexpr = False, STAGES: tl.constexpr = 1):
    TILES: tl.constexpr = triton.cdiv(N, TILE_N)
    pid = tl.program_id(0)
    grid = tl.num_programs(0)
    if PREPARE_X and K <= 8192:
        lo, delta, bias = _prepare_planar_activation(value, K)
        # Assign each program to one expert when the launch has at least as
        # many programs as routes, so its ID and bank bases stay loop invariant.
        if grid >= ROUTES:
            route = pid % ROUTES
            expert = tl.load(ids + route).to(tl.int64)
            first = route * TILES + pid // ROUTES
            last = (route + 1) * TILES
            step = grid // ROUTES + (route < grid % ROUTES)
            for task in tl.range(first, last, step):
                rows = task % TILES * TILE_N + tl.arange(0, TILE_N)
                y = _prepared_gate_up_tile(lo, delta, bias, gate, up, expert, rows, N, K, TILE_N, TILE_K, STAGES)
                tl.store(result + route * N + rows, y, rows < N)
        else:
            for task in tl.range(pid, ROUTES * TILES, grid):
                route = task // TILES
                rows = task % TILES * TILE_N + tl.arange(0, TILE_N)
                expert = tl.load(ids + route).to(tl.int64)
                y = _prepared_gate_up_tile(lo, delta, bias, gate, up, expert, rows, N, K, TILE_N, TILE_K, STAGES)
                tl.store(result + route * N + rows, y, rows < N)
    else:
        for task in tl.range(pid, ROUTES * TILES, grid):
            route = task // TILES
            rows = task % TILES * TILE_N + tl.arange(0, TILE_N)
            expert = tl.load(ids + route).to(tl.int64)
            g = _planar_projection(value, gate, expert, rows, N, K, TILE_N, TILE_K)
            u = _planar_projection(value, up, expert, rows, N, K, TILE_N, TILE_K)
            tl.store(result + route * N + rows, (g / (1.0 + tl.exp(-g))) * u, rows < N)

@triton.jit
def _weighted_planar_down_tile(value, ids, bank, scores, rows, N: tl.constexpr, K: tl.constexpr,
                               ROUTES: tl.constexpr, TILE_N: tl.constexpr, TILE_K: tl.constexpr,
                               STAGES: tl.constexpr):
    # Router weighting is linear. Accumulating across routes before the
    # horizontal reduction uses one lane reduction for the entire output tile.
    acc = tl.zeros((TILE_N, TILE_K // 2), tl.float32)
    for route in tl.range(ROUTES):
        expert = tl.load(ids + route).to(tl.int64)
        score = tl.load(scores + route).to(tl.float32)
        lo, delta, bias = _prepare_planar_activation(value + route * K, K)
        lo, delta, bias = lo * score, delta * score, bias * score
        for start in tl.range(0, K, TILE_K, num_stages=STAGES):
            xlo, xdelta, xbias = _prepared_activation_tile(lo, delta, bias, start, TILE_K)
            acc = _accumulate_planar_tile(acc, xlo, xdelta, xbias, bank, expert, rows, start,
                                          N, K, TILE_N, TILE_K)
    return tl.sum(acc, 1)

@triton.jit
def q4_0_planar_down(value, ids, bank, scores, result, N: tl.constexpr, K: tl.constexpr,
                       ROUTES: tl.constexpr, TILE_N: tl.constexpr, TILE_K: tl.constexpr,
                       PREPARE_X: tl.constexpr = False, STAGES: tl.constexpr = 1,
                       WEIGHTED_ACC: tl.constexpr = False):
    pid = tl.program_id(0)
    for task in tl.range(pid, triton.cdiv(N, TILE_N), tl.num_programs(0)):
        rows = task * TILE_N + tl.arange(0, TILE_N)
        if WEIGHTED_ACC:
            out = _weighted_planar_down_tile(value, ids, bank, scores, rows, N, K, ROUTES,
                                             TILE_N, TILE_K, STAGES)
        else:
            out = tl.zeros((TILE_N,), tl.float32)
            for route in range(ROUTES):
                expert = tl.load(ids + route).to(tl.int64)
                score = tl.load(scores + route)
                if PREPARE_X and K <= 8192:
                    lo, delta, bias = _prepare_planar_activation(value + route * K, K)
                    acc = tl.zeros((TILE_N, TILE_K // 2), tl.float32)
                    for start in tl.range(0, K, TILE_K, num_stages=STAGES):
                        xlo, xdelta, xbias = _prepared_activation_tile(lo, delta, bias, start, TILE_K)
                        acc = _accumulate_planar_tile(acc, xlo, xdelta, xbias, bank, expert, rows, start,
                                                      N, K, TILE_N, TILE_K)
                    projected = tl.sum(acc, 1)
                else:
                    projected = _planar_projection(value + route * K, bank, expert, rows, N, K, TILE_N, TILE_K)
                out += projected * score
        tl.store(result + rows, out, rows < N)
