# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unpack native Q6_K for BF16 and affine INT8 Tensor Core projections."""

import triton
import triton.language as tl


@triton.jit
def _q6_k_decode_tile(weight, row, active, block, K: tl.constexpr, N: tl.constexpr, BK: tl.constexpr):
    # Each 64-code quarter has two contiguous low-nibble lanes and one
    # shared high-bit lane. Expand each lane only after loading all its bytes.
    quarter = block * (BK // 64) + tl.arange(0, BK // 64)
    base = weight + row[:, None] * (K // 256 * 210) + (quarter[None, :] // 4) * 210
    lane = tl.arange(0, 32)
    half = quarter // 2 % 2
    nibble = quarter % 2 * 4
    low0 = tl.load(base[:, :, None] + (half * 64)[None, :, None] + lane[None, None, :],
                   active[:, None, None], 0)
    low1 = tl.load(base[:, :, None] + (half * 64)[None, :, None] + 32 + lane[None, None, :],
                   active[:, None, None], 0)
    hi = tl.load(base[:, :, None] + 128 + (half * 32)[None, :, None] + lane[None, None, :],
                 active[:, None, None], 0)
    hi = hi >> nibble[None, :, None]
    q0 = ((low0 >> nibble[None, :, None]) & 15) | ((hi & 3) << 4)
    q1 = ((low1 >> nibble[None, :, None]) & 15) | ((hi & 12) << 2)
    codes = tl.join(q0, q1).permute(0, 1, 3, 2).reshape(N, BK // 64, 4, 16)
    scale = tl.load(base[:, :, None] + 192 + ((quarter % 4) * 4)[None, :, None]
                    + tl.arange(0, 4)[None, None, :], active[:, None, None], 0).to(tl.int8)
    # The weight buffer is byte-addressable, including external weight views.
    d_low = tl.load(base + 208, active[:, None], 0).to(tl.uint16)
    d_high = tl.load(base + 209, active[:, None], 0).to(tl.uint16)
    d = (d_low | (d_high << 8)).to(tl.float16, bitcast=True)
    mult = scale.to(tl.float32) * d[:, :, None].to(tl.float32)
    decoded = (codes.to(tl.int32) - 32).to(tl.float32) * mult[:, :, :, None]
    return decoded.reshape(N, BK)


@triton.jit
def _affine_buffers(scratch, ROWS: tl.constexpr, K: tl.constexpr):
    # A K64 group takes 64 code bytes, 4 scale bytes and two BF16 values.
    # Each operand fits inside the original 128-byte BF16 scratch footprint.
    codes = scratch.to(tl.pointer_type(tl.int8))
    scales = (codes + ROWS * K).to(tl.pointer_type(tl.float32))
    centers = (scales + ROWS * (K // 64)).to(tl.pointer_type(tl.bfloat16))
    return codes, scales, centers, centers + ROWS * (K // 64)


@triton.jit
def _store_affine(value, scratch, group, active, GROUPS: tl.constexpr,
                  ROWS: tl.constexpr, K: tl.constexpr, WEIGHT: tl.constexpr):
    codes, scales, centers, sums = _affine_buffers(scratch, ROWS, K)
    value = value.reshape(GROUPS, 64).to(tl.float32)
    lo, hi = tl.min(value, 1), tl.max(value, 1)
    center = (hi + lo) * 0.5
    scale = (hi - lo) / 254.0
    scaled = (value - center[:, None]) / tl.where(scale > 0, scale, 1.0)[:, None]
    quantized = tl.inline_asm_elementwise(
        "cvt.rni.sat.s8.f32 $0, $1;", "=r,f", [scaled], dtype=tl.int32, is_pure=True, pack=1,
    )
    total = tl.sum(quantized, 1).to(tl.float32) * scale
    if WEIGHT:
        total += 64 * center
    tl.store(codes + group[:, None] * 64 + tl.arange(0, 64)[None, :], quantized, active[:, None])
    tl.store(scales + group, scale, active)
    tl.store(centers + group, center, active)
    tl.store(sums + group, total, active)


@triton.jit
def q6_k_unpack(value, weight, dense_value, dense_weight, tokens,
                N: tl.constexpr, K: tl.constexpr, PAIRED: tl.constexpr,
                ROWS: tl.constexpr = 8, CAST_BLOCK: tl.constexpr = 1024,
                AFFINE: tl.constexpr = False, MAX_TOKENS: tl.constexpr = 1):
    task = tl.program_id(0)
    weight_rows: tl.constexpr = N * (2 if PAIRED else 1)
    weight_tasks: tl.constexpr = triton.cdiv(weight_rows, ROWS) * (K // 256)
    if task < weight_tasks:
        block = task % (K // 256)
        row = task // (K // 256) * ROWS + tl.arange(0, ROWS)
        # Publish paired gate/up columns next to each other for the epilogue.
        source = row // 2 + (row % 2) * N if PAIRED else row
        w = _q6_k_decode_tile(weight, source, row < weight_rows, block, K, ROWS, 256)
        if AFFINE and tokens >= 256:
            groups = row[:, None] * (K // 64) + block * 4 + tl.arange(0, 4)[None, :]
            active = tl.broadcast_to(row[:, None] < weight_rows, (ROWS, 4))
            _store_affine(w, dense_weight, groups.reshape(ROWS * 4), active.reshape(ROWS * 4),
                          ROWS * 4, weight_rows, K, True)
            return
        k = block * 256 + tl.arange(0, 256)
        tl.store(dense_weight + row[:, None] * K + k[None, :], w, row[:, None] < weight_rows)
    else:
        i = (task - weight_tasks) * CAST_BLOCK + tl.arange(0, CAST_BLOCK)
        x = tl.load(value + i, i < tokens * K, 0)
        if AFFINE and tokens >= 256:
            group = (task - weight_tasks) * (CAST_BLOCK // 64) + tl.arange(0, CAST_BLOCK // 64)
            _store_affine(x, dense_value, group, group < tokens * (K // 64),
                          CAST_BLOCK // 64, MAX_TOKENS, K, False)
            return
        tl.store(dense_value + i, x.to(tl.bfloat16), i < tokens * K)


@triton.jit
def _multiply_affine(value, weight, m, n, tokens, N: tl.constexpr, K: tl.constexpr,
                     MAX_TOKENS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    a, a_scale, a_center, a_sum = _affine_buffers(value, MAX_TOKENS, K)
    b, b_scale, b_center, b_sum = _affine_buffers(weight, N, K)
    groups: tl.constexpr = K // 64
    result = tl.zeros((BM, BN), tl.float32)
    # K=4096 runs faster with one pipeline stage on SM120.
    stages: tl.constexpr = 3 if K == 2048 else 1
    for group in tl.range(groups, num_stages=stages):
        k = group * 64 + tl.arange(0, 64)
        x = tl.load(a + m[:, None] * K + k[None, :], m[:, None] < tokens, 0)
        w = tl.load(b + n[:, None] * K + k[None, :], n[:, None] < N, 0)
        prod = tl.dot(x, tl.trans(w), out_dtype=tl.int32)
        sa = tl.load(a_scale + m * groups + group, m < tokens, 0)
        sb = tl.load(b_scale + n * groups + group, n < N, 0)
        result += prod.to(tl.float32) * sa[:, None] * sb[None, :]
    # Sum the affine offset terms with two short BF16 dots after the INT8 loop.
    g = tl.arange(0, triton.next_power_of_2(groups))
    ag, bg = m[:, None] * groups + g[None, :], n[:, None] * groups + g[None, :]
    a_mask = (m[:, None] < tokens) & (g[None, :] < groups)
    b_mask = (n[:, None] < N) & (g[None, :] < groups)
    ca = tl.load(a_center + ag, a_mask, 0)
    xb = tl.load(b_sum + bg, b_mask, 0)
    result = tl.dot(ca, tl.trans(xb), result)
    xa = tl.load(a_sum + ag, a_mask, 0)
    cb = tl.load(b_center + bg, b_mask, 0)
    return tl.dot(xa, tl.trans(cb), result)


@triton.jit
def q6_k_mma(
    value, weight, output, tokens, task,
    N: tl.constexpr, K: tl.constexpr, PAIRED: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    STAGES: tl.constexpr, GROUP_M: tl.constexpr,
    AFFINE: tl.constexpr = False, MAX_TOKENS: tl.constexpr = 1,
):
    tl.static_assert(BLOCK_K % 64 == 0 and K % BLOCK_K == 0)
    outputs_per_tile: tl.constexpr = BLOCK_N // (2 if PAIRED else 1)
    tiles_n: tl.constexpr = triton.cdiv(N, outputs_per_tile)
    tiles_m = tl.cdiv(tokens, BLOCK_M)
    group_size: tl.constexpr = 8 if AFFINE and N == 12288 else GROUP_M
    group = task // (group_size * tiles_n)
    first_m = group * group_size
    group_m = tl.minimum(tiles_m - first_m, group_size)
    in_group = task % (group_size * tiles_n)
    tile_m = first_m + in_group % group_m
    tile_n = in_group // group_m
    m = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
    column = tl.arange(0, BLOCK_N)
    n = tile_n * outputs_per_tile + column // (2 if PAIRED else 1)
    row = tile_n * BLOCK_N + column
    if AFFINE and tokens >= 256:
        result = _multiply_affine(value, weight, m, n, tokens, N, K, MAX_TOKENS, BLOCK_M, BLOCK_N)
        tl.store(output + m[:, None] * N + n[None, :], result, (m[:, None] < tokens) & (n[None, :] < N))
        return
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for block in tl.range(K // BLOCK_K, num_stages=STAGES):
        k = block * BLOCK_K + tl.arange(0, BLOCK_K)
        x = tl.load(value + m[:, None] * K + k[None, :], m[:, None] < tokens, 0)
        w = tl.trans(tl.load(weight + row[:, None] * K + k[None, :], n[:, None] < N, 0))
        acc = tl.dot(x, w, acc)
    if PAIRED:
        gate, up = tl.split(acc.reshape(BLOCK_M, outputs_per_tile, 2))
        acc = (gate * tl.sigmoid(gate)) * up
    out_n = tile_n * outputs_per_tile + tl.arange(0, outputs_per_tile)
    tl.store(output + m[:, None] * N + out_n[None, :], acc,
             (m[:, None] < tokens) & (out_n[None, :] < N))
