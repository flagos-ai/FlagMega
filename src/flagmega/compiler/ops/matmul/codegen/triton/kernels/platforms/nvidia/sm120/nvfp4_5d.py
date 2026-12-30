# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 NVFP4 5D scale operand loads, GELU approximations, and deferred-norm helpers."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.sm120 import pdl


@triton.jit
def nvfp4_tile_coordinates(tile, TILES_M: tl.constexpr, TILES_N: tl.constexpr, GROUP_M: tl.constexpr):
    if GROUP_M == 0:
        return tile % TILES_M, tile // TILES_M
    else:
        first_m = (tile // (GROUP_M * TILES_N)) * GROUP_M
        group_m = tl.minimum(TILES_M - first_m, GROUP_M) if TILES_M % GROUP_M else GROUP_M
        inner = tile % (GROUP_M * TILES_N)
        return first_m + inner % group_m, inner // group_m


@triton.jit
def nvfp4_load_a(a, scale, row, k, M: tl.constexpr, K: tl.constexpr, BK: tl.constexpr, EVEN_M: tl.constexpr):
    kk = k * (BK // 2) + tl.arange(0, BK // 2)
    group = k * (BK // 16) + tl.arange(0, BK // 16)
    a_ptr = a + row[:, None] * (K // 2) + kk[None, :]
    s_ptr = scale + row[:, None] * (K // 16) + group[None, :]
    if EVEN_M and K % BK == 0:
        value = tl.load(a_ptr)
        scales = tl.load(s_ptr)
    else:
        value = tl.load(a_ptr, (row[:, None] < M) & (kk[None, :] < K // 2), 0)
        scales = tl.load(s_ptr, (row[:, None] < M) & (group[None, :] < K // 16), 0)
    return value, scales.to(tl.float8e4nv, bitcast=True)


@triton.jit
def nvfp4_load_b(
    b, scale, col, k, N: tl.constexpr, K: tl.constexpr, BK: tl.constexpr,
    EVEN_N: tl.constexpr, SWIZZLED: tl.constexpr,
):
    kk = k * (BK // 2) + tl.arange(0, BK // 2)
    group = k * (BK // 16) + tl.arange(0, BK // 16)
    b_ptr = b + col[None, :] * (K // 2) + kk[:, None]
    if SWIZZLED:
        offset = ((col[:, None] // 128) * (K // 64) + group[None, :] // 4) * 512
        offset += (col[:, None] % 32) * 16 + (col[:, None] % 128 // 32) * 4 + group[None, :] % 4
    else:
        offset = col[:, None] * (K // 16) + group[None, :]
    if EVEN_N and K % BK == 0:
        value = tl.load(b_ptr, eviction_policy="evict_first")
        scales = tl.load(scale + offset, eviction_policy="evict_first")
    else:
        value = tl.load(b_ptr, (col[None, :] < N) & (kk[:, None] < K // 2), 0, eviction_policy="evict_first")
        scales = tl.load(
            scale + offset, (col[:, None] < N) & (group[None, :] < K // 16), 0, eviction_policy="evict_first",
        )
    return value, scales.to(tl.float8e4nv, bitcast=True)


@triton.jit
def nvfp4_prefetch_b_5d(
    b, scale, col, start, stop, N: tl.constexpr, K: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr, S_ROWS: tl.constexpr,
):
    tl.static_assert(S_ROWS > 0)
    n = col + tl.arange(0, BN)
    for step in tl.static_range(2):
        index = start + step
        pdl.prefetch_immutable(b + n * (K // 2) + index * (BK // 2), (n < N) & (index < stop))
        lines = tl.arange(0, max(BN, S_ROWS) * BK // (16 * 128))
        base = (
            (col // S_ROWS + lines // (S_ROWS * BK // (16 * 128))) * (K // 64)
            + index * (BK // 64)
        ) * (S_ROWS * 4)
        pdl.prefetch_immutable(
            scale + base + lines % (S_ROWS * BK // (16 * 128)) * 128, (col < N) & (index < stop),
        )


@triton.jit
def nvfp4_alpha(ag, bg, MULTIPLIER: tl.constexpr):
    return tl.div_rn(bg, ag) if MULTIPLIER else ag * bg


@triton.jit
def _nvfp4_gelu_factor(value):
    z = 0.7978845608028654 * (value + 0.044715 * value * value * value)
    tanh = tl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;", "=f,f", [z], dtype=tl.float32, is_pure=True, pack=1,
    )
    return 1.0 + tanh


@triton.jit
def nvfp4_gelu(value):
    return (0.5 * value) * _nvfp4_gelu_factor(value)


@triton.jit
def nvfp4_fast_gelu_factor(value):
    z = value * (0.7978845608028654 + 0.035677408136300125 * (value * value))
    tanh = tl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;", "=f,f", [z], dtype=tl.float32, is_pure=True, pack=1,
    )
    return 1.0 + tanh


@triton.jit
def nvfp4_packed_gelu(value, DEGREE: tl.constexpr = 5):
    """Zero-MUFU f16x2 minimax bump-polynomial GELU approximation."""
    tl.static_assert(DEGREE == 5 or DEGREE == 6)
    begin: tl.constexpr = """{
        .reg .b32 zero, four, t, pos, bump, p, c0, c1, c2, c3, c4;
        mov.b32 zero, 0;
        mov.b32 four, 0x44004400;
        abs.f16x2 t, $1;
        min.f16x2 t, t, four;
        max.f16x2 pos, $1, zero;
        sub.f16x2 bump, four, t;
        mul.f16x2 bump, bump, t;
    """
    degree5: tl.constexpr = """
        mov.b32 c0, 0xb060b060;
        mov.b32 c1, 0x2f272f27;
        mov.b32 c2, 0xa793a793;
        mov.b32 c3, 0x19171917;
        fma.rn.f16x2 p, t, c3, c2;
    """
    degree6: tl.constexpr = """
        mov.b32 c0, 0xb031b031;
        mov.b32 c1, 0x2dec2dec;
        mov.b32 c2, 0xa142a142;
        mov.b32 c3, 0x9d1c9d1c;
        mov.b32 c4, 0x13fb13fb;
        fma.rn.f16x2 p, t, c4, c3;
        fma.rn.f16x2 p, t, p, c2;
    """
    end: tl.constexpr = """
        fma.rn.f16x2 p, t, p, c1;
        fma.rn.f16x2 p, t, p, c0;
        fma.rn.f16x2 $0, bump, p, pos;
    }"""
    assembly: tl.constexpr = begin + (degree5 if DEGREE == 5 else degree6) + end
    return tl.inline_asm_elementwise(
        assembly, "=r,r", [value.to(tl.float16)], dtype=tl.float16, is_pure=True, pack=2,
    )


@triton.jit
def nvfp4_deferred_norm(
    STATS, row, M: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, MMA: tl.constexpr,
    TILES: tl.constexpr, EPSILON: tl.constexpr, CENTER: tl.constexpr,
):
    rows = row + tle.gpu.set_layout(tl.arange(0, BM), tle.gpu.SlicedEncoding(1, MMA))
    tile = tle.gpu.set_layout(tl.arange(0, 8), tle.gpu.SlicedEncoding(0, MMA))
    fields: tl.constexpr = 2 if CENTER else 1
    sums = tle.gpu.set_layout(tl.zeros((BM, 8), tl.float32), MMA)
    squares = sums
    for start in tl.static_range(0, TILES, 8):
        offset = (rows[:, None] * TILES + tile[None, :] + start) * fields
        mask = (rows[:, None] < M) & (tile[None, :] + start < TILES)
        squares += tl.load(STATS + offset + fields - 1, mask, 0.0)
        if CENTER:
            sums += tl.load(STATS + offset, mask, 0.0)
    square_mean = tl.sum(squares, 1) * (1.0 / K)
    mean = square_mean * 0.0
    if CENTER:
        mean = tl.sum(sums, 1) * (1.0 / K)
        square_mean = tl.maximum(tl.fma(-mean, mean, square_mean), 0.0)
    return mean, tl.rsqrt(square_mean + EPSILON)


@triton.jit
def nvfp4_apply_deferred_layernorm(
    value, STATS, GAMMA, SHIFT, row, cols,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr,
    MMA: tl.constexpr, TILES: tl.constexpr, EPSILON: tl.constexpr,
):
    mean, invstd = nvfp4_deferred_norm(STATS, row, M, K, BM, MMA, TILES, EPSILON, True)
    gamma = tl.load(GAMMA + cols, cols < N, 0.0)
    shift = tl.load(SHIFT + cols, cols < N, 0.0)
    return tl.fma(tl.fma(-mean[:, None], gamma[None, :], value), invstd[:, None], shift[None, :])


@triton.jit
def nvfp4_tile_amax(value, mask):
    return tl.max(tl.max(tl.where(mask, tl.abs(value.to(tl.float32)), 0.0), 1), 0)


@triton.jit
def nvfp4_scale_offset(row, group, GROUPS: tl.constexpr, BLOCK_ROWS: tl.constexpr):
    if BLOCK_ROWS == 0:
        return row * GROUPS + group
    atom = (row // BLOCK_ROWS) * (GROUPS // 4) + group // 4
    return (
        atom * (BLOCK_ROWS * 4) + (row % 32) * (BLOCK_ROWS // 8)
        + (row % BLOCK_ROWS // 32) * 4 + group % 4
    )


@triton.jit
def load_scale_5d(
    scale, row, step, K: tl.constexpr, BK: tl.constexpr,
    BLOCK_ROWS: tl.constexpr, TILE_ROWS: tl.constexpr, EVICT: tl.constexpr,
):
    rep_k: tl.constexpr = BK // 64
    atom_k = step * rep_k + tl.arange(0, rep_k)
    byte = tl.arange(0, TILE_ROWS * 4)
    base = scale + ((row // BLOCK_ROWS) * (K // 64) + atom_k) * (BLOCK_ROWS * 4)
    if TILE_ROWS == 16:
        byte = (byte // 4 + row % 32) * (BLOCK_ROWS // 8) + row % BLOCK_ROWS // 32 * 4 + byte % 4
    elif TILE_ROWS < BLOCK_ROWS:
        byte = byte // (TILE_ROWS // 8) * (BLOCK_ROWS // 8) + byte % (TILE_ROWS // 8)
        byte += (row % BLOCK_ROWS // 32) * 4
    ptr = base[:, None] + byte[None, :]
    if K % BK:
        packed = tl.load(ptr, atom_k[:, None] < K // 64, 0, eviction_policy=EVICT)
    else:
        packed = tl.load(ptr, eviction_policy=EVICT)
    stripe_rows: tl.constexpr = min(TILE_ROWS, 32)
    return (
        packed.reshape(1, rep_k, stripe_rows, TILE_ROWS // stripe_rows, 4).trans(0, 3, 2, 1, 4)
        .reshape(TILE_ROWS, BK // 16).to(tl.float8e4nv, bitcast=True)
    )


@triton.jit
def load_scale_atoms(
    scale, row, step, R: tl.constexpr, K: tl.constexpr, BK: tl.constexpr,
    BLOCK_ROWS: tl.constexpr, TILE_ROWS: tl.constexpr, EVICT: tl.constexpr,
):
    rep_m: tl.constexpr = TILE_ROWS // BLOCK_ROWS
    rep_k: tl.constexpr = BK // 64
    atom_r = row // BLOCK_ROWS + tl.arange(0, rep_m)
    atom_k = step * rep_k + tl.arange(0, rep_k)
    byte = tl.arange(0, BLOCK_ROWS * 4)
    offsets = (atom_r[:, None, None] * (K // 64) + atom_k[None, :, None]) * (BLOCK_ROWS * 4)
    ptr = scale + offsets + byte[None, None, :]
    mask = None if R % TILE_ROWS == 0 and K % BK == 0 else (
        (atom_r[:, None, None] < triton.cdiv(R, BLOCK_ROWS)) & (atom_k[None, :, None] < K // 64)
    )
    packed = tl.load(ptr, mask, None if mask is None else 0, eviction_policy=EVICT)
    return (
        packed.reshape(rep_m, rep_k, 32, BLOCK_ROWS // 32, 4).trans(0, 3, 2, 1, 4)
        .reshape(TILE_ROWS, BK // 16).to(tl.float8e4nv, bitcast=True)
    )


@triton.jit
def nvfp4_load_a_5d(
    a, scale, row, step, M: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr, S_ROWS: tl.constexpr, EVEN_M: tl.constexpr,
):
    m = row + tl.arange(0, BM)
    if not S_ROWS:
        return nvfp4_load_a(a, scale, m, step, M, K, BK, EVEN_M)
    kk = step * (BK // 2) + tl.arange(0, BK // 2)
    ptr = a + m[:, None] * (K // 2) + kk[None, :]
    mask = None if EVEN_M and K % BK == 0 else (m[:, None] < M) & (kk[None, :] < K // 2)
    value = tl.load(ptr, mask, None if mask is None else 0)
    if BM == 32:
        scales = load_scale_5d(scale, row, step, K, BK, S_ROWS, 32, "")
    elif BM > S_ROWS:
        scales = load_scale_atoms(scale, row, step, M, K, BK, S_ROWS, BM, "")
    else:
        scales = load_scale_5d(scale, row, step, K, BK, S_ROWS, BM, "")
    return value, scales


@triton.jit
def nvfp4_load_b_5d(
    b, scale, col, step, N: tl.constexpr, K: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr, S_ROWS: tl.constexpr,
    SWIZZLED: tl.constexpr, EVICT: tl.constexpr,
):
    n = col + tl.arange(0, BN)
    if not S_ROWS:
        return nvfp4_load_b(b, scale, n, step, N, K, BK, N % BN == 0, SWIZZLED)
    kk = step * (BK // 2) + tl.arange(0, BK // 2)
    ptr = b + n[None, :] * (K // 2) + kk[:, None]
    if N % BN == 0 and K % BK == 0:
        value = tl.load(ptr, eviction_policy=EVICT)
    else:
        value = tl.load(ptr, (n[None, :] < N) & (kk[:, None] < K // 2), 0, eviction_policy=EVICT)
    if BN > S_ROWS:
        scales = load_scale_atoms(scale, col, step, N, K, BK, S_ROWS, BN, EVICT)
    else:
        scales = load_scale_5d(scale, col, step, K, BK, S_ROWS, BN, EVICT)
    return value, scales
