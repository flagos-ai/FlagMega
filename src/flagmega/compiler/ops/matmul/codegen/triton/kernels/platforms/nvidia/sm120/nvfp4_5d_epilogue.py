# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 NVFP4 5D shared-memory and in-register warp-shuffle quantization epilogues."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm120.nvfp4_5d import (
    nvfp4_scale_offset,
)


@triton.jit
def nvfp4_quantize_group(value, MULTIPLIER: tl.constexpr, factor=None):
    vector_max = tl.max(tl.abs(value), len(value.shape) - 1)
    if factor is not None:
        multiplier = MULTIPLIER * factor
        scale = vector_max * (tl.abs(multiplier) * (1.0 / 6.0))
    else:
        multiplier = MULTIPLIER
        scale = MULTIPLIER * (vector_max * (1.0 / 6.0))
    bits = tl.inline_asm_elementwise(
        "{ .reg .b16 s; cvt.rn.satfinite.e4m3x2.f32 s, $1, $1; cvt.u32.u16 $0, s; }",
        "=r,f", [scale], dtype=tl.uint32, is_pure=True, pack=1,
    ).to(tl.uint8)
    decoded = bits.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    reciprocal = tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;", "=f,f", [decoded], dtype=tl.float32, is_pure=True, pack=1,
    )
    inv = tl.where(decoded != 0, multiplier * reciprocal, 0.0)
    normalized = value * tl.expand_dims(inv, len(value.shape) - 1)
    if len(value.shape) == 3:
        lo, hi = tl.split(normalized.reshape(value.shape[0], value.shape[1] * 8, 2))
    else:
        lo, hi = tl.split(normalized.reshape(value.shape[0], 8, 2))
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, $2, $1; mov.b32 $0, {p,p,p,p}; }",
        "=r,f,f", [lo, hi], dtype=tl.uint32, is_pure=True, pack=1,
    ).to(tl.uint8)
    return packed, bits


@triton.jit
def store_nvfp4_5d_epilogue(
    value, Q, S, row, col, M: tl.constexpr, N: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, MMA: tl.constexpr,
    S_ROWS: tl.constexpr, MULTIPLIER: tl.constexpr,
    PACK_SCALES: tl.constexpr = False, row_indices=None, col_indices=None,
    WARPS: tl.constexpr = 4, factor=None, norm_weight=None, norm_stats=None,
    NORM_CENTER: tl.constexpr = False, NORM_WEIGHT_OFFSET: tl.constexpr = 0.0,
):
    mr = tle.gpu.set_layout(tl.arange(0, BM), tle.gpu.SlicedEncoding(1, MMA))
    nc = tle.gpu.set_layout(tl.arange(0, BN), tle.gpu.SlicedEncoding(0, MMA))
    shared = tle.gpu.alloc((BM, BN), value.dtype, nv_mma_shared_layout=False)
    if row_indices is None:
        ptrs = tle.gpu.local_ptr(shared, (mr[:, None], nc[None, :]), shape=(BM, BN))
    else:
        ptrs = tle.gpu.local_ptr(shared, (row_indices, col_indices))
    tl.store(ptrs, value)
    tl.debug_barrier()
    threads_m: tl.constexpr = 4 if BM == 16 else 8
    threads_n: tl.constexpr = 32 // threads_m
    load_layout: tl.constexpr = tle.gpu.BlockEncoding([1, 16], [threads_m, threads_n], [WARPS, 1], [1, 0])
    lr = tle.gpu.set_layout(tl.arange(0, BM), tle.gpu.SlicedEncoding(1, load_layout))
    lc = tle.gpu.set_layout(tl.arange(0, BN), tle.gpu.SlicedEncoding(0, load_layout))
    values = tl.load(tle.gpu.local_ptr(shared, (lr[:, None], lc[None, :]), shape=(BM, BN))).to(tl.float32)
    if norm_stats is not None:
        rows = row + lr
        fields: tl.constexpr = 2 if NORM_CENTER else 1
        stat_offset = (rows * (N // BN) + col // BN) * fields
        if NORM_CENTER:
            tl.store(norm_stats + stat_offset, tl.sum(values, 1), rows < M)
        tl.store(norm_stats + stat_offset + fields - 1, tl.sum(values * values, 1), rows < M)
        weight = tl.load(norm_weight + col + lc).to(tl.float32) + NORM_WEIGHT_OFFSET
        values = values * weight[None, :]
    packed, bits = nvfp4_quantize_group(values.reshape(BM, BN // 16, 16), MULTIPLIER, factor)
    out_layout: tl.constexpr = tle.gpu.BlockEncoding([1, 8], [threads_m, threads_n], [WARPS, 1], [1, 0])
    qr = row + tle.gpu.set_layout(tl.arange(0, BM), tle.gpu.SlicedEncoding(1, out_layout))
    qc = col // 2 + tle.gpu.set_layout(tl.arange(0, BN // 2), tle.gpu.SlicedEncoding(0, out_layout))
    tl.store(Q + qr[:, None] * (N // 2) + qc[None, :], packed, (qr[:, None] < M) & (qc[None, :] < N // 2))
    scale_layout: tl.constexpr = tle.gpu.SlicedEncoding(
        2, tle.gpu.BlockEncoding([1, 1, 16], [threads_m, threads_n, 1], [WARPS, 1, 1], [2, 1, 0]),
    )
    sr = row + tle.gpu.set_layout(tl.arange(0, BM), tle.gpu.SlicedEncoding(1, scale_layout))
    sg = col // 16 + tle.gpu.set_layout(tl.arange(0, BN // 16), tle.gpu.SlicedEncoding(0, scale_layout))
    padded_m: tl.constexpr = triton.cdiv(M, S_ROWS) * S_ROWS
    clean = tl.where(sr[:, None] < M, bits, 0)
    if PACK_SCALES:
        tl.static_assert(BN % 64 == 0)
        words = tl.sum((clean.to(tl.uint32) << ((sg[None, :] % 4) * 8)).reshape(BM, BN // 64, 4), 2)
        word_layout: tl.constexpr = tle.gpu.SlicedEncoding(
            2, tle.gpu.BlockEncoding([1, 1, 1], [threads_m, threads_n // 4, 4], [WARPS, 1, 1], [2, 1, 0]),
        )
        wr = row + tle.gpu.set_layout(tl.arange(0, BM), tle.gpu.SlicedEncoding(1, word_layout))
        wg = col // 16 + 4 * tle.gpu.set_layout(tl.arange(0, BN // 64), tle.gpu.SlicedEncoding(0, word_layout))
        word_offsets = nvfp4_scale_offset(wr[:, None], wg[None, :], N // 16, S_ROWS) // 4
        word_mask = (wr[:, None] < padded_m) & (wg[None, :] < N // 16)
        tl.store(S.to(tl.pointer_type(tl.uint32)) + word_offsets, words, word_mask)
    else:
        offset = nvfp4_scale_offset(sr[:, None], sg[None, :], N // 16, S_ROWS)
        tl.store(S + offset, clean, (sr[:, None] < padded_m) & (sg[None, :] < N // 16))
    if BM < S_ROWS and M % S_ROWS and triton.cdiv(M, BM) * BM < padded_m:  # noqa: SIM102
        if row == (triton.cdiv(M, BM) - 1) * BM:
            for stripe in tl.static_range(1, (padded_m - M + BM - 1) // BM + 1):
                if PACK_SCALES:
                    pad_row = wr[:, None] + stripe * BM
                    offset = nvfp4_scale_offset(pad_row, wg[None, :], N // 16, S_ROWS) // 4
                    tl.store(
                        S.to(tl.pointer_type(tl.uint32)) + offset, 0,
                        (pad_row < padded_m) & (wg[None, :] < N // 16),
                    )
                else:
                    pad_row = sr[:, None] + stripe * BM
                    offset = nvfp4_scale_offset(pad_row, sg[None, :], N // 16, S_ROWS)
                    tl.store(S + offset, 0, (pad_row < padded_m) & (sg[None, :] < N // 16))


@triton.jit
def nvfp4_to_mma_warp_order(weights, scales, BN: tl.constexpr, BK: tl.constexpr, WN: tl.constexpr):
    b = weights.reshape(BK // 2, WN, BN // (8 * WN), 8).trans(0, 2, 1, 3).reshape(BK // 2, BN)
    sb = scales.reshape(WN, BN // (8 * WN), 8, BK // 16).trans(1, 0, 2, 3).reshape(BN, BK // 16)
    return b, sb


@triton.jit
def nvfp4_from_mma_warp_order(value, BM: tl.constexpr, BN: tl.constexpr, WN: tl.constexpr):
    return value.reshape(BM, BN // (8 * WN), WN, 8).trans(0, 2, 1, 3).reshape(BM, BN)


@triton.constexpr_function
def _register_pair_layout(BN, WM, WN):
    return tle.gpu.BlockEncoding(
        [1, 2, 1, BN // (16 * WN), 1, 2, 2], [1, 1, 8, 1, 4, 1, 1],
        [WM, 1, 1, WN, 1, 1, 1], [6, 1, 5, 3, 4, 2, 0],
    )


@triton.jit
def _split_register_pairs(value, BM: tl.constexpr, BN: tl.constexpr, WM: tl.constexpr, WN: tl.constexpr):
    layout: tl.constexpr = _register_pair_layout(BN, WM, WN)
    shape: tl.constexpr = (BM // 16, 2, 8, BN // 16, 4, 2, 2)
    value = value.reshape(BM // 16, 2, 8, BN // 16, 2, 4, 2).trans(0, 1, 2, 3, 5, 4, 6)
    storage: tl.constexpr = tl.uint16 if value.dtype == tl.float16 else tl.uint32
    pairs = tle.gpu.set_layout(value, layout).to(storage, bitcast=True).to(tl.uint32)
    ids = tle.gpu.set_layout(tl.arange(0, BM * BN).reshape(shape), layout) % 4
    a = tl.xor_sum(tl.xor_sum(tl.where(ids == 0, pairs, 0), 6), 5).to(storage).to(value.dtype, bitcast=True)
    b = tl.xor_sum(tl.xor_sum(tl.where(ids == 1, pairs, 0), 6), 5).to(storage).to(value.dtype, bitcast=True)
    c = tl.xor_sum(tl.xor_sum(tl.where(ids == 2, pairs, 0), 6), 5).to(storage).to(value.dtype, bitcast=True)
    d = tl.xor_sum(tl.xor_sum(tl.where(ids == 3, pairs, 0), 6), 5).to(storage).to(value.dtype, bitcast=True)
    return a, b, c, d


@triton.jit
def _quad_maximum(a, b, c, d):
    if a.dtype == tl.float16:
        return tl.inline_asm_elementwise(
            """{
                .reg .b32 ab, cd, best, peer;
                .reg .b16 lo, hi;
                mov.b32 ab, {$1, $2};
                mov.b32 cd, {$3, $4};
                max.xorsign.abs.f16x2 best, ab, cd;
                and.b32 best, best, 0x7fff7fff;
                shfl.sync.bfly.b32 peer, best, 1, 31, -1;
                max.f16x2 best, best, peer;
                shfl.sync.bfly.b32 peer, best, 2, 31, -1;
                max.f16x2 best, best, peer;
                mov.b32 {lo, hi}, best;
                max.f16 lo, lo, hi;
                cvt.f32.f16 $0, lo;
            }""",
            "=f,h,h,h,h", [a, b, c, d], dtype=tl.float32, is_pure=True, pack=1,
        )
    value = tl.maximum(tl.maximum(tl.abs(a), tl.abs(b)), tl.maximum(tl.abs(c), tl.abs(d)))
    return tl.inline_asm_elementwise(
        """{
            .reg .b32 peer;
            shfl.sync.bfly.b32 peer, $1, 1, 31, -1;
            max.f32 $0, $1, peer;
            shfl.sync.bfly.b32 peer, $0, 2, 31, -1;
            max.f32 $0, $0, peer;
        }""",
        "=f,f", [value], dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def _quad_pack_e2m1(a0, b0, c0, d0, a1, b1, c1, d1, selector_pair, selector_word):
    return tl.inline_asm_elementwise(
        """{
            .reg .b8 lo0, hi0, lo1, hi1;
            .reg .b32 word, peer, pair;
            cvt.rn.satfinite.e2m1x2.f32 lo0, $2, $1;
            cvt.rn.satfinite.e2m1x2.f32 hi0, $4, $3;
            cvt.rn.satfinite.e2m1x2.f32 lo1, $6, $5;
            cvt.rn.satfinite.e2m1x2.f32 hi1, $8, $7;
            mov.b32 word, {lo0, hi0, lo1, hi1};
            shfl.sync.bfly.b32 peer, word, 1, 31, -1;
            prmt.b32 pair, word, peer, $9;
            shfl.sync.bfly.b32 peer, pair, 2, 31, -1;
            prmt.b32 $0, pair, peer, $10;
        }""",
        "=r,f,f,f,f,f,f,f,f,r,r", [a0, b0, c0, d0, a1, b1, c1, d1, selector_pair, selector_word],
        dtype=tl.uint32, is_pure=True, pack=1,
    )


@triton.jit
def _quad_pack_e2m1_f16(a0, b0, c0, d0, a1, b1, c1, d1, selector_pair, selector_word):
    return tl.inline_asm_elementwise(
        """{
            .reg .b8 lo0, hi0, lo1, hi1;
            .reg .b32 word, peer, pair, ab0, cd0, ab1, cd1;
            mov.b32 ab0, {$1, $2};
            mov.b32 cd0, {$3, $4};
            mov.b32 ab1, {$5, $6};
            mov.b32 cd1, {$7, $8};
            cvt.rn.satfinite.e2m1x2.f16x2 lo0, ab0;
            cvt.rn.satfinite.e2m1x2.f16x2 hi0, cd0;
            cvt.rn.satfinite.e2m1x2.f16x2 lo1, ab1;
            cvt.rn.satfinite.e2m1x2.f16x2 hi1, cd1;
            mov.b32 word, {lo0, hi0, lo1, hi1};
            shfl.sync.bfly.b32 peer, word, 1, 31, -1;
            prmt.b32 pair, word, peer, $9;
            shfl.sync.bfly.b32 peer, pair, 2, 31, -1;
            prmt.b32 $0, pair, peer, $10;
        }""",
        "=r,h,h,h,h,h,h,h,h,r,r", [a0, b0, c0, d0, a1, b1, c1, d1, selector_pair, selector_word],
        dtype=tl.uint32, is_pure=True, pack=1,
    )


@triton.jit
def _pair_quant_groups(value, BM: tl.constexpr, GROUPS: tl.constexpr):
    wide_storage: tl.constexpr = tl.uint64 if value.dtype.primitive_bitwidth == 64 else tl.uint32
    storage: tl.constexpr = tl.uint16 if value.dtype == tl.float16 else wide_storage
    pairs = value.reshape(BM // 16, 2, 8, GROUPS // 2, 2, 4).to(storage, bitcast=True)
    group = tl.arange(0, 2)[None, None, None, None, :, None]
    first = tl.xor_sum(tl.where(group == 0, pairs, 0), 4)
    second = tl.xor_sum(tl.where(group == 1, pairs, 0), 4)
    if value.dtype == tl.float16:
        first = first.to(tl.uint16)
        second = second.to(tl.uint16)
    return first.to(value.dtype, bitcast=True), second.to(value.dtype, bitcast=True)


@triton.jit
def store_nvfp4_5d_register_epilogue(
    value, Q, S, row, col,
    M: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    S_ROWS: tl.constexpr, MULTIPLIER: tl.constexpr,
    WM: tl.constexpr, WN: tl.constexpr, factor=None,
    HALF_QUANTIZE: tl.constexpr = False,
):
    """In-register warp-shuffle NVFP4-5D quantization epilogue (zero shared memory)."""
    tl.static_assert(BN % 32 == 0 and N % 64 == 0)
    scale_groups: tl.constexpr = min(4, BN // (16 * WN))
    tl.static_assert(scale_groups == 2 or scale_groups == 4)
    scale_word: tl.constexpr = tl.uint16 if scale_groups == 2 else tl.uint32
    a, b, d, e = _split_register_pairs(value, BM, BN, WM, WN)
    groups: tl.constexpr = BN // 16
    pair_layout: tl.constexpr = _register_pair_layout(BN, WM, WN)
    layout: tl.constexpr = tle.gpu.SlicedEncoding(5, tle.gpu.SlicedEncoding(6, pair_layout))
    indices = tl.arange(0, BM * groups * 4).reshape(BM // 16, 2, 8, groups, 4)
    indices = tle.gpu.set_layout(indices, layout)
    r = indices // (groups * 4)
    c = indices % (groups * 4) * 4
    maximum = _quad_maximum(a, b, d, e)
    multiplier = MULTIPLIER if factor is None else MULTIPLIER * factor
    scale = (
        multiplier * (maximum * (1.0 / 6.0))
        if factor is None
        else maximum * (tl.abs(multiplier) * (1.0 / 6.0))
    )
    bits = tl.inline_asm_elementwise(
        "{ .reg .b16 s; cvt.rn.satfinite.e4m3x2.f32 s, $1, $1; cvt.u32.u16 $0, s; }",
        "=r,f", [scale], dtype=tl.uint32, is_pure=True, pack=1,
    ) & 255
    decoded = bits.to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    reciprocal = tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;", "=f,f", [decoded], dtype=tl.float32, is_pure=True, pack=1,
    )
    inv = tl.where(decoded != 0, reciprocal * multiplier, 0.0)
    group = indices // 4 % scale_groups
    mr = row + r
    nc = col + c
    qr, _ = _pair_quant_groups(mr, BM, groups)
    qc, _ = _pair_quant_groups(nc, BM, groups)
    lane, _ = _pair_quant_groups(indices % 4, BM, groups)
    pair = tl.where(lane % 2 == 0, 0x6240, 0x3715)
    word = tl.where(lane < 2, 0x5410, 0x3276)
    if HALF_QUANTIZE:
        tl.static_assert(value.dtype == tl.float16)
        half_inv = inv.to(tl.float16)
        a0, a1 = _pair_quant_groups(a * half_inv, BM, groups)
        b0, b1 = _pair_quant_groups(b * half_inv, BM, groups)
        d0, d1 = _pair_quant_groups(d * half_inv, BM, groups)
        e0, e1 = _pair_quant_groups(e * half_inv, BM, groups)
        q_word = _quad_pack_e2m1_f16(a0, b0, d0, e0, a1, b1, d1, e1, pair, word)
    else:
        a0, a1 = _pair_quant_groups(a.to(tl.float32) * inv, BM, groups)
        b0, b1 = _pair_quant_groups(b.to(tl.float32) * inv, BM, groups)
        d0, d1 = _pair_quant_groups(d.to(tl.float32) * inv, BM, groups)
        e0, e1 = _pair_quant_groups(e.to(tl.float32) * inv, BM, groups)
        q_word = _quad_pack_e2m1(a0, b0, d0, e0, a1, b1, d1, e1, pair, word)
    q_index = qc // 32 * 4 + qc % 16 // 4
    tl.store(Q.to(tl.pointer_type(tl.uint32)) + qr * (N // 8) + q_index, q_word, (qr < M) & (qc < N))
    group_shape: tl.constexpr = (BM // 16, 2, 8, groups // scale_groups, scale_groups, 4)
    wr = tl.min(mr.reshape(group_shape), 4)
    wc = tl.min(nc.reshape(group_shape), 4)
    bits = tl.where(mr < M, bits, 0)
    words = tl.sum((bits << (group * 8)).reshape(group_shape), 4)
    padded_m: tl.constexpr = triton.cdiv(M, S_ROWS) * S_ROWS
    offset = nvfp4_scale_offset(wr, wc // 16, N // 16, S_ROWS) // scale_groups
    valid_n = (wc % 16 == 0) & (wc < N)
    tl.store(S.to(tl.pointer_type(scale_word)) + offset, words, (wr < padded_m) & valid_n)
    if BM < S_ROWS and M % S_ROWS and triton.cdiv(M, BM) * BM < padded_m:  # noqa: SIM102
        if row == (triton.cdiv(M, BM) - 1) * BM:
            for stripe in tl.static_range(1, (padded_m - M + BM - 1) // BM + 1):
                pad_row = wr + stripe * BM
                offset = nvfp4_scale_offset(pad_row, wc // 16, N // 16, S_ROWS) // scale_groups
                tl.store(S.to(tl.pointer_type(scale_word)) + offset, 0, (pad_row < padded_m) & valid_n)
