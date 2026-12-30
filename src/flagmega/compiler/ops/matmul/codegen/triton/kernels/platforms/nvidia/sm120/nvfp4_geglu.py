# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Generalized SM120 NVFP4-5D paired GeGLU projection with in-register NVFP4 epilogue."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.sm120 import pdl
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm120.nvfp4_5d import (
    _nvfp4_gelu_factor,
    nvfp4_alpha,
    nvfp4_deferred_norm,
    nvfp4_fast_gelu_factor,
    nvfp4_gelu,
    nvfp4_load_a_5d,
    nvfp4_load_b_5d,
    nvfp4_packed_gelu,
    nvfp4_tile_coordinates,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm120.nvfp4_5d_epilogue import (
    nvfp4_from_mma_warp_order,
    nvfp4_to_mma_warp_order,
    store_nvfp4_5d_epilogue,
    store_nvfp4_5d_register_epilogue,
)


@triton.jit
def _mixed_register_tail(pid, FULL_PER_TAIL: tl.constexpr, DOUBLE_TAILS: tl.constexpr):
    early_full: tl.constexpr = 2 * DOUBLE_TAILS * FULL_PER_TAIL
    rest = pid - DOUBLE_TAILS - early_full
    single_tail = (rest >= 0) & (rest % (FULL_PER_TAIL + 1) == FULL_PER_TAIL)
    block = rest // (FULL_PER_TAIL + 1)
    full = tl.where(
        rest < 0, pid - DOUBLE_TAILS, early_full + block * FULL_PER_TAIL + rest % (FULL_PER_TAIL + 1),
    )
    tail = tl.where(pid < DOUBLE_TAILS, 2 * pid, 2 * DOUBLE_TAILS + block)
    count = tl.where(pid < DOUBLE_TAILS, 2, single_tail.to(tl.int32))
    return full, tail, count


@triton.jit
def _split_geglu_octets(value, BM: tl.constexpr, BN: tl.constexpr):
    blocks = value.reshape(BM, BN // 16, 2, 8).to(tl.uint32, bitcast=True)
    gate = tl.xor_sum(tl.where(tl.arange(0, 2)[None, None, :, None] == 0, blocks, 0), 2)
    up = tl.xor_sum(tl.where(tl.arange(0, 2)[None, None, :, None] == 1, blocks, 0), 2)
    return gate.reshape(BM, BN // 2).to(tl.float32, bitcast=True), up.reshape(BM, BN // 2).to(tl.float32, bitcast=True)


@triton.jit
def _geglu_5d_store(
    value, OUTPUT, S_OUT, row, col, M: tl.constexpr, N: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, MMA: tl.constexpr,
    S_OUT_ROWS: tl.constexpr, GLOBAL_SCALE: tl.constexpr, PACK_SCALES: tl.constexpr,
    WARPS: tl.constexpr, factor=None, INTERLEAVE_STRIDE: tl.constexpr = 1, WN: tl.constexpr = 1,
):
    mr = tle.gpu.set_layout(tl.arange(0, BM), tle.gpu.SlicedEncoding(1, MMA))
    nc = tle.gpu.set_layout(tl.arange(0, BN), tle.gpu.SlicedEncoding(0, MMA))
    rows = tl.broadcast_to(mr[:, None], (BM, BN))
    cols = tl.broadcast_to(nc[None, :], (BM, BN))
    if INTERLEAVE_STRIDE == 8:
        if WN > 1:
            rows = nvfp4_from_mma_warp_order(rows, BM, BN, WN)
        rr = tl.min(rows.reshape(BM, BN // 16, 2, 8), 2).reshape(BM, BN // 2)
        if WN > 1:
            cols = (cols // 8 % WN) * (BN // WN) + cols // (8 * WN) * 8 + cols % 8
            cols = nvfp4_from_mma_warp_order(cols, BM, BN, WN)
        even = tl.min((cols // 16 * 8 + cols % 8).reshape(BM, BN // 16, 2, 8), 2)
        cc = 2 * even.reshape(BM, BN // 2)
    else:
        rr, _ = tl.split(rows.reshape(BM, BN // 2, 2))
        cc, _ = tl.split(cols.reshape(BM, BN // 2, 2))
    if S_OUT_ROWS:
        store_nvfp4_5d_epilogue(
            value, OUTPUT, S_OUT, row, col, M, N, BM, BN // 2, MMA, S_OUT_ROWS,
            1.0 / GLOBAL_SCALE, PACK_SCALES, rr, cc // 2, WARPS, factor,
        )
    else:
        rr += row
        cc = col + cc // 2
        tl.store(OUTPUT + rr * N + cc, value, (rr < M) & (cc < N))


@triton.jit
def _geglu_5d_tile(
    A, AS, B, BS, OUTPUT, S_OUT, agate, aup, row, col,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    WM: tl.constexpr, WN: tl.constexpr, STAGES: tl.constexpr,
    S_ROWS_A: tl.constexpr, S_ROWS_B: tl.constexpr, S_OUT_ROWS: tl.constexpr,
    GLOBAL_SCALE: tl.constexpr, EVICT: tl.constexpr,
    PACK_SCALES: tl.constexpr, EVEN_M: tl.constexpr, FOLD_HALF: tl.constexpr,
    FAST_GELU: tl.constexpr, INTERLEAVE_STRIDE: tl.constexpr, PACKED_GELU: tl.constexpr,
    NORM_IN, NORM_TILES: tl.constexpr, NORM_EPSILON: tl.constexpr,
):
    acc = tl.zeros((BM, BN), tl.float32)
    if INTERLEAVE_STRIDE == 8 and WN == 1 and K % BK == 0:
        for i in tl.range(0, tl.cdiv(K, BK), num_stages=STAGES):
            a, sa = nvfp4_load_a_5d(A, AS, row, i, M, K, BM, BK, S_ROWS_A, EVEN_M)
            b, sb = nvfp4_load_b_5d(B, BS, col, i, 2 * N, K, BN, BK, S_ROWS_B, False, EVICT)
            a0, a1 = tl.split(a.reshape(BM, 2, BK // 4).trans(0, 2, 1))
            b0, b1 = tl.split(b.reshape(2, BK // 4, BN).trans(1, 2, 0))
            sa0, sa1 = tl.split(sa.reshape(BM, 2, BK // 32).trans(0, 2, 1))
            sb0, sb1 = tl.split(sb.reshape(BN, 2, BK // 32).trans(0, 2, 1))
            acc = tl.dot_scaled(a0, sa0, "e2m1", b0, sb0, "e2m1", acc)
            acc = tl.dot_scaled(a1, sa1, "e2m1", b1, sb1, "e2m1", acc)
    else:
        for i in tl.range(0, tl.cdiv(K, BK), num_stages=STAGES):
            a, sa = nvfp4_load_a_5d(A, AS, row, i, M, K, BM, BK, S_ROWS_A, EVEN_M)
            b, sb = nvfp4_load_b_5d(B, BS, col, i, 2 * N, K, BN, BK, S_ROWS_B, False, EVICT)
            if INTERLEAVE_STRIDE == 8 and WN > 1:
                b, sb = nvfp4_to_mma_warp_order(b, sb, BN, BK, WN)
            acc = tl.dot_scaled(a, sa, "e2m1", b, sb, "e2m1", acc)
    mma: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [WM, WN], [16, 8])
    if NORM_IN is not None:
        _, invrms = nvfp4_deferred_norm(NORM_IN, row, M, K, BM, mma, NORM_TILES, NORM_EPSILON, False)
        if PACKED_GELU:
            cols = tle.gpu.set_layout(tl.arange(0, BN), tle.gpu.SlicedEncoding(0, mma))
            if INTERLEAVE_STRIDE == 8 and WN > 1:
                cols = cols // 8 % WN * (BN // WN) + cols // (8 * WN) * 8 + cols % 8
            gate_scale = invrms * agate
            up_scale = invrms * aup
            scale = tl.where(
                cols[None, :] // INTERLEAVE_STRIDE % 2 == 0, gate_scale[:, None], up_scale[:, None],
            )
            acc = acc * scale
        else:
            acc = acc * invrms[:, None]
    if INTERLEAVE_STRIDE == 8:
        if WN > 1:
            acc = nvfp4_from_mma_warp_order(acc, BM, BN, WN)
        gate, up = _split_geglu_octets(acc, BM, BN)
    else:
        gate, up = tl.split(acc.reshape(BM, BN // 2, 2))
    factor = None
    if PACKED_GELU:
        if NORM_IN is not None:
            value = nvfp4_packed_gelu(gate) * up.to(tl.float16)
        else:
            value = nvfp4_packed_gelu(gate * agate) * (up * aup).to(tl.float16)
    elif FAST_GELU:
        scaled_gate = gate * agate
        value = (scaled_gate * nvfp4_fast_gelu_factor(scaled_gate)) * up
        if S_OUT_ROWS:
            factor = 0.5 * aup
        else:
            value *= 0.5 * aup
    elif FOLD_HALF:
        scaled_gate = gate * agate
        value = (scaled_gate * _nvfp4_gelu_factor(scaled_gate)) * (up * (0.5 * aup))
    else:
        value = nvfp4_gelu(gate * agate) * (up * aup)
    if not (FAST_GELU or PACKED_GELU):
        value = value.to(tl.bfloat16)
    if INTERLEAVE_STRIDE == 8 and S_OUT_ROWS and BN // (2 * WN) >= 32:
        store_nvfp4_5d_register_epilogue(
            value, OUTPUT, S_OUT, row, col // 2, M, N, BM, BN // 2, S_OUT_ROWS,
            1.0 / GLOBAL_SCALE, WM, WN, factor, HALF_QUANTIZE=PACKED_GELU,
        )
    else:
        _geglu_5d_store(
            value, OUTPUT, S_OUT, row, col // 2, M, N, BM, BN, mma, S_OUT_ROWS,
            GLOBAL_SCALE, PACK_SCALES, WM * WN, factor, INTERLEAVE_STRIDE, WN,
        )


@triton.jit
def nvfp4_geglu_5d(
    A, AS, AG, B, BS, GG, UG, OUTPUT,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    WM: tl.constexpr, WN: tl.constexpr, STAGES: tl.constexpr,
    GROUP_M: tl.constexpr, MULTIPLIER: tl.constexpr, TASK=None, S_OUT=None,
    S_ROWS_A: tl.constexpr = 0, S_ROWS_B: tl.constexpr = 128,
    S_OUT_ROWS: tl.constexpr = 0, GLOBAL_SCALE: tl.constexpr = 1.0,
    TAIL32: tl.constexpr = True, EVICT: tl.constexpr = "",
    PACK_SCALES: tl.constexpr = False, PDL: tl.constexpr = False, TAIL16: tl.constexpr = False,
    MERGE_TAIL: tl.constexpr = False, FOLD_HALF: tl.constexpr = False,
    FAST_GELU: tl.constexpr = False, M_PER_CTA: tl.constexpr = 1,
    INTERLEAVE_STRIDE: tl.constexpr = 1, REGISTER_TAIL: tl.constexpr = False,
    REGISTER_TAIL_TILES: tl.constexpr = 1, REGISTER_DOUBLE_TAILS: tl.constexpr = 0,
    PACKED_GELU: tl.constexpr = False, NORM_IN=None,
    NORM_TILES: tl.constexpr = 0, NORM_EPSILON: tl.constexpr = 0.0,
):
    """5D-scale interleaved Gate+Up NVFP4 GeGLU with optional direct NVFP4 register epilogue."""
    if PDL:
        pdl.launch_dependents()
        pdl.wait()
    pid = tl.program_id(0) if TASK is None else TASK
    if INTERLEAVE_STRIDE == 8 and max(M * N, M * K, 2 * N * K) < 2**31:
        pid = pid.to(tl.int32)
    tail_m: tl.constexpr = 16 if TAIL16 else 32
    split_tail: tl.constexpr = (TAIL32 or TAIL16) and M % BM != 0 and tail_m >= M % BM
    tl.static_assert(not MERGE_TAIL or (split_tail and M >= BM))
    tl.static_assert(M_PER_CTA == 1 or (MERGE_TAIL and GROUP_M == 0))
    tiles_m: tl.constexpr = M // BM if MERGE_TAIL else triton.cdiv(M, BM)
    tiles_n: tl.constexpr = triton.cdiv(2 * N, BN)
    pm, pn = nvfp4_tile_coordinates(pid, triton.cdiv(tiles_m, M_PER_CTA), tiles_n, GROUP_M)
    ag = tl.load(AG)
    agate = nvfp4_alpha(ag, tl.load(GG), MULTIPLIER)
    aup = nvfp4_alpha(ag, tl.load(UG), MULTIPLIER)
    tail_bn: tl.constexpr = 128 * WM * WN
    tail_span: tl.constexpr = tail_bn * REGISTER_TAIL_TILES
    if REGISTER_TAIL and split_tail and TAIL16 and M >= BM and tail_bn % BN == 0 and (2 * N) % tail_span == 0:
        tl.static_assert(not MERGE_TAIL and M_PER_CTA == 1 and INTERLEAVE_STRIDE == 8 and GROUP_M == 0)
        main_m: tl.constexpr = M // BM
        group_n: tl.constexpr = tail_span // BN
        per_group: tl.constexpr = main_m * group_n + 1
        if REGISTER_DOUBLE_TAILS:
            tl.static_assert(REGISTER_TAIL_TILES == 1 and 2 * N // tail_bn >= 2 * REGISTER_DOUBLE_TAILS)
            full, tail, count = _mixed_register_tail(pid, per_group - 1, REGISTER_DOUBLE_TAILS)
            if count == 0:
                gm = full % main_m
                gn = full // main_m
                _geglu_5d_tile(
                    A, AS, B, BS, OUTPUT, S_OUT, agate, aup, gm * BM, gn * BN, M, N, K,
                    BM, BN, BK, WM, WN, STAGES, S_ROWS_A, S_ROWS_B, S_OUT_ROWS, GLOBAL_SCALE,
                    EVICT, PACK_SCALES, True, FOLD_HALF, FAST_GELU, INTERLEAVE_STRIDE, PACKED_GELU,
                    NORM_IN, NORM_TILES, NORM_EPSILON,
                )
            else:
                for tile_n in tl.range(tail, tail + count, num_stages=1):
                    _geglu_5d_tile(
                        A, AS, B, BS, OUTPUT, S_OUT, agate, aup, main_m * BM, tile_n * tail_bn, M, N, K,
                        16, tail_bn, BK // 2, 1, WM * WN, STAGES, S_ROWS_A, S_ROWS_B, S_OUT_ROWS,
                        GLOBAL_SCALE, EVICT, PACK_SCALES, False, FOLD_HALF, FAST_GELU,
                        INTERLEAVE_STRIDE, PACKED_GELU, NORM_IN, NORM_TILES, NORM_EPSILON,
                    )
            return
        local = pid % per_group
        tn = pid // per_group
        full = local - 1 if REGISTER_TAIL_TILES > 1 else local
        if full >= 0 and full < per_group - 1:
            gm = full % main_m
            gn = tn * group_n + full // main_m
            _geglu_5d_tile(
                A, AS, B, BS, OUTPUT, S_OUT, agate, aup, gm * BM, gn * BN, M, N, K,
                BM, BN, BK, WM, WN, STAGES, S_ROWS_A, S_ROWS_B, S_OUT_ROWS, GLOBAL_SCALE,
                EVICT, PACK_SCALES, True, FOLD_HALF, FAST_GELU, INTERLEAVE_STRIDE, PACKED_GELU,
                NORM_IN, NORM_TILES, NORM_EPSILON,
            )
        else:
            for tile_n in tl.static_range(REGISTER_TAIL_TILES):
                col = tn * tail_span + tile_n * tail_bn
                _geglu_5d_tile(
                    A, AS, B, BS, OUTPUT, S_OUT, agate, aup, main_m * BM, col, M, N, K,
                    16, tail_bn, BK // 2, 1, WM * WN, STAGES, S_ROWS_A, S_ROWS_B, S_OUT_ROWS,
                    GLOBAL_SCALE, EVICT, PACK_SCALES, False, FOLD_HALF, FAST_GELU,
                    INTERLEAVE_STRIDE, PACKED_GELU, NORM_IN, NORM_TILES, NORM_EPSILON,
                )
        return
    if M_PER_CTA > 1:
        for tile_m in tl.range(pm * M_PER_CTA, tl.minimum((pm + 1) * M_PER_CTA, tiles_m), num_stages=1):
            _geglu_5d_tile(
                A, AS, B, BS, OUTPUT, S_OUT, agate, aup, tile_m * BM, pn * BN, M, N, K,
                BM, BN, BK, WM, WN, STAGES, S_ROWS_A, S_ROWS_B, S_OUT_ROWS, GLOBAL_SCALE,
                EVICT, PACK_SCALES, True, FOLD_HALF, FAST_GELU, INTERLEAVE_STRIDE, PACKED_GELU,
                NORM_IN, NORM_TILES, NORM_EPSILON,
            )
    elif not split_tail or MERGE_TAIL or pm < tiles_m - 1:
        _geglu_5d_tile(
            A, AS, B, BS, OUTPUT, S_OUT, agate, aup, pm * BM, pn * BN, M, N, K,
            BM, BN, BK, WM, WN, STAGES, S_ROWS_A, S_ROWS_B, S_OUT_ROWS, GLOBAL_SCALE,
            EVICT, PACK_SCALES, split_tail or M % BM == 0, FOLD_HALF, FAST_GELU,
            INTERLEAVE_STRIDE, PACKED_GELU, NORM_IN, NORM_TILES, NORM_EPSILON,
        )
    if split_tail and pm == triton.cdiv(tiles_m, M_PER_CTA) - 1:
        tail_stages: tl.constexpr = STAGES if TAIL16 else 2
        _geglu_5d_tile(
            A, AS, B, BS, OUTPUT, S_OUT, agate, aup, (M // BM) * BM, pn * BN, M, N, K,
            tail_m, BN, BK, 1, WM * WN, tail_stages, S_ROWS_A, S_ROWS_B, S_OUT_ROWS, GLOBAL_SCALE,
            EVICT, PACK_SCALES, False, FOLD_HALF, FAST_GELU, INTERLEAVE_STRIDE, PACKED_GELU,
            NORM_IN, NORM_TILES, NORM_EPSILON,
        )
