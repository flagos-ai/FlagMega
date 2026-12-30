# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Generalized SM120 NVFP4-5D matmul with bias, GELU, residual, register epilogue, and Split-K."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.sm120 import pdl
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm120.nvfp4_5d import (
    nvfp4_alpha,
    nvfp4_apply_deferred_layernorm,
    nvfp4_fast_gelu_factor,
    nvfp4_gelu,
    nvfp4_load_a_5d,
    nvfp4_load_b_5d,
    nvfp4_packed_gelu,
    nvfp4_tile_amax,
    nvfp4_tile_coordinates,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm120.nvfp4_5d_epilogue import (
    nvfp4_from_mma_warp_order,
    nvfp4_to_mma_warp_order,
    store_nvfp4_5d_epilogue,
    store_nvfp4_5d_register_epilogue,
)


@triton.jit
def _store_coalesced(
    value, OUTPUT, row, col, M: tl.constexpr, N: tl.constexpr, BM: tl.constexpr,
    BN: tl.constexpr, MMA: tl.constexpr, WARPS: tl.constexpr, EVEN_M: tl.constexpr,
    RESIDUAL=None, SWIZZLE: tl.constexpr = False, EXACT_RESIDUAL: tl.constexpr = False,
):
    mr = tle.gpu.set_layout(tl.arange(0, BM), tle.gpu.SlicedEncoding(1, MMA))
    nc = tle.gpu.set_layout(tl.arange(0, BN), tle.gpu.SlicedEncoding(0, MMA))
    storage: tl.constexpr = OUTPUT.dtype.element_ty
    if SWIZZLE:
        shared_layout: tl.constexpr = tle.gpu.swizzled_shared_layout(
            8, 1, 8, [1, 0], 2, [1, 1], [1, 1], [1, 0],
        )
        shared = tle.gpu.alloc((BM, BN), storage, layout=shared_layout)
    else:
        shared = tle.gpu.alloc((BM, BN), storage, nv_mma_shared_layout=False)
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 8], [2, 16], [WARPS, 1], [1, 0])
    lr = tle.gpu.set_layout(tl.arange(0, BM), tle.gpu.SlicedEncoding(1, layout))
    lc = tle.gpu.set_layout(tl.arange(0, BN), tle.gpu.SlicedEncoding(0, layout))
    offset = (row + lr[:, None]) * N + col + lc[None, :]
    mask = None if EVEN_M and N % BN == 0 else (row + lr[:, None] < M) & (col + lc[None, :] < N)
    native = tle.gpu.local_ptr(shared, (mr[:, None], nc[None, :]), shape=(BM, BN))
    contiguous = tle.gpu.local_ptr(shared, (lr[:, None], lc[None, :]), shape=(BM, BN))
    if EXACT_RESIDUAL:
        residual = tl.load(RESIDUAL + offset, mask, None if mask is None else 0)
        tl.store(contiguous, residual)
        tl.debug_barrier()
        value += tl.load(native).to(tl.float32)
        tl.debug_barrier()
    tl.store(native, value.to(storage))
    tl.debug_barrier()
    projected = tl.load(contiguous)
    if RESIDUAL is not None and not EXACT_RESIDUAL:
        residual = tl.load(RESIDUAL + offset, mask, None if mask is None else 0).to(tl.float32)
        projected = (projected.to(tl.float32) + residual).to(storage)
    tl.store(OUTPUT + offset, projected, mask)


@triton.jit
def _store_deferred_norm(
    value, RESIDUAL, R, WEIGHT, STATS, Q, S, mo, no, row, col,
    M: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    WM: tl.constexpr, WN: tl.constexpr, S_ROWS: tl.constexpr, GLOBAL_SCALE: tl.constexpr,
    EVEN_M: tl.constexpr, CENTER: tl.constexpr, WEIGHT_OFFSET: tl.constexpr,
    REGISTER: tl.constexpr,
):
    rows = tl.broadcast_to(mo[:, None], (BM, BN))
    cols = tl.broadcast_to(no[None, :], (BM, BN))
    if REGISTER and WN > 1:
        value = nvfp4_from_mma_warp_order(value, BM, BN, WN)
        rows = nvfp4_from_mma_warp_order(rows, BM, BN, WN)
        cols = nvfp4_from_mma_warp_order(cols, BM, BN, WN)
    offset = rows * N + cols
    mask = None if EVEN_M else rows < M
    residual = tl.load(RESIDUAL + offset, mask, None if mask is None else 0).to(tl.float32)
    rounded = (value + residual).to(tl.bfloat16)
    tl.store(R + offset, rounded, mask)
    if not REGISTER:
        mma: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [WM, WN], [16, 8])
        store_nvfp4_5d_epilogue(
            rounded, Q, S, row, col, M, N, BM, BN, mma,
            S_ROWS, 1.0 / GLOBAL_SCALE, True, WARPS=WM * WN, norm_weight=WEIGHT,
            norm_stats=STATS, NORM_CENTER=CENTER, NORM_WEIGHT_OFFSET=WEIGHT_OFFSET,
        )
        return
    stats = rounded.to(tl.float32)
    fields: tl.constexpr = 2 if CENTER else 1
    stat_row = tl.min(rows, 1)
    stat_offset = (stat_row * (N // BN) + col // BN) * fields
    if CENTER:
        tl.store(STATS + stat_offset, tl.sum(stats, 1), stat_row < M)
    tl.store(STATS + stat_offset + fields - 1, tl.sum(stats * stats, 1), stat_row < M)
    weight = tl.load(WEIGHT + cols).to(tl.float32) + WEIGHT_OFFSET
    weighted = stats * weight
    store_nvfp4_5d_register_epilogue(
        weighted, Q, S, row, col, M, N, BM, BN, S_ROWS, 1.0 / GLOBAL_SCALE, WM, WN,
    )


@triton.jit
def _matmul_5d_tile(
    A, AS, B, BS, OUTPUT, S_OUT, BIAS, RESIDUAL, alpha, row, col,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    WM: tl.constexpr, WN: tl.constexpr, STAGES: tl.constexpr, SWIZZLED: tl.constexpr,
    S_ROWS_A: tl.constexpr, S_ROWS_B: tl.constexpr, S_OUT_ROWS: tl.constexpr,
    GLOBAL_SCALE: tl.constexpr, APPLY_GELU_TANH: tl.constexpr, EVICT: tl.constexpr,
    PACK_SCALES: tl.constexpr, EVEN_M: tl.constexpr, REDUCE_AMAX: tl.constexpr,
    COALESCED_RESIDUAL: tl.constexpr, REGISTER_EPILOGUE: tl.constexpr,
    PACKED_GELU: tl.constexpr, norm_in, NORM_TILES: tl.constexpr,
    NORM_EPSILON: tl.constexpr, norm_out, NORM_CENTER: tl.constexpr,
    NORM_WEIGHT_OFFSET: tl.constexpr, REGISTER_NORM_EPILOGUE: tl.constexpr,
):
    res_out, norm_weight, norm_stats = norm_out
    register_columns: tl.constexpr = (
        REGISTER_EPILOGUE or (norm_stats is not None and REGISTER_NORM_EPILOGUE)
    ) and WN > 1
    mma: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [WM, WN], [16, 8])
    acc = tl.zeros((BM, BN), tl.float32)
    for i in tl.range(0, triton.cdiv(K, BK), num_stages=STAGES):
        a, sa = nvfp4_load_a_5d(A, AS, row, i, M, K, BM, BK, S_ROWS_A, EVEN_M)
        b, sb = nvfp4_load_b_5d(B, BS, col, i, N, K, BN, BK, S_ROWS_B, SWIZZLED, EVICT)
        if register_columns:
            b, sb = nvfp4_to_mma_warp_order(b, sb, BN, BK, WN)
        acc = tl.dot_scaled(a, sa, "e2m1", b, sb, "e2m1", acc)
    mo = row + tle.gpu.set_layout(tl.arange(0, BM), tle.gpu.SlicedEncoding(1, mma))
    no = col + tle.gpu.set_layout(tl.arange(0, BN), tle.gpu.SlicedEncoding(0, mma))
    if register_columns:
        nc = no - col
        no = col + (nc // 8 % WN) * (BN // WN) + nc // (8 * WN) * 8 + nc % 8
    offset = mo[:, None] * N + no[None, :]
    mask = None if EVEN_M and N % BN == 0 and not REDUCE_AMAX else (mo[:, None] < M) & (no[None, :] < N)
    value = acc * alpha
    norm_in_stats, norm_gamma, norm_shift = norm_in
    if norm_in_stats is not None:
        value = nvfp4_apply_deferred_layernorm(
            value, norm_in_stats, norm_gamma, norm_shift, row, no, M, N, K, BM, mma, NORM_TILES, NORM_EPSILON,
        )
    if BIAS is not None:
        if not (RESIDUAL is not None or APPLY_GELU_TANH or REDUCE_AMAX):
            value = value.to(tl.bfloat16).to(tl.float32)
        value += tl.load(BIAS + no, no < N, 0).to(tl.float32)[None, :]
    if REGISTER_EPILOGUE:
        tl.static_assert(S_OUT_ROWS and APPLY_GELU_TANH and RESIDUAL is None and not REDUCE_AMAX)
        value = nvfp4_packed_gelu(value) if PACKED_GELU else (0.5 * value) * nvfp4_fast_gelu_factor(value)
        if WN > 1:
            value = nvfp4_from_mma_warp_order(value, BM, BN, WN)
        store_nvfp4_5d_register_epilogue(
            value, OUTPUT, S_OUT, row, col, M, N, BM, BN, S_OUT_ROWS, 1.0 / GLOBAL_SCALE, WM, WN,
        )
        return 0.0
    if APPLY_GELU_TANH:
        value = nvfp4_gelu(value)
    if norm_stats is not None:
        tl.static_assert(RESIDUAL is not None and S_OUT_ROWS and N % BN == 0)
        _store_deferred_norm(
            value, RESIDUAL, res_out, norm_weight, norm_stats, OUTPUT, S_OUT, mo, no, row, col,
            M, N, BM, BN, WM, WN, S_OUT_ROWS, GLOBAL_SCALE, EVEN_M, NORM_CENTER, NORM_WEIGHT_OFFSET,
            REGISTER_NORM_EPILOGUE,
        )
        return 0.0
    if COALESCED_RESIDUAL:
        tl.static_assert(RESIDUAL is not None and not S_OUT_ROWS and not REDUCE_AMAX)
        exact_residual: tl.constexpr = BK == 128
        _store_coalesced(
            value, OUTPUT, row, col, M, N, BM, BN, mma, WM * WN, EVEN_M, RESIDUAL,
            SWIZZLE=exact_residual, EXACT_RESIDUAL=exact_residual,
        )
        return 0.0
    if RESIDUAL is not None:
        value += tl.load(RESIDUAL + offset, mask, None if mask is None else 0).to(tl.float32)
    value = value.to(tl.bfloat16)
    if S_OUT_ROWS:
        store_nvfp4_5d_epilogue(
            value, OUTPUT, S_OUT, row, col, M, N, BM, BN, mma, S_OUT_ROWS,
            1.0 / GLOBAL_SCALE, PACK_SCALES, WARPS=WM * WN,
        )
    else:
        tl.store(OUTPUT + offset, value, mask)
    if REDUCE_AMAX:
        return nvfp4_tile_amax(value, mask)
    return 0.0


@triton.jit
def nvfp4_matmul_5d(
    A, AS, AG, B, BS, BG, OUTPUT,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    WM: tl.constexpr, WN: tl.constexpr, STAGES: tl.constexpr,
    GROUP_M: tl.constexpr, SWIZZLED: tl.constexpr, MULTIPLIER: tl.constexpr,
    TASK=None, BIAS=None, RESIDUAL=None, APPLY_GELU_TANH: tl.constexpr = False,
    S_OUT=None, S_ROWS_A: tl.constexpr = 0, S_ROWS_B: tl.constexpr = 128,
    S_OUT_ROWS: tl.constexpr = 0, GLOBAL_SCALE: tl.constexpr = 1.0,
    TAIL32: tl.constexpr = False, EVICT: tl.constexpr = "",
    PACK_SCALES: tl.constexpr = False, AMAX_OUT=None, PERSISTENT_CTAS: tl.constexpr = 0,
    PDL: tl.constexpr = False, TAIL16: tl.constexpr = False,
    MERGE_TAIL: tl.constexpr = False, COALESCED_RESIDUAL: tl.constexpr = False,
    REGISTER_EPILOGUE: tl.constexpr = False, PACKED_GELU: tl.constexpr = False,
    NORM_IN=None, NORM_GAMMA=None, NORM_SHIFT=None, NORM_TILES: tl.constexpr = 0,
    NORM_EPSILON: tl.constexpr = 0.0, RES_OUT=None, NORM_WEIGHT=None, NORM_OUT=None,
    NORM_CENTER: tl.constexpr = False, NORM_WEIGHT_OFFSET: tl.constexpr = 0.0,
    REGISTER_NORM_EPILOGUE: tl.constexpr = True,
):
    """5D-scale W4A4 NVFP4 matmul with optional bias, GELU, residual, and direct NVFP4 epilogue."""
    if PDL:
        pdl.wait()
        pdl.launch_dependents()
    tail_m: tl.constexpr = 16 if TAIL16 else 32
    pid = tl.program_id(0) if TASK is None else TASK
    if (REGISTER_EPILOGUE or NORM_OUT is not None) and max(M * N, M * K, N * K) < 2**31:
        pid = pid.to(tl.int32)
    split_tail: tl.constexpr = (TAIL32 or TAIL16) and M % BM != 0 and tail_m >= M % BM
    tl.static_assert(not MERGE_TAIL or (split_tail and M >= BM and not PERSISTENT_CTAS))
    tiles_m: tl.constexpr = M // BM if MERGE_TAIL else triton.cdiv(M, BM)
    tiles_n: tl.constexpr = triton.cdiv(N, BN)
    alpha = nvfp4_alpha(tl.load(AG), tl.load(BG), MULTIPLIER)
    if PERSISTENT_CTAS:
        maxval = 0.0
        for tile in tl.range(pid, tiles_m * tiles_n, PERSISTENT_CTAS, num_stages=1):
            pm, pn = nvfp4_tile_coordinates(tile, tiles_m, tiles_n, GROUP_M)
            tile_max = _matmul_5d_tile(
                A, AS, B, BS, OUTPUT, S_OUT, BIAS, RESIDUAL, alpha, pm * BM, pn * BN,
                M, N, K, BM, BN, BK, WM, WN, STAGES, SWIZZLED, S_ROWS_A, S_ROWS_B,
                S_OUT_ROWS, GLOBAL_SCALE, APPLY_GELU_TANH, EVICT, PACK_SCALES, False, True,
                COALESCED_RESIDUAL, REGISTER_EPILOGUE, PACKED_GELU,
                (NORM_IN, NORM_GAMMA, NORM_SHIFT), NORM_TILES, NORM_EPSILON,
                (RES_OUT, NORM_WEIGHT, NORM_OUT), NORM_CENTER, NORM_WEIGHT_OFFSET,
                REGISTER_NORM_EPILOGUE,
            )
            maxval = tl.maximum(tile_max, maxval)
        tl.store(AMAX_OUT + pid, maxval)
    else:
        pm, pn = nvfp4_tile_coordinates(pid, tiles_m, tiles_n, GROUP_M)
        if not split_tail or MERGE_TAIL or pm < tiles_m - 1:
            _matmul_5d_tile(
                A, AS, B, BS, OUTPUT, S_OUT, BIAS, RESIDUAL, alpha, pm * BM, pn * BN,
                M, N, K, BM, BN, BK, WM, WN, STAGES, SWIZZLED, S_ROWS_A, S_ROWS_B,
                S_OUT_ROWS, GLOBAL_SCALE, APPLY_GELU_TANH, EVICT, PACK_SCALES,
                split_tail or M % BM == 0, False, COALESCED_RESIDUAL, REGISTER_EPILOGUE, PACKED_GELU,
                (NORM_IN, NORM_GAMMA, NORM_SHIFT), NORM_TILES, NORM_EPSILON,
                (RES_OUT, NORM_WEIGHT, NORM_OUT), NORM_CENTER, NORM_WEIGHT_OFFSET,
                REGISTER_NORM_EPILOGUE,
            )
        if split_tail and pm == tiles_m - 1:
            _matmul_5d_tile(
                A, AS, B, BS, OUTPUT, S_OUT, BIAS, RESIDUAL, alpha, (M // BM) * BM, pn * BN,
                M, N, K, tail_m, BN, BK, 1, WM * WN, 2, SWIZZLED, S_ROWS_A, S_ROWS_B,
                S_OUT_ROWS, GLOBAL_SCALE, APPLY_GELU_TANH, EVICT, PACK_SCALES, False, False,
                COALESCED_RESIDUAL, REGISTER_EPILOGUE, PACKED_GELU,
                (NORM_IN, NORM_GAMMA, NORM_SHIFT), NORM_TILES, NORM_EPSILON,
                (RES_OUT, NORM_WEIGHT, NORM_OUT), NORM_CENTER, NORM_WEIGHT_OFFSET,
                REGISTER_NORM_EPILOGUE,
            )


@triton.jit
def _splitk_tile(
    A, AS, B, BS, OUTPUT, alpha, row, col, start, stop,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    WM: tl.constexpr, WN: tl.constexpr, STAGES: tl.constexpr,
    S_ROWS_A: tl.constexpr, S_ROWS_B: tl.constexpr, EVICT: tl.constexpr,
    EVEN_M: tl.constexpr, COALESCED_STORE: tl.constexpr,
):
    acc = tl.zeros((BM, BN), tl.float32)
    for i in tl.range(start, stop, num_stages=STAGES):
        a, sa = nvfp4_load_a_5d(A, AS, row, i, M, K, BM, BK, S_ROWS_A, EVEN_M)
        b, sb = nvfp4_load_b_5d(B, BS, col, i, N, K, BN, BK, S_ROWS_B, False, EVICT)
        acc = tl.dot_scaled(a, sa, "e2m1", b, sb, "e2m1", acc)
    mma: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [WM, WN], [16, 8])
    if alpha is not None:
        acc *= alpha
    if COALESCED_STORE:
        _store_coalesced(acc, OUTPUT, row, col, M, N, BM, BN, mma, WM * WN, EVEN_M, SWIZZLE=True)
        return
    mo = row + tle.gpu.set_layout(tl.arange(0, BM), tle.gpu.SlicedEncoding(1, mma))
    no = col + tle.gpu.set_layout(tl.arange(0, BN), tle.gpu.SlicedEncoding(0, mma))
    mask = None if EVEN_M and N % BN == 0 else (mo[:, None] < M) & (no[None, :] < N)
    tl.store(OUTPUT + mo[:, None] * N + no[None, :], acc, mask)


@triton.jit
def nvfp4_matmul_5d_splitk(
    A, AS, B, BS, PARTIAL,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    WM: tl.constexpr, WN: tl.constexpr, STAGES: tl.constexpr,
    SPLIT_K: tl.constexpr, S_ROWS_A: tl.constexpr, TASK=None,
    S_ROWS_B: tl.constexpr = 128, TAIL16: tl.constexpr = False,
    MERGE_TAIL: tl.constexpr = False, EVICT: tl.constexpr = "",
    AG=None, BG=None, PDL: tl.constexpr = False,
    REGISTER_TAIL_TILES: tl.constexpr = 0, UNSCALED_PARTIALS: tl.constexpr = False,
    COALESCED_STORE: tl.constexpr = False,
):
    """5D-scale Split-K W4A4 NVFP4 matmul emitting disjoint partial tiles."""
    steps: tl.constexpr = triton.cdiv(K, BK)
    split_tail: tl.constexpr = TAIL16 and M % BM != 0 and M % BM <= 16
    tl.static_assert(SPLIT_K > 1 and steps >= SPLIT_K)
    tl.static_assert(not MERGE_TAIL or (split_tail and M >= BM))
    tiles_m: tl.constexpr = M // BM if MERGE_TAIL else triton.cdiv(M, BM)
    tiles_n: tl.constexpr = triton.cdiv(N, BN)
    tail_bn: tl.constexpr = 128 * WM * WN
    tail_span: tl.constexpr = tail_bn * max(1, REGISTER_TAIL_TILES)
    wide_tail: tl.constexpr = (
        REGISTER_TAIL_TILES > 0 and split_tail and not MERGE_TAIL and M >= BM
        and tail_bn % BN == 0 and N % tail_span == 0
    )
    main_m: tl.constexpr = M // BM
    group_n: tl.constexpr = tail_span // BN
    per_group: tl.constexpr = main_m * group_n + 1
    tasks: tl.constexpr = N // tail_span * per_group if wide_tail else tiles_m * tiles_n
    task = tl.program_id(0) if TASK is None else TASK
    if max(M * K, N * K, SPLIT_K * M * N) < 2**31:
        task = task.to(tl.int32)
    part = task // tasks
    tile = task % tasks
    start = part * steps // SPLIT_K
    stop = (part + 1) * steps // SPLIT_K
    output = PARTIAL + part * (M * N)
    if PDL:
        pdl.launch_dependents()
        pdl.wait()
    alpha = None
    if PARTIAL.dtype.element_ty != tl.float32 and not UNSCALED_PARTIALS:
        tl.static_assert(PARTIAL.dtype.element_ty == tl.float16 or PARTIAL.dtype.element_ty == tl.bfloat16)
        alpha = nvfp4_alpha(tl.load(AG), tl.load(BG), True)
    if wide_tail:
        local = tile % per_group
        group = tile // per_group
        if local:
            full = local - 1
            row = full % main_m * BM
            col = (group * group_n + full // main_m) * BN
            _splitk_tile(
                A, AS, B, BS, output, alpha, row, col, start, stop, M, N, K,
                BM, BN, BK, WM, WN, STAGES, S_ROWS_A, S_ROWS_B, EVICT, True, COALESCED_STORE,
            )
        else:
            for tile_n in tl.static_range(REGISTER_TAIL_TILES):
                col = group * tail_span + tile_n * tail_bn
                _splitk_tile(
                    A, AS, B, BS, output, alpha, main_m * BM, col, start * 2, stop * 2, M, N, K,
                    16, tail_bn, BK // 2, 1, WM * WN, STAGES, S_ROWS_A, S_ROWS_B, EVICT, False,
                    COALESCED_STORE,
                )
        return
    pm, pn = nvfp4_tile_coordinates(tile, tiles_m, tiles_n, 0)
    if not split_tail or MERGE_TAIL or pm < tiles_m - 1:
        _splitk_tile(
            A, AS, B, BS, output, alpha, pm * BM, pn * BN, start, stop, M, N, K,
            BM, BN, BK, WM, WN, STAGES, S_ROWS_A, S_ROWS_B, EVICT, split_tail or M % BM == 0, COALESCED_STORE,
        )
    if split_tail and pm == tiles_m - 1:
        _splitk_tile(
            A, AS, B, BS, output, alpha, (M // BM) * BM, pn * BN, start, stop, M, N, K,
            16, BN, BK, 1, WM * WN, STAGES, S_ROWS_A, S_ROWS_B, EVICT, False, COALESCED_STORE,
        )
