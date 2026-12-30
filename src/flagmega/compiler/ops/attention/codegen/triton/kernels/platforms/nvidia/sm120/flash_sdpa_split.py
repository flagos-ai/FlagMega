# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 split-head-dim (64 < D < 128) async cp.async double-buffered BF16 FlashAttention-2."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl


@triton.jit
def _split_copy(
    base, lo, hi, tile, cols0, cols1,
    KV0: tl.constexpr, KV1: tl.constexpr, L: tl.constexpr, HK: tl.constexpr,
    D: tl.constexpr, D_REM: tl.constexpr, D_HI: tl.constexpr, BN: tl.constexpr,
    EVEN_L: tl.constexpr,
):
    rows = tile * BN + tl.arange(0, BN)
    rows0 = tle.gpu.set_layout(rows, tle.gpu.SlicedEncoding(1, KV0))
    rows1 = tle.gpu.set_layout(rows, tle.gpu.SlicedEncoding(1, KV1))
    ptr0 = base + rows0[:, None] * (HK * D) + cols0[None, :]
    ptr1 = base + rows1[:, None] * (HK * D) + (64 + cols1[None, :])
    if EVEN_L:
        tle.gpu.copy(ptr0, lo, [BN, 64], is_async=True, cache_modifier=".ca")
        tle.gpu.copy(ptr1, hi, [BN, D_HI], mask=cols1[None, :] < D_REM, is_async=True, cache_modifier=".ca")
    else:
        tle.gpu.copy(ptr0, lo, [BN, 64], mask=rows0[:, None] < L, is_async=True, cache_modifier=".ca")
        tle.gpu.copy(
            ptr1, hi, [BN, D_HI],
            mask=(rows1[:, None] < L) & (cols1[None, :] < D_REM),
            is_async=True, cache_modifier=".ca",
        )
    tle.gpu.async_commit_group()


@triton.jit
def _split_step(
    K, V, q0, q1, row, m, denom, acc0, acc1, k0, k1, v0, v1, vn0, vn1, p_smem,
    tile, cols0, cols1, HAS_NEXT, HAS_NEXT2,
    L: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, D_REM: tl.constexpr, D_HI: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, CAUSAL: tl.constexpr, SCALE: tl.constexpr,
    MMA: tl.constexpr, KV0: tl.constexpr, KV1: tl.constexpr,
    EVEN_L: tl.constexpr, DB: tl.constexpr, CAUSAL_OFFSET=0,
):
    if DB:
        if HAS_NEXT:
            tle.gpu.async_wait_group(2)
        else:
            tle.gpu.async_wait_group(1)
    else:
        _split_copy(V, v0, v1, tile, cols0, cols1, KV0, KV1, L, HK, D, D_REM, D_HI, BN, EVEN_L)
        tle.gpu.async_wait_group(1)
    tl.debug_barrier()
    qk_acc = tle.gpu.set_layout(tl.zeros((BM, BN), tl.float32), MMA)
    scores = tl.dot(q0, tl.trans(k0.load()), qk_acc)
    scores = tl.dot(q1, tl.trans(k1.load()), scores)
    if DB:
        if HAS_NEXT:
            _split_copy(V, vn0, vn1, tile + 1, cols0, cols1, KV0, KV1, L, HK, D, D_REM, D_HI, BN, EVEN_L)
    else:
        tl.debug_barrier()
        if HAS_NEXT:
            _split_copy(K, k0, k1, tile + 1, cols0, cols1, KV0, KV1, L, HK, D, D_REM, D_HI, BN, EVEN_L)
    if CAUSAL or not EVEN_L:
        col = tle.gpu.set_layout(tl.arange(0, BN), tle.gpu.SlicedEncoding(0, MMA))
        t = tile * BN + col[None, :]
        if CAUSAL:
            valid = (t <= CAUSAL_OFFSET + row[:, None]) & (t < L)
            scores = tl.where(valid, scores, -float("inf"))
        else:
            scores = tl.where(t < L, scores, -float("inf"))
    new_m = tl.maximum(m, tl.max(scores, 1))
    safe_m = tl.where(new_m == -float("inf"), 0.0, new_m)
    alpha = tl.where(m == -float("inf"), 0.0, tl.math.exp2((m - safe_m) * SCALE))
    p = tl.math.exp2(tl.fma(scores, SCALE, -(safe_m * SCALE)[:, None]))
    denom = denom * alpha + tl.sum(p, 1)
    p_smem.store(p.to(tl.bfloat16))
    acc0 = acc0 * alpha[:, None]
    acc1 = acc1 * alpha[:, None]
    if HAS_NEXT:
        if DB:
            tle.gpu.async_wait_group(2)
        else:
            tle.gpu.async_wait_group(1)
    else:
        tle.gpu.async_wait_group(0)
    tl.debug_barrier()
    p_in = p_smem.load()
    acc0 = tl.dot(p_in, v0.load(), acc0)
    acc1 = tl.dot(p_in, v1.load(), acc1)
    if DB and HAS_NEXT2:
        _split_copy(K, k0, k1, tile + 2, cols0, cols1, KV0, KV1, L, HK, D, D_REM, D_HI, BN, EVEN_L)
    tl.debug_barrier()
    return new_m, denom, acc0, acc1


@triton.jit
def flash_sdpa_split_sm120(
    Q, K, V, OUT,
    LQ: tl.constexpr, LK: tl.constexpr, HQ: tl.constexpr, HK: tl.constexpr,
    D: tl.constexpr, D_HI: tl.constexpr, CAUSAL: tl.constexpr,
    SCALE_VAL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, WM: tl.constexpr,
    EVEN_Q: tl.constexpr, EVEN_K: tl.constexpr, DB: tl.constexpr = True,
):
    """Split 64 + D_HI async FlashAttention-2 for non-power-of-two head dimensions (64 < D < 128)."""
    D_REM: tl.constexpr = D - 64
    tiles_q: tl.constexpr = (LQ + BM - 1) // BM
    task = tl.program_id(0)
    head = (task // tiles_q).to(tl.int32)
    q_block = (task % tiles_q).to(tl.int32)
    q_offset = head.to(tl.int64) * D
    kv_offset = (head // (HQ // HK)).to(tl.int64) * D
    K = K + kv_offset
    V = V + kv_offset

    mma_layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [WM, 1], [16, 8])
    kv0_block: tl.constexpr = tle.gpu.BlockEncoding([1, 8], [4, 8], [WM, 1], [1, 0])
    hi_tpw_c: tl.constexpr = D_HI // 8
    kv1_block: tl.constexpr = tle.gpu.BlockEncoding([1, 8], [32 // hi_tpw_c, hi_tpw_c], [WM, 1], [1, 0])
    kv0_layout: tl.constexpr = tle.gpu.swizzled_shared_layout(8, 1, 4, [1, 0], 1, [1, 1], [1, 1], [1, 0])
    kv1_layout: tl.constexpr = tle.gpu.swizzled_shared_layout(
        8, 64 // D_HI, D_HI // 8, [1, 0], 1, [1, 1], [1, 1], [1, 0],
    )
    p_per_phase: tl.constexpr = 64 // BN if BN < 64 else 1
    p_max_phase: tl.constexpr = BN // 8 if BN < 64 else 8
    p_layout: tl.constexpr = tle.gpu.swizzled_shared_layout(
        8, p_per_phase, p_max_phase, [1, 0], 1, [1, 1], [1, 1], [1, 0],
    )
    scale: tl.constexpr = SCALE_VAL * 1.4426950408889634

    row_raw = q_block * BM + tl.arange(0, BM)
    row0 = tle.gpu.set_layout(row_raw, tle.gpu.SlicedEncoding(1, kv0_block))
    row1 = tle.gpu.set_layout(row_raw, tle.gpu.SlicedEncoding(1, kv1_block))
    cols0 = tle.gpu.set_layout(tl.arange(0, 64), tle.gpu.SlicedEncoding(0, kv0_block))
    cols1 = tle.gpu.set_layout(tl.arange(0, D_HI), tle.gpu.SlicedEncoding(0, kv1_block))
    q0_ptr = Q + q_offset + row0[:, None] * (HQ * D) + cols0[None, :]
    q1_ptr = Q + q_offset + row1[:, None] * (HQ * D) + (64 + cols1[None, :])
    q0_smem = tle.gpu.alloc((BM, 64), tl.bfloat16, layout=kv0_layout)
    q1_smem = tle.gpu.alloc((BM, D_HI), tl.bfloat16, layout=kv1_layout)
    if EVEN_Q:
        q0_smem.store(tl.load(q0_ptr))
        q1_smem.store(tl.load(q1_ptr, cols1[None, :] < D_REM, 0))
    else:
        q0_smem.store(tl.load(q0_ptr, row0[:, None] < LQ, 0))
        q1_smem.store(tl.load(q1_ptr, (row1[:, None] < LQ) & (cols1[None, :] < D_REM), 0))
    q0 = tle.gpu.set_layout(q0_smem.load(), tle.gpu.DotOperandEncoding(0, mma_layout, 2))
    q1 = tle.gpu.set_layout(q1_smem.load(), tle.gpu.DotOperandEncoding(0, mma_layout, 2))
    tl.debug_barrier()

    row = tle.gpu.set_layout(row_raw, tle.gpu.SlicedEncoding(1, mma_layout))
    m = tle.gpu.set_layout(tl.full((BM,), -float("inf"), tl.float32), tle.gpu.SlicedEncoding(1, mma_layout))
    denom = tle.gpu.set_layout(tl.zeros((BM,), tl.float32), tle.gpu.SlicedEncoding(1, mma_layout))
    acc0 = tle.gpu.set_layout(tl.zeros((BM, 64), tl.float32), mma_layout)
    acc1 = tle.gpu.set_layout(tl.zeros((BM, D_HI), tl.float32), mma_layout)

    k0 = tle.gpu.alloc((BN, 64), tl.bfloat16, layout=kv0_layout)
    k1 = tle.gpu.alloc((BN, D_HI), tl.bfloat16, layout=kv1_layout)
    v0 = tle.gpu.alloc((BN, 64), tl.bfloat16, layout=kv0_layout)
    v1 = tle.gpu.alloc((BN, D_HI), tl.bfloat16, layout=kv1_layout)
    p_smem = tle.gpu.alloc((BM, BN), tl.bfloat16, layout=p_layout)
    end = tl.minimum(LK, (LK - LQ) + (q_block + 1) * BM) if CAUSAL else LK
    n_tiles = tl.cdiv(end, BN)
    causal_off = LK - LQ if CAUSAL else 0
    if n_tiles > 0:
        _split_copy(K, k0, k1, 0, cols0, cols1, kv0_block, kv1_block, LK, HK, D, D_REM, D_HI, BN, EVEN_K)
        if DB and not CAUSAL:
            kn0 = tle.gpu.alloc((BN, 64), tl.bfloat16, layout=kv0_layout)
            kn1 = tle.gpu.alloc((BN, D_HI), tl.bfloat16, layout=kv1_layout)
            vn0 = tle.gpu.alloc((BN, 64), tl.bfloat16, layout=kv0_layout)
            vn1 = tle.gpu.alloc((BN, D_HI), tl.bfloat16, layout=kv1_layout)
            _split_copy(V, v0, v1, 0, cols0, cols1, kv0_block, kv1_block, LK, HK, D, D_REM, D_HI, BN, EVEN_K)
            if n_tiles > 1:
                _split_copy(K, kn0, kn1, 1, cols0, cols1, kv0_block, kv1_block, LK, HK, D, D_REM, D_HI, BN, EVEN_K)
            for pair in tl.range(n_tiles // 2, num_stages=1):
                tile = pair * 2
                m, denom, acc0, acc1 = _split_step(
                    K, V, q0, q1, row, m, denom, acc0, acc1, k0, k1, v0, v1, vn0, vn1, p_smem,
                    tile, cols0, cols1, tile + 1 < n_tiles, tile + 2 < n_tiles,
                    LK, HK, D, D_REM, D_HI, BM, BN, False, scale, mma_layout, kv0_block, kv1_block, EVEN_K, True, 0,
                )
                m, denom, acc0, acc1 = _split_step(
                    K, V, q0, q1, row, m, denom, acc0, acc1, kn0, kn1, vn0, vn1, v0, v1, p_smem,
                    tile + 1, cols0, cols1, tile + 2 < n_tiles, tile + 3 < n_tiles,
                    LK, HK, D, D_REM, D_HI, BM, BN, False, scale, mma_layout, kv0_block, kv1_block, EVEN_K, True, 0,
                )
            if n_tiles % 2:
                m, denom, acc0, acc1 = _split_step(
                    K, V, q0, q1, row, m, denom, acc0, acc1, k0, k1, v0, v1, vn0, vn1, p_smem,
                    n_tiles - 1, cols0, cols1, False, False,
                    LK, HK, D, D_REM, D_HI, BM, BN, False, scale, mma_layout, kv0_block, kv1_block, EVEN_K, True, 0,
                )
        else:
            for tile in tl.range(n_tiles, num_stages=1):
                m, denom, acc0, acc1 = _split_step(
                    K, V, q0, q1, row, m, denom, acc0, acc1, k0, k1, v0, v1, v0, v1, p_smem,
                    tile, cols0, cols1, tile + 1 < n_tiles, False,
                    LK, HK, D, D_REM, D_HI, BM, BN, CAUSAL, scale, mma_layout, kv0_block, kv1_block,
                    EVEN_K, False, causal_off,
                )

    inv_l = tl.where(denom > 0.0, 1.0 / denom, 0.0)
    out0 = (acc0 * inv_l[:, None]).to(tl.bfloat16)
    out1 = (acc1 * inv_l[:, None]).to(tl.bfloat16)
    d0 = tle.gpu.set_layout(tl.arange(0, 64), tle.gpu.SlicedEncoding(0, mma_layout))
    d1 = tle.gpu.set_layout(tl.arange(0, D_HI), tle.gpu.SlicedEncoding(0, mma_layout))
    out_base = OUT + q_offset + row[:, None] * (HQ * D)
    if EVEN_Q:
        tl.store(out_base + d0[None, :], out0)
        tl.store(out_base + (64 + d1[None, :]), out1, d1[None, :] < D_REM)
    else:
        tl.store(out_base + d0[None, :], out0, row[:, None] < LQ)
        tl.store(out_base + (64 + d1[None, :]), out1, (row[:, None] < LQ) & (d1[None, :] < D_REM))
