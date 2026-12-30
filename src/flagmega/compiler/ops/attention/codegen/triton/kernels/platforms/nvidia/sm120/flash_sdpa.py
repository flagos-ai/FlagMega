# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 async cp.async + double-buffered BF16 FlashAttention-2 kernels."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl


@triton.jit
def _flash_copy(
    base, smem, rows, d, seq_len, HK: tl.constexpr, D: tl.constexpr, BN: tl.constexpr,
    EVEN_L: tl.constexpr, USE_CG: tl.constexpr,
):
    ptr = base + rows[:, None] * (HK * D) + d[None, :]
    if USE_CG:
        if EVEN_L:
            tle.gpu.copy(ptr, smem, [BN, D], is_async=True, cache_modifier=".cg")
        else:
            tle.gpu.copy(ptr, smem, [BN, D], mask=rows[:, None] < seq_len, is_async=True, cache_modifier=".cg")
    elif EVEN_L:
        tle.gpu.copy(ptr, smem, [BN, D], is_async=True, cache_modifier=".ca")
    else:
        tle.gpu.copy(ptr, smem, [BN, D], mask=rows[:, None] < seq_len, is_async=True, cache_modifier=".ca")
    tle.gpu.async_commit_group()


@triton.jit
def _flash_scores(q, k_smem, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, MMA: tl.constexpr):
    scores = tle.gpu.set_layout(tl.zeros((BM, BN), tl.float32), MMA)
    if D == 256:
        for i in tl.static_range(4):
            q_part = tle.gpu.set_layout(
                q.subslice(i * 64, 64, dim=1).load(),
                tle.gpu.DotOperandEncoding(0, MMA, 2),
            )
            k_part = k_smem.subslice(i * 64, 64, dim=1).load()
            scores = tl.dot(q_part, tl.trans(k_part), scores)
    else:
        scores = tl.dot(q, tl.trans(k_smem.load()), scores)
    return scores


@triton.jit
def _flash_scale_acc(acc, alpha, D: tl.constexpr):
    if D == 256:
        scaled = ()
        for i in tl.static_range(4):
            scaled += (acc[i] * alpha[:, None],)
        return scaled
    else:
        return acc * alpha[:, None]


@triton.jit
def _flash_update_acc(p_in, v_smem, acc, D: tl.constexpr):
    if D == 256:
        updated = ()
        for i in tl.static_range(4):
            v_part = v_smem.subslice(i * 64, 64, dim=1).load()
            updated += (tl.dot(p_in, v_part, acc[i]),)
        return updated
    else:
        return tl.dot(p_in, v_smem.load(), acc)


@triton.jit
def _flash_phase(
    K, V, q, q_block, row, m, denom, acc, k_smem, v_smem, p_smem,
    seq_len, HK: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    CAUSAL: tl.constexpr, SCALE: tl.constexpr, MMA: tl.constexpr, KV: tl.constexpr,
    EVEN_L: tl.constexpr, USE_CG: tl.constexpr, EARLY_K: tl.constexpr,
    STAGES: tl.constexpr, HOIST_ACC_SCALE: tl.constexpr = True,
    CAUSAL_OFFSET=0,
):
    d = tle.gpu.set_layout(tl.arange(0, D), tle.gpu.SlicedEncoding(0, KV))
    col = tl.arange(0, BN)
    kv_col = tle.gpu.set_layout(col, tle.gpu.SlicedEncoding(1, KV))
    end = tl.minimum(seq_len, CAUSAL_OFFSET + (q_block + 1) * BM) if CAUSAL else seq_len
    n_tiles = tl.cdiv(end, BN)
    if n_tiles <= 0:
        return m, denom, acc
    _flash_copy(K, k_smem, kv_col, d, seq_len, HK, D, BN, EVEN_L, USE_CG)
    for tile in tl.range(n_tiles, num_stages=STAGES):
        _flash_copy(V, v_smem, tile * BN + kv_col, d, seq_len, HK, D, BN, EVEN_L, USE_CG)
        tle.gpu.async_wait_group(1)
        tl.debug_barrier()
        scores = _flash_scores(q, k_smem, D, BM, BN, MMA)
        if EARLY_K:
            tl.debug_barrier()
            if tile + 1 < n_tiles:
                _flash_copy(K, k_smem, (tile + 1) * BN + kv_col, d, seq_len, HK, D, BN, EVEN_L, USE_CG)
        if CAUSAL or not EVEN_L:
            t = tile * BN + tle.gpu.set_layout(col, tle.gpu.SlicedEncoding(0, MMA))
            if CAUSAL:
                valid = (t[None, :] <= CAUSAL_OFFSET + row[:, None]) & (t[None, :] < seq_len)
                scores = tl.where(valid, scores, -float("inf"))
            else:
                scores = tl.where(t[None, :] < seq_len, scores, -float("inf"))
        new_m = tl.maximum(m, tl.max(scores, 1))
        safe_m = tl.where(new_m == -float("inf"), 0.0, new_m)
        alpha = tl.where(m == -float("inf"), 0.0, tl.math.exp2((m - safe_m) * SCALE))
        m_scaled = safe_m * SCALE
        p = tl.math.exp2(tl.fma(scores, SCALE, -m_scaled[:, None]))
        denom = denom * alpha + tl.sum(p, 1)
        p_smem.store(p.to(tl.bfloat16))
        if HOIST_ACC_SCALE:
            acc = _flash_scale_acc(acc, alpha, D)
        else:
            p_in = p_smem.load()
        if not EARLY_K:
            tl.debug_barrier()
            if tile + 1 < n_tiles:
                _flash_copy(K, k_smem, (tile + 1) * BN + kv_col, d, seq_len, HK, D, BN, EVEN_L, USE_CG)
        if tile + 1 < n_tiles:
            tle.gpu.async_wait_group(1)
        else:
            tle.gpu.async_wait_group(0)
        tl.debug_barrier()
        if HOIST_ACC_SCALE:
            p_in = p_smem.load()
            acc = _flash_update_acc(p_in, v_smem, acc, D)
        else:
            acc = _flash_update_acc(p_in, v_smem, _flash_scale_acc(acc, alpha, D), D)
        tl.debug_barrier()
        m = new_m
    return m, denom, acc


@triton.jit
def _flash_db_step(
    K, V, q, m, denom, acc, k_cur, v_cur, v_other, p_smem,
    tile, kv_col, d, seq_len, HK: tl.constexpr, D: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, SCALE: tl.constexpr,
    MMA: tl.constexpr, EVEN_L: tl.constexpr, USE_CG: tl.constexpr,
    HAS_NEXT: tl.constexpr, HAS_NEXT2: tl.constexpr,
):
    tle.gpu.async_wait_group(2 if HAS_NEXT else 1)
    tl.debug_barrier()
    qk_acc = tle.gpu.set_layout(tl.zeros((BM, BN), tl.float32), MMA)
    scores = tl.dot(q, tl.trans(k_cur.load()), qk_acc)
    if HAS_NEXT:
        _flash_copy(V, v_other, (tile + 1) * BN + kv_col, d, seq_len, HK, D, BN, EVEN_L, USE_CG)
    if not HAS_NEXT and not EVEN_L:
        col = tle.gpu.set_layout(tl.arange(0, BN), tle.gpu.SlicedEncoding(0, MMA))
        scores = tl.where(tile * BN + col[None, :] < seq_len, scores, -float("inf"))
    new_m = tl.maximum(m, tl.max(scores, 1))
    alpha = tl.math.exp2((m - new_m) * SCALE)
    p = tl.math.exp2(tl.fma(scores, SCALE, -(new_m * SCALE)[:, None]))
    denom = denom * alpha + tl.sum(p, 1)
    p_smem.store(p.to(tl.bfloat16))
    acc = acc * alpha[:, None]
    tle.gpu.async_wait_group(2 if HAS_NEXT else 0)
    tl.debug_barrier()
    acc = tl.dot(p_smem.load(), v_cur.load(), acc)
    if HAS_NEXT2:
        _flash_copy(K, k_cur, (tile + 2) * BN + kv_col, d, seq_len, HK, D, BN, EVEN_L, USE_CG)
    return new_m, denom, acc


@triton.jit
def _flash_phase_db(
    K, V, q, m, denom, acc, k0, k1, v0, v1, p_smem,
    L: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    SCALE: tl.constexpr, MMA: tl.constexpr, KV: tl.constexpr,
    EVEN_L: tl.constexpr, USE_CG: tl.constexpr,
):
    d = tle.gpu.set_layout(tl.arange(0, D), tle.gpu.SlicedEncoding(0, KV))
    kv_col = tle.gpu.set_layout(tl.arange(0, BN), tle.gpu.SlicedEncoding(1, KV))
    n_tiles: tl.constexpr = (L + BN - 1) // BN
    _flash_copy(K, k0, kv_col, d, L, HK, D, BN, EVEN_L, USE_CG)
    _flash_copy(V, v0, kv_col, d, L, HK, D, BN, EVEN_L, USE_CG)
    if n_tiles > 1:
        _flash_copy(K, k1, BN + kv_col, d, L, HK, D, BN, EVEN_L, USE_CG)
    main_pairs: tl.constexpr = (n_tiles - 2) // 2 if n_tiles >= 4 else 0
    for pair in tl.range(main_pairs, num_stages=1):
        m, denom, acc = _flash_db_step(
            K, V, q, m, denom, acc, k0, v0, v1, p_smem, pair * 2, kv_col, d,
            L, HK, D, BM, BN, SCALE, MMA, EVEN_L, USE_CG, True, True,
        )
        m, denom, acc = _flash_db_step(
            K, V, q, m, denom, acc, k1, v1, v0, p_smem, pair * 2 + 1, kv_col, d,
            L, HK, D, BM, BN, SCALE, MMA, EVEN_L, USE_CG, True, True,
        )
    rem_start: tl.constexpr = main_pairs * 2
    rem: tl.constexpr = n_tiles - rem_start
    m, denom, acc = _flash_db_step(
        K, V, q, m, denom, acc, k0, v0, v1, p_smem, rem_start, kv_col, d,
        L, HK, D, BM, BN, SCALE, MMA, EVEN_L, USE_CG, rem > 1, rem > 2,
    )
    if rem > 1:
        m, denom, acc = _flash_db_step(
            K, V, q, m, denom, acc, k1, v1, v0, p_smem, rem_start + 1, kv_col, d,
            L, HK, D, BM, BN, SCALE, MMA, EVEN_L, USE_CG, rem > 2, False,
        )
    if rem > 2:
        m, denom, acc = _flash_db_step(
            K, V, q, m, denom, acc, k0, v0, v1, p_smem, rem_start + 2, kv_col, d,
            L, HK, D, BM, BN, SCALE, MMA, EVEN_L, USE_CG, False, False,
        )
    tl.debug_barrier()
    return m, denom, acc


@triton.jit
def flash_sdpa_sm120(
    Q, PK, PV, K, V, OUT,
    LQ: tl.constexpr, LP: tl.constexpr, LK: tl.constexpr,
    HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr,
    HAS_PREFIX: tl.constexpr, CAUSAL: tl.constexpr,
    SCALE_VAL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    WM: tl.constexpr, WN: tl.constexpr, STAGES: tl.constexpr,
    EVEN_Q: tl.constexpr, EVEN_K: tl.constexpr,
    DOUBLE_BUFFER: tl.constexpr,
    USE_CG: tl.constexpr = False,
    EARLY_K: tl.constexpr = False,
):
    """SM120 BF16 FlashAttention-2 with async cp.async staging and optional double-buffering."""
    tiles_q: tl.constexpr = (LQ + BM - 1) // BM
    mma_layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [WM, WN], [16, 8])
    kv_tpw_c: tl.constexpr = D // 8
    kv_block: tl.constexpr = tle.gpu.BlockEncoding([1, 8], [32 // kv_tpw_c, kv_tpw_c], [WM * WN, 1], [1, 0])
    kv_max_phase: tl.constexpr = 4 if D == 256 else D // 16
    kv_layout: tl.constexpr = tle.gpu.swizzled_shared_layout(
        8, 1, kv_max_phase, [1, 0], 1, [1, 1], [1, 1], [1, 0],
    )
    p_per_phase: tl.constexpr = 64 // BN if BN < 64 else 1
    p_max_phase: tl.constexpr = BN // 8 if BN < 64 else 8
    p_layout: tl.constexpr = tle.gpu.swizzled_shared_layout(
        8, p_per_phase, p_max_phase, [1, 0], 1, [1, 1], [1, 1], [1, 0],
    )
    scale: tl.constexpr = SCALE_VAL * 1.4426950408889634

    task = tl.program_id(0)
    head = (task // tiles_q).to(tl.int32)
    q_block = (task % tiles_q).to(tl.int32)
    q_offset = head.to(tl.int64) * D
    kv_offset = (head // (HQ // HK)).to(tl.int64) * D
    row_raw = q_block * BM + tl.arange(0, BM)
    qr = tle.gpu.set_layout(row_raw, tle.gpu.SlicedEncoding(1, kv_block))
    qd = tle.gpu.set_layout(tl.arange(0, D), tle.gpu.SlicedEncoding(0, kv_block))
    q_ptr = Q + q_offset + qr[:, None] * (HQ * D) + qd[None, :]
    q_tile = tl.load(q_ptr) if EVEN_Q else tl.load(q_ptr, qr[:, None] < LQ, 0)
    q_smem = tle.gpu.alloc((BM, D), tl.bfloat16, layout=kv_layout)
    q_smem.store(q_tile)
    if D == 256:  # noqa: SIM108
        q = q_smem
    else:
        q = tle.gpu.set_layout(q_smem.load(), tle.gpu.DotOperandEncoding(0, mma_layout, 2))
    tl.debug_barrier()

    m = tle.gpu.set_layout(tl.full((BM,), -float("inf"), tl.float32), tle.gpu.SlicedEncoding(1, mma_layout))
    denom = tle.gpu.set_layout(tl.zeros((BM,), tl.float32), tle.gpu.SlicedEncoding(1, mma_layout))
    if D == 256:
        acc = (
            tle.gpu.set_layout(tl.zeros((BM, 64), tl.float32), mma_layout),
            tle.gpu.set_layout(tl.zeros((BM, 64), tl.float32), mma_layout),
            tle.gpu.set_layout(tl.zeros((BM, 64), tl.float32), mma_layout),
            tle.gpu.set_layout(tl.zeros((BM, 64), tl.float32), mma_layout),
        )
    else:
        acc = tle.gpu.set_layout(tl.zeros((BM, D), tl.float32), mma_layout)
    if DOUBLE_BUFFER and D != 256:
        k0 = tle.gpu.alloc((BN, D), tl.bfloat16, layout=kv_layout)
        k1 = tle.gpu.alloc((BN, D), tl.bfloat16, layout=kv_layout)
        v0 = tle.gpu.alloc((BN, D), tl.bfloat16, layout=kv_layout)
        v1 = tle.gpu.alloc((BN, D), tl.bfloat16, layout=kv_layout)
        p_smem = tle.gpu.alloc((BM, BN), tl.bfloat16, layout=p_layout)
        if HAS_PREFIX and LP > 0:
            m, denom, acc = _flash_phase_db(
                PK + kv_offset, PV + kv_offset, q, m, denom, acc, k0, k1, v0, v1, p_smem,
                LP, HK, D, BM, BN, scale, mma_layout, kv_block, LP % BN == 0, USE_CG,
            )
        m, denom, acc = _flash_phase_db(
            K + kv_offset, V + kv_offset, q, m, denom, acc, k0, k1, v0, v1, p_smem,
            LK, HK, D, BM, BN, scale, mma_layout, kv_block, EVEN_K, USE_CG,
        )
    else:
        row = tle.gpu.set_layout(row_raw, tle.gpu.SlicedEncoding(1, mma_layout))
        k_smem = q_smem if (BM == BN and D != 256) else tle.gpu.alloc((BN, D), tl.bfloat16, layout=kv_layout)
        v_smem = tle.gpu.alloc((BN, D), tl.bfloat16, layout=kv_layout)
        p_smem = tle.gpu.alloc((BM, BN), tl.bfloat16, layout=p_layout)
        if HAS_PREFIX and LP > 0:
            m, denom, acc = _flash_phase(
                PK + kv_offset, PV + kv_offset, q, q_block, row, m, denom, acc,
                k_smem, v_smem, p_smem, LP, HK, D, BM, BN, False, scale, mma_layout, kv_block,
                LP % BN == 0, USE_CG, EARLY_K, STAGES, True, 0,
            )
        m, denom, acc = _flash_phase(
            K + kv_offset, V + kv_offset, q, q_block, row, m, denom, acc,
            k_smem, v_smem, p_smem, LK, HK, D, BM, BN, CAUSAL, scale, mma_layout, kv_block,
            EVEN_K, USE_CG, EARLY_K, STAGES, True, LK - LQ if CAUSAL else 0,
        )
    out_task = tl.program_id(0)
    out_head = (out_task // tiles_q).to(tl.int32)
    out_q_block = (out_task % tiles_q).to(tl.int32)
    out_row = tle.gpu.set_layout(out_q_block * BM + tl.arange(0, BM), tle.gpu.SlicedEncoding(1, mma_layout))
    inv_l = tl.where(denom > 0.0, 1.0 / denom, 0.0)
    if D == 256:
        do_base = tle.gpu.set_layout(tl.arange(0, 64), tle.gpu.SlicedEncoding(0, mma_layout))
        out_base = OUT + out_head.to(tl.int64) * D + out_row[:, None] * (HQ * D)
        for i in tl.static_range(4):
            out_part = (acc[i] * inv_l[:, None]).to(tl.bfloat16)
            if EVEN_Q:
                tl.store(out_base + (i * 64 + do_base[None, :]), out_part)
            else:
                tl.store(out_base + (i * 64 + do_base[None, :]), out_part, out_row[:, None] < LQ)
    else:
        do = tle.gpu.set_layout(tl.arange(0, D), tle.gpu.SlicedEncoding(0, mma_layout))
        out_ptr = OUT + out_head.to(tl.int64) * D + out_row[:, None] * (HQ * D) + do[None, :]
        output = (acc * inv_l[:, None]).to(tl.bfloat16)
        if EVEN_Q:
            tl.store(out_ptr, output)
        else:
            tl.store(out_ptr, output, out_row[:, None] < LQ)
