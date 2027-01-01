# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 Q6_K unpack + symmetric per-row INT8 Tensor Core GEMM for prefill."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _q6_k_decode_tile(weight, row, active, block, K: tl.constexpr, N: tl.constexpr, BK: tl.constexpr):
    quarter = block * (BK // 64) + tl.arange(0, BK // 64)
    live = active[:, None] & (quarter[None, :] < K // 64)
    base = weight + row[:, None].to(tl.int64) * (K // 256 * 210) + (quarter[None, :] // 4) * 210
    lane = tl.arange(0, 32)
    half = quarter // 2 % 2
    nibble = quarter % 2 * 4
    low0 = tl.load(base[:, :, None] + (half * 64)[None, :, None] + lane[None, None, :], live[:, :, None], 0)
    low1 = tl.load(base[:, :, None] + (half * 64)[None, :, None] + 32 + lane[None, None, :], live[:, :, None], 0)
    hi = tl.load(base[:, :, None] + 128 + (half * 32)[None, :, None] + lane[None, None, :], live[:, :, None], 0)
    hi = hi >> nibble[None, :, None]
    q0 = ((low0 >> nibble[None, :, None]) & 15) | ((hi & 3) << 4)
    q1 = ((low1 >> nibble[None, :, None]) & 15) | ((hi & 12) << 2)
    codes = tl.join(q0, q1).permute(0, 1, 3, 2).reshape(N, BK // 64, 4, 16)
    scale = tl.load(
        base[:, :, None] + 192 + ((quarter % 4) * 4)[None, :, None] + tl.arange(0, 4)[None, None, :],
        live[:, :, None],
        0,
    ).to(tl.int8)
    d_low = tl.load(base + 208, live, 0).to(tl.uint16)
    d_high = tl.load(base + 209, live, 0).to(tl.uint16)
    d = (d_low | (d_high << 8)).to(tl.float16, bitcast=True)
    mult = scale.to(tl.float32) * d[:, :, None].to(tl.float32)
    decoded = (codes.to(tl.int32) - 32).to(tl.float32) * mult[:, :, :, None]
    return decoded.reshape(N, BK)


@triton.jit
def _row_int8_buffers(scratch, rows, K: tl.constexpr):
    codes = scratch.to(tl.pointer_type(tl.int8))
    scales = (codes + tl.cast(rows, tl.int64) * K).to(tl.pointer_type(tl.float32))
    return codes, scales


@triton.jit
def _load_int8_source(
    value, source, active, block, x_stride,
    K: tl.constexpr, ROWS: tl.constexpr, BK: tl.constexpr, PACKED: tl.constexpr,
):
    if PACKED:
        return _q6_k_decode_tile(value, source, active, block, K, ROWS, BK)
    k = block * BK + tl.arange(0, BK)
    return tl.load(
        value + source[:, None].to(tl.int64) * x_stride + k[None, :],
        active[:, None] & (k[None, :] < K),
        0,
    ).to(tl.float32)


@triton.jit
def _quantize_row_tile(tile, amax):
    inv_scale = tl.where(amax > 0, 127.0 / amax, 0.0)
    return tl.inline_asm_elementwise(
        "cvt.rni.sat.s8.f32 $0, $1;",
        "=r,f",
        [tile * inv_scale[:, None]],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    ).to(tl.int8)


@triton.jit
def _store_row_int8(
    value, scratch, row, source, active, rows, x_stride,
    K: tl.constexpr, ROWS: tl.constexpr, PACKED: tl.constexpr,
):
    codes, scales = _row_int8_buffers(scratch, rows, K)
    bk: tl.constexpr = min(4096 if PACKED and K <= 4096 else 2048, triton.next_power_of_2(K))
    lane = tl.arange(0, bk)
    if bk < K:
        partial_max = tl.zeros((ROWS, bk), tl.float32)
        for block in tl.range(triton.cdiv(K, bk), loop_unroll_factor=1):
            tile = _load_int8_source(value, source, active, block, x_stride, K, ROWS, bk, PACKED)
            partial_max = tl.maximum(partial_max, tl.abs(tile), propagate_nan=tl.PropagateNan.NONE)
        amax = tl.max(partial_max, 1)
        for block in tl.range(triton.cdiv(K, bk), loop_unroll_factor=1):
            k = block * bk + lane
            tile = _load_int8_source(value, source, active, block, x_stride, K, ROWS, bk, PACKED)
            tl.store(
                codes + row[:, None].to(tl.int64) * K + k[None, :],
                _quantize_row_tile(tile, amax),
                active[:, None] & (k[None, :] < K),
            )
    else:
        tile = _load_int8_source(value, source, active, 0, x_stride, K, ROWS, bk, PACKED)
        amax = tl.max(tl.abs(tile), 1)
        tl.store(
            codes + row[:, None].to(tl.int64) * K + lane[None, :],
            _quantize_row_tile(tile, amax),
            active[:, None] & (lane[None, :] < K),
        )
    tl.store(scales + row, amax / 127.0, active)


@triton.jit
def q6_k_unpack(
    value, weight, dense_value, dense_weight, tokens, x_stride,
    N: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr = 8, CAST_BLOCK: tl.constexpr = 1024,
):
    """Unpack Q6_K weights and activations into INT8 (tokens >= 64) or BF16 (tokens < 64)."""
    tl.static_assert(K % 256 == 0)
    base_tid = tl.program_id(0) + tl.num_programs(0) * (tl.program_id(1) + tl.num_programs(1) * tl.program_id(2))
    stride = tl.num_programs(0) * tl.num_programs(1) * tl.num_programs(2)
    if tokens >= 64:
        row_batch: tl.constexpr = max(1, (ROWS * 256) // triton.next_power_of_2(K))
        packed_tasks: tl.constexpr = triton.cdiv(N, row_batch)
        token_batch: tl.constexpr = 4
        total_tasks = packed_tasks + tl.cdiv(tokens, token_batch)
        for task in tl.range(base_tid, total_tasks, stride):
            if task < packed_tasks:
                w_row = task * row_batch + tl.arange(0, row_batch)
                _store_row_int8(weight, dense_weight, w_row, w_row, w_row < N, N, K, K, row_batch, True)
            else:
                base_tok = (task - packed_tasks) * token_batch
                a_row = base_tok + tl.arange(0, token_batch)
                _store_row_int8(
                    value, dense_value, a_row, a_row, a_row < tokens, tokens, x_stride, K, token_batch, False,
                )
        return
    weight_tasks: tl.constexpr = triton.cdiv(N, ROWS) * (K // 256)
    total_tasks = weight_tasks + tl.cdiv(tokens * K, CAST_BLOCK)
    for task in tl.range(base_tid, total_tasks, stride):
        if task < weight_tasks:
            block = task % (K // 256)
            bf_row = task // (K // 256) * ROWS + tl.arange(0, ROWS)
            w = _q6_k_decode_tile(weight, bf_row, bf_row < N, block, K, ROWS, 256).to(tl.bfloat16)
            k = block * 256 + tl.arange(0, 256)
            tl.store(
                dense_weight.to(tl.pointer_type(tl.bfloat16)) + bf_row[:, None].to(tl.int64) * K + k[None, :],
                w,
                bf_row[:, None] < N,
            )
        else:
            i = (task - weight_tasks) * CAST_BLOCK + tl.arange(0, CAST_BLOCK)
            tok = i // K
            col = i % K
            live = tok < tokens
            x = tl.load(value + tok.to(tl.int64) * x_stride + col, live, 0)
            tl.store(dense_value.to(tl.pointer_type(tl.bfloat16)) + i, x.to(tl.bfloat16), live)


@triton.jit
def _store_split_2d(
    out0, st0, out1, st1, out2, st2, out3, st3,
    col0, m, n, val, mask,
    NUM_SPLITS: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr, S3: tl.constexpr,
    residual_ptr=None, residual_stride=0,
):
    m64 = m[:, None].to(tl.int64)
    if NUM_SPLITS == 1:
        if residual_ptr is not None:
            residual = tl.load(residual_ptr + m64 * residual_stride + n[None, :], mask, 0)
            val = val.to(tl.float32) + residual.to(tl.float32)
        tl.store(out0 + m64 * st0 + n[None, :], val, mask)
    elif NUM_SPLITS == 2:
        if col0 < S1:
            tl.store(out0 + m64 * st0 + n[None, :], val, mask)
        else:
            tl.store(out1 + m64 * st1 + (n - S1)[None, :], val, mask)
    elif NUM_SPLITS == 3:
        if col0 < S1:
            tl.store(out0 + m64 * st0 + n[None, :], val, mask)
        elif col0 < S2:
            tl.store(out1 + m64 * st1 + (n - S1)[None, :], val, mask)
        else:
            tl.store(out2 + m64 * st2 + (n - S2)[None, :], val, mask)
    else:
        if col0 < S1:
            tl.store(out0 + m64 * st0 + n[None, :], val, mask)
        elif col0 < S2:
            tl.store(out1 + m64 * st1 + (n - S1)[None, :], val, mask)
        elif col0 < S3:
            tl.store(out2 + m64 * st2 + (n - S2)[None, :], val, mask)
        else:
            tl.store(out3 + m64 * st3 + (n - S3)[None, :], val, mask)


@triton.jit
def q6_k_int8_mma(
    dense_value, dense_weight, output, tokens, out_stride,
    N: tl.constexpr, K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    STAGES: tl.constexpr, GROUP_M: tl.constexpr, OUT_DTYPE: tl.constexpr,
    PAIRED_SWIGLU: tl.constexpr = False, GATE_FIRST: tl.constexpr = True,
    NUM_SPLITS: tl.constexpr = 1, S1: tl.constexpr = 0, S2: tl.constexpr = 0, S3: tl.constexpr = 0,
    out1=None, st1=0, out2=None, st2=0, out3=None, st3=0,
    residual_ptr=None, residual_stride=0,
):
    """Per-row INT8 Tensor Core GEMM (tokens >= 64) with spill-free BF16 fallback (< 64)."""
    tl.static_assert(BLOCK_K % 64 == 0 and K % BLOCK_K == 0)
    tiles_n: tl.constexpr = triton.cdiv(N, BLOCK_N)
    w_rows: tl.constexpr = 2 * N if PAIRED_SWIGLU else N
    tiles_m = tl.cdiv(tokens, BLOCK_M)
    total_tasks = tiles_m * tiles_n
    group_size: tl.constexpr = 8 if w_rows >= 9216 else GROUP_M
    base_tid = tl.program_id(0) + tl.num_programs(0) * (tl.program_id(1) + tl.num_programs(1) * tl.program_id(2))
    stride = tl.num_programs(0) * tl.num_programs(1) * tl.num_programs(2)
    for task in tl.range(base_tid, total_tasks, stride):
        group = task // (group_size * tiles_n)
        first_m = group * group_size
        group_m = tl.minimum(tiles_m - first_m, group_size)
        in_group = task % (group_size * tiles_n)
        tile_m = first_m + in_group % group_m
        tile_n = in_group // group_m
        col0 = tile_n * BLOCK_N
        m = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
        n = col0 + tl.arange(0, BLOCK_N)
        if tokens >= 64:
            a, a_scale = _row_int8_buffers(dense_value, tokens, K)
            b, b_scale = _row_int8_buffers(dense_weight, w_rows, K)
            cap_128: tl.constexpr = PAIRED_SWIGLU or (BLOCK_M == 128 and BLOCK_N == 128)
            bk_i8: tl.constexpr = 128 if cap_128 and BLOCK_K > 128 else BLOCK_K
            acc_i32 = tl.zeros((BLOCK_M, BLOCK_N), tl.int32)
            acc_up = tl.zeros((BLOCK_M, BLOCK_N), tl.int32) if PAIRED_SWIGLU else None
            for block in tl.range(K // bk_i8, num_stages=2 if PAIRED_SWIGLU else 3):
                k = block * bk_i8 + tl.arange(0, bk_i8)
                x = tl.load(a + m[:, None].to(tl.int64) * K + k[None, :], m[:, None] < tokens, 0)
                w = tl.load(b + n[:, None].to(tl.int64) * K + k[None, :], n[:, None] < N, 0)
                acc_i32 = tl.dot(x, tl.trans(w), acc_i32, out_dtype=tl.int32)
                if PAIRED_SWIGLU:
                    w2 = tl.load(b + (n + N)[:, None].to(tl.int64) * K + k[None, :], n[:, None] < N, 0)
                    acc_up = tl.dot(x, tl.trans(w2), acc_up, out_dtype=tl.int32)
            sa = tl.load(a_scale + m, m < tokens, 0)
            sb = tl.load(b_scale + n, n < N, 0)
            result = acc_i32.to(tl.float32) * sa[:, None] * sb[None, :]
            if PAIRED_SWIGLU:
                sb2 = tl.load(b_scale + (n + N), n < N, 0)
                res2 = acc_up.to(tl.float32) * sa[:, None] * sb2[None, :]
                g = result if GATE_FIRST else res2
                u = res2 if GATE_FIRST else result
                result = (g * tl.sigmoid(g)) * u
            _store_split_2d(
                output, out_stride, out1, st1, out2, st2, out3, st3,
                col0, m, n, result.to(OUT_DTYPE), (m[:, None] < tokens) & (n[None, :] < N),
                NUM_SPLITS, S1, S2, S3, residual_ptr, residual_stride,
            )
        elif BLOCK_M == 128 and BLOCK_N == 128 and not PAIRED_SWIGLU:
            val_bf16 = dense_value.to(tl.pointer_type(tl.bfloat16))
            wt_bf16 = dense_weight.to(tl.pointer_type(tl.bfloat16))
            for half in range(2):
                row_start = tile_m * BLOCK_M + half * 64
                if row_start < tokens:
                    mh = row_start + tl.arange(0, 64)
                    acc_h = tl.zeros((64, 128), tl.float32)
                    for block in tl.range(K // 64, num_stages=1):
                        k = block * 64 + tl.arange(0, 64)
                        x = tl.load(val_bf16 + mh[:, None].to(tl.int64) * K + k[None, :], mh[:, None] < tokens, 0)
                        w = tl.trans(tl.load(wt_bf16 + n[:, None].to(tl.int64) * K + k[None, :], n[:, None] < N, 0))
                        acc_h = tl.dot(x, w, acc_h)
                    _store_split_2d(
                        output, out_stride, out1, st1, out2, st2, out3, st3,
                        col0, mh, n, acc_h.to(OUT_DTYPE), (mh[:, None] < tokens) & (n[None, :] < N),
                        NUM_SPLITS, S1, S2, S3, residual_ptr, residual_stride,
                    )
        else:
            val_bf16 = dense_value.to(tl.pointer_type(tl.bfloat16))
            wt_bf16 = dense_weight.to(tl.pointer_type(tl.bfloat16))
            acc_f32 = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
            acc_up_f = tl.zeros((BLOCK_M, BLOCK_N), tl.float32) if PAIRED_SWIGLU else None
            for block in tl.range(K // BLOCK_K, num_stages=STAGES):
                k = block * BLOCK_K + tl.arange(0, BLOCK_K)
                x = tl.load(val_bf16 + m[:, None].to(tl.int64) * K + k[None, :], m[:, None] < tokens, 0)
                w = tl.trans(tl.load(wt_bf16 + n[:, None].to(tl.int64) * K + k[None, :], n[:, None] < N, 0))
                acc_f32 = tl.dot(x, w, acc_f32)
                if PAIRED_SWIGLU:
                    w2 = tl.trans(
                        tl.load(wt_bf16 + (n + N)[:, None].to(tl.int64) * K + k[None, :], n[:, None] < N, 0)
                    )
                    acc_up_f = tl.dot(x, w2, acc_up_f)
            if PAIRED_SWIGLU:
                g = acc_f32 if GATE_FIRST else acc_up_f
                u = acc_up_f if GATE_FIRST else acc_f32
                acc_f32 = (g * tl.sigmoid(g)) * u
            _store_split_2d(
                output, out_stride, out1, st1, out2, st2, out3, st3,
                col0, m, n, acc_f32.to(OUT_DTYPE), (m[:, None] < tokens) & (n[None, :] < N),
                NUM_SPLITS, S1, S2, S3, residual_ptr, residual_stride,
            )
