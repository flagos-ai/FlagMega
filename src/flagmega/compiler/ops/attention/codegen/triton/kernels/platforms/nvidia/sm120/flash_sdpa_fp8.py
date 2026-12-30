# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 FP8-MMA FlashAttention-2 for wide head_dim=256 BF16 SDPA."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl


@triton.jit
def _load_bf16_to_fp8(
    X, row, d, D: tl.constexpr, H: tl.constexpr, OFFSET: tl.constexpr,
    LAYOUT: tl.constexpr, END: tl.constexpr, HALF_SCALE: tl.constexpr,
):
    rows = tle.gpu.set_layout(row, tle.gpu.SlicedEncoding(1, LAYOUT))
    ptr = X + rows[:, None] * (H * D) + (OFFSET + d[None, :])
    if END < 0:  # noqa: SIM108
        x = tl.load(ptr, cache_modifier=".ca")
    else:
        x = tl.load(ptr, rows[:, None] < END, 0, cache_modifier=".ca")
    if HALF_SCALE:
        return tl.inline_asm_elementwise(
            "{ .reg .b32 xy, f; mov.b32 f, 0x3f003f00; mul.bf16x2 xy, $1, f;"
            " cvt.rn.satfinite.e4m3x2.bf16x2 $0, xy; }",
            constraints="=h,r", args=[x], dtype=tl.float8e4nv, is_pure=True, pack=2,
        )
    else:
        return tl.inline_asm_elementwise(
            "cvt.rn.satfinite.e4m3x2.bf16x2 $0, $1;",
            constraints="=h,r", args=[x], dtype=tl.float8e4nv, is_pure=True, pack=2,
        )


@triton.jit
def _fp8_step_d256(
    K, V, q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3, p_smem, d,
    m, denom, a0, a1, a2, a3, start,
    HK: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    MMA: tl.constexpr, BLK: tl.constexpr, END: tl.constexpr,
    SCALE: tl.constexpr, FIRST: tl.constexpr,
):
    rows = start + tl.arange(0, BN)
    k0.store(_load_bf16_to_fp8(K, rows, d, 256, HK, 0, BLK, END, True))
    k1.store(_load_bf16_to_fp8(K, rows, d, 256, HK, 64, BLK, END, True))
    k2.store(_load_bf16_to_fp8(K, rows, d, 256, HK, 128, BLK, END, True))
    k3.store(_load_bf16_to_fp8(K, rows, d, 256, HK, 192, BLK, END, True))
    tl.debug_barrier()
    scores = tle.gpu.set_layout(tl.zeros((BM, BN), tl.float16), MMA)
    scores = tl.dot(q0, tl.trans(k0.load()), scores, out_dtype=tl.float16)
    scores = tl.dot(q1, tl.trans(k1.load()), scores, out_dtype=tl.float16)
    scores = tl.dot(q2, tl.trans(k2.load()), scores, out_dtype=tl.float16)
    scores = tl.dot(q3, tl.trans(k3.load()), scores, out_dtype=tl.float16)
    if END >= 0:
        col = tle.gpu.set_layout(tl.arange(0, BN), tle.gpu.SlicedEncoding(0, MMA))
        scores = tl.where(start + col[None, :] < END, scores, float("-inf"))
    tile_max = tl.max(scores, 1).to(tl.float32)
    if FIRST:
        next_m = tile_max
        alpha = tile_max * 0.0
    else:
        next_m = tl.maximum(m, tile_max)
        alpha = tl.math.exp2((m - next_m) * SCALE)
    scale_h = tle.gpu.set_layout(tl.full((BM, BN), SCALE, tl.float16), MMA)
    diff = scores - next_m.to(tl.float16)[:, None]
    p = tl.inline_asm_elementwise(
        "{ .reg .b32 x, four; mov.b32 four, 0x44004400;"
        " fma.rn.f16x2 x, $1, $2, four; ex2.approx.f16x2 $0, x; }",
        constraints="=r,r,r", args=[diff, scale_h], dtype=tl.float16, is_pure=True, pack=2,
    )
    tile_l = tl.sum(p, 1).to(tl.float32)
    denom = tile_l if FIRST else denom * alpha + tile_l
    p_smem.store(
        tl.inline_asm_elementwise(
            "cvt.rn.satfinite.e4m3x2.f16x2 $0, $1;",
            constraints="=h,r", args=[p], dtype=tl.float8e4nv, is_pure=True, pack=2,
        )
    )
    tl.debug_barrier()
    v0.store(_load_bf16_to_fp8(V, rows, d, 256, HK, 0, BLK, END, False))
    v1.store(_load_bf16_to_fp8(V, rows, d, 256, HK, 64, BLK, END, False))
    v2.store(_load_bf16_to_fp8(V, rows, d, 256, HK, 128, BLK, END, False))
    v3.store(_load_bf16_to_fp8(V, rows, d, 256, HK, 192, BLK, END, False))
    tl.debug_barrier()
    p_in = p_smem.load()
    if FIRST:
        a0 = tl.dot(p_in, v0.load(), out_dtype=tl.float16)
        a1 = tl.dot(p_in, v1.load(), out_dtype=tl.float16)
        a2 = tl.dot(p_in, v2.load(), out_dtype=tl.float16)
        a3 = tl.dot(p_in, v3.load(), out_dtype=tl.float16)
    else:
        ah = alpha.to(tl.float16)[:, None]
        a0 = tl.dot(p_in, v0.load(), a0 * ah, out_dtype=tl.float16)
        a1 = tl.dot(p_in, v1.load(), a1 * ah, out_dtype=tl.float16)
        a2 = tl.dot(p_in, v2.load(), a2 * ah, out_dtype=tl.float16)
        a3 = tl.dot(p_in, v3.load(), a3 * ah, out_dtype=tl.float16)
    tl.debug_barrier()
    return next_m, denom, a0, a1, a2, a3


@triton.jit
def flash_sdpa_fp8_d256_sm120(
    Q, K, V, OUT,
    LQ: tl.constexpr, LK: tl.constexpr, HQ: tl.constexpr, HK: tl.constexpr,
    SCALE_VAL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    WM: tl.constexpr, EVEN_Q: tl.constexpr,
):
    """FP8-MMA FlashAttention-2 for non-causal BF16 SDPA with head_dim=256."""
    tiles_q: tl.constexpr = (LQ + BM - 1) // BM
    task = tl.program_id(0)
    head = (task // tiles_q).to(tl.int32)
    q_block = (task % tiles_q).to(tl.int32)
    q_offset = head.to(tl.int64) * 256
    kv_offset = (head // (HQ // HK)).to(tl.int64) * 256
    K = K + kv_offset
    V = V + kv_offset

    mma: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [WM, 1], [16, 8])
    blk: tl.constexpr = tle.gpu.BlockEncoding([1, 8], [4, 8], [WM, 1], [1, 0])
    sh: tl.constexpr = tle.gpu.swizzled_shared_layout(16, 2, 4, [1, 0], 1, [1, 1], [1, 1], [1, 0])
    p_sh: tl.constexpr = tle.gpu.swizzled_shared_layout(
        16, 128 // BN, BN // 16, [1, 0], 1, [1, 1], [1, 1], [1, 0],
    )
    d = tle.gpu.set_layout(tl.arange(0, 64), tle.gpu.SlicedEncoding(0, blk))
    q_rows = q_block * BM + tl.arange(0, BM)
    q_end: tl.constexpr = -1 if EVEN_Q else LQ
    q_s = tle.gpu.alloc((BM, 64), tl.float8e4nv, layout=sh)
    q_s.store(_load_bf16_to_fp8(Q + q_offset, q_rows, d, 256, HQ, 0, blk, q_end, True))
    q0 = tle.gpu.set_layout(q_s.load(), tle.gpu.DotOperandEncoding(0, mma, 4))
    tl.debug_barrier()
    q_s.store(_load_bf16_to_fp8(Q + q_offset, q_rows, d, 256, HQ, 64, blk, q_end, True))
    q1 = tle.gpu.set_layout(q_s.load(), tle.gpu.DotOperandEncoding(0, mma, 4))
    tl.debug_barrier()
    q_s.store(_load_bf16_to_fp8(Q + q_offset, q_rows, d, 256, HQ, 128, blk, q_end, True))
    q2 = tle.gpu.set_layout(q_s.load(), tle.gpu.DotOperandEncoding(0, mma, 4))
    tl.debug_barrier()
    q_s.store(_load_bf16_to_fp8(Q + q_offset, q_rows, d, 256, HQ, 192, blk, q_end, True))
    q3 = tle.gpu.set_layout(q_s.load(), tle.gpu.DotOperandEncoding(0, mma, 4))
    tl.debug_barrier()

    # Reuse the 4 shared 64-col tiles for both K and V (only 16 KB + 4 KB p_smem = 20 KB total!).
    k0 = tle.gpu.alloc((BN, 64), tl.float8e4nv, layout=sh)
    k1 = tle.gpu.alloc((BN, 64), tl.float8e4nv, layout=sh)
    k2 = tle.gpu.alloc((BN, 64), tl.float8e4nv, layout=sh)
    k3 = tle.gpu.alloc((BN, 64), tl.float8e4nv, layout=sh)
    p_smem = tle.gpu.alloc((BM, BN), tl.float8e4nv, layout=p_sh)

    eff_scale: tl.constexpr = (SCALE_VAL * 4.0) * 1.4426950408889634
    m = tle.gpu.set_layout(tl.full((BM,), -float("inf"), tl.float32), tle.gpu.SlicedEncoding(1, mma))
    denom = tle.gpu.set_layout(tl.zeros((BM,), tl.float32), tle.gpu.SlicedEncoding(1, mma))
    a0 = tle.gpu.set_layout(tl.zeros((BM, 64), tl.float16), mma)
    a1 = tle.gpu.set_layout(tl.zeros((BM, 64), tl.float16), mma)
    a2 = tle.gpu.set_layout(tl.zeros((BM, 64), tl.float16), mma)
    a3 = tle.gpu.set_layout(tl.zeros((BM, 64), tl.float16), mma)

    n_full: tl.constexpr = LK // BN
    if n_full > 0:
        m, denom, a0, a1, a2, a3 = _fp8_step_d256(
            K, V, q0, q1, q2, q3, k0, k1, k2, k3, k0, k1, k2, k3, p_smem, d,
            m, denom, a0, a1, a2, a3, 0, HK, BM, BN, mma, blk, -1, eff_scale, True,
        )
        for tile in tl.range(1, n_full, num_stages=1):
            m, denom, a0, a1, a2, a3 = _fp8_step_d256(
                K, V, q0, q1, q2, q3, k0, k1, k2, k3, k0, k1, k2, k3, p_smem, d,
                m, denom, a0, a1, a2, a3, tile * BN, HK, BM, BN, mma, blk, -1, eff_scale, False,
            )
    if LK % BN != 0:
        m, denom, a0, a1, a2, a3 = _fp8_step_d256(
            K, V, q0, q1, q2, q3, k0, k1, k2, k3, k0, k1, k2, k3, p_smem, d,
            m, denom, a0, a1, a2, a3, n_full * BN, HK, BM, BN, mma, blk, LK, eff_scale, n_full == 0,
        )

    inv_l = tl.where(denom > 0.0, 1.0 / denom, 0.0)
    out_row = tle.gpu.set_layout(q_block * BM + tl.arange(0, BM), tle.gpu.SlicedEncoding(1, mma))
    do = tle.gpu.set_layout(tl.arange(0, 64), tle.gpu.SlicedEncoding(0, mma))
    out_base = OUT + q_offset + out_row[:, None] * (HQ * 256)
    if EVEN_Q:
        tl.store(out_base + do[None, :], (a0.to(tl.float32) * inv_l[:, None]).to(tl.bfloat16))
        tl.store(out_base + (64 + do[None, :]), (a1.to(tl.float32) * inv_l[:, None]).to(tl.bfloat16))
        tl.store(out_base + (128 + do[None, :]), (a2.to(tl.float32) * inv_l[:, None]).to(tl.bfloat16))
        tl.store(out_base + (192 + do[None, :]), (a3.to(tl.float32) * inv_l[:, None]).to(tl.bfloat16))
    else:
        rm = out_row[:, None] < LQ
        tl.store(out_base + do[None, :], (a0.to(tl.float32) * inv_l[:, None]).to(tl.bfloat16), rm)
        tl.store(out_base + (64 + do[None, :]), (a1.to(tl.float32) * inv_l[:, None]).to(tl.bfloat16), rm)
        tl.store(out_base + (128 + do[None, :]), (a2.to(tl.float32) * inv_l[:, None]).to(tl.bfloat16), rm)
        tl.store(out_base + (192 + do[None, :]), (a3.to(tl.float32) * inv_l[:, None]).to(tl.bfloat16), rm)
