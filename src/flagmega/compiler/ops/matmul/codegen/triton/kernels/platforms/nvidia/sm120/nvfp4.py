# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 NVFP4 dynamic activation quantization and tl.dot_scaled GEMM kernels."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl


@triton.jit
def _load_swiglu_pairs(x, row, col, mask, K: tl.constexpr, GATE_OFF: tl.constexpr, UP_OFF: tl.constexpr,
                       scales):
    other = None if mask is None else 0
    if scales is None:
        row_base = x.to(tl.pointer_type(tl.uint32)) + row * K
        gate = tl.load(row_base + GATE_OFF + col, mask, other)
        up = tl.load(row_base + UP_OFF + col, mask, other)
        gl = gate.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        gh = (gate >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        ul = up.to(tl.uint16).to(tl.bfloat16, bitcast=True)
        uh = (up >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    else:
        gate_col = 2 * (GATE_OFF + col)
        up_col = 2 * (UP_OFF + col)
        base = x + row * (2 * K)
        gl = (tl.load(base + gate_col, mask, other) * tl.load(scales + gate_col, mask, other)).to(tl.bfloat16)
        gh = (tl.load(base + gate_col + 1, mask, other) * tl.load(scales + gate_col + 1, mask, other)).to(tl.bfloat16)
        ul = (tl.load(base + up_col, mask, other) * tl.load(scales + up_col, mask, other)).to(tl.bfloat16)
        uh = (tl.load(base + up_col + 1, mask, other) * tl.load(scales + up_col + 1, mask, other)).to(tl.bfloat16)
        gl, gh = gl.to(tl.float32), gh.to(tl.float32)
    lo = ((gl * tl.sigmoid(gl)).to(tl.bfloat16) * ul).to(tl.bfloat16).to(tl.float32)
    hi = ((gh * tl.sigmoid(gh)).to(tl.bfloat16) * uh).to(tl.bfloat16).to(tl.float32)
    return lo, hi


@triton.jit
def nvfp4_amax_partials(
    X, A, TOTAL_ELEMS, P: tl.constexpr, TILE: tl.constexpr,
    SWIGLU: tl.constexpr = False, K: tl.constexpr = 0,
    GATE_OFF: tl.constexpr = 0, UP_OFF: tl.constexpr = 0,
    scales=None,
):
    """Multi-CTA partial absmax reduction for dynamic per-tensor NVFP4 scaling."""
    pid = tl.program_id(0)
    if SWIGLU:
        # Process pairs of bf16 elements in u32 for fused SwiGLU + amax.
        total_pairs = TOTAL_ELEMS // 2
        half_k: tl.constexpr = K // 2
        val = tl.full((TILE,), 0.0, tl.float32)
        for start in tl.range(0, total_pairs, P * TILE, num_stages=1):
            idx = start + pid * TILE + tl.arange(0, TILE)
            mask = idx < total_pairs
            row = idx // half_k
            col = idx % half_k
            lo, hi = _load_swiglu_pairs(X, row, col, mask, K, GATE_OFF, UP_OFF, scales)
            val = tl.maximum(val, tl.maximum(tl.abs(lo), tl.abs(hi)))
        tl.store(A + pid, tl.max(val, 0))
    else:
        offset = pid * TILE + tl.arange(0, TILE)
        val = tl.full((TILE,), 0.0, tl.float32)
        for start in tl.range(0, TOTAL_ELEMS, P * TILE, num_stages=1):
            mask = start + offset < TOTAL_ELEMS
            x = tl.load(X + start + offset, mask, 0.0).to(tl.float32)
            val = tl.maximum(val, tl.abs(x))
        tl.store(A + pid, tl.max(val, 0))


@triton.jit
def _quantize_nvfp4_group_tile(
    X, Q, S, tensor_scale, tile_idx, GROUPS,
    BG: tl.constexpr, WARPS: tl.constexpr,
    STORE_MULTIPLIER: tl.constexpr, EVEN_GROUPS: tl.constexpr,
    SWIGLU: tl.constexpr = False, K: tl.constexpr = 0,
    GATE_OFF: tl.constexpr = 0, UP_OFF: tl.constexpr = 0,
    scales=None,
):
    group = tile_idx * BG + tl.arange(0, BG)
    pair = tl.arange(0, 8)
    offset = group[:, None] * 8 + pair[None, :]
    mask = None if EVEN_GROUPS else group < GROUPS
    if SWIGLU:
        groups_k: tl.constexpr = K // 16
        row = group // groups_k
        g_col = group % groups_k
        col = g_col[:, None] * 8 + pair[None, :]
        live = None if EVEN_GROUPS else mask[:, None]
        lo, hi = _load_swiglu_pairs(X, row[:, None], col, live, K, GATE_OFF, UP_OFF, scales)
    else:
        u32_ptr = X.to(tl.pointer_type(tl.uint32))
        words = tl.load(u32_ptr + offset, None if EVEN_GROUPS else mask[:, None], None if EVEN_GROUPS else 0)
        lo = words.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        hi = (words >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    _store_nvfp4_groups(
        lo, hi, Q + offset, S + group, mask, tensor_scale, WARPS, STORE_MULTIPLIER, EVEN_GROUPS,
    )


@triton.jit
def _store_nvfp4_groups(lo, hi, q_ptr, s_ptr, mask, tensor_scale,
                       WARPS: tl.constexpr, STORE_MULTIPLIER: tl.constexpr, EVEN_GROUPS: tl.constexpr):
    vector_max = tl.max(tl.maximum(tl.abs(lo), tl.abs(hi)), 1)
    if STORE_MULTIPLIER:
        scale = tensor_scale * (vector_max * 0.16666666666666666)
    else:
        scale = tl.div_rn(vector_max, 6.0 * tensor_scale)
    bits = tl.inline_asm_elementwise(
        "{ .reg .b16 s; cvt.rn.satfinite.e4m3x2.f32 s, $1, $1; cvt.u32.u16 $0, s; }",
        constraints="=r,f", args=[scale], dtype=tl.uint32, is_pure=True, pack=1,
    )
    s = bits.to(tl.uint8).to(tl.float8e4nv, bitcast=True)
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 4], [8, 4], [WARPS, 1], [1, 0])
    scale_layout: tl.constexpr = tle.gpu.SlicedEncoding(1, layout)
    tl.store(tle.gpu.set_layout(s_ptr, scale_layout), bits.to(tl.uint8), mask)
    s_f32 = s.to(tl.float32)
    if STORE_MULTIPLIER:
        reciprocal = tl.inline_asm_elementwise(
            "rcp.approx.ftz.f32 $0, $1;", constraints="=f,f", args=[s_f32],
            dtype=tl.float32, is_pure=True, pack=1,
        )
        inv = tl.where(s_f32 != 0, tensor_scale * reciprocal, 0.0)
    else:
        denom = s_f32 * tensor_scale
        inv = tl.where(denom > 0, tl.div_rn(1.0, denom), 0.0)
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, $2, $1; mov.b32 $0, {p,p,p,p}; }",
        constraints="=r,f,f", args=[lo * inv[:, None], hi * inv[:, None]],
        dtype=tl.uint32, is_pure=True, pack=1,
    ).to(tl.uint8)
    tl.store(q_ptr, packed, None if EVEN_GROUPS else mask[:, None])


@triton.jit
def nvfp4_quantize_activation(
    X, A, Q, S, G, GROUPS,
    P: tl.constexpr, BG: tl.constexpr, WARPS: tl.constexpr,
    PER_TENSOR: tl.constexpr, EVEN_GROUPS: tl.constexpr,
    SWIGLU: tl.constexpr = False, K: tl.constexpr = 0,
    GATE_OFF: tl.constexpr = 0, UP_OFF: tl.constexpr = 0,
    scales=None,
):
    """Multi-CTA flat-group NVFP4 activation quantization (with optional per-tensor amax)."""
    tile_idx = tl.program_id(0)
    if PER_TENSOR:
        partial = tl.load(A + tl.arange(0, P))
        amax = tl.max(partial, 0)
        ag_scale = tl.maximum(tl.div_rn(amax, 2688.0), 1e-12)
        tl.store(G, ag_scale, tile_idx == 0)
        tensor_scale = tl.div_rn(1.0, ag_scale)
    else:
        tensor_scale = 1.0
    num_tiles = tl.cdiv(GROUPS, BG)
    if tile_idx < num_tiles:
        _quantize_nvfp4_group_tile(
            X, Q, S, tensor_scale, tile_idx, GROUPS, BG, WARPS, True, EVEN_GROUPS,
            SWIGLU, K, GATE_OFF, UP_OFF, scales,
        )


@triton.jit
def nvfp4_rms_norm_quantize(
    X, GAMMA, Q, S, TOKENS, X_STRIDE,
    K: tl.constexpr, EPS: tl.constexpr, WEIGHT_BIAS: tl.constexpr, FP32_SCALE_MUL: tl.constexpr,
    GATE_W=None, GATE_OUT=None, GATE_STRIDE: tl.constexpr = 1,
):
    """Normalize and quantize one token per CTA, optionally writing a BF16 sigmoid gate."""
    token = tl.program_id(0)
    if token < TOKENS:
        pair = tl.arange(0, K // 2)
        words = tl.load((X + token.to(tl.int64) * X_STRIDE).to(tl.pointer_type(tl.uint32)) + pair)
        lo = words.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        hi = (words >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        squares = lo * lo + hi * hi
        inv = tl.rsqrt(tl.sum(squares, 0) * (1.0 / K) + EPS)
        gl = tl.load(GAMMA + 2 * pair).to(tl.float32) + WEIGHT_BIAS
        gh = tl.load(GAMMA + 2 * pair + 1).to(tl.float32) + WEIGHT_BIAS
        lo, hi = lo * inv, hi * inv
        if not FP32_SCALE_MUL:
            lo, hi = lo.to(tl.bfloat16).to(tl.float32), hi.to(tl.bfloat16).to(tl.float32)
            gl, gh = gl.to(tl.bfloat16).to(tl.float32), gh.to(tl.bfloat16).to(tl.float32)
        lo = (lo * gl).to(tl.bfloat16).to(tl.float32)
        hi = (hi * gh).to(tl.bfloat16).to(tl.float32)
        if GATE_W is not None:
            wl = tl.load(GATE_W + 2 * pair).to(tl.float32)
            wh = tl.load(GATE_W + 2 * pair + 1).to(tl.float32)
            dot = tl.sum(lo * wl + hi * wh, 0).to(tl.bfloat16).to(tl.float32)
            tl.store(GATE_OUT + token.to(tl.int64) * GATE_STRIDE, tl.sigmoid(dot).to(tl.bfloat16))
        group = tl.arange(0, K // 16)
        offset = group[:, None] * 8 + tl.arange(0, 8)[None, :]
        _store_nvfp4_groups(
            lo.reshape(K // 16, 8), hi.reshape(K // 16, 8),
            Q + token.to(tl.int64) * (K // 2) + offset,
            S + token.to(tl.int64) * (K // 16) + group, None, 1.0, 4, True, True,
        )


@triton.jit
def _nvfp4_tile_ids(task, tiles_m, tiles_n: tl.constexpr, GROUP_M: tl.constexpr, SINGLE_M: tl.constexpr):
    num_in_group: tl.constexpr = GROUP_M * tiles_n
    if SINGLE_M:
        pid_m = 0
        pid_n = task
    elif GROUP_M == 1:
        pid_m = task // tiles_n
        pid_n = task % tiles_n
    else:
        gid = task // num_in_group
        first_m = gid * GROUP_M
        gsm = tl.minimum(tiles_m - first_m, GROUP_M)
        pid_m = first_m + (task % gsm)
        pid_n = (task % num_in_group) // gsm
    return pid_m, pid_n


@triton.jit
def nvfp4_dot_scaled_matmul(
    A, AS, B, BS, OUTPUT,
    TOKENS, WSCALE,
    N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    WM: tl.constexpr, WN: tl.constexpr, STAGES: tl.constexpr,
    GROUP_M: tl.constexpr, SWIZZLED: tl.constexpr,
    EVEN_M: tl.constexpr, EVEN_N: tl.constexpr,
    OUT_ROW_STRIDE: tl.constexpr, OUT_DTYPE: tl.constexpr,
    SINGLE_M: tl.constexpr = False,
    Residual=None, residual_stride: tl.constexpr = 0, HAS_RESIDUAL: tl.constexpr = False,
    RowScale=None, row_scale_stride: tl.constexpr = 1,
    ColumnScale=None, SplitOutputs=None, SPLIT_STRIDES: tl.constexpr = None, SPLIT_ENDS: tl.constexpr = None,
):
    """SM120 block-16 W4A4 NVFP4 Tensor Core GEMM with tile-specialized scale loading."""
    # The pool ABI guarantees that the low four address bits are zero.
    # Keep the alignment visible after inlining and pointer canonicalization.
    A = tl.multiple_of((A.to(tl.uint64) & 0xFFFFFFFFFFFFFFF0).to(A.dtype), 16)
    AS = tl.multiple_of((AS.to(tl.uint64) & 0xFFFFFFFFFFFFFFF0).to(AS.dtype), 16)
    B = tl.multiple_of((B.to(tl.uint64) & 0xFFFFFFFFFFFFFFF0).to(B.dtype), 16)
    BS = tl.multiple_of((BS.to(tl.uint64) & 0xFFFFFFFFFFFFFFF0).to(BS.dtype), 16)
    if HAS_RESIDUAL:
        Residual = tl.multiple_of((Residual.to(tl.uint64) & 0xFFFFFFFFFFFFFFF0).to(Residual.dtype), 16)
    task = tl.program_id(0)
    tiles_m = tl.cdiv(TOKENS, BM)
    tiles_n: tl.constexpr = (N + BN - 1) // BN
    pair = tl.arange(0, BK // 2)
    g = tl.arange(0, BK // 16)
    narrow_tile: tl.constexpr = BM <= 64 and BN <= 64
    vector_scales: tl.constexpr = not narrow_tile or (BM == 16 and BN >= 32)
    padded_g4: tl.constexpr = ((K // 16) + 3) // 4
    layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [WM, WN], [16, 8])
    sa_u8_ptr = AS.to(tl.pointer_type(tl.uint8))
    sb_u8_ptr = BS.to(tl.pointer_type(tl.uint8))

    pid_m, pid_n = _nvfp4_tile_ids(task, tiles_m, tiles_n, GROUP_M, SINGLE_M)
    m = pid_m * BM + tl.arange(0, BM)
    n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    a_base = A + m[:, None] * (K // 2)
    sa_base = sa_u8_ptr + m[:, None] * (K // 16)
    b_base = B + n[None, :] * (K // 2)
    sb_base = sb_u8_ptr + n[:, None] * (K // 16)
    for start in tl.range(0, K, BK, num_stages=STAGES):
        kk = (start // 2) + pair
        a = tl.load(a_base + kk[None, :]) if EVEN_M else tl.load(a_base + kk[None, :], m[:, None] < TOKENS, 0)
        b = tl.load(b_base + kk[:, None]) if EVEN_N else tl.load(b_base + kk[:, None], n[None, :] < N, 0)
        if not vector_scales:
            sa = tl.full((BM, BK // 16), 0, tl.uint8)
            sb = tl.full((BN, BK // 16), 0, tl.uint8)
            for j in tl.static_range(BK // 16):
                gg = (start // 16) + j
                asc_ptr = sa_u8_ptr + m * (K // 16) + gg
                asc = tl.load(asc_ptr) if EVEN_M else tl.load(asc_ptr, m < TOKENS, 0)
                if SWIZZLED:
                    boff = ((n // 128) * padded_g4 + (gg // 4)) * 512 + (n % 32) * 16 + ((n % 128) // 32) * 4 + (gg % 4)
                    bsc_ptr = sb_u8_ptr + boff
                else:
                    bsc_ptr = sb_u8_ptr + n * (K // 16) + gg
                bsc = tl.load(bsc_ptr) if EVEN_N else tl.load(bsc_ptr, n < N, 0)
                sa = tl.where(g[None, :] == j, asc[:, None], sa)
                sb = tl.where(g[None, :] == j, bsc[:, None], sb)
        else:
            gg = (start // 16) + g
            sa_ptr = sa_base + gg[None, :]
            sa = tl.load(sa_ptr) if EVEN_M else tl.load(sa_ptr, m[:, None] < TOKENS, 0)
            if SWIZZLED:
                boff = (
                    ((n[:, None] // 128) * padded_g4 + (gg[None, :] // 4)) * 512
                    + (n[:, None] % 32) * 16
                    + ((n[:, None] % 128) // 32) * 4
                    + (gg[None, :] % 4)
                )
                sb_ptr = sb_u8_ptr + boff
            else:
                sb_ptr = sb_base + gg[None, :]
            sb = tl.load(sb_ptr) if EVEN_N else tl.load(sb_ptr, n[:, None] < N, 0)
        acc = tl.dot_scaled(
            a, sa.to(tl.float8e4nv, bitcast=True), "e2m1",
            b, sb.to(tl.float8e4nv, bitcast=True), "e2m1", acc,
        )
    result = acc * WSCALE
    if HAS_RESIDUAL or RowScale is not None or ColumnScale is not None or SPLIT_ENDS is not None:
        pid_m, pid_n = _nvfp4_tile_ids(tl.program_id(0), tl.cdiv(TOKENS, BM), tiles_n, GROUP_M, SINGLE_M)
        mo = pid_m * BM + tle.gpu.set_layout(tl.arange(0, BM), tle.gpu.SlicedEncoding(1, layout))
        no = pid_n * BN + tle.gpu.set_layout(tl.arange(0, BN), tle.gpu.SlicedEncoding(0, layout))
        mask = (mo[:, None] < TOKENS) & (no[None, :] < N)
        if ColumnScale is not None:
            scale = tl.load(ColumnScale + no, no < N, 0)
            result = result * scale[None, :]
        result = result.to(OUT_DTYPE)
        if RowScale is not None:
            row_scale = tl.load(RowScale + mo * row_scale_stride, mo < TOKENS, 0)
            # Explicit rounding prevents contraction with the residual addition.
            result = tl.inline_asm_elementwise(
                "mul.rn.bf16 $0, $1, $2;", "=h,h,h", [result, row_scale[:, None]],
                dtype=tl.bfloat16, is_pure=True, pack=1,
            )
        if HAS_RESIDUAL:
            residual = tl.load(Residual + mo[:, None] * residual_stride + no[None, :], mask, 0)
            result = (result.to(tl.float32) + residual.to(tl.float32)).to(OUT_DTYPE)
        if SPLIT_ENDS is not None:
            for i in tl.static_range(len(SPLIT_ENDS)):
                lo = 0 if i == 0 else SPLIT_ENDS[i - 1]
                hi = SPLIT_ENDS[i]
                if pid_n >= lo // BN and pid_n < tl.cdiv(hi, BN):
                    local_n = no - lo
                    ptr = SplitOutputs[i] + mo[:, None] * SPLIT_STRIDES[i] + local_n[None, :]
                    live = (local_n >= 0) & (local_n < hi - lo)
                    tl.store(ptr, result, (mo[:, None] < TOKENS) & live[None, :])
        else:
            tl.store(OUTPUT + mo[:, None] * OUT_ROW_STRIDE + no[None, :], result, mask)
        return
    result = result.to(OUT_DTYPE)
    if narrow_tile:
        out_ptr = tle.gpu.set_layout(OUTPUT + m[:, None] * OUT_ROW_STRIDE + n[None, :], layout)
        if EVEN_M and EVEN_N:
            tl.store(out_ptr, result)
        else:
            tl.store(out_ptr, result, (m[:, None] < TOKENS) & (n[None, :] < N))
    else:
        mo = pid_m * BM + tle.gpu.set_layout(tl.arange(0, BM), tle.gpu.SlicedEncoding(1, layout))
        no = pid_n * BN + tle.gpu.set_layout(tl.arange(0, BN), tle.gpu.SlicedEncoding(0, layout))
        out_ptr = OUTPUT + mo[:, None] * OUT_ROW_STRIDE + no[None, :]
        if EVEN_M and EVEN_N:
            tl.store(out_ptr, result)
        else:
            tl.store(out_ptr, result, (mo[:, None] < TOKENS) & (no[None, :] < N))


_FP4_CODE_LAYOUT = tl.constexpr(
    tle.gpu.swizzled_shared_layout(16, 2, 4, [2, 1, 0], [1, 1, 1], [1, 1, 1], [1, 1, 1], [2, 1, 0]),
)
_FP4_WEIGHT_LAYOUT = tl.constexpr(
    tle.gpu.swizzled_shared_layout(16, 2, 4, [1, 2, 0], [1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 2, 0]),
)
_FP4_SCALE_LAYOUT = tl.constexpr(
    tle.gpu.swizzled_shared_layout(4, 1, 1, [2, 1, 0], [1, 1, 1], [1, 1, 1], [1, 1, 1], [2, 1, 0]),
)


@triton.jit
def _copy_nvfp4_operand(
    rows, live, step, tile, buffer, ROWS: tl.constexpr, COLS: tl.constexpr, TRANSPOSE: tl.constexpr = False,
):
    copy_layout: tl.constexpr = (
        tle.gpu.BlockEncoding([1, 16], [8, 4], [4, 1], [1, 0]) if COLS >= 16
        else tle.gpu.BlockEncoding([1, 4], [16, 2], [4, 1], [1, 0])
    )
    row_layout: tl.constexpr = tle.gpu.SlicedEncoding(1, copy_layout)
    col_layout: tl.constexpr = tle.gpu.SlicedEncoding(0, copy_layout)
    row_ptr = tle.gpu.set_layout(rows, row_layout)
    col = tle.gpu.set_layout(tl.arange(0, COLS), col_layout)
    ptr = row_ptr[:, None] + (step * COLS + col[None, :])
    if TRANSPOSE:
        tle.gpu.copy(tl.trans(ptr), buffer.slot(tile), [COLS, ROWS], is_async=True, cache_modifier=".ca")
    else:
        mask = None if live is None else tle.gpu.set_layout(live, row_layout)[:, None]
        tle.gpu.copy(ptr, buffer.slot(tile), [ROWS, COLS], mask=mask, is_async=True, cache_modifier=".ca")


@triton.jit
def _copy_nvfp4_stage(
    a_ptr, sa_ptr, b_ptr, sb_ptr, live, step, stage, a, sa, b, sb,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    _copy_nvfp4_operand(a_ptr, live, step, stage, a, BM, BK // 2)
    _copy_nvfp4_operand(sa_ptr, live, step, stage, sa, BM, BK // 16)
    _copy_nvfp4_operand(b_ptr, None, step, stage, b, BN, BK // 2, TRANSPOSE=True)
    _copy_nvfp4_operand(sb_ptr, None, step, stage, sb, BN, BK // 16)
    tle.gpu.async_commit_group()


@triton.jit
def nvfp4_prefetched_dot(
    a_ptr, sa_ptr, b_ptr, sb_ptr, live,
    K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, STAGES: tl.constexpr,
    LAYOUT: tl.constexpr,
):
    """Accumulate a packed NVFP4 tile using an explicit async-copy ring."""
    a = tle.gpu.alloc((STAGES, BM, BK // 2), tl.uint8, layout=_FP4_CODE_LAYOUT)
    b = tle.gpu.alloc((STAGES, BK // 2, BN), tl.uint8, layout=_FP4_WEIGHT_LAYOUT)
    sa = tle.gpu.alloc((STAGES, BM, BK // 16), tl.uint8, layout=_FP4_SCALE_LAYOUT)
    sb = tle.gpu.alloc((STAGES, BN, BK // 16), tl.uint8, layout=_FP4_SCALE_LAYOUT)
    for initial in tl.static_range(STAGES - 1):
        _copy_nvfp4_stage(a_ptr, sa_ptr, b_ptr, sb_ptr, live, initial, initial, a, sa, b, sb, BM, BN, BK)

    acc = tle.gpu.set_layout(tl.zeros((BM, BN), tl.float32), LAYOUT)
    for step in tl.range(K // BK):
        future = step + STAGES - 1
        if future < K // BK:
            _copy_nvfp4_stage(a_ptr, sa_ptr, b_ptr, sb_ptr, live, future, future % STAGES, a, sa, b, sb, BM, BN, BK)
            tle.gpu.async_wait_group(STAGES - 1)
        else:
            tle.gpu.async_wait_group(0)
        tl.debug_barrier()
        stage = step % STAGES
        a_codes = a.slot(stage).load()
        a_scales = sa.slot(stage).load().to(tl.float8e4nv, bitcast=True)
        b_codes = b.slot(stage).load()
        b_scales = sb.slot(stage).load().to(tl.float8e4nv, bitcast=True)
        acc = tl.dot_scaled(a_codes, a_scales, "e2m1", b_codes, b_scales, "e2m1", acc)
        tl.debug_barrier()
    return acc


@triton.jit
def quantize_activation_tile(
    x, Codes, Scales, Globals, row, active, WIDTH: tl.constexpr, ROWS: tl.constexpr,
):
    """Quantize a [ROWS, WIDTH] FP32 activation tile to block-16 NVFP4 (e2m1x2 + e4m3)."""
    global_scale = tl.maximum(tl.div_rn(tl.max(tl.abs(x), 1), 2688.0), 1e-12)
    tl.store(Globals + row, global_scale, active)
    maximum = tl.max(tl.reshape(tl.abs(x), (ROWS, WIDTH // 16, 16)), 2)
    scale = tl.div_rn(maximum, 6.0 * global_scale[:, None]).to(tl.float8e4nv)
    denom = scale.to(tl.float32) * global_scale[:, None]
    inv = tl.where(denom > 0, tl.div_rn(1.0, denom), 0.0)
    pairs = (x.reshape(ROWS, WIDTH // 16, 16) * inv[:, :, None]).reshape(ROWS, WIDTH // 2, 2)
    lo, hi = tl.split(pairs)
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, $2, $1; mov.b32 $0, {q,q,q,q}; }",
        "=r,f,f", [lo, hi], dtype=tl.uint32, is_pure=True, pack=1,
    ).to(tl.uint8)
    r64 = row[:, None].to(tl.int64)
    tl.store(Codes + r64 * (WIDTH // 2) + tl.arange(0, WIDTH // 2)[None, :], packed, active[:, None])
    tl.store(
        Scales + r64 * (WIDTH // 16) + tl.arange(0, WIDTH // 16)[None, :],
        scale.to(tl.uint8, bitcast=True), active[:, None],
    )


@triton.jit
def pack_prescaled_activation(rounded, BM: tl.constexpr, BN: tl.constexpr, ACT_PRE_SCALE: tl.constexpr):
    groups = rounded.to(tl.float32).reshape(BM, BN // 16, 16)
    maximum = tl.max(tl.abs(groups), 2)
    scale = tl.minimum(maximum * (ACT_PRE_SCALE / 6.0), 448.0).to(tl.float8e4nv)
    denom = scale.to(tl.float32)
    reciprocal = tl.div_rn(ACT_PRE_SCALE, denom)
    inverse = tl.where(denom > 0.0, reciprocal, 0.0)
    lo, hi = tl.split((groups * inverse[:, :, None]).reshape(BM, BN // 2, 2))
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, $2, $1; mov.b32 $0, {q,q,q,q}; }",
        "=r,f,f", [lo, hi], dtype=tl.uint32, is_pure=True, pack=1,
    ).to(tl.uint8)
    return packed, scale.to(tl.uint8, bitcast=True)


@triton.jit
def quantize_rows_fp4(
    X, Codes, Scales, Globals, rows, x_stride,
    WIDTH: tl.constexpr, ROWS: tl.constexpr = 4, ZeroAccum=None,
):
    """Quantize [rows, WIDTH] input activations to NVFP4 and optionally zero int32 accumulator."""
    base_tid = tl.program_id(0)
    stride = tl.num_programs(0)
    total_tiles = tl.cdiv(rows, ROWS)
    col = tl.arange(0, WIDTH)
    r_idx = tl.arange(0, ROWS)
    for tile in tl.range(base_tid, total_tiles, stride):
        row = tile * ROWS + r_idx
        active = row < rows
        x = tl.load(X + row[:, None].to(tl.int64) * x_stride + col[None, :], active[:, None], 0.0).to(tl.float32)
        quantize_activation_tile(x, Codes, Scales, Globals, row, active, WIDTH, ROWS)
        if ZeroAccum is not None:
            tl.store(
                ZeroAccum + row[:, None].to(tl.int64) * WIDTH + col[None, :],
                tl.zeros((ROWS, WIDTH), tl.int32),
                active[:, None],
            )
