# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 NVFP4 dynamic activation quantization and tl.dot_scaled GEMM kernels."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl


@triton.jit
def nvfp4_amax_partials(
    X, A, TOTAL_ELEMS, P: tl.constexpr, TILE: tl.constexpr,
    SWIGLU: tl.constexpr = False, K: tl.constexpr = 0,
    GATE_OFF: tl.constexpr = 0, UP_OFF: tl.constexpr = 0,
):
    """Multi-CTA partial absmax reduction for dynamic per-tensor NVFP4 scaling."""
    pid = tl.program_id(0)
    if SWIGLU:
        # Process pairs of bf16 elements in u32 for fused SwiGLU + amax.
        total_pairs = TOTAL_ELEMS // 2
        half_k: tl.constexpr = K // 2
        u32_ptr = X.to(tl.pointer_type(tl.uint32))
        val = tl.full((TILE,), 0.0, tl.float32)
        for start in tl.range(0, total_pairs, P * TILE, num_stages=1):
            idx = start + pid * TILE + tl.arange(0, TILE)
            mask = idx < total_pairs
            row = idx // half_k
            col = idx % half_k
            row_base = u32_ptr + row * K
            gu32 = tl.load(row_base + GATE_OFF + col, mask, 0)
            uu32 = tl.load(row_base + UP_OFF + col, mask, 0)
            gl = (gu32 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            gh = (gu32 >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            ul = (uu32 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True)
            uh = (uu32 >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
            lo = ((gl * tl.sigmoid(gl)).to(tl.bfloat16) * ul).to(tl.bfloat16).to(tl.float32)
            hi = ((gh * tl.sigmoid(gh)).to(tl.bfloat16) * uh).to(tl.bfloat16).to(tl.float32)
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
):
    group = tile_idx * BG + tl.arange(0, BG)
    pair = tl.arange(0, 8)
    offset = group[:, None] * 8 + pair[None, :]
    mask = None if EVEN_GROUPS else group < GROUPS
    u32_ptr = X.to(tl.pointer_type(tl.uint32))
    if SWIGLU:
        groups_k: tl.constexpr = K // 16
        row = group // groups_k
        g_col = group % groups_k
        col = g_col[:, None] * 8 + pair[None, :]
        row_base = u32_ptr + row[:, None] * K
        gu32 = tl.load(row_base + GATE_OFF + col, None if EVEN_GROUPS else mask[:, None], None if EVEN_GROUPS else 0)
        uu32 = tl.load(row_base + UP_OFF + col, None if EVEN_GROUPS else mask[:, None], None if EVEN_GROUPS else 0)
        gl = (gu32 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        gh = (gu32 >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        ul = (uu32 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        uh = (uu32 >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        lo = ((gl * tl.sigmoid(gl)).to(tl.bfloat16) * ul).to(tl.bfloat16).to(tl.float32)
        hi = ((gh * tl.sigmoid(gh)).to(tl.bfloat16) * uh).to(tl.bfloat16).to(tl.float32)
    else:
        words = tl.load(u32_ptr + offset, None if EVEN_GROUPS else mask[:, None], None if EVEN_GROUPS else 0)
        lo = words.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        hi = (words >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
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
    tl.store(tle.gpu.set_layout(S + group, scale_layout), bits.to(tl.uint8), mask)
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
    tl.store(Q + offset, packed, None if EVEN_GROUPS else mask[:, None])


@triton.jit
def nvfp4_quantize_activation(
    X, A, Q, S, G, GROUPS,
    P: tl.constexpr, BG: tl.constexpr, WARPS: tl.constexpr,
    PER_TENSOR: tl.constexpr, EVEN_GROUPS: tl.constexpr,
    SWIGLU: tl.constexpr = False, K: tl.constexpr = 0,
    GATE_OFF: tl.constexpr = 0, UP_OFF: tl.constexpr = 0,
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
            SWIGLU, K, GATE_OFF, UP_OFF,
        )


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
):
    """SM120 block-16 W4A4 NVFP4 Tensor Core GEMM with tile-specialized scale loading."""
    task = tl.program_id(0)
    tiles_m = tl.cdiv(TOKENS, BM)
    tiles_n: tl.constexpr = (N + BN - 1) // BN
    num_in_group: tl.constexpr = GROUP_M * tiles_n
    pair = tl.arange(0, BK // 2)
    g = tl.arange(0, BK // 16)
    narrow_tile: tl.constexpr = BM <= 64 and BN <= 64
    padded_g4: tl.constexpr = ((K // 16) + 3) // 4
    layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [WM, WN], [16, 8])
    sa_u8_ptr = AS.to(tl.pointer_type(tl.uint8))
    sb_u8_ptr = BS.to(tl.pointer_type(tl.uint8))

    if GROUP_M == 1:
        pid_m = task // tiles_n
        pid_n = task % tiles_n
    else:
        gid = task // num_in_group
        first_m = gid * GROUP_M
        gsm = tl.minimum(tiles_m - first_m, GROUP_M)
        pid_m = first_m + (task % gsm)
        pid_n = (task % num_in_group) // gsm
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
        if narrow_tile:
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
    result = (acc * WSCALE).to(OUT_DTYPE)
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
