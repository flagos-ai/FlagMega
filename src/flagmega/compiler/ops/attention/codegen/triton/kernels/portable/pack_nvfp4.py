# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pack 256-wide NVFP4 rows with group-16 E4M3 scales and an FP16 row scale."""

import triton
import triton.language as tl


@triton.jit
def wht16(x, ROWS: tl.constexpr):
    groups = x.reshape(ROWS * 16, 16)
    lane = tl.broadcast_to(tl.arange(0, 16)[None, :], (ROWS * 16, 16))
    for stage in tl.static_range(4):
        bit = 1 << stage
        partner = tl.gather(groups, lane ^ bit, 1)
        groups = tl.where((lane & bit) == 0, groups + partner, partner - groups)
    return (groups * 0.25).reshape(ROWS, 256)


@triton.jit
def pack_nvfp4_rows(x, ROWS: tl.constexpr):
    grouped = x.reshape(ROWS, 16, 16)
    peak = tl.max(tl.abs(grouped), 2)
    global_scale = tl.clamp(tl.max(peak, 1) / 2688.0, 2.0 ** -14, 65504.0).to(tl.float16)
    g = global_scale.to(tl.float32)
    scales = tl.minimum(tl.div_rn(peak, 6.0 * g[:, None]), 448.0).to(tl.float8e4nv)
    scale = scales.to(tl.float32) * g[:, None]
    inv = tl.where(scale > 0, tl.div_rn(1.0, scale), 0.0)
    lo, hi = tl.split((grouped * inv[:, :, None]).reshape(ROWS, 128, 2))
    codes = tl.inline_asm_elementwise(
        "{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, $2, $1; mov.b32 $0, {p,p,p,p}; }",
        constraints="=r,f,f", args=[lo, hi], dtype=tl.uint32, is_pure=True, pack=1,
    ).to(tl.uint8)
    return codes, scales, global_scale


@triton.jit
def store_nvfp4_kv_row(
    src, plane, row, stride: tl.constexpr, scale_offset: tl.constexpr, global_offset: tl.constexpr,
    dim: tl.constexpr, USE_WHT16: tl.constexpr = False,
):
    tl.static_assert(dim == 256)
    x = tl.load(src + tl.arange(0, dim) * stride).to(tl.float32)
    if USE_WHT16:
        x = wht16(x[None, :], 1).reshape(dim)
    codes, scales, global_scale = pack_nvfp4_rows(x[None, :], 1)
    tl.store(plane + row * 128 + tl.arange(0, 128), codes.reshape(128))
    tl.store(plane + scale_offset + row * 16 + tl.arange(0, 16), scales.reshape(16).to(tl.uint8, bitcast=True))
    tl.store((plane + global_offset).to(tl.pointer_type(tl.float16)) + row, tl.sum(global_scale, 0))


@triton.jit
def nvfp4_nibble(code):
    code = code.to(tl.int32)
    magnitude = code & 7
    magnitude = tl.where(magnitude < 4, magnitude * 0.5, tl.where(magnitude == 7, 6.0, magnitude - 2.0))
    return tl.where((code & 8) != 0, -magnitude, magnitude)


@triton.jit
def load_nvfp4_kv(plane, row, dim, mask, ROW_COUNT: tl.constexpr):
    code = tl.load(plane + row[:, None] * 128 + dim[None, :] // 2, mask, 0)
    code = code >> (4 * (dim[None, :] % 2))
    scale = tl.load(plane + ROW_COUNT * 128 + row[:, None] * 16 + dim[None, :] // 16, mask, 0)
    global_scale = tl.load(
        (plane + ROW_COUNT * 144).to(tl.pointer_type(tl.float16)) + row[:, None], mask, 0,
    ).to(tl.float32)
    return nvfp4_nibble(code) * scale.to(tl.float8e4nv, bitcast=True).to(tl.float32) * global_scale
