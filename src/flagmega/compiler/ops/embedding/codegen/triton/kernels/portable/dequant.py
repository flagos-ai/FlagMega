# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable pure-Python Triton GGML embedding dequantization helpers."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def q8_0_embedding(weight_row, feature, mask, DTYPE: tl.constexpr = tl.bfloat16):
    f16 = weight_row.to(tl.pointer_type(tl.float16))
    i8 = weight_row.to(tl.pointer_type(tl.int8))
    block = feature // 32
    lane = feature % 32
    scale = tl.load(f16 + block * 17, mask=mask, other=0).to(tl.float32)
    code = tl.load(i8 + block * 34 + 2 + lane, mask=mask, other=0).to(tl.float32)
    return (scale * code).to(DTYPE)


@triton.jit
def iq4_value(code):
    return tl.where(
        code == 0, -127.0,
        tl.where(code == 1, -104.0,
        tl.where(code == 2, -83.0,
        tl.where(code == 3, -65.0,
        tl.where(code == 4, -49.0,
        tl.where(code == 5, -35.0,
        tl.where(code == 6, -22.0,
        tl.where(code == 7, -10.0,
        tl.where(code == 8, 1.0,
        tl.where(code == 9, 13.0,
        tl.where(code == 10, 25.0,
        tl.where(code == 11, 38.0,
        tl.where(code == 12, 53.0,
        tl.where(code == 13, 69.0,
        tl.where(code == 14, 89.0, 113.0)))))))))))))))


@triton.jit
def iq4_nl_embedding(
    weight_row,
    feature,
    mask,
    DTYPE: tl.constexpr = tl.bfloat16,
    EXPLICIT_I32_BYTES: tl.constexpr = False,
):
    base = feature // 32 * 18
    lane = feature % 32
    d = tl.load(weight_row.to(tl.pointer_type(tl.float16)) + base // 2, mask=mask, other=0.0).to(tl.float32)
    packed = tl.load(weight_row + base + 2 + lane % 16, mask=mask, other=0)
    if EXPLICIT_I32_BYTES:
        packed = packed.to(tl.int32)
    code = tl.where(lane < 16, packed & 0xF, packed >> 4)
    return (d * iq4_value(code)).to(DTYPE)


@triton.jit
def iq4_xs_embedding(
    weight,
    token_id,
    feature,
    mask,
    H: tl.constexpr,
    DTYPE: tl.constexpr = tl.bfloat16,
    EXPLICIT_I32_BYTES: tl.constexpr = False,
    AVOID_U16_LOAD: tl.constexpr = False,
):
    u8 = weight.to(tl.pointer_type(tl.uint8))
    f16 = weight.to(tl.pointer_type(tl.float16))
    block = feature // 256
    inside = feature % 256
    group = inside // 32
    lane = inside % 32
    base = token_id * (H // 256) * 136 + block * 136
    sl = tl.load(u8 + base + 4 + group // 2, mask=mask, other=0)
    if EXPLICIT_I32_BYTES:
        sl = sl.to(tl.int32)
    scale_high_lo = tl.load(u8 + base + 2, mask=mask, other=0).to(tl.int32)
    scale_high_hi = tl.load(u8 + base + 3, mask=mask, other=0).to(tl.int32)
    sh = scale_high_lo | (scale_high_hi << 8)
    sc = ((sl >> ((group % 2) * 4)) & 0xF) | (((sh >> (group * 2)) & 0x3) * 16)
    d = tl.load(f16 + base // 2, mask=mask, other=0.0).to(tl.float32)
    packed = tl.load(u8 + base + 8 + group * 16 + lane % 16, mask=mask, other=0)
    if EXPLICIT_I32_BYTES:
        packed = packed.to(tl.int32)
    code = tl.where(lane // 16 == 0, packed & 0xF, packed >> 4)
    return (d * (sc.to(tl.float32) - 32.0) * iq4_value(code)).to(DTYPE)


@triton.jit
def q4_k_embedding(
    weight,
    token_id,
    feature,
    mask,
    H: tl.constexpr,
    DTYPE: tl.constexpr = tl.bfloat16,
    EXPLICIT_I32_BYTES: tl.constexpr = False,
):
    u8 = weight.to(tl.pointer_type(tl.uint8))
    f16 = weight.to(tl.pointer_type(tl.float16))
    block = feature // 256
    inside = feature % 256
    group = inside // 32
    lane = inside % 32
    base = token_id * (H // 256) * 144 + block * 144
    d = tl.load(f16 + base // 2, mask=mask, other=0.0).to(tl.float32)
    dmin = tl.load(f16 + (base + 2) // 2, mask=mask, other=0.0).to(tl.float32)
    scales = u8 + base + 4
    s0 = tl.load(scales + group % 4, mask=mask, other=0)
    s1 = tl.load(scales + 4 + group % 4, mask=mask, other=0)
    s2 = tl.load(scales + 8 + group % 4, mask=mask, other=0)
    if EXPLICIT_I32_BYTES:
        s0 = s0.to(tl.int32)
        s1 = s1.to(tl.int32)
        s2 = s2.to(tl.int32)
    low_group = group < 4
    sc = tl.where(low_group, s0 & 0x3F, (s2 & 0xF) | ((s0 >> 2) & 0x30))
    mn = tl.where(low_group, s1 & 0x3F, (s2 >> 4) | ((s1 >> 2) & 0x30))
    packed = tl.load(
        u8 + base + 16 + (group // 2) * 32 + lane,
        mask=mask,
        other=0,
    )
    if EXPLICIT_I32_BYTES:
        packed = packed.to(tl.int32)
    q = tl.where(group % 2 == 0, packed & 0xF, packed >> 4).to(tl.float32)
    return (d * sc.to(tl.float32) * q - dmin * mn.to(tl.float32)).to(DTYPE)


__all__ = [
    "iq4_nl_embedding",
    "iq4_value",
    "iq4_xs_embedding",
    "q4_k_embedding",
    "q8_0_embedding",
]
