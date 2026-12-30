# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA PTX IQ4 embedding dequantization helpers."""

from __future__ import annotations

import triton
import triton.language as tl

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.common.iq4_codebook import (
    _flagmega_iq4_value as iq4_value,
)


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
    u16 = weight.to(tl.pointer_type(tl.uint16))
    block = feature // 256
    inside = feature % 256
    group = inside // 32
    lane = inside % 32
    base = token_id * (H // 256) * 136 + block * 136
    sl = tl.load(u8 + base + 4 + group // 2, mask=mask, other=0)
    sh = tl.load(u16 + (base + 2) // 2, mask=mask, other=0)
    sc = ((sl >> ((group % 2) * 4)) & 0xF) | (((sh >> (group * 2)) & 0x3) * 16)
    d = tl.load(f16 + base // 2, mask=mask, other=0.0).to(tl.float32)
    packed = tl.load(u8 + base + 8 + group * 16 + lane % 16, mask=mask, other=0)
    code = tl.where(lane // 16 == 0, packed & 0xF, packed >> 4)
    return (d * (sc.to(tl.float32) - 32.0) * iq4_value(code)).to(DTYPE)


__all__ = ["iq4_nl_embedding", "iq4_value", "iq4_xs_embedding"]
