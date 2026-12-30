# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""AMD native GGUF IQ4 embedding dequantization helpers."""

from __future__ import annotations

import triton
import triton.language as tl

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.amd.common.native_gguf import (
    _flagmega_amd_iq4_nl_lookup,
    _flagmega_amd_signed_byte,
)
from flagmega.compiler.ops.embedding.codegen.triton.kernels.portable.dequant import (
    iq4_nl_embedding,
    iq4_value,
)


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
    cv = _flagmega_amd_signed_byte(_flagmega_amd_iq4_nl_lookup(code.to(tl.uint32)), 0)
    return (d * (sc.to(tl.float32) - 32.0) * cv).to(DTYPE)


__all__ = ["iq4_nl_embedding", "iq4_value", "iq4_xs_embedding"]
