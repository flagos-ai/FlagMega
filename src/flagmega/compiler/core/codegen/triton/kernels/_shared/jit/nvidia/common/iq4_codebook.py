# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA PTX prmt-based IQ4_NL codebook lookup helper."""

import triton
import triton.language as tl


@triton.jit
def _flagmega_iq4_value(code):
    return tl.inline_asm_elementwise(
        """{
        .reg .b32 idx, lo, hi, b, sel;
        .reg .s32 s;
        and.b32 idx, $1, 7;
        prmt.b32 lo, 0xbfad9881, 0xf6eaddcf, idx;
        prmt.b32 hi, 0x26190d01, 0x71594535, idx;
        shr.u32 sel, $1, 3;
        and.b32 sel, sel, 1;
        shl.b32 sel, sel, 2;
        prmt.b32 b, lo, hi, sel;
        bfe.s32 s, b, 0, 8;
        cvt.rn.f32.s32 $0, s;
        }""",
        constraints="=f,r",
        args=[code.to(tl.uint32)],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
