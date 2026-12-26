# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Quantized packet and warp arithmetic used by routed projections."""

import triton as tr
import triton.language as tl


@tr.jit
def swiglu_cuda_fast(gate, up):
    # NVCC --use_fast_math lowers expf(-g) to EX2 with a scaled argument,
    # then uses a fast divide for g / (1 + expf(-g)).
    return tl.inline_asm_elementwise(
        """{
        .reg .f32 arg,e,den,s;
        mul.rn.ftz.f32 arg,$1,0fBFB8AA3B;
        ex2.approx.ftz.f32 e,arg;
        add.rn.ftz.f32 den,e,0f3F800000;
        div.approx.ftz.f32 s,$1,den;
        mul.rn.ftz.f32 $0,s,$2;
        }""",
        constraints="=f,f,f", args=[gate, up], dtype=tl.float32, is_pure=True, pack=1,
    )


@tr.jit
def mul_rn(a, b):
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0,$1,$2;", constraints="=f,f,f", args=[a, b],
        dtype=tl.float32, is_pure=True, pack=1,
    )

@tr.jit
def add_rn(a, b):
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0,$1,$2;", constraints="=f,f,f", args=[a, b],
        dtype=tl.float32, is_pure=True, pack=1,
    )
