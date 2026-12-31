# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA bounded-angle FP32 sincos Triton helper."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _trig_fma(a, b, c):
    return tl.inline_asm_elementwise(
        "fma.rn.ftz.f32 $0, $1, $2, $3;",
        constraints="=f,f,f,f",
        args=[a, b, c],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _trig_constant(bits: tl.constexpr):
    return tl.full((), bits, tl.uint32).to(tl.float32, bitcast=True)


@triton.jit
def bounded_sincos(angle):
    """NVIDIA libdevice's exact FP32 finite-angle path with shared reduction."""
    quadrant = tl.inline_asm_elementwise(
        "cvt.rni.ftz.s32.f32 $0, $1;",
        constraints="=r,f",
        args=[angle * _trig_constant(0x3F22F983)],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    multiple = quadrant.to(tl.float32)
    reduced = _trig_fma(multiple, _trig_constant(0xBFC90FDA), angle)
    reduced = _trig_fma(multiple, _trig_constant(0xB3A22168), reduced)
    reduced = _trig_fma(multiple, _trig_constant(0xA7C234C5), reduced)
    square = tl.inline_asm_elementwise(
        "mul.rn.ftz.f32 $0, $1, $1;",
        constraints="=f,f",
        args=[reduced],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    cosine_poly = _trig_fma(_trig_constant(0x37CBAC00), square, _trig_constant(0xBAB607ED))
    cosine_poly = _trig_fma(cosine_poly, square, _trig_constant(0x3D2AAABB))
    cosine_poly = _trig_fma(cosine_poly, square, _trig_constant(0xBEFFFFFF))
    cosine = _trig_fma(cosine_poly, _trig_fma(square, 1.0, 0.0), 1.0)
    sine_poly = _trig_fma(_trig_constant(0xB94D4153), square, _trig_constant(0x3C0885E4))
    sine_poly = _trig_fma(sine_poly, square, _trig_constant(0xBE2AAAA8))
    sine = _trig_fma(sine_poly, _trig_fma(square, reduced, 0.0), reduced)
    cosine_value = tl.where((quadrant & 1) != 0, sine, cosine)
    sine_value = tl.where((quadrant & 1) != 0, cosine, sine)
    cosine_value = tl.where(((quadrant + 1) & 2) != 0, _trig_fma(cosine_value, -1.0, 0.0), cosine_value)
    sine_value = tl.where((quadrant & 2) != 0, _trig_fma(sine_value, -1.0, 0.0), sine_value)
    return cosine_value, sine_value


__all__ = ["bounded_sincos"]
