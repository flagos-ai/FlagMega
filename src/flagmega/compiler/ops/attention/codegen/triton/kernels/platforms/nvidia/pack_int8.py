# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA PTX int8 KV-cache quantization Triton helper."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def pack_int8_kv(x, scale, HEAD_DIM: tl.constexpr):
    return (
        tl.inline_asm_elementwise(
            "cvt.rni.sat.s8.f32 $0, $1;",
            "=r,f",
            [x / scale.to(tl.float32)[:, None]],
            dtype=tl.int32,
            is_pure=True,
            pack=1,
        )
        .to(tl.int8)
        .to(tl.uint8, bitcast=True)
        .reshape(HEAD_DIM)
    )


__all__ = ["pack_int8_kv"]
