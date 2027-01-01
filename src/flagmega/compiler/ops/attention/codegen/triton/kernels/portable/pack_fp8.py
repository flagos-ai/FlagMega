# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""One e4m3 payload and one FP16 scale per KV token and head."""

import triton
import triton.language as tl


@triton.jit
def pack_fp8_kv(x):
    # Bound both operands so the 256-wide QK product fits in an FP16 MMA output.
    # Store the rounded scale used for quantization, including for tiny rows.
    scale = tl.clamp(tl.max(tl.abs(x), 0) / 15.0, 2.0 ** -24, 65504.0).to(tl.float16)
    codes = tl.clamp(x / scale.to(tl.float32), -15.0, 15.0).to(tl.float8e4nv)
    return codes.to(tl.uint8, bitcast=True), scale


@triton.jit
def store_fp8_kv_row(src, plane, row, stride: tl.constexpr, scale_offset: tl.constexpr, dim: tl.constexpr):
    col = tl.arange(0, dim)
    x = tl.load(src + col * stride).to(tl.float32)
    codes, scale = pack_fp8_kv(x)
    tl.store(plane + row * dim + col, codes)
    tl.store((plane + scale_offset).to(tl.pointer_type(tl.float16)) + row, scale)
