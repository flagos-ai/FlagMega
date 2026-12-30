# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable FP4 E2M1 dequantization primitive for Triton kernels."""

import triton
import triton.language as tl


@triton.jit
def decode_e2m1(code):
    # Nibble lookup of twice the magnitude: 0, 1, 2, 3, 4, 6, 8, 12.
    magnitude = (0xC8643210 >> (4 * (code.to(tl.uint32) & 7))) & 15
    decoded = 0.5 * magnitude
    return tl.where((code & 8) != 0, -decoded, decoded)
