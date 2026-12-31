# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Software E4M3FN roundtrip for finite dynamic-FP8 activation units."""

import triton
import triton.language as tl


@triton.jit
def fp8_roundtrip(value):
    # The input is clamped to the finite E4M3FN range. Round normals to
    # three fraction bits and subnormals to multiples of 2**-9.
    bits = value.to(tl.int32, bitcast=True)
    magnitude = bits & 0x7fffffff
    normal_bits = (magnitude + 0x7ffff + ((magnitude >> 20) & 1)) & 0x7ff00000
    subnormal = magnitude < 0x3c800000
    units = tl.where(subnormal, magnitude.to(tl.float32, bitcast=True), 0.0) * 512.0
    lower = tl.floor(units)
    delta = units - lower
    nearest = lower + ((delta > 0.5) | ((delta == 0.5) & ((lower.to(tl.int32) & 1) != 0)))
    subnormal_bits = (nearest * 0.001953125).to(tl.int32, bitcast=True)
    payload = tl.where(subnormal, subnormal_bits, normal_bits)
    result = ((bits & -2147483648) | payload).to(tl.float32, bitcast=True)
    return tl.where(magnitude > 0x7f800000, value, result)
