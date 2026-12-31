# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable int8 KV-cache quantization Triton helper."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def pack_int8_kv(x, scale, HEAD_DIM: tl.constexpr):
    units = x / scale.to(tl.float32)[:, None]
    units = tl.clamp(tl.where(units == units, units, 0.0), -128.0, 127.0)  # noqa: PLR0124
    lower = tl.floor(units)
    fraction = units - lower
    round_up = (fraction > 0.5) | ((fraction == 0.5) & ((lower.to(tl.int32) & 1) != 0))
    return (lower + round_up.to(tl.float32)).to(tl.int8).to(tl.uint8, bitcast=True).reshape(HEAD_DIM)


__all__ = ["pack_int8_kv"]
