# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""IQ4_XS single-block projection and weighted stream reduction."""

import triton
import triton.language as tl

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.fp32 import (
    _flagmega_iq4_k256_collapse_fp32,
)


@triton.jit
def packed_hc_stream_collapse(
    head, weights, norm, result, rows, WIDTH: tl.constexpr, STREAMS: tl.constexpr,
    TILE: tl.constexpr, WARPS: tl.constexpr, ALIGNMENT: tl.constexpr, WIDE_HEAD: tl.constexpr,
    STREAM_SCALE: tl.constexpr,
):
    tl.static_assert(WIDTH % TILE == 0)
    tiles: tl.constexpr = WIDTH // TILE
    for task in tl.range(tl.program_id(0), rows * tiles, tl.num_programs(0)):
        row = task // tiles
        start = task % tiles * TILE
        _flagmega_iq4_k256_collapse_fp32(
            head + row * 256, weights, norm + row * STREAMS * WIDTH, result + row * WIDTH,
            start, WIDTH, STREAMS, TILE, WARPS, ALIGNMENT, WIDE_HEAD, STREAM_SCALE,
        )
