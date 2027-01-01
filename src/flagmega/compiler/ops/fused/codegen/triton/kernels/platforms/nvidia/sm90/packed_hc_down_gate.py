# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""IQ4_XS low-rank projection with fused head and injection outputs."""

import triton
import triton.language as tl

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.dispatch import iq4_xs_dp4a_rows


@triton.jit
def packed_hc_down_gate(
    source, weights, head, gate, rows, K: tl.constexpr, RANK: tl.constexpr, STREAMS: tl.constexpr,
    WARPS: tl.constexpr, ALIGNMENT: tl.constexpr, WIDE_SOURCE: tl.constexpr,
    HEAD_SCALE: tl.constexpr, GATE_IN_SCALE: tl.constexpr, GATE_OUT_SCALE: tl.constexpr,
):
    width: tl.constexpr = RANK + STREAMS
    row_bytes: tl.constexpr = K // 256 * 136
    for task in tl.range(tl.program_id(0), rows * width, tl.num_programs(0)):
        token = task // width
        row = task % width
        iq4_xs_dp4a_rows(
            source + token * K, weights + row.to(tl.int64) * row_bytes, head + token * RANK,
            K, 1, WARPS, ALIGNMENT, WIDE_SOURCE, SCHEDULE="fp32_simt",
            inject_result=gate + token * STREAMS, output_row=row, UP_RANK=RANK,
            DOWN_SCALE=HEAD_SCALE, INJECT_IN_SCALE=GATE_IN_SCALE, INJECT_OUT_SCALE=GATE_OUT_SCALE,
        )
