# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Triton JIT constexpr names follow the generated launch ABI.
"""Prepare the GGML DS4 activation groups once for a Hopper Q5_K projection."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm90.native_projection import (
    native_projection,
    q8_1_codes_scale_sum,
)


@triton.jit
def q5_k_ds4_prepared(source, weight, output, prepared, groups, WIDTH: tl.constexpr, K: tl.constexpr,
                      TILE_N: tl.constexpr, WEIGHT_ROW_STRIDE: tl.constexpr, PHASE: tl.constexpr):
    if PHASE == "prepare":
        layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [1, 32], [4, 1], [1, 0])
        group_layout: tl.constexpr = tle.gpu.SlicedEncoding(1, layout)
        lane_layout: tl.constexpr = tle.gpu.SlicedEncoding(0, layout)
        group = 4 * tl.program_id(0) + tle.gpu.set_layout(tl.arange(0, 4), group_layout)
        lane = tle.gpu.set_layout(tl.arange(0, 32), lane_layout)
        offset = group[:, None] * 32 + lane[None, :]
        codes, scale, group_sum = q8_1_codes_scale_sum(tl.load(source + offset).to(tl.float32), 1)
        tl.store(prepared + offset, codes)
        tl.store(groups + group, scale.to(tl.float16))
        tl.store(groups + K // 32 + group, group_sum.to(tl.float16))
    else:
        native_projection(
            source, weight, output, 1, WIDTH, K, TILE_N, K, WEIGHT_ROW_STRIDE, WIDTH, "q5_k", "ggml_q8_1_ds4",
            prepared_codes=prepared, prepared_group_values=groups,
        )
