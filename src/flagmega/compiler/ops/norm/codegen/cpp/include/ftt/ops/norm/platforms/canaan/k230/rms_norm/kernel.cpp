// Copyright 2026 FlagOS Contributors
// Portions Copyright (c) 2023-2026 The ggml authors
// SPDX-License-Identifier: MIT
// Numerical source: ggml CPU ops.cpp and vec.h (MIT, ggml authors).
#include <ftt/ops/norm/platforms/canaan/k230/rms_norm/kernel.h>
#include <flagmega/platforms/canaan/k230/validation.h>
#include <ftt/ops/norm/platforms/canaan/k230/norm_stats/detail.h>
#include <ftt/ops/norm/platforms/canaan/k230/norm_apply/detail.h>
#include <ftt/ops/norm/platforms/riscv64/rvv/rms_norm.h>
#include <cmath>

namespace flagmega_k230_cpu {

void rms_norm_f32(const float * input, const float * weight, int64_t rows, int64_t columns,
                  float epsilon, float * output, float weight_bias) {
    matrix_shape(rows, columns);
    check_epsilon(epsilon);
    require(input && weight && output, "K230 CPU missing RMSNorm input/output");
    for (int64_t row = 0; row < rows; ++row) {
        const float inverse = 1.0f / sqrtf(mean_square_row(input + row * columns, columns) + epsilon);
        ftt::ops::riscv64_rvv::rms_scale_row_f32(
            input + row * columns, weight, static_cast<size_t>(columns), inverse, weight_bias, output + row * columns);
    }
}

} // namespace flagmega_k230_cpu
