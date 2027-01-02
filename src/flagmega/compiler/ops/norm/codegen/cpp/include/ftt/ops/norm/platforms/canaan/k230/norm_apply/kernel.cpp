// Copyright 2026 FlagOS Contributors
// Portions Copyright (c) 2023-2026 The ggml authors
// SPDX-License-Identifier: MIT
// Numerical source: ggml CPU ops.cpp and vec.h (MIT, ggml authors).
#include <ftt/ops/norm/platforms/canaan/k230/norm_apply/kernel.h>
#include <flagmega/platforms/canaan/k230/validation.h>
#include <ftt/ops/norm/platforms/canaan/k230/norm_apply/detail.h>
#include <ftt/ops/norm/platforms/riscv64/rvv/rms_norm.h>
#include <cmath>

namespace flagmega_k230_cpu {

void norm_apply_f32(const float * input, const float * mean_square, const float * scale, const float * bias,
                    int64_t rows, int64_t columns, float epsilon, float * output) {
    matrix_shape(rows, columns);
    check_epsilon(epsilon);
    require(input && mean_square && scale && bias && output, "K230 CPU missing norm apply input/output");
    for (int64_t column = 0; column < columns; ++column) {
        require(bias[column] == 0.0f, "K230 CPU native norm requires zero bias");
    }
    for (int64_t row = 0; row < rows; ++row) {
        const float inverse = 1.0f / sqrtf(mean_square[row] + epsilon);
        ftt::ops::riscv64_rvv::rms_scale_row_f32(
            input + row * columns, scale, static_cast<size_t>(columns), inverse, output + row * columns);
    }
}

} // namespace flagmega_k230_cpu
