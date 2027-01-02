// Copyright 2026 FlagOS Contributors
// Portions Copyright (c) 2023-2026 The ggml authors
// SPDX-License-Identifier: MIT
// Numerical source: ggml CPU ops.cpp and vec.h (MIT, ggml authors).
#include <ftt/ops/norm/platforms/canaan/k230/norm_stats/kernel.h>
#include <flagmega/platforms/canaan/k230/validation.h>
#include <ftt/ops/norm/platforms/canaan/k230/norm_stats/detail.h>

namespace flagmega_k230_cpu {

void norm_stats_f32(const float * input, int64_t rows, int64_t columns, float * mean_square) {
    matrix_shape(rows, columns);
    require(input && mean_square, "K230 CPU missing norm statistics input/output");
    for (int64_t row = 0; row < rows; ++row) {
        mean_square[row] = mean_square_row(input + row * columns, columns);
    }
}

} // namespace flagmega_k230_cpu
