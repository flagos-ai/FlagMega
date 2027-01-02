// Copyright 2026 FlagOS Contributors
// Portions Copyright (c) 2023-2026 The ggml authors
// SPDX-License-Identifier: MIT
// Numerical source: ggml CPU ops.cpp and vec.h (MIT, ggml authors).
#include <ftt/ops/sampling/platforms/canaan/k230/greedy_sample/kernel.h>
#include <ftt/ops/sampling/platforms/riscv64/rvv/greedy_sample.h>
#include <flagmega/platforms/canaan/k230/validation.h>

namespace flagmega_k230_cpu {

void greedy_f32(const float * logits, int64_t rows, int64_t vocabulary, int32_t * output) {
    matrix_shape(rows, vocabulary);
    require(logits && output, "K230 CPU missing greedy input/output");
    for (int64_t row = 0; row < rows; ++row) {
        output[row] = ftt::ops::riscv64_rvv::argmax_row_f32(
            logits + row * vocabulary, static_cast<size_t>(vocabulary));
    }
}

} // namespace flagmega_k230_cpu
