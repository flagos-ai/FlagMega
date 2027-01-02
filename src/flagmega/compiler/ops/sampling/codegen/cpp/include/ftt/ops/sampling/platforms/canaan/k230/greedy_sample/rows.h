// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <ftt/ops/sampling/platforms/canaan/k230/greedy_sample/kernel.h>
#include <flagmega/platforms/canaan/k230/validation.h>

namespace flagmega_k230_cpu {

namespace {

void greedy_rows_f32(const float * logits, int64_t rows, int64_t vocabulary, int32_t * output) {
    matrix_shape(rows, vocabulary);
    require(logits && output, "K230 CPU missing greedy row input/output");
    for (int64_t row = 0; row < rows; ++row) {
        greedy_f32(logits + row * vocabulary, 1, vocabulary, output + row);
    }
}

} // namespace

} // namespace flagmega_k230_cpu
