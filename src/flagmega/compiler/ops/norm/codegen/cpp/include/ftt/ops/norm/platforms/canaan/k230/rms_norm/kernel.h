// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <cstddef>

namespace flagmega_k230_cpu {

void rms_norm_f32(const float * input, const float * weight, int64_t rows, int64_t columns,
                  float epsilon, float * output, float weight_bias = 0.0f);

} // namespace flagmega_k230_cpu
