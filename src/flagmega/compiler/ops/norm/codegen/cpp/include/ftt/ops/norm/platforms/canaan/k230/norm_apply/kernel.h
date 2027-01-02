// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <cstddef>

namespace flagmega_k230_cpu {

// Initial native normalization accepts zero bias only.
void norm_apply_f32(const float * input, const float * mean_square, const float * scale, const float * bias,
                    int64_t rows, int64_t columns, float epsilon, float * output);

} // namespace flagmega_k230_cpu
