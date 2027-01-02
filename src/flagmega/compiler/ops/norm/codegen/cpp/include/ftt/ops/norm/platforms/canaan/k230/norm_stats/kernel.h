// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <cstddef>

namespace flagmega_k230_cpu {

void norm_stats_f32(const float * input, int64_t rows, int64_t columns, float * mean_square);

} // namespace flagmega_k230_cpu
