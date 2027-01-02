// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <cstddef>

namespace flagmega_k230_cpu {

void greedy_f32(const float * logits, int64_t rows, int64_t vocabulary, int32_t * output);

} // namespace flagmega_k230_cpu
