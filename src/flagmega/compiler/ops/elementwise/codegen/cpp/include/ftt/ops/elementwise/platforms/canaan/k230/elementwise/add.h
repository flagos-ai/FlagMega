// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <cstddef>

namespace flagmega_k230_cpu {

void add_f32(const float * lhs, const float * rhs, int64_t elements, float * output);

} // namespace flagmega_k230_cpu
