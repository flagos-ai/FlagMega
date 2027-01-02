// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <cstddef>

namespace flagmega_k230_cpu {

// Output may alias gate, but must not overlap up.
void silu_product_f32(const float * gate, const float * up, int64_t elements, float * output);

} // namespace flagmega_k230_cpu
