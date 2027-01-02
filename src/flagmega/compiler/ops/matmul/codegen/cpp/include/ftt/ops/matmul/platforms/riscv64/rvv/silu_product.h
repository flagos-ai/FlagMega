/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <ftt/arch/riscv64/primitive_ops_math.h>
#include <ftt/vector_traits.h>
#include <cstddef>

namespace ftt::ops::riscv64_rvv {

template <ftt::math_policy Policy = ftt::math_policy::exact>
inline void silu_product_f32(const float *gate, const float *up, size_t elements, float *output) noexcept {
#if defined(__riscv_vector) || defined(FTT_RVV)
    ftt::riscv64::sigmoid_or_silu_span<Policy>(gate, output, elements, true, up);
#else
    for (size_t i = 0; i < elements; ++i) {
        output[i] = (gate[i] / (1.0f + __builtin_expf(-gate[i]))) * up[i];
    }
#endif
}

} // namespace ftt::ops::riscv64_rvv
