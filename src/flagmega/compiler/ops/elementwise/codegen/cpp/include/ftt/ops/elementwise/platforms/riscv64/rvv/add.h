/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <ftt/arch/riscv64/primitive_ops.h>
#include <cstddef>

namespace ftt::ops::riscv64_rvv {

inline void add_f32(const float *lhs, const float *rhs, size_t elements, float *output) noexcept {
#if defined(__riscv_vector) || defined(FTT_RVV)
    ftt::riscv64::add_f32_rvv(lhs, rhs, elements, output);
#else
    for (size_t i = 0; i < elements; ++i) {
        output[i] = lhs[i] + rhs[i];
    }
#endif
}

} // namespace ftt::ops::riscv64_rvv
