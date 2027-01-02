/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <ftt/arch/riscv64/primitive_ops.h>
#include <cstddef>
#include <cstdint>

namespace ftt::ops::riscv64_rvv {

// NaN-first argmax matching torch.argmax / np.argmax (lowest index wins ties).
inline int32_t argmax_row_f32(const float *values, size_t count) noexcept {
#if defined(__riscv_vector) || defined(FTT_RVV)
    return static_cast<int32_t>(ftt::riscv64::argmax_nan_first_f32_rvv(values, static_cast<dim_t>(count)));
#else
    int32_t best = 0;
    for (size_t i = 1; i < count; ++i) {
        const bool best_nan = values[best] != values[best];
        const bool cur_nan = values[i] != values[i];
        if (!best_nan && (cur_nan || values[i] > values[best])) {
            best = static_cast<int32_t>(i);
        }
    }
    return best;
#endif
}

} // namespace ftt::ops::riscv64_rvv
