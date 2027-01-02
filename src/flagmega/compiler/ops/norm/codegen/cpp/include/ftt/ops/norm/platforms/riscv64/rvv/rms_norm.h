/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <ftt/arch/riscv64/primitive_ops.h>
#include <cstddef>

namespace ftt::ops::riscv64_rvv {

inline float mean_square_row_f32(const float *input, size_t columns) noexcept {
#if (defined(__riscv_vector) || defined(FTT_RVV)) && defined(__riscv_v_elen_fp) && __riscv_v_elen_fp >= 64
    return ftt::riscv64::mean_square_f32_rvv(input, columns);
#else
    double sum = 0.0;
    for (size_t i = 0; i < columns; ++i) {
        sum += static_cast<double>(input[i] * input[i]);
    }
    return static_cast<float>(sum / static_cast<double>(columns));
#endif
}

inline void rms_scale_row_f32(const float *input, const float *weight, size_t columns,
                              float inverse, float *output) noexcept {
#if defined(__riscv_vector) || defined(FTT_RVV)
    ftt::riscv64::rms_scale_f32_rvv(input, weight, columns, inverse, output);
#else
    for (size_t i = 0; i < columns; ++i) {
        output[i] = (input[i] * inverse) * weight[i];
    }
#endif
}

inline void rms_scale_row_f32(const float *input, const float *weight, size_t columns,
                              float inverse, float weight_bias, float *output) noexcept {
#if defined(__riscv_vector) || defined(FTT_RVV)
    ftt::riscv64::rms_scale_f32_rvv(input, weight, columns, inverse, weight_bias, output);
#else
    for (size_t i = 0; i < columns; ++i) {
        output[i] = (input[i] * inverse) * (weight[i] + weight_bias);
    }
#endif
}

} // namespace ftt::ops::riscv64_rvv
