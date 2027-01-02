/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <ftt/arch/riscv64/primitive_ops.h>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ftt::ops::riscv64_rvv {

// Normalize and apply split-half RoPE to one head vector.
// Output may be float (for queries) or uint16_t FP16 (for cached keys).
template <class Output>
inline void normalize_and_rotate_f32(const float *input, const float *scale,
                                     const float *cosine, const float *sine,
                                     size_t half, float inverse, Output *output) noexcept {
    static_assert(std::is_same_v<Output, float> || std::is_same_v<Output, uint16_t>,
                  "normalize_and_rotate_f32 supports float or uint16_t FP16 output.");
#if (defined(__riscv_vector) || defined(FTT_RVV)) && defined(__riscv_zvfh)
    for (size_t i = 0; i < half;) {
        const size_t vl = __riscv_vsetvl_e32m4(half - i);
        auto x0 = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(input + i, vl), inverse, vl);
        auto x1 = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(input + half + i, vl), inverse, vl);
        x0 = __riscv_vfmul_vv_f32m4(x0, __riscv_vle32_v_f32m4(scale + i, vl), vl);
        x1 = __riscv_vfmul_vv_f32m4(x1, __riscv_vle32_v_f32m4(scale + half + i, vl), vl);
        const auto c = __riscv_vle32_v_f32m4(cosine + i, vl);
        const auto s = __riscv_vle32_v_f32m4(sine + i, vl);
        const auto y0 = __riscv_vfmsac_vv_f32m4(__riscv_vfmul_vv_f32m4(x1, s, vl), x0, c, vl);
        const auto y1 = __riscv_vfmacc_vv_f32m4(__riscv_vfmul_vv_f32m4(x1, c, vl), x0, s, vl);
        if constexpr (std::is_same_v<Output, float>) {
            __riscv_vse32_v_f32m4(output + i, y0, vl);
            __riscv_vse32_v_f32m4(output + half + i, y1, vl);
        } else {
            const auto h0 = __riscv_vfncvt_f_f_w_f16m2(y0, vl);
            const auto h1 = __riscv_vfncvt_f_f_w_f16m2(y1, vl);
            __riscv_vse16_v_u16m2(output + i, __riscv_vreinterpret_v_f16m2_u16m2(h0), vl);
            __riscv_vse16_v_u16m2(output + half + i, __riscv_vreinterpret_v_f16m2_u16m2(h1), vl);
        }
        i += vl;
    }
#else
    for (size_t i = 0; i < half; ++i) {
        const float x0 = (input[i] * inverse) * scale[i];
        const float x1 = (input[half + i] * inverse) * scale[half + i];
        const float y0 = x0 * cosine[i] - x1 * sine[i];
        const float y1 = x0 * sine[i] + x1 * cosine[i];
        if constexpr (std::is_same_v<Output, float>) {
            output[i] = y0;
            output[half + i] = y1;
        } else {
            output[i] = ftt::riscv64::narrow_f16(y0);
            output[half + i] = ftt::riscv64::narrow_f16(y1);
        }
    }
#endif
}

} // namespace ftt::ops::riscv64_rvv
