/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../../compiler_defs.h"
#include "../../dtype.h"
#include <cstddef>
#include <cstdint>

#if defined(__riscv_vector) || defined(FTT_RVV)
#include <riscv_vector.h>
#endif

namespace ftt::riscv64 {

// Canonical FP32 -> IEEE-754 FP16 conversion preserving NaN sign with canonical payload.
FTT_HOST_DEVICE inline uint16_t narrow_f16(float value) noexcept {
    const uint32_t bits = detail::copy_bits<uint32_t>(value);
    return (bits & 0x7fffffffu) > 0x7f800000u
        ? uint16_t((bits >> 16 & 0x8000u) | 0x7e00u)
        : f32_to_f16(value);
}

FTT_HOST_DEVICE inline void narrow_f16_row(const float *input, uint16_t *output, size_t count) noexcept {
    for (size_t i = 0; i < count; ++i) {
        output[i] = narrow_f16(input[i]);
    }
}

#if defined(__riscv)
// RVV floating-point conversions read frm. Set round-to-nearest-even once for
// a batch and restore the caller's mode without changing accrued flags.
class scoped_rvv_rne {
public:
    scoped_rvv_rne() noexcept { asm volatile("fsrmi %0, 0" : "=r"(previous_) :: "memory"); }
    ~scoped_rvv_rne() noexcept { asm volatile("fsrm %0" :: "r"(previous_) : "memory"); }
    scoped_rvv_rne(const scoped_rvv_rne &) = delete;
    scoped_rvv_rne &operator=(const scoped_rvv_rne &) = delete;

private:
    unsigned previous_;
};
#endif

#if defined(__riscv_vector) || defined(FTT_RVV)

inline void add_f32_rvv(const float *lhs, const float *rhs, size_t elements, float *output) noexcept {
    for (size_t i = 0; i < elements;) {
        const size_t vl = __riscv_vsetvl_e32m8(elements - i);
        const auto a = __riscv_vle32_v_f32m8(lhs + i, vl);
        const auto b = __riscv_vle32_v_f32m8(rhs + i, vl);
        __riscv_vse32_v_f32m8(output + i, __riscv_vfadd_vv_f32m8(a, b, vl), vl);
        i += vl;
    }
}

#if defined(__riscv_v_elen_fp) && __riscv_v_elen_fp >= 64
// Square in FP32 and accumulate in FP64 with VLA widening reduction.
inline float mean_square_f32_rvv(const float *input, size_t columns) noexcept {
    const size_t vlmax = __riscv_vsetvlmax_e64m8();
    auto acc = __riscv_vfmv_v_f_f64m8(0.0, vlmax);
    for (size_t i = 0; i < columns;) {
        const size_t vl = __riscv_vsetvl_e32m4(columns - i);
        const auto value = __riscv_vle32_v_f32m4(input + i, vl);
        const auto square = __riscv_vfmul_vv_f32m4(value, value, vl);
        const auto wide = __riscv_vfwcvt_f_f_v_f64m8(square, vl);
        acc = __riscv_vfadd_vv_f64m8_tu(acc, acc, wide, vl);
        i += vl;
    }
    const auto seed = __riscv_vfmv_v_f_f64m1(0.0, 1);
    const double sum = __riscv_vfmv_f_s_f64m1_f64(__riscv_vfredusum_vs_f64m8_f64m1(acc, seed, vlmax));
    return static_cast<float>(sum / static_cast<double>(columns));
}
#endif

inline void rms_scale_f32_rvv(const float *input, const float *weight, size_t columns,
                              float inverse, float *output) noexcept {
    for (size_t i = 0; i < columns;) {
        const size_t vl = __riscv_vsetvl_e32m4(columns - i);
        const auto x = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(input + i, vl), inverse, vl);
        const auto w = __riscv_vle32_v_f32m4(weight + i, vl);
        __riscv_vse32_v_f32m4(output + i, __riscv_vfmul_vv_f32m4(x, w, vl), vl);
        i += vl;
    }
}

inline void rms_scale_f32_rvv(const float *input, const float *weight, size_t columns,
                              float inverse, float weight_bias, float *output) noexcept {
    for (size_t i = 0; i < columns;) {
        const size_t vl = __riscv_vsetvl_e32m4(columns - i);
        const auto x = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(input + i, vl), inverse, vl);
        const auto w = __riscv_vfadd_vf_f32m4(__riscv_vle32_v_f32m4(weight + i, vl), weight_bias, vl);
        __riscv_vse32_v_f32m4(output + i, __riscv_vfmul_vv_f32m4(x, w, vl), vl);
        i += vl;
    }
}

// Ordered argmax: retains the first maximum; retains index 0 if values[0] is NaN
// and ignores subsequent NaNs (matching ftt::ukernels::u_ordered_argmax).
inline dim_t ordered_argmax_f32_rvv(const float *values, dim_t count) noexcept {
    if (count <= 0) {
        return 0;
    }
    dim_t best = 0;
    float maximum = values[0];
    for (dim_t i = 0; i < count;) {
        const size_t vl = __riscv_vsetvl_e32m4(static_cast<size_t>(count - i));
        const auto v = __riscv_vle32_v_f32m4(values + i, vl);
        const auto seed = __riscv_vfmv_v_f_f32m1(maximum, 1);
        const float peak = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(v, seed, vl));
        if (peak > maximum) {
            maximum = peak;
            best = i + static_cast<dim_t>(__riscv_vfirst_m_b8(__riscv_vmfeq_vf_f32m4_b8(v, peak, vl), vl));
        }
        i += static_cast<dim_t>(vl);
    }
    return best;
}

// NaN-first argmax: matches torch.argmax / np.argmax (first NaN wins; ties pick lowest index).
inline dim_t argmax_nan_first_f32_rvv(const float *values, dim_t count) noexcept {
    if (count <= 0) {
        return 0;
    }
    dim_t best = 0;
    float score = values[0];
    if (score != score) {
        return 0;
    }
    for (dim_t i = 1; i < count;) {
        const size_t vl = __riscv_vsetvl_e32m8(static_cast<size_t>(count - i));
        const auto v = __riscv_vle32_v_f32m8(values + i, vl);
        const long nan = __riscv_vfirst_m_b4(__riscv_vmfne_vv_f32m8_b4(v, v, vl), vl);
        if (nan >= 0) {
            return i + static_cast<dim_t>(nan);
        }
        const auto seed = __riscv_vfmv_v_f_f32m1(score, 1);
        const float maximum = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m8_f32m1(v, seed, vl));
        if (maximum > score) {
            best = i + static_cast<dim_t>(__riscv_vfirst_m_b4(__riscv_vmfeq_vf_f32m8_b4(v, maximum, vl), vl));
            score = maximum;
        }
        i += static_cast<dim_t>(vl);
    }
    return best;
}

#if defined(__riscv_zvfh)

inline void narrow_f16_row_rvv(const float *input, uint16_t *output, size_t count) noexcept {
    for (size_t i = 0; i < count;) {
        const size_t vl = __riscv_vsetvl_e32m2(count - i);
        const auto values = __riscv_vle32_v_f32m2(input + i, vl);
        const auto halves = __riscv_vfncvt_f_f_w_f16m1(values, vl);
        __riscv_vse16_v_u16m1(output + i, __riscv_vreinterpret_v_f16m1_u16m1(halves), vl);
        i += vl;
    }
}

inline void scale_f16_rvv(_Float16 *output, float value, size_t count) noexcept {
    const auto scale = static_cast<_Float16>(value);
    for (size_t i = 0; i < count;) {
        const size_t vl = __riscv_vsetvl_e16m4(count - i);
        const auto y = __riscv_vle16_v_f16m4(output + i, vl);
        __riscv_vse16_v_f16m4(output + i, __riscv_vfmul_vf_f16m4(y, scale, vl), vl);
        i += vl;
    }
}

inline void mad_f16_rvv(_Float16 *output, const _Float16 *input, float value, size_t count) noexcept {
    const auto scale = static_cast<_Float16>(value);
    for (size_t i = 0; i < count;) {
        const size_t vl = __riscv_vsetvl_e16m4(count - i);
        const auto x = __riscv_vle16_v_f16m4(input + i, vl);
        const auto y = __riscv_vle16_v_f16m4(output + i, vl);
        __riscv_vse16_v_f16m4(output + i, __riscv_vfmacc_vf_f16m4(y, scale, x, vl), vl);
        i += vl;
    }
}

#endif // defined(__riscv_zvfh)
#endif // defined(__riscv_vector) || defined(FTT_RVV)

} // namespace ftt::riscv64
