/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../../compiler_defs.h"
#include "../../vector_traits.h"
#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(__riscv_vector) || defined(FTT_RVV)
#include <riscv_vector.h>

namespace ftt::riscv64 {

// Evaluate exp(-magnitude) for magnitudes in [0, 87] using a relative-error
// minimax polynomial on [-ln(2)/2, ln(2)/2].
inline vfloat32m4_t exp_negative_rvv(vfloat32m4_t magnitude, size_t vl) noexcept {
    const auto log2 = __riscv_vfmul_vf_f32m4(magnitude, 1.4426950408889634f, vl);
    const auto whole = __riscv_vfcvt_rtz_x_f_v_i32m4(__riscv_vfadd_vf_f32m4(log2, .5f, vl), vl);
    const auto n = __riscv_vfcvt_f_x_v_f32m4(whole, vl);
    const auto t = __riscv_vfmacc_vf_f32m4(__riscv_vfneg_v_f32m4(magnitude, vl), .6931471805599453f, n, vl);
    const auto exponent = __riscv_vsll_vx_i32m4(__riscv_vrsub_vx_i32m4(whole, 127, vl), 23, vl);
    auto polynomial = __riscv_vfmv_v_f_f32m4(.04145860672f, vl);
    constexpr float coeffs[4] = {.16790907085f, .50004357100f, .99996340275f, .99999928474f};
    for (float coefficient : coeffs) {
        polynomial = __riscv_vfmadd_vv_f32m4(polynomial, t, __riscv_vfmv_v_f_f32m4(coefficient, vl), vl);
    }
    return __riscv_vfmul_vv_f32m4(polynomial, __riscv_vreinterpret_v_i32m4_f32m4(exponent), vl);
}

inline vfloat32m4_t sigmoid_rvv(vfloat32m4_t x, size_t vl) noexcept {
    const auto magnitude = __riscv_vfmin_vf_f32m4(__riscv_vfabs_v_f32m4(x, vl), 87.f, vl);
    const auto exp = exp_negative_rvv(magnitude, vl);
    const auto denom = __riscv_vfadd_vf_f32m4(exp, 1.f, vl);
    const auto estimate = __riscv_vfrec7_v_f32m4(denom, vl);
    const auto correction = __riscv_vfnmsac_vv_f32m4(__riscv_vfmv_v_f_f32m4(2.f, vl), denom, estimate, vl);
    const auto refined = __riscv_vfmul_vv_f32m4(estimate, correction, vl);
    const auto residual = __riscv_vfnmsac_vv_f32m4(__riscv_vfmv_v_f_f32m4(1.f, vl), denom, refined, vl);
    const auto inv = __riscv_vfmacc_vv_f32m4(refined, refined, residual, vl);
    const auto signed_result = __riscv_vmerge_vvm_f32m4(
        inv, __riscv_vfmul_vv_f32m4(exp, inv, vl), __riscv_vmflt_vf_f32m4_b8(x, 0.f, vl), vl);
    return __riscv_vmerge_vvm_f32m4(signed_result, x, __riscv_vmfne_vv_f32m4_b8(x, x, vl), vl);
}

template <class V>
[[gnu::always_inline]] inline V fast_exp(V x, size_t vl) noexcept {
    const auto y = __riscv_vfmul(x, 0x1.715476p+0f, vl);
    const auto n = __riscv_vfcvt_x(y, vl);
    const auto r = __riscv_vfsub(y, __riscv_vfcvt_f(n, vl), vl);
    const auto bits = __riscv_vsll(__riscv_vadd(n, 127, vl), 23, vl);
    const auto scale = [&] {
        if constexpr (std::is_same_v<V, vfloat32m8_t>) {
            return __riscv_vreinterpret_v_i32m8_f32m8(bits);
        } else if constexpr (std::is_same_v<V, vfloat32m4_t>) {
            return __riscv_vreinterpret_v_i32m4_f32m4(bits);
        } else {
            return __riscv_vreinterpret_v_i32m2_f32m2(bits);
        }
    }();
    auto poly = __riscv_vfadd(__riscv_vfmul(r, 0.0551716691f, vl), 0.242611122f, vl);
    poly = __riscv_vfadd(__riscv_vfmul(poly, r, vl), 0.693260985f, vl);
    poly = __riscv_vfadd(__riscv_vfmul(poly, r, vl), 0.999928074f, vl);
    return __riscv_vfmul(poly, scale, vl);
}

template <class V>
[[gnu::always_inline]] inline V fast_reciprocal(V divisor, size_t vl) noexcept {
    const auto estimate = __riscv_vfrec7(divisor, vl);
    const auto residual = __riscv_vfrsub(__riscv_vfmul(divisor, estimate, vl), 2.0f, vl);
    return __riscv_vfmul(estimate, residual, vl);
}

template <class V>
[[gnu::always_inline]] inline V fast_sigmoid_or_silu(V x, size_t vl, bool silu) noexcept {
    const auto bounded = __riscv_vfmin(__riscv_vfmax(__riscv_vfneg(x, vl), -16.0f, vl), 16.0f, vl);
    const auto reciprocal = fast_reciprocal(__riscv_vfadd(fast_exp(bounded, vl), 1.0f, vl), vl);
    return silu ? __riscv_vfmul(x, reciprocal, vl) : reciprocal;
}

[[gnu::cold, gnu::noinline]] inline void fix_activation_range(
    const float *input, float *output, size_t count, bool silu) noexcept {
    for (size_t i = 0; i < count; ++i) {
        if (!(__builtin_fabsf(input[i]) <= 87.f)) {
            output[i] = (silu ? input[i] : 1.0f) / (1.0f + __builtin_expf(-input[i]));
        }
    }
}

// Forward-declare activation_exp so detail_math::fix_activation_range stays
// 100% vector-register resident (zero stack buffers, zero libm calls, zero
// vlenb-scaled register spills at any VLEN).
[[gnu::always_inline]] inline vfloat32m4_t activation_exp(vfloat32m4_t x, size_t vl) noexcept;
[[gnu::always_inline]] inline vfloat32m2_t activation_exp(vfloat32m2_t x, size_t vl) noexcept;

namespace detail_math {

// glibc expf lookup table (EXP2F_TABLE_BITS = 5) for bit-aligned exact expf rows.
alignas(64) inline constexpr uint64_t exact_expf_table[32] = {
    0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51,
    0x3fef72b83c7d517b, 0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1,
    0x3fef06fe0a31b715, 0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d,
    0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429, 0x3feea47eb03a5585,
    0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13,
    0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d,
    0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069,
    0x3fef5818dcfba487, 0x3fef7c97337b9b5f, 0x3fefa4afa2a490da, 0x3fefd0765b6e4540,
};

[[gnu::cold, gnu::noinline]] inline vfloat32m4_t fix_activation_range(
    vfloat32m4_t x, vfloat32m4_t result, size_t vl, bool silu) noexcept {
    constexpr float exp_neg44 = 0x1.6f741ep-64f;   // correctly rounded expf(-44.0f)
    constexpr float neg_overflow = -0x1.62e430p+6f; // largest FP32 x < 0 where expf(-x) == +Inf

    const auto gt_hi = __riscv_vmfgt_vf_f32m4_b8(x, 87.f, vl);
    auto fixed = silu
        ? __riscv_vmerge_vvm_f32m4(result, x, gt_hi, vl)
        : __riscv_vfmerge_vfm_f32m4(result, 1.0f, gt_hi, vl);

    const auto is_strip = __riscv_vmand_mm_b8(
        __riscv_vmflt_vf_f32m4_b8(x, -87.f, vl),
        __riscv_vmfgt_vf_f32m4_b8(x, neg_overflow, vl), vl);
    if (__riscv_vfirst_m_b8(is_strip, vl) >= 0) {
        const auto shifted_x = __riscv_vfmerge_vfm_f32m4(
            __riscv_vfadd_vf_f32m4(x, 44.f, vl), -44.f, __riscv_vmnot_m_b8(is_strip, vl), vl);
        auto strip_val = ftt::riscv64::activation_exp(shifted_x, vl);
        if (silu) {
            strip_val = __riscv_vfmul_vv_f32m4(x, strip_val, vl);
        }
        strip_val = __riscv_vfmul_vf_f32m4(strip_val, exp_neg44, vl);
        fixed = __riscv_vmerge_vvm_f32m4(fixed, strip_val, is_strip, vl);
    }

    const auto is_underflow = __riscv_vmfle_vf_f32m4_b8(x, neg_overflow, vl);
    fixed = silu
        ? __riscv_vmerge_vvm_f32m4(fixed, __riscv_vfmul_vf_f32m4(x, 0.0f, vl), is_underflow, vl)
        : __riscv_vfmerge_vfm_f32m4(fixed, 0.0f, is_underflow, vl);
    return __riscv_vmerge_vvm_f32m4(fixed, x, __riscv_vmfne_vv_f32m4_b8(x, x, vl), vl);
}

[[gnu::cold, gnu::noinline]] inline vfloat32m2_t fix_activation_range(
    vfloat32m2_t x, vfloat32m2_t result, size_t vl, bool silu) noexcept {
    constexpr float exp_neg44 = 0x1.6f741ep-64f;   // correctly rounded expf(-44.0f)
    constexpr float neg_overflow = -0x1.62e430p+6f; // largest FP32 x < 0 where expf(-x) == +Inf

    const auto gt_hi = __riscv_vmfgt_vf_f32m2_b16(x, 87.f, vl);
    auto fixed = silu
        ? __riscv_vmerge_vvm_f32m2(result, x, gt_hi, vl)
        : __riscv_vfmerge_vfm_f32m2(result, 1.0f, gt_hi, vl);

    const auto is_strip = __riscv_vmand_mm_b16(
        __riscv_vmflt_vf_f32m2_b16(x, -87.f, vl),
        __riscv_vmfgt_vf_f32m2_b16(x, neg_overflow, vl), vl);
    if (__riscv_vfirst_m_b16(is_strip, vl) >= 0) {
        const auto shifted_x = __riscv_vfmerge_vfm_f32m2(
            __riscv_vfadd_vf_f32m2(x, 44.f, vl), -44.f, __riscv_vmnot_m_b16(is_strip, vl), vl);
        auto strip_val = ftt::riscv64::activation_exp(shifted_x, vl);
        if (silu) {
            strip_val = __riscv_vfmul_vv_f32m2(x, strip_val, vl);
        }
        strip_val = __riscv_vfmul_vf_f32m2(strip_val, exp_neg44, vl);
        fixed = __riscv_vmerge_vvm_f32m2(fixed, strip_val, is_strip, vl);
    }

    const auto is_underflow = __riscv_vmfle_vf_f32m2_b16(x, neg_overflow, vl);
    fixed = silu
        ? __riscv_vmerge_vvm_f32m2(fixed, __riscv_vfmul_vf_f32m2(x, 0.0f, vl), is_underflow, vl)
        : __riscv_vfmerge_vfm_f32m2(fixed, 0.0f, is_underflow, vl);
    return __riscv_vmerge_vvm_f32m2(fixed, x, __riscv_vmfne_vv_f32m2_b16(x, x, vl), vl);
}

} // namespace detail_math

// Policy-parameterized expf rows. Output may alias input.
template <math_policy Policy = math_policy::exact>
inline void expf_rows_rvv(const float *input, float *output, size_t count) noexcept {
    if constexpr (Policy == math_policy::fast) {
        for (size_t i = 0; i < count;) {
            const size_t vl = __riscv_vsetvl_e32m4(count - i);
            const auto x = __riscv_vle32_v_f32m4(input + i, vl);
            const auto bounded = __riscv_vfmin(__riscv_vfmax(x, -87.0f, vl), 88.0f, vl);
            const auto underflow = __riscv_vmflt_vf_f32m4_b8(x, -87.0f, vl);
            const auto exp = __riscv_vfmerge_vfm_f32m4(fast_exp(bounded, vl), 0.0f, underflow, vl);
            __riscv_vse32_v_f32m4(output + i, exp, vl);
            i += vl;
        }
    } else {
        size_t i = 0;
#if defined(__riscv_v_elen_fp) && __riscv_v_elen_fp >= 64
        constexpr size_t vl = 8;
        constexpr double shift = 0x1.8p52;
        constexpr double inverse_ln2 = 0x1.71547652b82fep+5;
        constexpr double c0 = 0x1.c6af84b912394p-20;
        constexpr double c1 = 0x1.ebfce50fac4f3p-13;
        constexpr double c2 = 0x1.62e42ff0c52d6p-6;
        if (count >= vl && __riscv_vsetvlmax_e32m2() >= vl) {
            const vfloat64m4_t shift_v = __riscv_vfmv_v_f_f64m4(shift, vl);
            const vfloat64m4_t c1_v = __riscv_vfmv_v_f_f64m4(c1, vl);
            const vfloat64m4_t one_v = __riscv_vfmv_v_f_f64m4(1.0, vl);
            for (; i + vl <= count; i += vl) {
                const vfloat32m2_t x = __riscv_vle32_v_f32m2(input + i, vl);
                const vuint32m2_t top = __riscv_vand_vx_u32m2(
                    __riscv_vsrl_vx_u32m2(__riscv_vreinterpret_v_f32m2_u32m2(x), 20, vl), 0x7ff, vl);
                const vbool16_t special = __riscv_vmsgtu_vx_u32m2_b16(top, 0x42a, vl);
                if (__builtin_expect(__riscv_vfirst_m_b16(special, vl) >= 0, false)) {
                    for (size_t j = 0; j < vl; ++j) { output[i + j] = __builtin_expf(input[i + j]); }
                    continue;
                }
                const vfloat64m4_t xd = __riscv_vfwcvt_f_f_v_f64m4(x, vl);
                vfloat64m4_t kd = __riscv_vfmacc_vf_f64m4(shift_v, inverse_ln2, xd, vl);
                const vuint64m4_t ki = __riscv_vreinterpret_v_f64m4_u64m4(kd);
                kd = __riscv_vfsub_vf_f64m4(kd, shift, vl);
                const vfloat64m4_t r = __riscv_vfmsac_vf_f64m4(kd, inverse_ln2, xd, vl);
                const vuint64m4_t offset = __riscv_vsll_vx_u64m4(__riscv_vand_vx_u64m4(ki, 31, vl), 3, vl);
                const vuint64m4_t t = __riscv_vadd_vv_u64m4(
                    __riscv_vluxei64_v_u64m4(detail_math::exact_expf_table, offset, vl),
                    __riscv_vsll_vx_u64m4(ki, 47, vl), vl);
                const vfloat64m4_t z = __riscv_vfmacc_vf_f64m4(c1_v, c0, r, vl);
                const vfloat64m4_t r2 = __riscv_vfmul_vv_f64m4(r, r, vl);
                vfloat64m4_t y = __riscv_vfmacc_vf_f64m4(one_v, c2, r, vl);
                y = __riscv_vfmacc_vv_f64m4(y, z, r2, vl);
                y = __riscv_vfmul_vv_f64m4(y, __riscv_vreinterpret_v_u64m4_f64m4(t), vl);
                __riscv_vse32_v_f32m2(output + i, __riscv_vfncvt_f_f_w_f32m2(y, vl), vl);
            }
        }
#endif
        for (; i < count; ++i) { output[i] = __builtin_expf(input[i]); }
    }
}

[[gnu::always_inline]] inline vfloat32m4_t activation_exp(vfloat32m4_t x, size_t vl) noexcept {
    // Reduce by half ln(2). The reduced argument stays within ln(2)/4,
    // allowing a degree-five polynomial and one final FP32 multiplication.
    const auto n = __riscv_vfcvt_x_f_v_i32m4(__riscv_vfmul_vf_f32m4(x, 0x1.715476p+1f, vl), vl);
    const auto k = __riscv_vfcvt_f_x_v_f32m4(n, vl);
    auto r = __riscv_vfmacc_vf_f32m4(x, -0x1.62e400p-2f, k, vl);
    r = __riscv_vfmacc_vf_f32m4(r, -0x1.7f7d1cp-21f, k, vl);
    auto poly = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vf_f32m4(r, 1.0f / 120, vl), 0.04172922565f, vl);
    constexpr float coeffs[3] = {1.0f / 6, 0.49999929555f, 1.0f};
    for (float coeff : coeffs) {
        poly = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(poly, r, vl), coeff, vl);
    }
    poly = __riscv_vfmul_vv_f32m4(poly, r, vl);
    const auto odd = __riscv_vmsne_vx_i32m4_b8(__riscv_vand_vx_i32m4(n, 1, vl), 0, vl);
    poly = __riscv_vfadd_vf_f32m4_mu(odd, poly, poly, 1.7114271e-8f, vl);
    poly = __riscv_vfadd_vf_f32m4(poly, 1.f, vl);
    poly = __riscv_vfmul_vf_f32m4_mu(odd, poly, poly, 0x1.6a09e6p+0f, vl);
    const auto bits = __riscv_vsll_vx_i32m4(__riscv_vadd_vx_i32m4(__riscv_vsra_vx_i32m4(n, 1, vl), 127, vl), 23, vl);
    return __riscv_vfmul_vv_f32m4(poly, __riscv_vreinterpret_v_i32m4_f32m4(bits), vl);
}

template <math_policy Policy = math_policy::exact>
[[gnu::always_inline]] inline vfloat32m4_t sigmoid_or_silu(vfloat32m4_t x, size_t vl, bool silu) noexcept {
    if constexpr (Policy == math_policy::fast) {
        return fast_sigmoid_or_silu(x, vl, silu);
    } else {
        const auto normal = __riscv_vmfle_vf_f32m4_b8(__riscv_vfabs_v_f32m4(x, vl), 87.f, vl);
        const bool all_normal = __riscv_vcpop_m_b8(normal, vl) == vl;
        const auto reduced = all_normal ? x
            : __riscv_vfmerge_vfm_f32m4(x, 0.f, __riscv_vmnot_m_b8(normal, vl), vl);
        const auto exp = activation_exp(__riscv_vfneg_v_f32m4(reduced, vl), vl);
        const auto divisor = __riscv_vfadd_vf_f32m4(exp, 1.f, vl);
        auto reciprocal = __riscv_vfrec7_v_f32m4(divisor, vl);
        for (int i = 0; i < 2; ++i) {
            const auto product = __riscv_vfmul_vv_f32m4(divisor, reciprocal, vl);
            reciprocal = __riscv_vfmul_vv_f32m4(reciprocal, __riscv_vfrsub_vf_f32m4(product, 2.0f, vl), vl);
        }
        const auto result = silu ? __riscv_vfmul_vv_f32m4(reduced, reciprocal, vl) : reciprocal;
        if (__builtin_expect(all_normal, true)) { return result; }
        return detail_math::fix_activation_range(x, result, vl, silu);
    }
}

[[gnu::always_inline]] inline vfloat32m2_t activation_exp(vfloat32m2_t x, size_t vl) noexcept {
    const auto n = __riscv_vfcvt_x_f_v_i32m2(__riscv_vfmul_vf_f32m2(x, 0x1.715476p+1f, vl), vl);
    const auto k = __riscv_vfcvt_f_x_v_f32m2(n, vl);
    auto r = __riscv_vfmacc_vf_f32m2(x, -0x1.62e400p-2f, k, vl);
    r = __riscv_vfmacc_vf_f32m2(r, -0x1.7f7d1cp-21f, k, vl);
    auto poly = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(r, 1.0f / 120, vl), 0.04172922565f, vl);
    constexpr float coeffs[3] = {1.0f / 6, 0.49999929555f, 1.0f};
    for (float coeff : coeffs) {
        poly = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(poly, r, vl), coeff, vl);
    }
    poly = __riscv_vfmul_vv_f32m2(poly, r, vl);
    const auto odd = __riscv_vmsne_vx_i32m2_b16(__riscv_vand_vx_i32m2(n, 1, vl), 0, vl);
    poly = __riscv_vfadd_vf_f32m2_mu(odd, poly, poly, 1.7114271e-8f, vl);
    poly = __riscv_vfadd_vf_f32m2(poly, 1.f, vl);
    poly = __riscv_vfmul_vf_f32m2_mu(odd, poly, poly, 0x1.6a09e6p+0f, vl);
    const auto bits = __riscv_vsll_vx_i32m2(__riscv_vadd_vx_i32m2(__riscv_vsra_vx_i32m2(n, 1, vl), 127, vl), 23, vl);
    return __riscv_vfmul_vv_f32m2(poly, __riscv_vreinterpret_v_i32m2_f32m2(bits), vl);
}

[[gnu::always_inline]] inline vfloat32m2_t sigmoid_or_silu_normal_f32m2(
    vfloat32m2_t x, size_t vl, bool silu) noexcept {
    const auto exp = activation_exp(__riscv_vfneg_v_f32m2(x, vl), vl);
    const auto divisor = __riscv_vfadd_vf_f32m2(exp, 1.f, vl);
    auto reciprocal = __riscv_vfrec7_v_f32m2(divisor, vl);
    for (int i = 0; i < 2; ++i) {
        const auto product = __riscv_vfmul_vv_f32m2(divisor, reciprocal, vl);
        reciprocal = __riscv_vfmul_vv_f32m2(reciprocal, __riscv_vfrsub_vf_f32m2(product, 2.0f, vl), vl);
    }
    return silu ? __riscv_vfmul_vv_f32m2(x, reciprocal, vl) : reciprocal;
}

template <math_policy Policy = math_policy::exact>
[[gnu::always_inline]] inline vfloat32m2_t sigmoid_or_silu_f32m2(vfloat32m2_t x, size_t vl, bool silu) noexcept {
    if constexpr (Policy == math_policy::fast) {
        return fast_sigmoid_or_silu(x, vl, silu);
    } else {
        const auto normal = __riscv_vmfle_vf_f32m2_b16(__riscv_vfabs_v_f32m2(x, vl), 87.f, vl);
        const bool all_normal = __riscv_vcpop_m_b16(normal, vl) == vl;
        const auto reduced = all_normal ? x
            : __riscv_vfmerge_vfm_f32m2(x, 0.f, __riscv_vmnot_m_b16(normal, vl), vl);
        const auto result = sigmoid_or_silu_normal_f32m2(reduced, vl, silu);
        if (__builtin_expect(all_normal, true)) { return result; }
        return detail_math::fix_activation_range(x, result, vl, silu);
    }
}

template <math_policy Policy = math_policy::exact>
inline void sigmoid_or_silu_span(const float *input, float *output, size_t count, bool silu,
                                 const float *multiplier = nullptr) noexcept {
    for (size_t i = 0; i < count;) {
        const size_t vl = __riscv_vsetvl_e32m4(count - i);
        auto value = sigmoid_or_silu<Policy>(__riscv_vle32_v_f32m4(input + i, vl), vl, silu);
        if (multiplier) {
            value = __riscv_vfmul_vv_f32m4(value, __riscv_vle32_v_f32m4(multiplier + i, vl), vl);
        }
        __riscv_vse32_v_f32m4(output + i, value, vl);
        i += vl;
    }
}

} // namespace ftt::riscv64
#endif // defined(__riscv_vector) || defined(FTT_RVV)
