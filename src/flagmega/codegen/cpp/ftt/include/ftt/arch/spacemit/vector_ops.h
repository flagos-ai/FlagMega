/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../../compiler_defs.h"

#if defined(FTT_RVV)
#include <initializer_list>
#include <riscv_vector.h>

namespace ftt::k3 {
// Evaluate exp(-magnitude) for magnitudes in [0, 87].
inline vfloat32m4_t exp_negative_rvv(vfloat32m4_t magnitude, std::size_t vl) {
    const auto log2 = __riscv_vfmul_vf_f32m4(magnitude, 1.4426950408889634f, vl);
    const auto whole = __riscv_vfcvt_rtz_x_f_v_i32m4(__riscv_vfadd_vf_f32m4(log2, .5f, vl), vl);
    const auto n = __riscv_vfcvt_f_x_v_f32m4(whole, vl);
    const auto t = __riscv_vfmacc_vf_f32m4(__riscv_vfneg_v_f32m4(magnitude, vl), .6931471805599453f, n, vl);
    const auto exponent = __riscv_vsll_vx_i32m4(__riscv_vrsub_vx_i32m4(whole, 127, vl), 23, vl);
    // Relative-error minimax for exp(t) on [-ln(2)/2, ln(2)/2].
    auto polynomial = __riscv_vfmv_v_f_f32m4(.04145860672f, vl);
    for (const float coefficient : {.16790907085f, .50004357100f, .99996340275f, .99999928474f}) {
        polynomial = __riscv_vfmadd_vv_f32m4(polynomial, t, __riscv_vfmv_v_f_f32m4(coefficient, vl), vl);
    }
    return __riscv_vfmul_vv_f32m4(polynomial, __riscv_vreinterpret_v_i32m4_f32m4(exponent), vl);
}

inline vfloat32m4_t sigmoid_rvv(vfloat32m4_t x, std::size_t vl) {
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
} // namespace ftt::k3
#endif
