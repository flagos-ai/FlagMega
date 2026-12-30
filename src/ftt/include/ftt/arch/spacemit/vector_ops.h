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
}  // namespace ftt::k3

#if defined(__riscv_v_fixed_vlen) && (__riscv_v_fixed_vlen == 256)
#include "../../vector_ops.h"
#include "arch_types.h"
namespace ftt {
using k3_f32x32_t = vfloat32m4_t __attribute__((riscv_rvv_vector_bits(1024)));
template <>
struct vector_storage_traits<float, fixed_shape_t<32>, arch::spacemit_k3> {
    using buffer_type = k3_f32x32_t;
    using element_type = float;
    template <class I>
    FTT_HOST_DEVICE static float get_element(const buffer_type &buffer, const I &index) noexcept {
        float tmp[32];
        __riscv_vse32_v_f32m4(tmp, buffer, 32);
        return tmp[index.at(0)];
    }
    template <class I>
    FTT_HOST_DEVICE static void set_element(buffer_type &buffer, const I &index, float value) noexcept {
        float tmp[32];
        __riscv_vse32_v_f32m4(tmp, buffer, 32);
        tmp[index.at(0)] = value;
        buffer = __riscv_vle32_v_f32m4(tmp, 32);
    }
};
template <>
struct native_vector_traits<arch::spacemit_k3, float> {
    static constexpr dim_t lanes = 32;
    static constexpr dim_t unroll = 1;
    static constexpr size_t align_bytes = 32;
    static constexpr bool has_native_vector = true;
};
template <>
struct vector_io_traits<float, fixed_shape_t<32>, arch::spacemit_k3> {
    using vec_t = arch_vector<arch::spacemit_k3, float, 32>;
    FTT_HOST_DEVICE static vec_t load(const float *src) noexcept { return vec_t(__riscv_vle32_v_f32m4(src, 32)); }
    FTT_HOST_DEVICE static vec_t load_unaligned(const float *src) noexcept { return load(src); }
    FTT_HOST_DEVICE static void store(float *dst, const vec_t &v) noexcept { __riscv_vse32_v_f32m4(dst, v.buffer(), 32); }
    FTT_HOST_DEVICE static void store_unaligned(float *dst, const vec_t &v) noexcept { store(dst, v); }
    FTT_HOST_DEVICE static void store_nt(float *dst, const vec_t &v) noexcept { store(dst, v); }
    FTT_HOST_DEVICE static vec_t load_masked(const float *src, dim_t valid, float fill = 0.0f) noexcept {
        if (valid <= 0) return vec_t(__riscv_vfmv_v_f_f32m4(fill, 32));
        float tmp[32];
        for (dim_t i = 0; i < 32; ++i) tmp[i] = i < valid ? src[i] : fill;
        return load(tmp);
    }
    FTT_HOST_DEVICE static void store_masked(float *dst, const vec_t &v, dim_t valid) noexcept {
        if (valid <= 0) return;
        float tmp[32];
        store(tmp, v);
        for (dim_t i = 0; i < 32 && i < valid; ++i) dst[i] = tmp[i];
    }
};
namespace vops {
using k3_vec = arch_vector<arch::spacemit_k3, float, 32>;
template <> struct add<k3_vec, k3_vec, arch::spacemit_k3> {
    FTT_HOST_DEVICE k3_vec operator()(const k3_vec &a, const k3_vec &b) const noexcept {
        return k3_vec(__riscv_vfadd_vv_f32m4(a.buffer(), b.buffer(), 32));
    }
};
template <> struct add<k3_vec, float, arch::spacemit_k3> {
    FTT_HOST_DEVICE k3_vec operator()(const k3_vec &a, float b) const noexcept {
        return k3_vec(__riscv_vfadd_vf_f32m4(a.buffer(), b, 32));
    }
};
template <> struct sub<k3_vec, k3_vec, arch::spacemit_k3> {
    FTT_HOST_DEVICE k3_vec operator()(const k3_vec &a, const k3_vec &b) const noexcept {
        return k3_vec(__riscv_vfsub_vv_f32m4(a.buffer(), b.buffer(), 32));
    }
};
template <> struct sub<k3_vec, float, arch::spacemit_k3> {
    FTT_HOST_DEVICE k3_vec operator()(const k3_vec &a, float b) const noexcept {
        return k3_vec(__riscv_vfsub_vf_f32m4(a.buffer(), b, 32));
    }
};
template <> struct mul<k3_vec, k3_vec, arch::spacemit_k3> {
    FTT_HOST_DEVICE k3_vec operator()(const k3_vec &a, const k3_vec &b) const noexcept {
        return k3_vec(__riscv_vfmul_vv_f32m4(a.buffer(), b.buffer(), 32));
    }
};
template <> struct mul<k3_vec, float, arch::spacemit_k3> {
    FTT_HOST_DEVICE k3_vec operator()(const k3_vec &a, float b) const noexcept {
        return k3_vec(__riscv_vfmul_vf_f32m4(a.buffer(), b, 32));
    }
};
template <> struct max<k3_vec, k3_vec, arch::spacemit_k3> {
    FTT_HOST_DEVICE k3_vec operator()(const k3_vec &a, const k3_vec &b) const noexcept {
        return k3_vec(__riscv_vfmax_vv_f32m4(a.buffer(), b.buffer(), 32));
    }
};
template <> struct mul_add<k3_vec, k3_vec, k3_vec, arch::spacemit_k3> {
    FTT_HOST_DEVICE k3_vec operator()(const k3_vec &a, const k3_vec &b, const k3_vec &c) const noexcept {
        return k3_vec(__riscv_vfmacc_vv_f32m4(c.buffer(), a.buffer(), b.buffer(), 32));
    }
};
template <> struct sigmoid<k3_vec, arch::spacemit_k3, math_policy::fast> {
    FTT_HOST_DEVICE k3_vec operator()(const k3_vec &v) const noexcept { return k3_vec(k3::sigmoid_rvv(v.buffer(), 32)); }
};
template <> struct silu<k3_vec, arch::spacemit_k3, math_policy::fast> {
    FTT_HOST_DEVICE k3_vec operator()(const k3_vec &v) const noexcept {
        return k3_vec(__riscv_vfmul_vv_f32m4(v.buffer(), k3::sigmoid_rvv(v.buffer(), 32), 32));
    }
};
template <> struct reduce<add, float, k3_vec, arch::spacemit_k3> {
    FTT_HOST_DEVICE float operator()(const k3_vec &v, float seed) const noexcept {
        return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(v.buffer(), __riscv_vfmv_v_f_f32m1(seed, 1), 32));
    }
    FTT_HOST_DEVICE float operator()(const k3_vec &v) const noexcept { return (*this)(v, 0.0f); }
};
template <> struct reduce<max, float, k3_vec, arch::spacemit_k3> {
    FTT_HOST_DEVICE float operator()(const k3_vec &v, float seed) const noexcept {
        return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(v.buffer(), __riscv_vfmv_v_f_f32m1(seed, 1), 32));
    }
    FTT_HOST_DEVICE float operator()(const k3_vec &v) const noexcept { return (*this)(v, -__builtin_huge_valf()); }
};
}  // namespace vops
}  // namespace ftt
#endif
#endif
