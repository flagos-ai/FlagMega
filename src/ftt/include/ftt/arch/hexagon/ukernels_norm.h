/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../../ukernels/u_reduce_norm.h"
#include "arch_types.h"
#include "vector_ops.h"

namespace ftt::ukernels {
template <> struct u_affine_norm_row<arch::hexagon_v73> {
    template <dim_t N, class Src, class Scale, class Bias, class Res>
    static constexpr bool supports =
        std::is_same_v<Src, float> && std::is_same_v<Scale, float>
        && std::is_same_v<Bias, float> && std::is_same_v<Res, float> && N % 32 == 0;

    template <dim_t N>
    static void apply(const float *source, const float *scale, const float *bias,
                      float *result, float mean, float inverse_std) {
        const float *__restrict src = source;
        const float *__restrict sc = scale;
        const float *__restrict bi = bias;
        float *__restrict res = result;
        const HVX_Vector m = hexagon::hvx_f32(mean), inv = hexagon::hvx_f32(inverse_std);
        const bool zero_mean = (mean == 0.0f);
        // Four vectors per step: loads, arithmetic, then stores (result may
        // alias source; per lane the same operations).
        constexpr int G = (N % 128 == 0) ? 4 : 1;
        constexpr int nv = int(N / 32);
        const bool aligned = !((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(sc)
                                | reinterpret_cast<uintptr_t>(bi) | reinterpret_cast<uintptr_t>(res)) & 127);
        if (zero_mean && aligned) {
            const HVX_Vector *__restrict sv = reinterpret_cast<const HVX_Vector *>(src);
            const HVX_Vector *__restrict wv = reinterpret_cast<const HVX_Vector *>(sc);
            const HVX_Vector *__restrict bv = reinterpret_cast<const HVX_Vector *>(bi);
            HVX_Vector *__restrict rv = reinterpret_cast<HVX_Vector *>(res);
            for (int i = 0; i < nv; i += G) {
                HVX_Vector x[G], w[G], b[G];
                for (int j = 0; j < G; ++j) { x[j] = sv[i + j]; w[j] = wv[i + j]; b[j] = bv[i + j]; }
                for (int j = 0; j < G; ++j)
                    x[j] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x[j], inv)), w[j]), b[j]));
                for (int j = 0; j < G; ++j) rv[i + j] = x[j];
            }
        } else if (zero_mean) {
            for (int i = 0; i < nv; i += G) {
                HVX_Vector x[G], w[G], b[G];
                for (int j = 0; j < G; ++j) {
                    x[j] = *reinterpret_cast<const HVX_UVector *>(src + (i + j) * 32);
                    w[j] = *reinterpret_cast<const HVX_UVector *>(sc + (i + j) * 32);
                    b[j] = *reinterpret_cast<const HVX_UVector *>(bi + (i + j) * 32);
                }
                for (int j = 0; j < G; ++j)
                    x[j] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x[j], inv)), w[j]), b[j]));
                for (int j = 0; j < G; ++j) *reinterpret_cast<HVX_UVector *>(res + (i + j) * 32) = x[j];
            }
        } else {
            for (int i = 0; i < nv; i += G) {
                HVX_Vector x[G], w[G], b[G];
                for (int j = 0; j < G; ++j) {
                    x[j] = *reinterpret_cast<const HVX_UVector *>(src + (i + j) * 32);
                    w[j] = *reinterpret_cast<const HVX_UVector *>(sc + (i + j) * 32);
                    b[j] = *reinterpret_cast<const HVX_UVector *>(bi + (i + j) * 32);
                }
                for (int j = 0; j < G; ++j)
                    x[j] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(x[j], m)), inv)), w[j]), b[j]));
                for (int j = 0; j < G; ++j) *reinterpret_cast<HVX_UVector *>(res + (i + j) * 32) = x[j];
            }
        }
    }
};
} // namespace ftt::ukernels

#if defined(__hexagon__) && defined(__HVX__)
namespace ftt::hexagon {

struct norm_rows {
    struct statistics_result { float square, sum; };

    template <class Fn>
    static void for_ranges(dim_t rows, Fn fn) { parallel_for(rows, fn); }

    static void prefetch_rows(const float *source, dim_t width, dim_t stride, dim_t rows) {
        const uint64_t bytes = uint64_t(width) * 4;
        if (bytes <= 0xffff && stride * 4 <= 0xffff)
            Q6_l2fetch_AP(const_cast<float *>(source),
                          (uint64_t(stride * 4) << 32) | (bytes << 16) | uint64_t(rows));
    }

    template <bool Mean>
    static statistics_result statistics(const float *source, dim_t count) {
        HVX_Vector square0 = Q6_V_vzero(), square1 = Q6_V_vzero();
        HVX_Vector sum0 = Q6_V_vzero(), sum1 = Q6_V_vzero();
        dim_t i = 0;
        for (; i + 64 <= count; i += 64) {
            const auto v0 = *reinterpret_cast<const HVX_UVector *>(source + i);
            const auto v1 = *reinterpret_cast<const HVX_UVector *>(source + i + 32);
            square0 = Q6_Vqf32_vadd_Vqf32Vqf32(square0, Q6_Vqf32_vmpy_VsfVsf(v0, v0));
            square1 = Q6_Vqf32_vadd_Vqf32Vqf32(square1, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
            if constexpr (Mean) {
                sum0 = Q6_Vqf32_vadd_Vqf32Vsf(sum0, v0);
                sum1 = Q6_Vqf32_vadd_Vqf32Vsf(sum1, v1);
            }
        }
        if (i < count) {
            const auto v0 = *reinterpret_cast<const HVX_UVector *>(source + i);
            square0 = Q6_Vqf32_vadd_Vqf32Vqf32(square0, Q6_Vqf32_vmpy_VsfVsf(v0, v0));
            if constexpr (Mean) sum0 = Q6_Vqf32_vadd_Vqf32Vsf(sum0, v0);
        }
        const auto squares = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(square0, square1));
        float sum = 0.0f;
        if constexpr (Mean) sum = hvx_sum_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sum0, sum1)));
        return {hvx_sum_sf(squares), sum};
    }
};

} // namespace ftt::hexagon
#endif
