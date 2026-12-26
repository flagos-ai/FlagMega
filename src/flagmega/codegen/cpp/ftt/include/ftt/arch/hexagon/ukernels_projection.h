/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../../compiler_defs.h"
#include <stdint.h>
#include <type_traits>
#include "ukernels_hmx.h"

#if defined(__hexagon__) && defined(__HVX__)
#include "runtime.h"
#include "vector_ops.h"
#endif

namespace ftt::arch::hexagon {

struct policy {
#if defined(FTT_HEXAGON_HMX) && defined(FTT_HEXAGON_W8A8_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    static constexpr bool has_i8_tiles = true;
    using i8_tile = ::ftt::hexagon::hmx_i8_tile;
#else
    static constexpr bool has_i8_tiles = false;
#endif
#if defined(FTT_HEXAGON_HMX)
    static constexpr bool has_f16_tiles = true;
    using f16_tile = ::ftt::hexagon::hmx_f16_tile;
#else
    static constexpr bool has_f16_tiles = false;
#endif

    template<class Fn> static void for_ranges(dim_t size, Fn fn) {
#if defined(__hexagon__) && defined(__HVX__)
        ::ftt::hexagon::parallel_for(size, fn);
#else
        if (size > 0) fn(0, size);
#endif
    }

    static float dot_f32(const float *a, const float *b, dim_t count) {
        float sum = 0;
        dim_t i = 0;
#if defined(__hexagon__) && defined(__HVX__)
        HVX_Vector acc = Q6_V_vzero();
        for (; i + 32 <= count; i += 32) {
            const auto av = *reinterpret_cast<const HVX_UVector *>(a + i);
            const auto bv = *reinterpret_cast<const HVX_UVector *>(b + i);
            acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(av, bv));
        }
        sum = ::ftt::hexagon::hvx_sum_sf(acc);
#endif
        for (; i < count; ++i) sum += a[i] * b[i];
        return sum;
    }

    static int32_t dot_i8(const int8_t *a, const int8_t *b, int count) {
#if defined(__hexagon__) && defined(__HVX__)
        if (count == 32) {
            HVX_Vector av = Q6_V_vzero(), bv = Q6_V_vzero();
            __builtin_memcpy(&av, a, 32);
            __builtin_memcpy(&bv, b, 32);
            auto sums = Q6_Vw_vrmpy_VbVb(av, bv);
            for (int shift = 16; shift >= 4; shift /= 2)
                sums = Q6_Vw_vadd_VwVw(sums, Q6_V_vror_VR(sums, shift));
            return Q6_R_vextract_VR(sums, 0);
        }
#endif
        int32_t sum = 0;
        for (int i = 0; i < count; ++i) sum += int32_t(a[i]) * int32_t(b[i]);
        return sum;
    }

    template<class Half> static float dot_half(const float *a, const Half *b, dim_t count) {
        float sum = 0;
        dim_t i = 0;
#if defined(__hexagon__) && defined(__HVX__)
        if constexpr (std::is_same_v<Half, _Float16>) {
            HVX_Vector acc = Q6_V_vzero();
            for (; i + 64 <= count; i += 64) {
                const auto pair = Q6_Wsf_vcvt_Vhf(*reinterpret_cast<const HVX_UVector *>(b + i));
                const auto x0 = *reinterpret_cast<const HVX_UVector *>(a + i);
                const auto x1 = *reinterpret_cast<const HVX_UVector *>(a + i + 32);
                const auto packed = Q6_W_vdeal_VVR(x1, x0, -4);
                acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(packed), Q6_V_lo_W(pair)));
                acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(packed), Q6_V_hi_W(pair)));
            }
            sum = ::ftt::hexagon::hvx_sum_sf(acc);
        }
#endif
        for (; i < count; ++i) sum += a[i] * float(b[i]);
        return sum;
    }
};

} // namespace ftt::arch::hexagon
