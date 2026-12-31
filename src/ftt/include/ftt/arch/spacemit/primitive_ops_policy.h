/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../../compiler_defs.h"
#include <stdint.h>

#if defined(FTT_RVV)
#include <riscv_vector.h>
#endif

namespace ftt::arch::spacemit {

struct policy {
    static constexpr bool has_i8_tiles = false;
    static constexpr bool has_f16_tiles = false;

    template<class Fn> static void for_ranges(dim_t count, Fn fn) {
        if (count > 0) fn(0, count);
    }

    static float dot_f32(const float *a, const float *b, dim_t count) {
        float sum = 0.f;
#if defined(FTT_RVV)
        for (dim_t i = 0; i < count;) {
            const auto vl = __riscv_vsetvl_e32m4(count - i);
            const auto av = __riscv_vle32_v_f32m4(a + i, vl), bv = __riscv_vle32_v_f32m4(b + i, vl);
            const auto products = __riscv_vfmul_vv_f32m4(av, bv, vl);
            const auto seed = __riscv_vfmv_v_f_f32m1(sum, 1);
            sum = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m4_f32m1(products, seed, vl));
            i += vl;
        }
#else
        for (dim_t i = 0; i < count; ++i) sum += a[i] * b[i];
#endif
        return sum;
    }

    static int32_t dot_i8(const int8_t *a, const int8_t *b, int count) {
        int32_t sum = 0;
        for (int i = 0; i < count; ++i) sum += int32_t(a[i]) * int32_t(b[i]);
        return sum;
    }
    template<class Half> static float dot_half(const float *a, const Half *b, dim_t count) {
        float sum = 0;
        for (dim_t i = 0; i < count; ++i) sum += a[i] * float(b[i]);
        return sum;
    }
};

} // namespace ftt::arch::spacemit
