/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../../ukernels/u_argmax.h"
#include "../../ukernels/u_elementwise.h"
#include "arch_types.h"
#include "vector_ops.h"

#if defined(FTT_RVV)
namespace ftt::ukernels {

template <> struct u_sigmoid_span<arch::spacemit_k3> {
    template <bool Silu, math_policy Policy = math_policy::exact>
    static void apply(const float *source, float *target, dim_t count, const float *gate) {
        if constexpr (Policy == math_policy::exact) {
            u_sigmoid_span<generic_arch>::template apply<Silu, math_policy::exact>(source, target, count, gate);
            return;
        }
        for (dim_t i = 0; i < count;) {
            const auto vl = __riscv_vsetvl_e32m4(count - i);
            const auto x = __riscv_vle32_v_f32m4(source + i, vl);
            auto y = k3::sigmoid_rvv(x, vl);
            if constexpr (Silu) y = __riscv_vfmul_vv_f32m4(x, y, vl);
            if (gate) y = __riscv_vfmul_vv_f32m4(y, __riscv_vle32_v_f32m4(gate + i, vl), vl);
            __riscv_vse32_v_f32m4(target + i, y, vl);
            i += vl;
        }
    }
};

template <> struct u_ordered_argmax<arch::spacemit_k3> {
    static dim_t scan(const float *values, dim_t count) {
        dim_t best = 0;
        float maximum = values[0];
        for (dim_t i = 0; i < count;) {
            const auto vl = __riscv_vsetvl_e32m4(count - i);
            const auto v = __riscv_vle32_v_f32m4(values + i, vl);
            const auto seed = __riscv_vfmv_v_f_f32m1(maximum, 1);
            const float peak = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(v, seed, vl));
            if (peak > maximum) {
                maximum = peak;
                best = i + __riscv_vfirst_m_b8(__riscv_vmfeq_vf_f32m4_b8(v, peak, vl), vl);
            }
            i += vl;
        }
        return best;
    }
};

} // namespace ftt::ukernels
#endif
