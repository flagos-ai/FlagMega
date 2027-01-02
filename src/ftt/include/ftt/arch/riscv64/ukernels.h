/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../../ukernels/u_argmax.h"
#include "../../ukernels/u_elementwise.h"
#include "arch_types.h"
#include "primitive_ops.h"
#include "primitive_ops_math.h"
#include <type_traits>

namespace ftt::riscv64 {

// Shared FP16-state GDN recurrent step (width=128) using RVV + Zvfh when available,
// with a bit-aligned FMA scalar fallback for host testing and non-RVV targets.
#if defined(__GNUC__) && !defined(__clang__) && (defined(__riscv_vector) || defined(FTT_RVV))
[[gnu::optimize("no-schedule-insns")]]
#endif
[[gnu::noinline]] inline void gdn_step_fp16(
    _Float16 *state_tcm, const float *q, const float *k, const float *v,
    float beta, float decay, float *y) noexcept {
    constexpr int width = 128;
#if (defined(__riscv_vector) || defined(FTT_RVV)) && defined(__riscv_zvfh)
    for (int j = 0; j < width;) {
        const auto vl = __riscv_vsetvl_e32m4(static_cast<size_t>(width - j));
        const auto load = [&](const _Float16 *row) {
            return __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(row, vl), vl);
        };
        auto proj0 = __riscv_vfmv_v_f_f32m4(0.f, vl), proj1 = proj0, proj2 = proj0, proj3 = proj0;
        for (int i = 0; i < width; i += 4) {
            const auto *row = state_tcm + i * width + j;
            proj0 = __riscv_vfmacc_vf_f32m4(proj0, k[i], load(row), vl);
            proj1 = __riscv_vfmacc_vf_f32m4(proj1, k[i + 1], load(row + width), vl);
            proj2 = __riscv_vfmacc_vf_f32m4(proj2, k[i + 2], load(row + 2 * width), vl);
            proj3 = __riscv_vfmacc_vf_f32m4(proj3, k[i + 3], load(row + 3 * width), vl);
        }
        const auto projection = __riscv_vfadd_vv_f32m4(
            __riscv_vfadd_vv_f32m4(proj0, proj2, vl), __riscv_vfadd_vv_f32m4(proj1, proj3, vl), vl);
        const auto residual = __riscv_vfsub_vv_f32m4(
            __riscv_vle32_v_f32m4(v + j, vl), __riscv_vfmul_vf_f32m4(projection, decay, vl), vl);
        const auto delta = __riscv_vfmul_vf_f32m4(residual, beta, vl);
        // Barrier prevents GCC from spilling the pass-one zero vector across loops.
        float zero = 0.f;
        asm volatile("" : "+f"(zero));
        auto result = __riscv_vfmv_v_f_f32m4(zero, vl);
        for (int i = 0; i < width; ++i) {
            auto *row = state_tcm + i * width + j;
            const auto decayed = __riscv_vfmul_vf_f32m4(load(row), decay, vl);
            const auto next = __riscv_vfmacc_vf_f32m4(decayed, k[i], delta, vl);
            result = __riscv_vfmacc_vf_f32m4(result, q[i], next, vl);
            __riscv_vse16_v_f16m2(row, __riscv_vfncvt_f_f_w_f16m2(next, vl), vl);
        }
        __riscv_vse32_v_f32m4(y + j, result, vl);
        j += static_cast<int>(vl);
    }
#else
    for (int j = 0; j < width; ++j) {
        float projection[4]{}, result = 0.f;
        for (int i = 0; i < width; ++i) {
            projection[i % 4] = __builtin_fmaf(k[i], float(state_tcm[i * width + j]), projection[i % 4]);
        }
        const float delta =
            (v[j] - decay * ((projection[0] + projection[2]) + (projection[1] + projection[3]))) * beta;
        for (int i = 0; i < width; ++i) {
            auto &old = state_tcm[i * width + j];
            const float next = __builtin_fmaf(k[i], delta, decay * float(old));
            result = __builtin_fmaf(q[i], next, result);
            old = static_cast<_Float16>(next);
        }
        y[j] = result;
    }
#endif
}

} // namespace ftt::riscv64

#if defined(__riscv_vector) || defined(FTT_RVV)
namespace ftt::ukernels {

template <class Arch>
struct u_sigmoid_span<Arch, std::enable_if_t<arch::is_rvv_arch_v<Arch>>> {
    template <bool Silu, math_policy Policy = math_policy::exact>
    static void apply(const float *source, float *target, dim_t count, const float *gate) noexcept {
        if constexpr (Policy == math_policy::exact) {
            u_sigmoid_span<generic_arch>::template apply<Silu, math_policy::exact>(source, target, count, gate);
            return;
        }
        for (dim_t i = 0; i < count;) {
            const auto vl = __riscv_vsetvl_e32m4(static_cast<size_t>(count - i));
            const auto x = __riscv_vle32_v_f32m4(source + i, vl);
            auto y = riscv64::sigmoid_rvv(x, vl);
            if constexpr (Silu) y = __riscv_vfmul_vv_f32m4(x, y, vl);
            if (gate) y = __riscv_vfmul_vv_f32m4(y, __riscv_vle32_v_f32m4(gate + i, vl), vl);
            __riscv_vse32_v_f32m4(target + i, y, vl);
            i += static_cast<dim_t>(vl);
        }
    }
};

template <class Arch>
struct u_ordered_argmax<Arch, std::enable_if_t<arch::is_rvv_arch_v<Arch>>> {
    static dim_t scan(const float *values, dim_t count) noexcept {
        return riscv64::ordered_argmax_f32_rvv(values, count);
    }
};

} // namespace ftt::ukernels
#endif // defined(__riscv_vector) || defined(FTT_RVV)
