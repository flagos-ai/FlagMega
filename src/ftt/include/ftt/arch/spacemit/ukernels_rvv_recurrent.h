/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "ukernels_rvv.h"
#include <cmath>

namespace ftt::arch::spacemit {
#if defined(__GNUC__) && !defined(__clang__) && defined(FTT_RVV)
[[gnu::optimize("no-schedule-insns")]]
#endif
[[gnu::noinline]] inline void gdn_step_fp16(_Float16 *state_tcm, const float *q, const float *k, const float *v,
                          float beta, float decay, float *y) {
    constexpr int width = 128;
#if defined(FTT_RVV) && defined(__riscv_zvfh)
    for (int j = 0; j < width;) {
        const auto vl = __riscv_vsetvl_e32m4(width - j);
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
        const auto residual = __riscv_vfsub_vv_f32m4(__riscv_vle32_v_f32m4(v + j, vl),
            __riscv_vfmul_vf_f32m4(projection, decay, vl), vl);
        const auto delta = __riscv_vfmul_vf_f32m4(residual, beta, vl);
        // Clear the pass-two accumulators here so GCC does not spill the
        // pass-one zero vector to keep it live across the projection loop.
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
        j += vl;
    }
#else
    for (int j = 0; j < width; ++j) {
        float projection[4]{}, result = 0.f;
        for (int i = 0; i < width; ++i)
            projection[i % 4] = std::fma(k[i], float(state_tcm[i * width + j]), projection[i % 4]);
        const float delta = (v[j] - decay * ((projection[0] + projection[2]) + (projection[1] + projection[3]))) * beta;
        for (int i = 0; i < width; ++i) {
            auto &old = state_tcm[i * width + j];
            const float next = std::fma(k[i], delta, decay * float(old));
            result = std::fma(q[i], next, result);
            old = static_cast<_Float16>(next);
        }
        y[j] = result;
    }
#endif
}

} // namespace ftt::arch::spacemit
