// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once


// Each layer retains the float-sized ABI stride. Fast mode uses the first
// half of that layer's allocation for contiguous half-precision state.
#if defined(FLAGMEGA_FAST_MATH) && FLAGMEGA_FAST_MATH
using DeltaState = _Float16;
#else
using DeltaState = float;
#endif

inline float sigmoid(float value) {
    return 1.0f / (1.0f + std::exp(-value));
}

#if defined(__riscv_vector) && defined(__riscv_zvfh)

[[gnu::always_inline]] inline float sum_f32m2_pair(vfloat32m2_t lo, vfloat32m2_t hi) {
    const auto sum8 = __riscv_vfadd_vv_f32m2(lo, hi, 8);
    const auto sum4 = __riscv_vfadd_vv_f32m1(
        __riscv_vget_v_f32m2_f32m1(sum8, 0), __riscv_vget_v_f32m2_f32m1(sum8, 1), 4);
    // Only lane zero seeds the reduction. Reuse the folded vector's tail.
    const auto zero = __riscv_vfmv_s_f_f32m1_tu(sum4, 0.0f, 4);
    return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(sum4, zero, 4));
}

template <bool full_c908_vector = false>
inline float sum_f32m4(vfloat32m4_t values, size_t vl) {
    if (full_c908_vector || (vl == 16 && __riscv_vsetvlmax_e32m4() == 16)) {
        return sum_f32m2_pair(__riscv_vget_v_f32m4_f32m2(values, 0), __riscv_vget_v_f32m4_f32m2(values, 1));
    }
    const auto zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(values, zero, vl));
}

#endif
