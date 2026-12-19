/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <cstdint>

#include "../../compiler_defs.h"

namespace ftt::arch {
FTT_DEVICE_INLINE constexpr dim_t thread_id() { return 0; }
FTT_DEVICE_INLINE constexpr dim_t block_id() { return 0; }
FTT_DEVICE_INLINE void cta_sync() {}

template <int Size>
FTT_DEVICE_INLINE constexpr float lane_group_reduce_sum(float value) {
    static_assert(Size == 1);
    return value;
}

FTT_DEVICE_INLINE float fma_f32(float a, float b, float c) {
#if defined(__riscv_flen) && (__riscv_flen >= 32)
    return __builtin_fmaf(a, b, c);
#else
    return a * b + c;
#endif
}

template <int32_t K>
FTT_DEVICE_INLINE float dot_f32(const float *__restrict__ source, const float *__restrict__ weight) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int32_t k = 0;
    for (; k < K - K % 4; k += 4) {
        a0 = fma_f32(source[0], weight[0], a0);
        a1 = fma_f32(source[1], weight[1], a1);
        a2 = fma_f32(source[2], weight[2], a2);
        a3 = fma_f32(source[3], weight[3], a3);
        source += 4;
        weight += 4;
    }
    float sum = (a0 + a1) + (a2 + a3);
    for (; k < K; ++k) {
        sum = fma_f32(*source++, *weight++, sum);
    }
    return sum;
}

template <int32_t N, int32_t K>
FTT_DEVICE_INLINE void gemv_f32_nt(const float *__restrict__ source,
                                 const float *__restrict__ weight,
                                 float *__restrict__ result) {
    int32_t n = 0;
    constexpr int32_t rows = 2;
    constexpr int32_t unroll = 4;
    for (; n < N - N % rows; n += rows) {
        const float *x = source;
        const float *w0 = weight + n * K;
        const float *w1 = weight + (n + 1) * K;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        int32_t k = 0;
        for (; k < K - K % unroll; k += unroll) {
            // Reuse each activation across rows and alternate independent FMA chains.
            const float x0 = x[0];
            a0 = fma_f32(x0, w0[0], a0);
            a2 = fma_f32(x0, w1[0], a2);
            const float x1 = x[1];
            a1 = fma_f32(x1, w0[1], a1);
            a3 = fma_f32(x1, w1[1], a3);
            const float x2 = x[2];
            a0 = fma_f32(x2, w0[2], a0);
            a2 = fma_f32(x2, w1[2], a2);
            const float x3 = x[3];
            a1 = fma_f32(x3, w0[3], a1);
            a3 = fma_f32(x3, w1[3], a3);
            x += unroll;
            w0 += unroll;
            w1 += unroll;
        }
        a0 += a1;
        a2 += a3;
        for (; k < K; ++k) {
            const float value = *x++;
            a0 = fma_f32(value, *w0++, a0);
            a2 = fma_f32(value, *w1++, a2);
        }
        result[n] = a0;
        result[n + 1] = a2;
    }
    for (; n < N; ++n) {
        result[n] = dot_f32<K>(source, weight + n * K);
    }
}
} // namespace ftt::arch
