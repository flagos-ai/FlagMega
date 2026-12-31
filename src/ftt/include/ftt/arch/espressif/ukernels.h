/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "primitive_ops.h"

namespace ftt::arch {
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

#if defined(__riscv_flen) && (__riscv_flen >= 32)
inline constexpr int gemv_f32_rows = 4;

struct GemvF32Block {
    // Share each activation across four weight rows.
    static constexpr int width = 2;
    float x[width];
    float w[gemv_f32_rows][width];
};

FTT_DEVICE_INLINE void gemv_f32_load(const float *ptr, float (&out)[2]) {
    // Keep this group of loads ahead of the previous block's FMAs.
    __asm__ volatile(
        "flw %0, %2\n\t"
        "flw %1, %3"
        : "=f"(out[0]), "=f"(out[1])
        : "m"(ptr[0]), "m"(ptr[1]));
}

template <int K>
FTT_DEVICE_INLINE GemvF32Block gemv_f32_load_block(const float *x, const float *w) {
    GemvF32Block block;
    gemv_f32_load(x, block.x);
#pragma GCC unroll 4
    for (int row = 0; row < gemv_f32_rows; ++row) {
        gemv_f32_load(w + row * K, block.w[row]);
    }
    return block;
}

FTT_DEVICE_INLINE void gemv_f32_mac(const GemvF32Block &block, float (&sum)[gemv_f32_rows][2]) {
#pragma GCC unroll 4
    for (int i = 0; i < GemvF32Block::width; ++i) {
#pragma GCC unroll 4
        for (int row = 0; row < gemv_f32_rows; ++row) {
            float &acc = sum[row][i];
            __asm__ volatile("fmadd.s %0, %1, %2, %0" : "+f"(acc) : "f"(block.x[i]), "f"(block.w[row][i]));
        }
    }
}

template <int32_t N, int32_t K>
FTT_DEVICE_INLINE void gemv_f32_nt(const float *__restrict__ source,
                                 const float *__restrict__ weight,
                                 float *__restrict__ result) {
    constexpr int unroll = 8;
    constexpr int width = GemvF32Block::width;
    constexpr int bulk = K - K % unroll;
    int n = 0;
    for (; n < N - N % gemv_f32_rows; n += gemv_f32_rows) {
        const float *x = source;
        const float *w = weight + n * K;
        float sum[gemv_f32_rows][2] = {};
        if constexpr (bulk != 0) {
            auto current = gemv_f32_load_block<K>(x, w);
            // Load the next block before consuming the current one, including across tile boundaries.
            for (int k = 0; k < bulk - unroll; k += unroll) {
#pragma GCC unroll 4
                for (int i = width; i <= unroll; i += width) {
                    auto next = gemv_f32_load_block<K>(x + i, w + i);
                    gemv_f32_mac(current, sum);
                    current = next;
                }
                x += unroll;
                w += unroll;
            }
            // The last block uses the same schedule up to the final in-bounds load.
#pragma GCC unroll 4
            for (int i = width; i < unroll; i += width) {
                auto next = gemv_f32_load_block<K>(x + i, w + i);
                gemv_f32_mac(current, sum);
                current = next;
            }
            gemv_f32_mac(current, sum);
            x += unroll;
            w += unroll;
        }
        for (int k = bulk; k < K - K % width; k += width) {
            gemv_f32_mac(gemv_f32_load_block<K>(x, w), sum);
            x += width;
            w += width;
        }
#pragma GCC unroll 4
        for (int row = 0; row < gemv_f32_rows; ++row) {
            float value = sum[row][0] + sum[row][1];
#pragma GCC unroll 4
            for (int i = 0; i < K % width; ++i) {
                value = fma_f32(x[i], w[row * K + i], value);
            }
            result[n + row] = value;
        }
    }
    for (; n < N; ++n) {
        result[n] = dot_f32<K>(source, weight + n * K);
    }
}
#endif
} // namespace ftt::arch
