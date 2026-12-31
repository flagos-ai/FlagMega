// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ftt/ftt.h>

namespace ftt::kernels {

// Each lane owns both dimensions of a rotary pair. Pooling and both
// normalization boundaries use the same BF16 rounding as the prepared keys.
template <int Dim, int Ratio, class Cache, class Norm, class KeyAt, class Visit, class Reduce>
FTT_DEVICE_INLINE void rank_pool_keys(int lane, int start, int groups, int step, dim_t token_stride, float theta,
                                      float rotary_half, float epsilon, const Cache *cache, const Norm *norm,
                                      KeyAt key_at, Visit visit, Reduce reduce) {
    constexpr int parts = Dim / 32;
    float scale[parts];
    FTT_UNROLL
    for (int p = 0; p < parts; ++p)
        scale[p] = 1.0f + ftt::to_float(norm[p * 32 + lane]);
    const float frequency = __builtin_exp2f(-theta * float(lane) / rotary_half);
    for (int group = start; group < groups; group += step) {
        const int token = group * Ratio;
        const dim_t base = key_at(token);
        float key[parts], square = 0.0f;
        FTT_UNROLL
        for (int p = 0; p < parts; ++p) {
            float pooled = 0.0f;
            FTT_UNROLL
            for (int t = 0; t < Ratio; ++t)
                pooled += ftt::to_float(cache[base + t * token_stride + p * 32 + lane]);
            key[p] = ftt::to_float(ftt::to_bfloat16(pooled / float(Ratio)));
            square += key[p] * key[p];
        }
        const float rms = ftt::rsqrt(reduce(square) / float(Dim) + epsilon);
        FTT_UNROLL
        for (int p = 0; p < parts; ++p)
            key[p] = ftt::to_float(ftt::to_bfloat16(key[p] * rms * scale[p]));
        const float angle = float(token) * frequency;
        const float cosine = __builtin_cosf(angle), sine = __builtin_sinf(angle);
        const float low = key[0] * cosine - key[1] * sine;
        const float high = key[1] * cosine + key[0] * sine;
        key[0] = low;
        key[1] = high;
        visit(group, key);
    }
}

// Treat nonnegative scores as ordered unsigned keys. The query may be one
// row, multiple independent rows, or the mean of a block of rows.
template <int Rows, int Heads, int Dim, int MeanRows = 1, class Query, class Keys, class Reduce>
FTT_DEVICE_INLINE void rank_score_queries(int lane, const Query *query_base, dim_t query_stride, unsigned int *keys,
                                          dim_t group_stride, float scale, Keys walk_keys, Reduce reduce) {
    constexpr int parts = Dim / 32;
    float query[Rows][Heads][parts];
    FTT_UNROLL
    for (int row = 0; row < Rows; ++row)
        FTT_UNROLL
    for (int head = 0; head < Heads; ++head)
        FTT_UNROLL
    for (int p = 0; p < parts; ++p) {
        const auto *at = query_base + (row * MeanRows) * query_stride + head * Dim + p * 32 + lane;
        float value = ftt::to_float(at[0]);
        if constexpr (MeanRows > 1) {
            for (int t = 1; t < MeanRows; ++t)
                value += ftt::to_float(at[t * query_stride]);
            value *= 1.0f / float(MeanRows);
        }
        query[row][head][p] = value;
    }
    walk_keys([&](int group, const float (&key)[parts]) {
        FTT_UNROLL
        for (int row = 0; row < Rows; ++row) {
            float score = 0.0f;
            FTT_UNROLL
            for (int head = 0; head < Heads; ++head) {
                float dot = 0.0f;
                FTT_UNROLL
                for (int p = 0; p < parts; ++p)
                    dot += query[row][head][p] * key[p];
                score += ftt::max(reduce(dot), 0.0f);
            }
            if (lane == 0) {
                score *= scale;
                __builtin_memcpy(keys + row * group_stride + group, &score, sizeof(score));
            }
        }
    });
}

template <int Dim, class Visit>
FTT_DEVICE_INLINE void rank_walk_prepared(int lane, int start, int groups, int step, const bfloat16_t *prepared,
                                          Visit visit) {
    for (int group = start; group < groups; group += step) {
        float key[Dim / 32];
        FTT_UNROLL
        for (int p = 0; p < Dim / 32; ++p)
            key[p] = ftt::to_float(prepared[dim_t(group) * Dim + p * 32 + lane]);
        visit(group, key);
    }
}

} // namespace ftt::kernels
