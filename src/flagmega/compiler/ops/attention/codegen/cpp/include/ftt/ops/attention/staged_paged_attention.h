// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ftt/ftt.h>

namespace ftt::kernels {

// Stage 64 tokens cooperatively, then perform four ordered 16-token online
// softmax updates. The value partial buffers alternate before slot reuse.
template <int HEADS, int Threads, int TILE, int DIM, int Padding, int QueryLanes, int Warp, class Query, class KV,
          class M, class S, class A, class KeyOffset, class Sync, class Shuffle>
FTT_DEVICE_INLINE void staged_paged_attention(float *scores, dim_t ftt_thread, bool active, dim_t token_begin,
                                              dim_t token_end, const Query *ftt_query, const KV *ftt_kv_cache,
                                              M *ftt_partial_max, S *ftt_partial_sum, A *ftt_partial_accumulator,
                                              dim_t query_stride, dim_t accumulator_stride, dim_t value_offset,
                                              float scale, KeyOffset key_offset, Sync sync, Shuffle shuffle) {
    constexpr int THREADS = Threads / HEADS;
    constexpr int GROUPS = 8;
    const int head_lane = ftt_thread / THREADS;
    const int thread = ftt_thread % THREADS;
    auto *probabilities = scores + HEADS * TILE;
    auto *scales = probabilities + HEADS * TILE;
    auto *values = scales + HEADS * 16;
    float running_max = -__builtin_inff(), running_sum = 0.0f;
    constexpr int VALUE_LANES = THREADS / GROUPS;
    float accumulator[(DIM + VALUE_LANES - 1) / VALUE_LANES] = {};
    auto *stage = reinterpret_cast<ftt::bfloat16_t *>(values + HEADS * 2 * GROUPS * DIM);
    constexpr int PREFETCH = 64, STAGEDIM = DIM + Padding;
    // The query is invariant across every KV batch. Retain this lane's
    // four low/high dimensions in registers instead of reloading them.
    const int query_base = (thread % 16) * 4;
    float query_low[4], query_high[4];
    FTT_UNROLL
    for (int g = 0; g < 4; ++g) {
        const int dimension = query_base + g;
        query_low[g] =
            active ? ftt::to_float(ftt_query[(dimension / QueryLanes) * query_stride + dimension % QueryLanes]) : 0.0f;
        query_high[g] =
            active ? ftt::to_float(
                         ftt_query[((dimension + 64) / QueryLanes) * query_stride + (dimension + 64) % QueryLanes])
                   : 0.0f;
    }
    for (ftt::dim_t batch_start = token_begin; batch_start < token_end; batch_start += PREFETCH) {
        FTT_UNROLL
        for (int item = thread + (head_lane % 2) * THREADS; item < PREFETCH * DIM / 8; item += THREADS * 2) {
            int t = item / (DIM / 8), dimension = (item % (DIM / 8)) * 8;
            ftt::dim_t token = batch_start + t;
            ftt::bf16_run_t<8> k = {}, v = {};
            if (active && token < token_end) {
                const ftt::dim_t key = key_offset(token);
                const auto *kp = ftt_kv_cache + key + dimension;
                const auto *vp = kp + value_offset;
                if ((reinterpret_cast<unsigned long long>(ftt_kv_cache) & 15ULL) == 0) {
                    k = ftt::load_run<8>(kp);
                    v = ftt::load_run<8>(vp);
                } else {
                    FTT_UNROLL
                    for (int w = 0; w < 4; ++w) {
                        const auto *kb = reinterpret_cast<const unsigned short *>(kp);
                        const auto *vb = reinterpret_cast<const unsigned short *>(vp);
                        k.word[w] =
                            static_cast<unsigned int>(kb[2 * w]) | (static_cast<unsigned int>(kb[2 * w + 1]) << 16);
                        v.word[w] =
                            static_cast<unsigned int>(vb[2 * w]) | (static_cast<unsigned int>(vb[2 * w + 1]) << 16);
                    }
                }
            }
            auto *ks = reinterpret_cast<unsigned int *>(stage + ((head_lane / 2) * 2) * PREFETCH * STAGEDIM +
                                                        t * STAGEDIM + dimension);
            auto *vs = reinterpret_cast<unsigned int *>(stage + ((head_lane / 2) * 2 + 1) * PREFETCH * STAGEDIM +
                                                        t * STAGEDIM + dimension);
            FTT_UNROLL
            for (int w = 0; w < 4; ++w) {
                ks[w] = k.word[w];
                vs[w] = v.word[w];
            }
        }
        sync();
        for (int local_tile = 0; local_tile < PREFETCH && batch_start + local_tile < token_end; local_tile += TILE) {
            const ftt::dim_t token_start = batch_start + local_tile;
            for (int token_lane = thread / 16; token_lane < TILE; token_lane += THREADS / 16) {
                const int dim_lane = thread % 16;
                const ftt::dim_t token = token_start + token_lane;
                float score = 0;
                if (active && token < token_end) {
                    const int base = dim_lane * 4;
                    float partial[4];
                    FTT_UNROLL
                    for (int g = 0; g < 4; ++g) {
                        partial[g] = ftt::to_float(stage[((head_lane / 2) * 2) * PREFETCH * STAGEDIM +
                                                         (local_tile + token_lane) * STAGEDIM + base + g]) *
                                     query_low[g];
                        partial[g] += ftt::to_float(stage[((head_lane / 2) * 2) * PREFETCH * STAGEDIM +
                                                          (local_tile + token_lane) * STAGEDIM + base + g + 64]) *
                                      query_high[g];
                    }
                    FTT_UNROLL
                    for (int offset = 8; offset > 0; offset >>= 1) {
                        FTT_UNROLL
                        for (int g = 0; g < 4; ++g)
                            partial[g] += shuffle(partial[g], ((thread % Warp) ^ offset));
                    }
                    score = (partial[0] + partial[2]) + (partial[1] + partial[3]);
                }
                if (dim_lane == 0)
                    scores[head_lane * TILE + token_lane] =
                        (active && token < token_end) ? score * scale : -__builtin_inff();
            }
            sync();
            // Four 16-token softmax updates preserve the canonical fold.
            // Compute exponentials concurrently after deriving the prefix maxima.
            if (thread < 64) {
                const int subtile = thread / 16, lane = thread % 16;
                const float own_score = scores[head_lane * TILE + thread];
                float tile_max = own_score;
                FTT_UNROLL
                for (int offset = 8; offset > 0; offset >>= 1)
                    tile_max = ftt::max(tile_max, shuffle(tile_max, ((thread % Warp) ^ offset)));
                float updated_max = running_max;
                FTT_UNROLL
                for (int t = 0; t < 4; ++t) {
                    float earlier = shuffle(tile_max, t * 16);
                    if (t <= subtile) updated_max = ftt::max(updated_max, earlier);
                }
                probabilities[head_lane * TILE + thread] =
                    (active && token_start + thread < token_end) ? ftt::exp(own_score - updated_max) : 0.0f;
                if (lane == 0) {
                    float previous_max = running_max;
                    FTT_UNROLL
                    for (int t = 0; t < 4; ++t) {
                        float earlier = shuffle(tile_max, t * 16);
                        if (t < subtile) previous_max = ftt::max(previous_max, earlier);
                    }
                    scales[head_lane * 16 + subtile * 4] = ftt::exp(previous_max - updated_max);
                    scales[head_lane * 16 + subtile * 4 + 1] = updated_max;
                }
            }
            sync();
            if (thread < 64 && thread % 16 == 0) {
                float sum = 0.0f;
                FTT_UNROLL
                for (int t = 0; t < 16; ++t)
                    sum += probabilities[head_lane * TILE + thread + t];
                scales[head_lane * 16 + (thread / 16) * 4 + 2] = sum;
            }
            for (int subtile = 0; subtile < 4 && token_start + subtile * 16 < token_end; ++subtile) {
                const float previous_scale = scales[head_lane * 16 + subtile * 4],
                            updated_max = scales[head_lane * 16 + subtile * 4 + 1];
                const int group = thread / 32, dim_lane = thread % 32;
                for (int dimension = dim_lane, slot = 0; dimension < DIM; dimension += 32, ++slot) {
                    const int t0 = group + subtile * 16, t1 = t0 + 8;
                    const float p0 = probabilities[head_lane * TILE + t0], p1 = probabilities[head_lane * TILE + t1];
                    const float v0 = ftt::to_float(stage[((head_lane / 2) * 2 + 1) * PREFETCH * STAGEDIM +
                                                         (local_tile + t0) * STAGEDIM + dimension]);
                    const float v1 = ftt::to_float(stage[((head_lane / 2) * 2 + 1) * PREFETCH * STAGEDIM +
                                                         (local_tile + t1) * STAGEDIM + dimension]);
                    float weighted = 0;
                    if (active && token_start + t0 < token_end) weighted = __builtin_fmaf(p0, v0, weighted);
                    if (active && token_start + t1 < token_end) weighted = __builtin_fmaf(p1, v1, weighted);
                    values[((head_lane * 2 + (subtile & 1)) * 8 + group) * DIM + dimension] = weighted;
                }
                sync();
                // All dimension lanes read eight groups together to hide shared
                // latency; groups finish before the state write in registers.
                if (group == 0) {
                    float gathered[4][8];
                    FTT_UNROLL
                    for (int slot = 0; slot < 4; ++slot) {
                        FTT_UNROLL
                        for (int g = 0; g < 8; ++g)
                            gathered[slot][g] =
                                values[((head_lane * 2 + (subtile & 1)) * 8 + g) * DIM + dim_lane + slot * 32];
                    }
                    FTT_UNROLL
                    for (int slot = 0; slot < 4; ++slot) {
                        float sum = gathered[slot][0];
                        FTT_UNROLL
                        for (int g = 1; g < 8; ++g)
                            sum += gathered[slot][g];
                        accumulator[slot] = __builtin_fmaf(accumulator[slot], previous_scale, sum);
                    }
                }
                running_sum = __builtin_fmaf(running_sum, previous_scale, scales[head_lane * 16 + subtile * 4 + 2]);
                running_max = updated_max;
            }
            sync();
        }
    }
    if (active) {
        if (thread == 0) {
            ftt_partial_max[0] = ftt::store_as(ftt_partial_max, running_max);
            ftt_partial_sum[0] = ftt::store_as(ftt_partial_sum, running_sum);
        }
        if (thread < VALUE_LANES) {
            for (int dimension = thread, slot = 0; dimension < DIM; dimension += VALUE_LANES, ++slot)
                ftt_partial_accumulator[dimension * accumulator_stride] =
                    ftt::store_as(ftt_partial_accumulator, accumulator[slot]);
        }
    }
    sync();
}
} // namespace ftt::kernels
