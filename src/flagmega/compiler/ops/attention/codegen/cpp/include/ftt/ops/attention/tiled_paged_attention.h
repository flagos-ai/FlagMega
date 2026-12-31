// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ftt/ftt.h>

namespace ftt::kernels {

template <int Width, int BlockSize, int KVHeads, int Layers, bool TokenMajor, class Page>
FTT_DEVICE_INLINE dim_t paged_key_offset(const Page *pages, dim_t blocks, dim_t layer, dim_t head, dim_t token) {
    // Clamp stale tail entries before addressing a cache page.
    const dim_t page = ftt::min(ftt::max(static_cast<dim_t>(pages[token / BlockSize]), dim_t(0)), blocks - 1);
    const dim_t base = (page * Layers + layer) * 2 * KVHeads * BlockSize;
    const dim_t in_page = token % BlockSize;
    return (base + (TokenMajor ? in_page * KVHeads + head : head * BlockSize + in_page)) * Width;
}

// Query-key reductions run across dimensions. Value reductions run across
// tokens, with one bounded partial per complete token group.
template <int Width, int Threads, int ScoreGroup, int TokenTile, int ValueWidth, int ValueGroups, int QueryLanes,
          bool Normalized, class Query, class KV, class M, class S, class A, class KeyOffset, class Sync, class Reduce>
FTT_DEVICE_INLINE void
tiled_paged_attention(dim_t ftt_thread, dim_t ftt_threads, dim_t token_begin, dim_t token_end,
                      dim_t attention_context_shard, const Query *ftt_query, const KV *ftt_kv_cache, M *ftt_partial_max,
                      S *ftt_partial_sum, A *ftt_partial_accumulator, dim_t query_stride, dim_t accumulator_stride,
                      dim_t value_offset, float scale, float *ftt_attention_score, float *ftt_attention_probability,
                      float *ftt_attention_reduce, float *ftt_attention_value_partial, KeyOffset key_offset, Sync sync,
                      Reduce reduce) {
    float running_max = -__builtin_inff();
    float running_sum = 0.0f;
    float accumulator[(Width + Threads - 1) / Threads] = {};
    if constexpr (Normalized) {
        // Global BF16 probabilities cannot be normalized independently per shard.
        if (attention_context_shard != 0) {
            if (ftt_thread == 0) {
                ftt_partial_max[0] = ftt::store_as(ftt_partial_max, -__builtin_inff());
                ftt_partial_sum[0] = ftt::store_as(ftt_partial_sum, 0.0f);
            }
            for (ftt::dim_t dimension = ftt_thread, slot = 0; dimension < Width; dimension += ftt_threads, ++slot) {
                ftt_partial_accumulator[dimension * accumulator_stride] =
                    ftt::store_as(ftt_partial_accumulator, accumulator[slot]);
            }
            sync();
            return;
        }
    }
    const auto compute_attention_scores = [&](ftt::dim_t token_start) {
        for (ftt::dim_t token_lane = ftt_thread / ScoreGroup; token_lane < TokenTile;
             token_lane += ftt_threads / ScoreGroup) {
            const ftt::dim_t attention_dim_lane = ftt_thread % ScoreGroup;
            const ftt::dim_t token = token_start + token_lane;
            if (token >= token_end) {
                if (attention_dim_lane == 0) {
                    ftt_attention_score[token_lane] = -__builtin_inff();
                }
                continue;
            }
            const ftt::dim_t key_base = key_offset(token);
            float score = 0.0f;
            for (ftt::dim_t dimension = attention_dim_lane; dimension < Width; dimension += ScoreGroup) {
                const ftt::dim_t query_offset = (dimension / QueryLanes) * query_stride + dimension % QueryLanes;
                score += ftt::to_float(ftt_kv_cache[key_base + dimension]) * ftt::to_float(ftt_query[query_offset]);
            }
            score = reduce(score);
            if (attention_dim_lane == 0) {
                ftt_attention_score[token_lane] = score * scale;
            }
        }
        sync();
    };
    if constexpr (Normalized) {
        for (ftt::dim_t token_start = token_begin; token_start < token_end; token_start += TokenTile) {
            compute_attention_scores(token_start);
            if (ftt_thread == 0) {
                float tile_max = -__builtin_inff();
                for (ftt::dim_t token_lane = 0; token_lane < TokenTile; ++token_lane) {
                    tile_max = ftt::max(tile_max, ftt_attention_score[token_lane]);
                }
                const float updated_max = ftt::max(running_max, tile_max);
                const float previous_scale = ftt::exp(running_max - updated_max);
                float probability_sum = 0.0f;
                for (ftt::dim_t token_lane = 0; token_lane < TokenTile; ++token_lane) {
                    const bool valid = (token_start + token_lane) < token_end;
                    const float probability = valid ? ftt::exp(ftt_attention_score[token_lane] - updated_max) : 0.0f;
                    probability_sum += probability;
                }
                running_sum = running_sum * previous_scale + probability_sum;
                running_max = updated_max;
            }
            sync();
        }
    }
    for (ftt::dim_t token_start = token_begin; token_start < token_end; token_start += TokenTile) {
        compute_attention_scores(token_start);
        if (ftt_thread == 0) {
            if constexpr (Normalized) {
                for (ftt::dim_t token_lane = 0; token_lane < TokenTile; ++token_lane) {
                    const bool valid = (token_start + token_lane) < token_end;
                    ftt_attention_probability[token_lane] =
                        valid ? ftt::to_float(ftt::store_as(
                                    ftt_query, ftt::exp(ftt_attention_score[token_lane] - running_max) / running_sum))
                              : 0.0f;
                }
                ftt_attention_reduce[0] = 1.0f;
                ftt_attention_reduce[1] = running_max;
                ftt_attention_reduce[2] = 0.0f;
            } else {
                float tile_max = -__builtin_inff();
                for (ftt::dim_t token_lane = 0; token_lane < TokenTile; ++token_lane) {
                    tile_max = ftt::max(tile_max, ftt_attention_score[token_lane]);
                }
                const float updated_max = ftt::max(running_max, tile_max);
                const float previous_scale = ftt::exp(running_max - updated_max);
                float probability_sum = 0.0f;
                for (ftt::dim_t token_lane = 0; token_lane < TokenTile; ++token_lane) {
                    const bool valid = (token_start + token_lane) < token_end;
                    const float probability = valid ? ftt::exp(ftt_attention_score[token_lane] - updated_max) : 0.0f;
                    ftt_attention_probability[token_lane] = probability;
                    probability_sum += probability;
                }
                ftt_attention_reduce[0] = previous_scale;
                ftt_attention_reduce[1] = updated_max;
                ftt_attention_reduce[2] = probability_sum;
            }
        }
        sync();
        const float previous_scale = ftt_attention_reduce[0];
        const float updated_max = ftt_attention_reduce[1];
        const float probability_sum = ftt_attention_reduce[2];
        for (ftt::dim_t attention_dimension_base = 0, slot = 0; attention_dimension_base < Width;
             attention_dimension_base += ValueWidth, ++slot) {
            const ftt::dim_t attention_dimension_lane = ftt_thread % ValueWidth;
            const ftt::dim_t attention_token_group = ftt_thread / ValueWidth;
            const ftt::dim_t dimension = attention_dimension_base + attention_dimension_lane;
            const bool attention_dimension_active = dimension < Width && attention_token_group < ValueGroups;
            float weighted = 0.0f;
            if (attention_dimension_active) {
                for (ftt::dim_t token_lane = attention_token_group; token_lane < TokenTile; token_lane += ValueGroups) {
                    const ftt::dim_t token = token_start + token_lane;
                    if (token >= token_end) {
                        continue;
                    }
                    const ftt::dim_t value_base = key_offset(token) + value_offset;
                    weighted +=
                        ftt_attention_probability[token_lane] * ftt::to_float(ftt_kv_cache[value_base + dimension]);
                }
                ftt_attention_value_partial[attention_token_group * ValueWidth + attention_dimension_lane] = weighted;
            }
            sync();
            if (attention_token_group == 0 && dimension < Width) {
                FTT_UNROLL
                for (ftt::dim_t g = 1; g < ValueGroups; ++g) {
                    weighted += ftt_attention_value_partial[g * ValueWidth + attention_dimension_lane];
                }
                accumulator[slot] = accumulator[slot] * previous_scale + weighted;
            }
            sync();
        }
        if constexpr (!Normalized) {
            running_sum = running_sum * previous_scale + probability_sum;
            running_max = updated_max;
        }
        sync();
    }

    if constexpr (Normalized) {
        running_max = 0.0f;
        running_sum = 1.0f;
    }
    if (ftt_thread == 0) {
        ftt_partial_max[0] = ftt::store_as(ftt_partial_max, running_max);
        ftt_partial_sum[0] = ftt::store_as(ftt_partial_sum, running_sum);
    }
    for (ftt::dim_t dimension = ftt_thread, slot = 0; dimension < Width; dimension += ftt_threads, ++slot) {
        ftt_partial_accumulator[dimension * accumulator_stride] =
            ftt::store_as(ftt_partial_accumulator, accumulator[slot]);
    }
    sync();
}
} // namespace ftt::kernels
