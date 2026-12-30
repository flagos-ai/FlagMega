// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ftt/ftt.h>

namespace ftt::kernels {

template <int Width, int QueryLanes, bool Normalized, class Rows, class Query, class KV, class M, class S, class A,
          class KeyOffset>
void worker_paged_attention(dim_t token_begin, dim_t token_end, const Query *ftt_query, const KV *ftt_kv_cache,
                            M *ftt_partial_max, S *ftt_partial_sum, A *ftt_partial_accumulator, dim_t query_stride,
                            dim_t accumulator_stride, dim_t value_offset, float scale, KeyOffset key_offset) {
    float query[Width];
    for (ftt::dim_t dimension = 0; dimension < Width; ++dimension) {
        query[dimension] = ftt::to_float(ftt_query[(dimension / QueryLanes) * query_stride + dimension % QueryLanes]);
    }
    const auto attention_score = [&](dim_t token) {
        return Rows::template score<Width>(query, ftt_kv_cache + key_offset(token)) * scale;
    };
    float accumulator[Width] = {};
    const auto attention_accumulate = [&](dim_t token, float rescale, float probability) {
        Rows::template accumulate<Width>(accumulator, ftt_kv_cache + key_offset(token) + value_offset, rescale,
                                         probability);
    };
    float running_max = -__builtin_inff();
    float running_sum = 0.0f;
    if constexpr (Normalized) {
        // Scratch grows per worker so a long context stays off its stack.
        static thread_local float *attention_scratch = nullptr;
        static thread_local size_t attention_scratch_capacity = 0;
        const size_t attention_span = static_cast<size_t>(token_end - token_begin + 1);
        if (attention_scratch_capacity < 2 * attention_span) {
            __builtin_free(attention_scratch);
            attention_scratch = static_cast<float *>(__builtin_malloc(sizeof(float) * 2 * attention_span));
            attention_scratch_capacity = 2 * attention_span;
        }
        float *const attention_scores = attention_scratch;
        float *const attention_probabilities = attention_scratch + attention_span;
        ftt::dim_t attention_final_maximum_token = token_begin;
        for (ftt::dim_t token = token_begin; token < token_end; ++token) {
            const float score = attention_score(token);
            if (score > running_max) {
                attention_final_maximum_token = token;
            }
            const float updated_max = ftt::max(running_max, score);
            const float previous_scale = score <= running_max ? 1.0f : ftt::exp(running_max - updated_max);
            const float probability = ftt::exp(score - updated_max);
            running_sum = running_sum * previous_scale + probability;
            running_max = updated_max;
            attention_scores[token - token_begin] = score;
            attention_probabilities[token - token_begin] = probability;
        }
        const float attention_maximum = running_max;
        const float attention_sum = running_sum;
        for (ftt::dim_t token = token_begin; token < token_end; ++token) {
            const float probability = ftt::to_float(
                ftt::store_as(ftt_query, (token >= attention_final_maximum_token
                                              ? attention_probabilities[token - token_begin]
                                              : ftt::exp(attention_scores[token - token_begin] - attention_maximum)) /
                                             attention_sum));
            attention_accumulate(token, 1.0f, probability);
        }
        running_max = 0.0f;
        running_sum = 1.0f;
    } else {
        for (ftt::dim_t token = token_begin; token < token_end; ++token) {
            const float score = attention_score(token);
            const float updated_max = ftt::max(running_max, score);
            const float previous_scale = ftt::exp(running_max - updated_max);
            const float probability = ftt::exp(score - updated_max);
            const float rounded_probability = ftt::to_float(ftt::store_as(ftt_query, probability));
            running_sum = running_sum * previous_scale + probability;
            attention_accumulate(token, previous_scale, rounded_probability);
            running_max = updated_max;
        }
    }
    ftt_partial_max[0] = ftt::store_as(ftt_partial_max, running_max);
    ftt_partial_sum[0] = ftt::store_as(ftt_partial_sum, running_sum);
    for (ftt::dim_t dimension = 0; dimension < Width; ++dimension) {
        ftt_partial_accumulator[dimension * accumulator_stride] =
            ftt::store_as(ftt_partial_accumulator, accumulator[dimension]);
    }
}
} // namespace ftt::kernels
