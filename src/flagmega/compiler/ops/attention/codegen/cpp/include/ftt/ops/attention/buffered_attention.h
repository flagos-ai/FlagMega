/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <ftt/parallel/context.h>
#include <ftt/std_containers.h>

namespace ftt::ukernels {

template <class Arch, int HeadDim>
struct u_buffered_attention {
    using cache_value = float;
    using tile = ftt::array<float, HeadDim>;

    template <class QueryAt>
    FTT_HOST_DEVICE static tile pack_query(QueryAt query_at, float scale) {
        tile query{};
        for (int c = 0; c < HeadDim; ++c) query[c] = *query_at(c) * scale;
        return query;
    }

    FTT_HOST_DEVICE static float score(const tile &query, const float *key) {
        float dot = 0.0f;
        for (int c = 0; c < HeadDim; ++c) dot += query[c] * key[c];
        return dot;
    }

    FTT_HOST_DEVICE static float weights(float *scores, dim_t count, float maximum) {
        float sum = 0.0f;
        for (dim_t i = 0; i < count; ++i) {
            scores[i] = __builtin_expf(scores[i] - maximum);
            sum += scores[i];
        }
        return sum;
    }

    FTT_HOST_DEVICE static tile zero_values() { return {}; }

    FTT_HOST_DEVICE static void accumulate(tile &result, const float *value, float weight) {
        for (int c = 0; c < HeadDim; ++c) result[c] += value[c] * weight;
    }

    template <class AccumulatorAt>
    FTT_HOST_DEVICE static void store(const tile &result, AccumulatorAt accumulator_at) {
        for (int c = 0; c < HeadDim; ++c) *accumulator_at(c) = result[c];
    }
};
} // namespace ftt::ukernels

namespace ftt::kernels {
// Two-pass attention over one head and one sequence partition. The cache
// policy supplies physical addressing and optionally prefetches rows, while
// the microkernel owns arithmetic and the accumulator's register layout.
template <class Arch, int HeadDim, int MaxContext, class Geometry,
          class QueryAt, class KV, class M, class Page, class AccumulatorAt>
FTT_HOST_DEVICE bool buffered_attention(QueryAt query_at, const KV *cache, const Page *pages,
                                        dim_t layer, dim_t kv_head, dim_t begin, dim_t end, float scale,
                                        M *partial_max, M *partial_sum, AccumulatorAt accumulator_at,
                                        float *scores_buffer = nullptr) {
    using math = ukernels::u_buffered_attention<Arch, HeadDim>;
    using query_value = std::remove_cv_t<std::remove_pointer_t<decltype(query_at(0))>>;
    if constexpr (!std::is_same_v<query_value, float> || !std::is_same_v<KV, typename math::cache_value>
                  || !std::is_same_v<M, float> || !std::is_same_v<Page, int>) {
        return false;
    } else {
        constexpr int stack_limit = 4096;
        constexpr int stack_scores = MaxContext <= stack_limit ? MaxContext : 1;
        static_assert(MaxContext > 0, "Attention requires a positive context capacity");
        alignas(128) float stack_buffer[stack_scores];
        float *const scores = MaxContext <= stack_limit ? stack_buffer : scores_buffer;
        const dim_t count = end > begin ? end - begin : 0;
        ftt::detail::require(count <= MaxContext && scores != nullptr);
        auto query = math::pack_query(query_at, scale);
        constexpr dim_t ahead = 32;

        auto walk = [&](dim_t value_offset, auto visit) {
            Geometry::prefetch(cache, pages, layer, kv_head, begin, count < 2 * ahead ? count : 2 * ahead,
                               value_offset);
            for (dim_t i = 0; i < count; ++i) {
                const dim_t token = begin + i;
                if (i % ahead == 0 && count - i >= ahead) {
                    const dim_t remaining = count - i - ahead;
                    Geometry::prefetch(cache, pages, layer, kv_head, token + ahead,
                                       remaining < ahead ? remaining : ahead, value_offset);
                }
                visit(i, Geometry::key(cache, pages, layer, kv_head, token) + value_offset);
            }
        };

        float maximum = -__builtin_huge_valf();
        walk(0, [&](dim_t i, const KV *key) {
            const float score = math::score(query, key);
            scores[i] = score;
            maximum = score > maximum ? score : maximum;
        });
        const float sum = math::weights(scores, count, maximum);

        auto value = math::zero_values();
        walk(Geometry::value_offset, [&](dim_t i, const KV *row) {
            math::accumulate(value, row, scores[i]);
        });
        math::store(value, accumulator_at);
        *partial_max = maximum;
        *partial_sum = sum;
        return true;
    }
}
} // namespace ftt::kernels
