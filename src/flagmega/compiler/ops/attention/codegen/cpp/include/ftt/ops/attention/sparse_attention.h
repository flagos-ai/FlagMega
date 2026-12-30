// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ftt/ftt.h>

namespace ftt::kernels {

// One split of the selection is staged by each CTA. Publish max, sum and
// weighted values in a scratch record for the final cross-split reduction.
template <int Heads, int Dim, int Warps, class Cache, class Tokens, class TokenBase, class Query, class Reduce,
          class Sync>
FTT_DEVICE_INLINE void sparse_attention_slice(dim_t ftt_thread, dim_t ftt_threads, dim_t block_index, dim_t blocks,
                                              int ftt_row, int begin, int count, int position, int topk_stride,
                                              dim_t value_stride, float scale, const Cache *ftt_cache,
                                              const Tokens *ftt_tokens, float *ftt_records, float *ftt_accumulated,
                                              float (&ftt_partial)[Warps][Heads], TokenBase token_base, Query query_at,
                                              Reduce reduce, Sync sync) {
    const int lane = int(ftt_thread) & 31, warp = int(ftt_thread) >> 5;
    float *const ftt_scores = ftt_accumulated + Warps * Heads * Dim;
    constexpr int record = Heads * (Dim + 2);
    constexpr int width = Dim / 32;
    float query[Heads][width];
    FTT_UNROLL
    for (int h = 0; h < Heads; ++h)
        FTT_UNROLL
    for (int d = 0; d < width; ++d)
        query[h][d] = query_at(h, lane, d);
    sync();
    float maximum[Heads];
    FTT_UNROLL
    for (int h = 0; h < Heads; ++h)
        maximum[h] = -__builtin_inff();
    // Each warp issues the reads of `depth` tokens before using any, so the
    // dependent index -> cache loads overlap instead of costing one latency per
    // token. Tokens are still visited, and summed, in the same order.
    constexpr int depth = 8;
    using cache_type = std::remove_cv_t<std::remove_pointer_t<decltype(ftt_cache)>>;
    struct alignas(16) run {
        cache_type at[width];
    };
    for (int first = warp; first < count; first += Warps * depth) {
        int token[depth];
        run key[depth];
        // Branch-free issue: every slot loads (an out-of-range slot reads index 0 / token 0, a
        // valid address) so the `depth` dependent loads leave back to back; `valid` masks below.
        FTT_UNROLL
        for (int u = 0; u < depth; ++u) {
            const int index = first + u * Warps;
            const int fetched = (int)ftt_tokens[(begin + ftt::min(index, count - 1)) * topk_stride];
            token[u] = index < count ? fetched : -1;
        }
        FTT_UNROLL
        for (int u = 0; u < depth; ++u) {
            const bool usable = token[u] >= 0 && token[u] <= position;
            key[u] = *reinterpret_cast<const run *>(ftt_cache + token_base(usable ? token[u] : 0) + lane * width);
        }
        FTT_UNROLL
        for (int u = 0; u < depth; ++u) {
            const int index = first + u * Warps;
            if (index >= count) continue;
            const bool valid = token[u] >= 0 && token[u] <= position;
            float score[Heads];
            FTT_UNROLL
            for (int h = 0; h < Heads; ++h)
                score[h] = 0.0f;
            if (valid) {
                FTT_UNROLL
                for (int d = 0; d < width; ++d) {
                    const float value = ftt::to_float(key[u].at[d]);
                    FTT_UNROLL
                    for (int h = 0; h < Heads; ++h)
                        score[h] += value * query[h][d];
                }
            }
            FTT_UNROLL
            for (int h = 0; h < Heads; ++h) {
                const float total = valid ? reduce(score[h]) * scale : -__builtin_inff();
                maximum[h] = ftt::max(maximum[h], total);
                if (lane == 0) ftt_scores[index * Heads + h] = total;
            }
        }
    }
    if (lane == 0)
        for (int h = 0; h < Heads; ++h)
            ftt_partial[warp][h] = maximum[h];
    sync();
    float sum[Heads], accumulated[Heads][width];
    FTT_UNROLL
    for (int h = 0; h < Heads; ++h) {
        sum[h] = 0.0f;
        maximum[h] = ftt_partial[0][h];
        for (int other = 1; other < Warps; ++other)
            maximum[h] = ftt::max(maximum[h], ftt_partial[other][h]);
        FTT_UNROLL
        for (int d = 0; d < width; ++d)
            accumulated[h][d] = 0.0f;
    }
    sync();
    for (int first = warp; first < count; first += Warps * depth) {
        int token[depth];
        run values[depth];
        FTT_UNROLL
        for (int u = 0; u < depth; ++u) {
            const int index = first + u * Warps;
            const int fetched = (int)ftt_tokens[(begin + ftt::min(index, count - 1)) * topk_stride];
            token[u] = index < count ? fetched : -1;
        }
        FTT_UNROLL
        for (int u = 0; u < depth; ++u) {
            const bool usable = token[u] >= 0 && token[u] <= position;
            values[u] = *reinterpret_cast<const run *>(ftt_cache + token_base(usable ? token[u] : 0) + value_stride +
                                                       lane * width);
        }
        FTT_UNROLL
        for (int u = 0; u < depth; ++u) {
            const int index = first + u * Warps;
            if (token[u] < 0 || token[u] > position) continue;
            const run &value = values[u];
            float weight[Heads];
            FTT_UNROLL
            for (int h = 0; h < Heads; ++h) {
                weight[h] = ftt::exp(ftt_scores[index * Heads + h] - maximum[h]);
                sum[h] += weight[h];
            }
            FTT_UNROLL
            for (int d = 0; d < width; ++d) {
                const float element = ftt::to_float(value.at[d]);
                FTT_UNROLL
                for (int h = 0; h < Heads; ++h)
                    accumulated[h][d] += weight[h] * element;
            }
        }
    }
    FTT_UNROLL
    for (int h = 0; h < Heads; ++h) {
        if (lane == 0) ftt_partial[warp][h] = sum[h];
        FTT_UNROLL
        for (int d = 0; d < width; ++d)
            ftt_accumulated[(warp * Heads + h) * Dim + lane * width + d] = accumulated[h][d];
    }
    sync();
    float *const ftt_mine = ftt_records + (ftt_row * blocks + block_index) * record;
    if (ftt_thread < Heads) {
        float total = 0.0f;
        for (int other = 0; other < Warps; ++other)
            total += ftt_partial[other][ftt_thread];
        ftt_mine[ftt_thread * 2] = maximum[ftt_thread];
        ftt_mine[ftt_thread * 2 + 1] = total;
    }
    for (dim_t element = ftt_thread; element < Heads * Dim; element += ftt_threads) {
        float total = 0.0f;
        FTT_UNROLL
        for (int other = 0; other < Warps; ++other)
            total += ftt_accumulated[other * Heads * Dim + element];
        ftt_mine[Heads * 2 + element] = total;
    }
    // The next row reuses the LDS scores and partials.
    sync();
}

// Rescale every slice to the merged maximum before adding the partials.
template <int Heads, int Dim, int Split, class Store>
FTT_DEVICE_INLINE void merge_sparse_attention(dim_t ftt_thread, dim_t ftt_threads, dim_t block_index, dim_t blocks,
                                              int ftt_row, dim_t split_index, dim_t sibling_step,
                                              const float *ftt_records, Store store) {
    constexpr int record = Heads * (Dim + 2);
    const float *const ftt_mine = ftt_records + (ftt_row * blocks + block_index) * record;
    const ftt::dim_t sibling_stride = record * sibling_step;
    const float *const ftt_group = ftt_mine - split_index * sibling_stride;
    float merge_maximum[Heads], merge_total[Heads], merge_scale[Heads][Split];
    FTT_UNROLL
    for (int h = 0; h < Heads; ++h) {
        merge_maximum[h] = -__builtin_inff();
        merge_total[h] = 0.0f;
        FTT_UNROLL
        for (int sibling = 0; sibling < Split; ++sibling)
            merge_maximum[h] = ftt::max(merge_maximum[h], ftt_group[sibling * sibling_stride + h * 2]);
        FTT_UNROLL
        for (int sibling = 0; sibling < Split; ++sibling) {
            const float total = ftt_group[sibling * sibling_stride + h * 2 + 1];
            merge_scale[h][sibling] =
                total > 0.0f ? ftt::exp(ftt_group[sibling * sibling_stride + h * 2] - merge_maximum[h]) : 0.0f;
            merge_total[h] += total * merge_scale[h][sibling];
        }
    }
    for (dim_t element = ftt_thread; element < Heads * Dim; element += ftt_threads) {
        const int h = (int)element / Dim;
        float total = 0.0f;
        FTT_UNROLL
        for (int sibling = 0; sibling < Split; ++sibling)
            total += ftt_group[sibling * sibling_stride + Heads * 2 + element] * merge_scale[h][sibling];
        store(ftt_row, element, total / ftt::max(merge_total[h], 1e-20f));
    }
}

// A warp owns all selected tokens for a row, with fixed-order score and
// value accumulation for every query head that shares the same KV head.
template <int Heads, int width_per_lane, class Cache, class Tokens, class TokenBase, class Query, class Store,
          class Reduce>
FTT_DEVICE_INLINE void warp_sparse_attention(int lane, int limit, int position, int topk_stride, dim_t value_stride,
                                             float scale, const Cache *ftt_cache, const Tokens *ftt_tokens,
                                             TokenBase token_base, Query query_at, Store store, Reduce reduce) {
    constexpr int width = width_per_lane;
    float query[Heads][width];
    FTT_UNROLL
    for (int h = 0; h < Heads; ++h)
        FTT_UNROLL
    for (int d = 0; d < width; ++d)
        query[h][d] = query_at(h, lane, d);
    constexpr int depth = 4;
    using cache_type = std::remove_cv_t<std::remove_pointer_t<decltype(ftt_cache)>>;
    struct alignas(16) run {
        cache_type at[width];
    };
    auto fetch = [&](int first, int *token) {
        FTT_UNROLL
        for (int u = 0; u < depth; ++u) {
            const int index = first + u;
            const int fetched = (int)ftt_tokens[ftt::min(index, limit - 1) * topk_stride];
            token[u] = index < limit && fetched >= 0 && fetched <= position ? fetched : -1;
        }
    };
    auto score = [&](const run &key, float *out) {
        FTT_UNROLL
        for (int h = 0; h < Heads; ++h) {
            float partial = 0.0f;
            FTT_UNROLL
            for (int d = 0; d < width; ++d)
                partial += ftt::to_float(key.at[d]) * query[h][d];
            out[h] = reduce(partial) * scale;
        }
    };
    float maximum[Heads];
    FTT_UNROLL
    for (int h = 0; h < Heads; ++h)
        maximum[h] = -__builtin_inff();
    for (int first = 0; first < limit; first += depth) {
        int token[depth];
        run key[depth];
        fetch(first, token);
        FTT_UNROLL
        for (int u = 0; u < depth; ++u)
            key[u] =
                *reinterpret_cast<const run *>(ftt_cache + token_base(token[u] >= 0 ? token[u] : 0) + lane * width);
        FTT_UNROLL
        for (int u = 0; u < depth; ++u) {
            if (token[u] < 0) continue;
            float total[Heads];
            score(key[u], total);
            FTT_UNROLL
            for (int h = 0; h < Heads; ++h)
                maximum[h] = ftt::max(maximum[h], total[h]);
        }
    }
    float sum[Heads], accumulated[Heads][width];
    FTT_UNROLL
    for (int h = 0; h < Heads; ++h) {
        sum[h] = 0.0f;
        FTT_UNROLL
        for (int d = 0; d < width; ++d)
            accumulated[h][d] = 0.0f;
    }
    for (int first = 0; first < limit; first += depth) {
        int token[depth];
        run key[depth], value[depth];
        fetch(first, token);
        FTT_UNROLL
        for (int u = 0; u < depth; ++u) {
            const ftt::dim_t at = token_base(token[u] >= 0 ? token[u] : 0) + lane * width;
            key[u] = *reinterpret_cast<const run *>(ftt_cache + at);
            value[u] = *reinterpret_cast<const run *>(ftt_cache + at + value_stride);
        }
        FTT_UNROLL
        for (int u = 0; u < depth; ++u) {
            if (token[u] < 0) continue;
            float total[Heads];
            score(key[u], total);
            FTT_UNROLL
            for (int h = 0; h < Heads; ++h) {
                const float weight = ftt::exp(total[h] - maximum[h]);
                sum[h] += weight;
                FTT_UNROLL
                for (int d = 0; d < width; ++d)
                    accumulated[h][d] += weight * ftt::to_float(value[u].at[d]);
            }
        }
    }
    FTT_UNROLL
    for (int h = 0; h < Heads; ++h)
        FTT_UNROLL
    for (int d = 0; d < width; ++d)
        store(h, lane, d, accumulated[h][d] / ftt::max(sum[h], 1e-20f));
}
} // namespace ftt::kernels
