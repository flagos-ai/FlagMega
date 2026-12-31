/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/ops/elementwise/strided_elementwise.h>

namespace ftt::kernels::strided {
inline bool attention_tree_reduction() {
    static const bool tree = [] {
        const char *setting = std::getenv("FLAGMEGA_K3_ATTN_REDUCE");
        return setting && std::string_view(setting) == "tree";
    }();
    return tree;
}

namespace group8_attention {
inline constexpr Index group = 8, width = 256, lanes = 128, chunks = 4, score_tile = 32;
inline constexpr Index value_lanes = 64;

struct alignas(64) Partial {
    float maximum[group], sum[group], value[group][width];
};

struct alignas(64) Workspace {
    float query[group * width], key[width], value[width];
    Partial partial;
    float scores[group][score_tile];
};


inline void scores_four(const float *query, const float *key, bool tree, float *scores) {
    for (Index h = 0; h < 4; ++h) {
        const auto *q = query + h * width;
        float values[lanes];
        for (Index i = 0; i < lanes; ++i)
            values[i] = std::fma(q[i + lanes], key[i + lanes], q[i] * key[i]);
        if (tree) {
            for (Index step = lanes / 2; step; step /= 2)
                for (Index i = 0; i < step; ++i) values[i] += values[i + step];
            scores[h] = values[0];
        } else {
            scores[h] = std::accumulate(values, values + lanes, 0.f);
        }
    }
}

inline void accumulate(Partial &p, const float *value, const float *scores, float scale) {
    float carry[group], weight[group];
    for (Index h = 0; h < group; ++h) {
        const float score = scores[h] * scale;
        const float maximum = std::max(p.maximum[h], score);
        carry[h] = p.sum[h] ? (maximum == p.maximum[h] ? 1.f : std::exp(p.maximum[h] - maximum)) : 0.f;
        weight[h] = score == maximum ? 1.f : std::exp(score - maximum);
        p.sum[h] = p.sum[h] * carry[h] + weight[h];
        p.maximum[h] = maximum;
    }
    for (Index h = 0; h < group; ++h)
        for (Index j = 0; j < width; ++j) p.value[h][j] = std::fma(weight[h], value[j], p.value[h][j] * carry[h]);
}
// Input tiles are stored in feature groups of eight. Each group contains
// eight adjacent values for every live row.
template<class Read>
void pack_half_tile(_Float16 *out, Index rows, Index columns, Read read) {
    for (Index k = 0; k < columns; k += 8)
        for (Index row = 0; row < rows; ++row)
            for (Index lane = 0; lane < 8; ++lane)
                out[k * rows + row * 8 + lane] = static_cast<_Float16>(read(row, k + lane));
}

inline bool attention_pv_f16_enabled() {
    static const bool round = [] {
        const char *setting = std::getenv("FLAGMEGA_K3_ATTN_PV_F16");
        return setting && std::string_view(setting) == "1";
    }();
    return round;
}

inline void accumulate_tile_f16(Workspace &w, const _Float16 *cache, Index value_offset,
                                const Index *positions, Index count, float scale) {
    std::fill_n(w.partial.maximum, group, -std::numeric_limits<float>::infinity());
    std::fill_n(w.partial.sum, group, 0.f);
    for (auto &row : w.partial.value) std::fill_n(row, width, 0.f);
    const bool round_value_weights = attention_pv_f16_enabled();
    const bool tree = attention_tree_reduction();
    const auto *policy = schedule::active;
    for (Index first = 0; first < count; first += score_tile) {
        const auto length = std::min(score_tile, count - first);
        bool accelerated = false;
        if (length == score_tile && policy && policy->score_f16 && schedule::on_accelerator()) {
            alignas(64) _Float16 q[group * width], k[score_tile * width];
            pack_half_tile(q, group, width, [&](Index h, Index j) { return w.query[h * width + j]; });
            pack_half_tile(k, score_tile, width, [&](Index j, Index d) { return cache[positions[first + j] + d]; });
            accelerated = policy->score_f16(q, k, w.scores[0], scale);
        }
        if (!accelerated) for (Index t = 0; t < length; ++t) {
            for (Index d = 0; d < width; ++d) w.key[d] = float(cache[positions[first + t] + d]);
            float scores[group];
            scores_four(w.query, w.key, tree, scores);
            scores_four(w.query + 4 * width, w.key, tree, scores + 4);
            for (Index h = 0; h < group; ++h) w.scores[h][t] = scores[h] * scale;
        }
        for (Index h = 0; h < group; ++h) {
            auto &maximum = w.partial.maximum[h], &sum = w.partial.sum[h];
            const auto next = std::max(maximum, *std::max_element(w.scores[h], w.scores[h] + length));
            const auto carry = sum ? std::exp(maximum - next) : 0.f;
            maximum = next;
            sum *= carry;
            auto &out = w.partial.value[h];
            for (auto &v : out) v *= carry;
            for (Index t = 0; t < length; ++t) {
                const float probability = std::exp(w.scores[h][t] - maximum);
                sum += probability;
                const float weight = round_value_weights ? float(static_cast<_Float16>(probability)) : probability;
                const auto *v = cache + positions[first + t] + value_offset;
                for (Index d = 0; d < width; ++d) out[d] = std::fma(weight, float(v[d]), out[d]);
            }
        }
    }
}
} // namespace group8_attention

} // namespace ftt::kernels::strided
