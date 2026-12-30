/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/ops/matmul/strided_matmul.h>
#include <ftt/ops/moe/moe_route.h>
#include <utility>

namespace ftt::kernels::strided {
inline Index argmax_f32(const float *values, Index count) {
    if (const auto *policy = schedule::active; policy && policy->argmax) return policy->argmax(values, count);
    return ftt::kernels::ordered_argmax<ftt::generic_arch>(values, count);
}

[[gnu::noinline]] inline void greedy(Args inputs, Args outputs) {
    const auto &logits = *inputs.begin(), &out = *outputs.begin();
    if (out.size() == 1 && logits.dense_f32() && logits.width() >= 8192 &&
        !std::isnan(logits.floats()[0])) {
        constexpr Index partitions = 16;
        const Index width = logits.width();
        const auto *values = logits.floats();
        Index local_candidates[partitions];
        auto *worker = schedule::team();
        auto candidates = worker ? worker->shared_scratch<Index>(partitions)
                                 : ftt::span<Index>(local_candidates, std::size(local_candidates));
        schedule::parallel_host(0, partitions, [&](Index part) {
            const Index begin = part * width / partitions, end = (part + 1) * width / partitions;
            // Seed each partition with the first non-NaN to preserve greedy's
            // original comparison semantics across partition boundaries.
            Index first = begin;
            while (first + 1 < end && std::isnan(values[first])) ++first;
            candidates[part] = first + argmax_f32(values + first, end - first);
        });
        schedule::single([&] {
            Index best = 0;
            for (Index candidate : candidates) if (values[candidate] > values[best]) best = candidate;
            out.set_int(0, best);
        });
        return;
    }
    schedule::parallel_for(out.size(), [&](Index row) {
        if (logits.dense_f32() && logits.width()) {
            const auto *begin = logits.floats() + row * logits.width();
            out.set_int(row, argmax_f32(begin, logits.width()));
            return;
        }
        Index best = 0;
        for (Index col = 1; col < logits.width(); ++col) {
            if (logits.get(row * logits.width() + col) > logits.get(row * logits.width() + best)) best = col;
        }
        out.set_int(row, best);
    });
}

using RouteScore = std::pair<float, Index>;

inline bool route_before(RouteScore left, RouteScore right) {
    return left.first == right.first ? left.second < right.second : left.first > right.first;
}

inline RouteScore route_insert(RouteScore *first, RouteScore *end, RouteScore score) {
    const auto dropped = end[-1];
    auto *pos = end - 1;
    for (; pos != first && route_before(score, pos[-1]); --pos) *pos = pos[-1];
    *pos = score;
    return dropped;
}

template<bool Top8 = false>
inline void route_row(const Tensor &x, const Tensor &weights, const Tensor &ids, Index row,
                      int k, float scaling, std::string_view scoring, bool normalize) {
    thread_local Scratch<RouteScore> storage;
    auto scores = storage.get(x.width());
    const auto *source = x.dense_f32() ? x.floats() + row * x.width() : nullptr;
    const auto at = [&](Index i) { return source ? source[i] : x.get(row * x.width() + i); };
    const bool softmax = scoring == "softmax";
    float maximum = -std::numeric_limits<float>::infinity();
    if (softmax) for (Index i = 0; i < x.width(); ++i) maximum = std::max(maximum, at(i));
    const auto select = [&](Index count) {
        if constexpr (Top8) {
            auto *begin = scores.data(), *end = begin + count;
            std::sort(begin, end, route_before);
            for (Index i = count; i < x.width(); ++i) {
                // Later indices lose score ties to the existing prefix.
                if (scores[i].first > end[-1].first) scores[i] = route_insert(begin, end, scores[i]);
            }
        } else {
            std::partial_sort(scores.begin(), scores.begin() + count, scores.end(), route_before);
        }
    };
    const auto scalar_scores = [&] {
        for (Index i = 0; i < x.width(); ++i) {
            const float value = at(i);
            scores[i] = {softmax ? std::exp(value - maximum) : ftt::sigmoid(value), i};
        }
    };
    {
        scalar_scores();
        select(k);
    }
    float sum = 0;
    if (normalize || scoring == "softmax") {
        for (Index i = 0; i < (normalize ? k : x.width()); ++i) sum += scores[i].first;
    } else {
        sum = 1;
    }
    for (Index i = 0; i < k; ++i) {
        weights.set(row * k + i, scaling * scores[i].first / sum);
        ids.set_int(row * k + i, scores[i].second);
    }
}

[[gnu::noinline]] inline void routing(Args inputs, Args outputs, int k, float scaling, std::string_view scoring, bool normalize) {
    const auto &x = arg(inputs, 0), &weights = arg(outputs, 0), &ids = arg(outputs, 1);
    const Index rows = x.size() / x.width();
    const auto route = [&](Index row) { route_row(x, weights, ids, row, k, scaling, scoring, normalize); };
    if (schedule::team()) {
        schedule::single([&] {
            for (Index row = 0; row < rows; ++row) route(row);
        });
    } else if (rows < prefill_rows) {
        for (Index row = 0; row < rows; ++row) route(row);
    } else {
        schedule::parallel_for(rows, route);
    }
}

struct ExpertRows {
    ftt::span<Index> offsets, routes, active;

    ExpertRows(const Tensor &ids, Index expert_count) {
        thread_local Scratch<Index> storage;
        auto memory = storage.get(3 * expert_count + 1 + ids.size());
        offsets = memory.first(expert_count + 1);
        auto cursor = memory.subspan(expert_count + 1, expert_count);
        active = memory.subspan(2 * expert_count + 1, expert_count);
        routes = memory.subspan(3 * expert_count + 1);
        std::fill(offsets.begin(), offsets.end(), 0);
        for (Index i = 0; i < ids.size(); ++i) {
            const auto expert = ids.integer(i);
            if (expert < 0 || expert >= expert_count) ftt::detail::host_error<std::out_of_range>("expert ID");
            ++offsets[expert + 1];
        }
        Index count = 0;
        for (Index expert = 0; expert < expert_count; ++expert) {
            if (offsets[expert + 1]) active[count++] = expert;
            offsets[expert + 1] += offsets[expert];
            cursor[expert] = offsets[expert];
        }
        active = active.first(count);
        for (Index i = 0; i < ids.size(); ++i) routes[cursor[ids.integer(i)]++] = i;
    }

    ftt::span<const Index> rows(Index expert) const {
        return routes.subspan(offsets[expert], offsets[expert + 1] - offsets[expert]);
    }
};

// A single projection with the same routing and activation contract as gate/up.
inline void q4_k_routed(const Tensor &x, const Tensor &ids, const Tensor &weight, const Tensor &out) {
    const Index cols = out.width(), k = ids.width();
    const ExpertRows experts(ids, weight.shape[0]);
    const auto activation = quantize(x, true, "q8_1_rne_hp");
    q4_project<1>({q4_bank(weight)}, activation.data(), x.width() / 256, cols, ids.size() / k,
                  experts.active, [&](Index e) { return experts.rows(e).size(); },
                  [&](Index e, Index r) { return experts.rows(e)[r] / k; },
                  [&](Index e, Index r, Index col, Index lanes, const float *value, const float *) {
        const Index offset = experts.rows(e)[r] * cols + col;
        if (out.dense_f32()) std::copy_n(value, lanes, out.floats() + offset);
        else for (Index n = 0; n < lanes; ++n) out.set(offset + n, value[n]);
    });
}

inline void q4_routed_gate_up(const Tensor &x, const Tensor &ids, const Tensor &gate, const Tensor &up,
                              const Tensor &out, std::string_view mode, const ExpertRows &experts) {
    const Index width = x.width(), inner = out.width(), k = ids.width();
    const auto activation = quantize(x, true, mode);
    q4_project<2>({q4_bank(gate), q4_bank(up)}, activation.data(), width / 256, inner, ids.size() / k,
                  experts.active, [&](Index e) { return experts.rows(e).size(); },
                  [&](Index e, Index r) { return experts.rows(e)[r] / k; },
                  [&](Index e, Index r, Index col, Index lanes, const float *g, const float *u) {
        const Index offset = experts.rows(e)[r] * inner + col;
        if (out.dense_f32()) sigmoid_range<true>(g, out.floats() + offset, lanes, u);
        else for (Index n = 0; n < lanes; ++n) out.set(offset + n, elementwise_value<elementwise_op::silu_accurate>(g[n]) * u[n]);
    });
}

[[gnu::noinline]] inline void routed_gate_up(Args inputs, Args outputs, std::string_view encoding,
                                             std::string_view mode) {
    const auto &x = arg(inputs, 0), &ids = arg(inputs, 1), &gate = arg(inputs, 2), &up = arg(inputs, 3);
    const auto &out = *outputs.begin();
    const Index width = x.width(), inner = out.width(), k = ids.width();
    const ExpertRows experts(ids, gate.shape[0]);
    if (q4_projection_mode(encoding, mode, width)) {
        q4_routed_gate_up(x, ids, gate, up, out, mode, experts);
        return;
    }
    const auto activation = activations(x, ids.size() / k, width, mode);
    with_encoding(encoding, [&](auto encoding_tag) {
        constexpr auto Encoding = decltype(encoding_tag)::value;
        schedule::parallel_for_dynamic(Index(experts.active.size()) * inner, [&](Index i) {
            const auto expert = experts.active[i / inner];
            const Index channel = i % inner;
            thread_local Scratch<float> storage;
            auto decoded = storage.get(2 * width);
            float *g = decoded.data(), *u = g + width;
            quantized::decode_row<Encoding>(gate.data + expert * gate.stride[0] + channel * gate.stride[1], g, width);
            quantized::decode_row<Encoding>(up.data + expert * up.stride[0] + channel * up.stride[1], u, width);
            for (const auto route : experts.rows(expert)) {
                const auto *a = activation.data() + route / k * width;
                out.set(route * inner + channel, elementwise_value<elementwise_op::silu_accurate>(dot(a, g, width)) * dot(a, u, width));
            }
        });
    });
}

template<class Partial>
inline void reduce_routed_down(const Partial &partial, const Tensor &routes, const Tensor &out,
                               Index tokens, Index k) {
    const Index cols = out.width();
    const Index tiles = (cols + 255) / 256;
    const auto reduce_tile = [&](Index task) {
        const Index token = task / tiles, col = task % tiles * 256;
        const Index lanes = std::min<Index>(cols - col, 256), base = token * cols + col;
        float values[256]{};
        for (Index slot = 0; slot < k; ++slot) {
            const Index route = token * k + slot;
            const float weight = routes.dense_f32() ? routes.floats()[route] : routes.get(route);
            scale_add(values, partial.data() + route * cols + col, weight, lanes);
        }
        if (out.dense_f32()) std::copy_n(values, lanes, out.floats() + base);
        else for (Index n = 0; n < lanes; ++n) out.set(base + n, values[n]);
    };
    if (schedule::team()) {
        decode_for(tokens * tiles, reduce_tile);
    } else if (tokens == 1) {
        for (Index tile = 0; tile < tiles; ++tile) reduce_tile(tile);
    } else if (tokens >= 32) {
        schedule::parallel_all(tokens * tiles, reduce_tile);
    } else {
        schedule::parallel_for(tokens * tiles, reduce_tile);
    }
}

inline void q4_routed_down(const Tensor &x, const Tensor &ids, const Tensor &weight, const Tensor &routes,
                           const Tensor &out, std::string_view mode, const ExpertRows &experts) {
    const Index width = x.width(), k = ids.width(), cols = out.width();
    const auto activation = quantize(x, true, mode);
    if (ids.size() == routed_q4::routes && k == routed_q4::routes &&
        width == routed_q4::inner && cols == routed_q4::columns && out.dense_f32()) {
        std::array<Index, routed_q4::routes> expert_ids;
        std::array<float, routed_q4::routes> scores;
        for (Index slot = 0; slot < k; ++slot) {
            expert_ids[slot] = ids.integer(slot);
            scores[slot] = routes.get(slot);
        }
        q4_down_colmajor_tcm(q4_bank(weight), activation.data(), {expert_ids.data(), expert_ids.size()},
                             {scores.data(), scores.size()}, out.floats());
        return;
    }
    // Experts own disjoint route slots. Reduce in routing order after
    // dispatch so repeated IDs and concurrent experts need no atomics.
    thread_local Scratch<float> storage;
    auto *worker = schedule::team();
    const auto partial = worker ? worker->shared_scratch<float>(ids.size() * cols, 1)
                                : storage.get(ids.size() * cols);
    const Index tokens = ids.size() / k;
    q4_project<1>({q4_bank(weight)}, activation.data(), width / 256, cols, tokens,
                  experts.active, [&](Index e) { return experts.rows(e).size(); },
                  [&](Index e, Index r) { return experts.rows(e)[r]; },
                  [&](Index e, Index r, Index col, Index lanes, const float *value, const float *) {
        const Index route = experts.rows(e)[r];
        std::copy_n(value, lanes, partial.data() + route * cols + col);
    });
    reduce_routed_down(partial, routes, out, tokens, k);
}

[[gnu::noinline]] inline void routed_down(Args inputs, Args outputs, std::string_view encoding,
                                          std::string_view mode) {
    const auto &x = arg(inputs, 0), &ids = arg(inputs, 1), &weight = arg(inputs, 2), &routes = arg(inputs, 3);
    const auto &out = *outputs.begin();
    const Index width = x.width(), k = ids.width(), cols = out.width();
    const ExpertRows experts(ids, weight.shape[0]);
    if (q4_projection_mode(encoding, mode, width)) {
        q4_routed_down(x, ids, weight, routes, out, mode, experts);
        return;
    }
    const auto activation = activations(x, ids.size(), width, mode);
    with_encoding(encoding, [&](auto encoding_tag) {
        constexpr auto Encoding = decltype(encoding_tag)::value;
        schedule::parallel_for_dynamic(cols, [&](Index col) {
            thread_local Scratch<float> storage;
            auto memory = storage.get(width + ids.size());
            auto partial = memory.subspan(width);
            for (const auto expert : experts.active) {
                const Index offset = expert * weight.stride[0] + col * weight.stride[1];
                quantized::decode_row<Encoding>(weight.data + offset, memory.data(), width);
                for (const auto route : experts.rows(expert)) {
                    partial[route] = dot(activation.data() + route * width, memory.data(), width) * routes.get(route);
                }
            }
            for (Index start = 0; start < ids.size(); start += k) {
                float sum = 0;
                for (Index route = 0; route < k; ++route) sum += partial[start + route];
                out.set(start / k * cols + col, sum);
            }
        });
    });
}
} // namespace ftt::kernels::strided
