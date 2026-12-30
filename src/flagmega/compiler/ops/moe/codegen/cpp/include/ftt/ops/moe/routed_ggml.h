/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/ops/matmul/ggml_projection.h>
#include <ftt/ops/elementwise/reduce_softmax.h>

namespace ftt::kernels {
template<class Arch, class Gate, class Up, class Down, bool UseI8, class Scratch>
void routed_ggml_token(const float *x, const float *router, const uint8_t *gate, const uint8_t *up,
                       const uint8_t *down, const float *shared, const float *shared_gate, float *out,
                       dim_t hidden, dim_t experts, dim_t inner, int top, bool normalize, bool sigmoid,
                       const float *bias, float scale, Scratch scratch) {
    ftt::detail::require(top > 0 && top <= experts && top <= 32 && hidden > 0 && inner > 0);
    auto *scores = scratch(0, experts * 2 + inner);
    auto *probabilities = scores + experts, *activated = probabilities + experts;
    Arch::for_ranges(experts, [&](dim_t first, dim_t end) {
        for (dim_t e = first; e < end; ++e) {
            const float logit = Arch::dot_f32(x, router + e * hidden, hidden);
            probabilities[e] = sigmoid ? ftt::sigmoid(logit) : logit;
            scores[e] = probabilities[e] + (sigmoid && bias ? bias[e] : 0.f);
        }
    });
    int selected[32];
    float weights[32];
    for (int i = 0; i < top; ++i) {
        dim_t best = -1;
        for (dim_t e = 0; e < experts; ++e) {
            bool already_selected = false;
            for (int j = 0; j < i; ++j) already_selected |= e == selected[j];
            if (!already_selected && (best < 0 || scores[e] > scores[best])) best = e;
        }
        selected[i] = int(best);
        weights[i] = probabilities[best];
    }
    float total = 0;
    if (!sigmoid) {
        const auto *end = normalize ? weights + top : probabilities + experts;
        const auto *begin = normalize ? weights : probabilities;
        const float max = *weights;
        for (auto *p = begin; p != end; ++p) total += __builtin_expf(*p - max);
        for (int i = 0; i < top; ++i) weights[i] = __builtin_expf(weights[i] - max) / total;
    } else {
        for (int i = 0; i < top; ++i) total += weights[i];
        const float factor = normalize ? scale / ftt::max(total, 0.00006103515625f) : scale;
        for (int i = 0; i < top; ++i) weights[i] *= factor;
    }

    const float shared_weight = shared_gate ? ftt::sigmoid(Arch::dot_f32(x, shared_gate, hidden)) : 1.f;
    for (dim_t c = 0; c < hidden; ++c) out[c] = shared[c] * shared_weight;
    constexpr auto format = UseI8 ? activation_format::i8_block32 : activation_format::i16_block32;
    for (int i = 0; i < top; ++i) {
        const auto expert = selected[i];
        const auto gate_stride = hidden / Gate::block_elements * Gate::block_bytes;
        const auto up_stride = hidden / Up::block_elements * Up::block_bytes;
        const auto down_stride = inner / Down::block_elements * Down::block_bytes;
        Arch::for_ranges(inner, [&](dim_t first, dim_t end) {
            for (dim_t c = first; c < end; ++c) {
                const auto offset = expert * inner + c;
                const auto input = [&](dim_t k) { return x[k]; };
                const auto g = ggml_dot<Arch, Gate, format>(input, gate + offset * gate_stride, hidden);
                const auto u = ggml_dot<Arch, Up, format>(input, up + offset * up_stride, hidden);
                activated[c] = g * ftt::sigmoid(g) * u;
            }
        });
        Arch::for_ranges(hidden, [&](dim_t first, dim_t end) {
            for (dim_t c = first; c < end; ++c) {
                const auto offset = expert * hidden + c;
                out[c] += weights[i] * ggml_dot<Arch, Down, format>(
                    [&](dim_t k) { return activated[k]; }, down + offset * down_stride, inner);
            }
        });
    }
}
} // namespace ftt::kernels
