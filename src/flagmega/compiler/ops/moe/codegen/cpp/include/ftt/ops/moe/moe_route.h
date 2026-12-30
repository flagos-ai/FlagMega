/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/ops/elementwise/reduce_softmax.h>

namespace ftt::kernels {
// Match decode routing's softmax, stable insertion order, and renormalization.
template <dim_t Experts, dim_t TopK>
inline void moe_route_top_k(const float (&ftt_logits)[Experts], float (&ftt_scores)[TopK],
                           dim_t (&ftt_slots)[TopK]) {
    float ftt_maximum = ftt_logits[0];
    FTT_NO_UNROLL
    for (ftt::dim_t ftt_e = 1; ftt_e < Experts; ++ftt_e)
        ftt_maximum = ftt::max(ftt_maximum, ftt_logits[ftt_e]);
    float ftt_denominator = 0.0f;
    FTT_NO_UNROLL
    for (ftt::dim_t ftt_e = 0; ftt_e < Experts; ++ftt_e)
        ftt_denominator += expf(ftt_logits[ftt_e] - ftt_maximum);
    FTT_NO_UNROLL
    for (ftt::dim_t ftt_s = 0; ftt_s < TopK; ++ftt_s) {
        ftt_scores[ftt_s] = -1.0f;
        ftt_slots[ftt_s] = -1;
    }
    FTT_NO_UNROLL
    for (ftt::dim_t ftt_e = 0; ftt_e < Experts; ++ftt_e) {
        const float ftt_probability = expf(ftt_logits[ftt_e] - ftt_maximum) / ftt_denominator;
        if (ftt_probability <= ftt_scores[TopK - 1]) {
            continue;
        }
        ftt::dim_t ftt_s = TopK - 1;
        while (ftt_s > 0 && ftt_scores[ftt_s - 1] < ftt_probability) {
            ftt_scores[ftt_s] = ftt_scores[ftt_s - 1];
            ftt_slots[ftt_s] = ftt_slots[ftt_s - 1];
            --ftt_s;
        }
        ftt_scores[ftt_s] = ftt_probability;
        ftt_slots[ftt_s] = ftt_e;
    }
    float ftt_selected = 0.0f;
    FTT_NO_UNROLL
    for (ftt::dim_t ftt_s = 0; ftt_s < TopK; ++ftt_s)
        ftt_selected += ftt_scores[ftt_s];
    FTT_NO_UNROLL
    for (ftt::dim_t ftt_s = 0; ftt_s < TopK; ++ftt_s)
        ftt_scores[ftt_s] /= ftt_selected;
}

template <class Arch, class Scores, class Weights, class Indices>
FTT_HOST_DEVICE void moe_route(const exec_context<Arch> &ctx, const Scores &scores, Weights &&weights,
                               Indices &&indices, bool renormalize = true) {
    ftt::detail::require(scores.extent(0) == indices.extent(0) && weights.shape() == indices.shape());
    parallel_for_1d(ctx, scores.extent(0), [&](dim_t token) {
        const auto selected = weights.row(token);
        top_k(scores.row(token), selected, indices.row(token));
        if (renormalize) {
            const auto sum = ukernels::u_reduce(selected, 0.0f, [](float acc, auto weight) { return acc + float(weight); });
            if (sum != 0) {
                for (dim_t i = 0; i < selected.extent(0); ++i) {
                    selected(i) = static_cast<typename decltype(selected)::value_type>(float(selected(i)) / sum);
                }
            }
        }
    });
}

// Group ranking uses the maximum score in each group. The caller supplies
// one scratch score per original expert and selects groups before experts.
template <class Scores, class Scratch>
FTT_HOST_DEVICE void moe_group_mask(const Scores &scores, Scratch &&scratch, dim_t groups, dim_t keep) {
    ftt::detail::require(scores.shape() == scratch.shape() && scores.extent(0) > 0 && groups > 0 &&
                         scores.extent(0) % groups == 0 && keep > 0 && keep <= groups);
    const auto width = scores.extent(0) / groups;
    tfill(scratch, -__builtin_huge_valf());
    dim_t previous_id = -1;
    float previous_score = __builtin_huge_valf();
    for (dim_t rank = 0; rank < keep; ++rank) {
        dim_t best_id = -1;
        float best_score = -__builtin_huge_valf();
        for (dim_t group = 0; group < groups; ++group) {
            const auto row = scores.template slice<0>(group * width, width);
            const auto peak = float(row(argmax(row)));
            if (peak > previous_score || (peak == previous_score && group <= previous_id)) {
                continue;
            }
            if (best_id < 0 || peak > best_score) {
                best_id = group;
                best_score = peak;
            }
        }
        ftt::detail::require(best_id >= 0);
        tcopy(scores.template slice<0>(best_id * width, width), scratch.template slice<0>(best_id * width, width));
        previous_id = best_id;
        previous_score = best_score;
    }
}

// The grouped expert results have already been restored to token order.
template <class Arch, class ExpertResults, class Weights, class Output>
FTT_HOST_DEVICE void moe_combine(const exec_context<Arch> &ctx, const ExpertResults &experts,
                                 const Weights &weights, Output &&output) {
    ftt::detail::require(experts.extent(0) == output.extent(0) && experts.extent(2) == output.extent(1) &&
                         experts.extent(0) == weights.extent(0) && experts.extent(1) == weights.extent(1));
    parallel_for_2d(ctx, output.extent(0), output.extent(1), [&](dim_t token, dim_t feature) {
        float result = 0;
        for (dim_t i = 0; i < weights.extent(1); ++i) {
            result += float(weights(token, i)) * float(experts(token, i, feature));
        }
        output(token, feature) = static_cast<typename ftt::detail::remove_cvref_t<Output>::value_type>(result);
    });
}
} // namespace ftt::kernels
