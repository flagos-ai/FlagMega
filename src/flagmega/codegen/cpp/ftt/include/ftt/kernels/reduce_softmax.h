/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../parallel/dispatch.h"
#include "../post_ops.h"
#include "../shape_infer/reduce.h"
#include "../ukernels/u_reduce_norm.h"

namespace ftt::kernels {
template <dim_t Axis = -1, class Arch, class In, class Out, class T, class Combine, class Post = identity_post_op>
FTT_HOST_DEVICE void reduce(const exec_context<Arch> &ctx, const In &input, Out &&output,
                            T identity, Combine &&combine, Post post = {}) {
    const auto axes = fixed_dims_v<Axis>;
    ftt::detail::require(output.shape() == shape_infer::reduce(input.shape(), axes));
    constexpr dim_t axis = positive_index(fixed_dim_v<Axis>, In::rank);
    parallel_for_1d(ctx, output.size(), [&](dim_t linear) {
        const auto index = unravel_index(linear, output.shape());
        auto full = unsqueeze_dims(index, axes, dim_t{});
        auto acc = identity;
        for (dim_t i = 0; i < input.extent(axis); ++i) {
            full.template at<axis>() = i;
            acc = combine(acc, input(full));
        }
        output(index) = static_cast<typename ftt::detail::remove_cvref_t<Out>::value_type>(
            post_ops::invoke(post, acc, index));
    });
}

template <class Arch, class In, class Out>
FTT_HOST_DEVICE void softmax(const exec_context<Arch> &ctx, const In &input, Out &&output) {
    ftt::detail::require(input.shape() == output.shape());
    const auto rows = input.shape().template slice<0, In::rank() - 1>();
    parallel_for_1d(ctx, rows.length(), [&](dim_t linear) {
        const auto index = unravel_index(linear, rows);
        ukernels::u_softmax(input.view(index), output.view(index));
    });
}

// Stable descending top-k. Equal scores retain their original index order.
template <class In, class Values, class Indices>
FTT_HOST_DEVICE void top_k(const In &input, Values &&values, Indices &&indices) {
    ftt::detail::require(values.size() == indices.size() && values.size() <= input.size());
    for (dim_t rank = 0; rank < values.extent(0); ++rank) {
        dim_t best = -1;
        for (dim_t i = 0; i < input.extent(0); ++i) {
            const auto score = float(input(i));
            if (rank > 0) {
                const dim_t prev = indices(rank - 1);
                const auto previous = float(input(prev));
                if (score > previous || (score == previous && i <= prev)) {
                    continue;
                }
            }
            if (best < 0 || score > float(input(best))) {
                best = i;
            }
        }
        ftt::detail::require(best >= 0);
        values(rank) = static_cast<typename ftt::detail::remove_cvref_t<Values>::value_type>(input(best));
        indices(rank) = best;
    }
}
template <class In>
FTT_HOST_DEVICE dim_t argmax(const In &input) {
    ftt::detail::require(!input.empty());
    dim_t best = 0;
    for (dim_t i = 1; i < input.extent(0); ++i) {
        if (float(input(i)) > float(input(best))) {
            best = i;
        }
    }
    return best;
}

// Inverse CDF sampling with a caller-supplied draw in [0, 1).
template <class In>
FTT_HOST_DEVICE dim_t sample(const In &probabilities, float draw) {
    ftt::detail::require(!probabilities.empty() && draw >= 0 && draw < 1);
    const auto sum = ukernels::u_reduce(probabilities, 0.0f, [](float acc, auto p) {
        ftt::detail::require(float(p) >= 0);
        return acc + float(p);
    });
    ftt::detail::require(sum > 0 && sum < __builtin_huge_valf());
    auto target = draw * sum;
    dim_t last = 0;
    for (dim_t i = 0; i < probabilities.extent(0); ++i) {
        const auto p = float(probabilities(i));
        if (p > 0) {
            last = i;
            if (target < p) {
                return i;
            }
        }
        target -= p;
    }
    return last;
}
} // namespace ftt::kernels
