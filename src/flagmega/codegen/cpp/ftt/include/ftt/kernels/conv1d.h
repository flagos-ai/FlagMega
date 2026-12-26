/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../parallel/dispatch.h"
#include "../post_ops.h"

namespace ftt::kernels {
// Depthwise causal convolution. Taps are oldest to newest. History consists
// of the previous K-1 samples per channel, also in chronological order.
template <class Arch, class In, class Weight, class State, class Out, class Post = identity_post_op>
FTT_HOST_DEVICE void conv1d(const exec_context<Arch> &ctx, const In &input, const Weight &weight,
                            State &&history, Out &&output, Post post = {}) {
    const auto taps = weight.extent(1);
    ftt::detail::require(taps > 0 && input.shape() == output.shape() && weight.extent(0) == input.extent(1) &&
                         history.extent(0) == taps - 1 && history.extent(1) == input.extent(1));
    parallel_for_1d(ctx, input.extent(1), [&](dim_t channel) {
        for (dim_t token = 0; token < input.extent(0); ++token) {
            const auto sample = input(token, channel);
            float sum = float(sample) * float(weight(channel, taps - 1));
            for (dim_t k = 0; k + 1 < taps; ++k) {
                sum += float(history(k, channel)) * float(weight(channel, k));
            }
            for (dim_t k = 1; k + 1 < taps; ++k) {
                history(k - 1, channel) = history(k, channel);
            }
            if (taps > 1) {
                history(taps - 2, channel) = static_cast<typename ftt::detail::remove_cvref_t<State>::value_type>(sample);
            }
            output(token, channel) = static_cast<typename ftt::detail::remove_cvref_t<Out>::value_type>(
                post_ops::invoke(post, sum, make_dims(token, channel)));
        }
    });
}
} // namespace ftt::kernels
