/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/parallel/dispatch.h>
#include <ftt/post_ops.h>

namespace ftt::kernels {
// One channel's causal step. Strides allow the same update for a
// channel-major history and for a history interleaved across channels.
template <dim_t History, dim_t Taps, dim_t Dilation, bool CurrentFirst, bool RoundProducts,
          class State, class Weight, class Read, class WriteState, class Round>
FTT_HOST_DEVICE float causal_conv1d_step(float sample, State *history, dim_t history_stride,
                                       const Weight *weight, dim_t weight_stride,
                                       Read read, WriteState write_state, Round round) {
    static_assert(Taps > 0 && History >= 0 && Dilation > 0);
    static_assert(Taps == 1 || (Taps - 2) * Dilation < History);
    auto accumulate = [&](float value, float coefficient, float sum) {
        if constexpr (RoundProducts) return sum + round(value * coefficient);
        else return __builtin_fmaf(value, coefficient, sum);
    };
    const float last = read(weight[(Taps - 1) * weight_stride]);
    float sum = 0.0f;
    if constexpr (CurrentFirst) {
        sum = sample * last;
        if constexpr (RoundProducts) sum = round(sum);
    }
    for (dim_t tap = 0; tap < Taps - 1; ++tap) {
        sum = accumulate(read(history[tap * Dilation * history_stride]), read(weight[tap * weight_stride]), sum);
    }
    for (dim_t slot = 1; slot < History; ++slot) {
        history[(slot - 1) * history_stride] = history[slot * history_stride];
    }
    if constexpr (History > 0) history[(History - 1) * history_stride] = write_state(sample);
    if constexpr (!CurrentFirst) sum = accumulate(sample, last, sum);
    return sum;
}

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
