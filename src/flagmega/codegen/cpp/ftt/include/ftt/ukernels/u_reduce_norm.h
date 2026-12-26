/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../tensor_ops.h"

namespace ftt::ukernels {
template <class Arch> struct u_affine_norm_row {
    template <dim_t Width, class Src, class Scale, class Bias, class Res>
    FTT_HOST_DEVICE static void apply(const Src *source, const Scale *scale, const Bias *bias,
                                      Res *result, float mean, float inverse_std) {
        for (dim_t col = 0; col < Width; ++col) {
            const float normalized = (float(source[col]) - mean) * inverse_std;
            result[col] = static_cast<Res>(normalized * float(scale[col]) + float(bias[col]));
        }
    }
};

template <class In, class T, class Combine>
FTT_HOST_DEVICE constexpr T u_reduce(const In &input, T seed, Combine &&combine) {
    apply(input.shape(), [&](const auto &i) { seed = combine(seed, input(i)); });
    return seed;
}

struct moments {
    float mean = 0;
    float centered_sum = 0;
    float square_sum = 0;
};

template <class In>
FTT_HOST_DEVICE moments u_moments(const In &input) noexcept {
    moments stats;
    size_t count = 0;
    apply(input.shape(), [&](const auto &i) {
        const float x = float(input(i));
        const float delta = x - stats.mean;
        stats.mean += delta / float(++count);
        stats.centered_sum += delta * (x - stats.mean);
        stats.square_sum += x * x;
    });
    return stats;
}

// Stable row softmax. Fully masked rows (all -infinity) produce zeros.
template <class In, class Out>
FTT_HOST_DEVICE void u_softmax(const In &input, const Out &output) noexcept {
    detail::require(input.shape() == output.shape());
    if (input.empty()) {
        return;
    }
    const float peak = u_reduce(input, float(input(0)), [](float a, auto b) {
        return a > float(b) ? a : float(b);
    });
    if (peak == -__builtin_huge_valf()) {
        tfill(output, 0);
        return;
    }
    const auto exp_at = [&](dim_t i) {
        const float value = float(input(i));
        return peak == __builtin_huge_valf() ? float(value == peak) : __builtin_expf(value - peak);
    };
    float sum = 0;
    for (dim_t i = 0; i < input.extent(0); ++i) {
        sum += exp_at(i);
    }
    for (dim_t i = 0; i < input.extent(0); ++i) {
        output(i) = static_cast<typename Out::value_type>(exp_at(i) / sum);
    }
}
} // namespace ftt::ukernels
