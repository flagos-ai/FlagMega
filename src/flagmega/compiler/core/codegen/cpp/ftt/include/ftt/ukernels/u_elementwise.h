/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../tensor_ops.h"

namespace ftt::ukernels {
template <class Out, class F, class... In>
FTT_HOST_DEVICE constexpr void u_elementwise(Out &&output, F &&fn, const In &...input) {
    detail::require(((input.shape() == output.shape()) && ...));
    apply(output.shape(), [&](const auto &i) {
        output(i) = static_cast<typename detail::remove_cvref_t<Out>::value_type>(fn(input(i)...));
    });
}

template <class Arch> struct u_sigmoid_span {
    template <bool Silu>
    FTT_HOST_DEVICE static void apply(const float *source, float *target, dim_t count, const float *gate) {
        for (dim_t i = 0; i < count; ++i) {
            const float x = source[i];
            const float denominator = 1.0f + __builtin_expf(-x);
            const float y = (Silu ? x : 1.0f) / denominator;
            target[i] = gate ? y * gate[i] : y;
        }
    }
};

} // namespace ftt::ukernels
