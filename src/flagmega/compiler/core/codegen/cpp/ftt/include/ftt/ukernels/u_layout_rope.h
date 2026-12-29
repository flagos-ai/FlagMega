/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../tensor_ops.h"

namespace ftt::ukernels {
template <class In, class Out, class Cos, class Sin>
FTT_HOST_DEVICE void u_rope(const In &input, const Out &output, const Cos &cos, const Sin &sin,
                            bool interleaved = false) noexcept {
    const auto pairs = cos.extent(0);
    detail::require(sin.extent(0) == pairs && output.shape() == input.shape() && 2 * pairs <= input.extent(0));
    for (dim_t i = 0; i < pairs; ++i) {
        const auto lo = interleaved ? 2 * i : i;
        const auto hi = interleaved ? 2 * i + 1 : i + pairs;
        const float x = float(input(lo)), y = float(input(hi));
        const float c = float(cos(i)), s = float(sin(i));
        output(lo) = static_cast<typename Out::value_type>(x * c - y * s);
        output(hi) = static_cast<typename Out::value_type>(y * c + x * s);
    }
    for (dim_t i = 2 * pairs; i < input.extent(0); ++i) {
        output(i) = static_cast<typename Out::value_type>(input(i));
    }
}

template <class In, class Out, class Perm>
FTT_HOST_DEVICE constexpr void u_transpose(const In &input, const Out &output, const Perm &perm) noexcept {
    tcopy(input.transpose(perm), output);
}
} // namespace ftt::ukernels
