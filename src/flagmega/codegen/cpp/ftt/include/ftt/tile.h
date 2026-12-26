/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "apply.h"

namespace ftt {
template <class S, class B, class F>
FTT_HOST_DEVICE constexpr void tile(const S &shape, const B &block, F &&body) noexcept {
    static_assert(S::rank() == B::rank(), "Tile and domain ranks must match");
    const auto grid = generate_shape<S::rank()>([&](auto axis) {
        const auto extent = shape.at(axis);
        const auto width = block.at(axis);
        detail::require(extent >= 0 && width > 0);
        return ceil_div(extent, width);
    });
    apply(grid, [&](const auto &index) {
        const auto origin = generate_dims<S::rank()>([&](auto axis) {
            return index.at(axis) * block.at(axis);
        });
        const auto clipped = generate_shape<S::rank()>([&](auto axis) {
            const auto width = block.at(axis);
            const auto remaining = shape.at(axis) - origin.at(axis);
            return ftt::min<decltype(width), decltype(remaining)>(width, remaining);
        });
        body(origin, clipped);
    });
}

template <dim_t... Block, class S, class F>
FTT_HOST_DEVICE constexpr void tile(const S &shape, F &&body) noexcept {
    tile(shape, fixed_shape_v<Block...>, static_cast<F &&>(body));
}
} // namespace ftt
