/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../shape.h"

namespace ftt::shape_infer {
template <dim_t Axis, class S, class V>
FTT_HOST_DEVICE constexpr auto vectorize(const S &shape, V lanes) noexcept {
    const auto extent = shape.template at<Axis>();
    ftt::detail::require(lanes > 0 && extent % lanes == 0);
    return shape.template replace_at<Axis>(extent / lanes);
}

template <dim_t Axis, class S, class V>
FTT_HOST_DEVICE constexpr auto devectorize(const S &shape, V lanes) noexcept {
    ftt::detail::require(lanes > 0);
    return shape.template replace_at<Axis>(shape.template at<Axis>() * lanes);
}
} // namespace ftt::shape_infer
