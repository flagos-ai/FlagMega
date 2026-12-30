/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../shape.h"

namespace ftt::shape_infer {
template <bool KeepDims = false, class S, class A>
FTT_HOST_DEVICE constexpr auto reduce(const S &shape, const A &axes) noexcept {
    const auto reduced = squeeze_dims(shape, axes);
    if constexpr (KeepDims) {
        return unsqueeze_dims(reduced, axes, dim_one);
    } else {
        return reduced;
    }
}
} // namespace ftt::shape_infer
