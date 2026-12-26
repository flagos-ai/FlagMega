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
} // namespace ftt::ukernels
