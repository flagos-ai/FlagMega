/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "broadcast.h"

namespace ftt::shape_infer {
template <bool TransposeA = false, bool TransposeB = false, class A, class B>
FTT_HOST_DEVICE constexpr auto matmul(const A &a, const B &b) noexcept {
    static_assert(A::rank() >= 2 && B::rank() >= 2, "Matmul operands must have matrix axes");
    ftt::detail::require(a.template at<TransposeA ? -2 : -1>() == b.template at<TransposeB ? -1 : -2>());
    return broadcast(a.template slice<0, A::rank() - 2>(), b.template slice<0, B::rank() - 2>())
        .append(a.template at<TransposeA ? -1 : -2>(), b.template at<TransposeB ? -2 : -1>());
}
} // namespace ftt::shape_infer
