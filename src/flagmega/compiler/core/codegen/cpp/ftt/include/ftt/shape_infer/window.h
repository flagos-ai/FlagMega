/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../shape.h"

namespace ftt::shape_infer {
template <class I, class K, class S, class D, class P, class Q>
FTT_HOST_DEVICE constexpr auto window_extent(I input, K kernel, S stride, D dilation, P before, Q after) noexcept {
    ftt::detail::require(input >= 0 && kernel > 0 && stride > 0 && dilation > 0);
    const auto available = input + before + after - ((kernel - dim_one) * dilation + dim_one);
    return where(available < dim_zero, dim_zero, available / stride + dim_one);
}

template <class I, class K, class S, class D, class P, class Q>
FTT_HOST_DEVICE constexpr auto window(const I &input, const K &kernel, const S &stride,
                                      const D &dilation, const P &before, const Q &after) noexcept {
    static_assert(I::rank() == K::rank() && I::rank() == S::rank() && I::rank() == D::rank() &&
                  I::rank() == P::rank() && I::rank() == Q::rank(), "Window ranks must match");
    return generate_shape<I::rank()>([&](auto axis) {
        return window_extent(input.at(axis), kernel.at(axis), stride.at(axis), dilation.at(axis),
                             before.at(axis), after.at(axis));
    });
}
} // namespace ftt::shape_infer
