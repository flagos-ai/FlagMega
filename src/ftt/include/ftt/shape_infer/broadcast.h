/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../shape.h"

namespace ftt::shape_infer {
namespace detail {
template <dim_t Rank, dim_t Axis, class S>
FTT_HOST_DEVICE constexpr auto aligned_extent(const S &shape) noexcept {
    constexpr dim_t source = Axis - (Rank - S::rank());
    if constexpr (source < 0) {
        return dim_one;
    } else {
        return shape.template at<source>();
    }
}
} // namespace detail

template <class A, class B>
FTT_HOST_DEVICE constexpr auto broadcast(const A &a, const B &b) noexcept {
    constexpr dim_t rank = A::rank() > B::rank() ? A::rank() : B::rank();
    return generate_shape<rank>([&](auto axis) {
        const auto lhs = detail::aligned_extent<rank, decltype(axis)::value>(a);
        const auto rhs = detail::aligned_extent<rank, decltype(axis)::value>(b);
        ftt::detail::require(lhs == rhs || lhs == dim_one || rhs == dim_one);
        return where(lhs == dim_one, rhs, lhs);
    });
}

template <class I, class S>
FTT_HOST_DEVICE constexpr auto broadcast_index(const I &index, const S &source) noexcept {
    static_assert(I::rank() >= S::rank(), "Cannot broadcast to a lower rank");
    return generate_dims<S::rank()>([&](auto axis) {
        return where(source.at(axis) == dim_one, dim_zero,
                     index.template at<I::rank() - S::rank() + decltype(axis)::value>());
    });
}
} // namespace ftt::shape_infer
