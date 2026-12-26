/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../detail/shape_storage.h"

namespace ftt::distributed {
template <class Shape> class mesh : public detail::shape_storage<Shape> {
    using dimensions = detail::shape_storage<Shape>;

  public:
    FTT_HOST_DEVICE constexpr explicit mesh(Shape shape = {}) noexcept : dimensions(shape) {
        for (dim_t axis = 0; axis < Shape::rank(); ++axis) {
            detail::require(shape.at(axis) > 0);
        }
    }
    template <class I>
    FTT_HOST_DEVICE constexpr dim_t device_id(const I &coordinate) const noexcept {
        const auto index = positive_index(coordinate, this->shape());
        detail::require(in_bound(index, this->shape()));
        return linear_offset(index, this->shape());
    }
    FTT_HOST_DEVICE constexpr auto coordinate(dim_t device) const noexcept {
        detail::require(device >= 0 && size_t(device) < this->size());
        return unravel_index(device, this->shape());
    }
};
} // namespace ftt::distributed
