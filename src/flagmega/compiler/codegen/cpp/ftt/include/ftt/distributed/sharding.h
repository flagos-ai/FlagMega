/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "mesh.h"

namespace ftt::distributed {
inline constexpr dim_t broadcast_axis = -1;
inline constexpr dim_t partial_sum_axis = -2;

template <class Mesh, class AxisMap> class sharding {
  public:
    using mesh_type = Mesh;
    static_assert(Mesh::rank() == AxisMap::rank(), "Each mesh axis needs a placement");

    FTT_HOST_DEVICE constexpr sharding(Mesh devices, AxisMap mapping) noexcept : devices_(devices), mapping_(mapping) {}

    FTT_HOST_DEVICE constexpr const Mesh &devices() const noexcept { return devices_; }

    // Nonnegative entries split the corresponding tensor axis into contiguous
    // pieces. Repeated tensor axes flatten the corresponding mesh axes.
    template <class S, class I>
    FTT_HOST_DEVICE constexpr auto local_region(const S &shape, const I &coordinates) const noexcept {
        detail::require(in_bound(coordinates, devices().shape()));
        for (dim_t axis = 0; axis < Mesh::rank(); ++axis) {
            detail::require(mapping_.at(axis) >= partial_sum_axis && mapping_.at(axis) < S::rank());
        }
        array<dim_t, S::rank()> offsets{}, sizes{};
        for (dim_t axis = 0; axis < S::rank(); ++axis) {
            dim_t count = 1;
            dim_t shard = 0;
            for (dim_t mesh_axis = 0; mesh_axis < Mesh::rank(); ++mesh_axis) {
                if (mapping_.at(mesh_axis) == axis) {
                    const auto extent = devices().extent(mesh_axis);
                    count *= extent;
                    shard = shard * extent + coordinates.at(mesh_axis);
                }
            }
            const auto width = shape.at(axis) / count;
            const auto tail = shape.at(axis) % count;
            offsets[axis] = width * shard + ftt::min<dim_t, dim_t>(shard, tail);
            sizes[axis] = width + (shard < tail);
        }
        return region<S::rank()>{generate_dims<S::rank()>([&](auto i) { return offsets[i]; }),
                                  generate_shape<S::rank()>([&](auto i) { return sizes[i]; })};
    }

    template <size_t Rank> struct region {
        dynamic_dims_t<Rank> origin;
        dynamic_shape_t<Rank> shape;
    };

  private:
    Mesh devices_;
    AxisMap mapping_;
};
} // namespace ftt::distributed
