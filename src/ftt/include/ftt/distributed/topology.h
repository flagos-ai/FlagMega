/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "mesh.h"

namespace ftt::distributed {
enum class communication_domain { same_device, same_node, inter_node };

template <class Mesh> struct topology {
    Mesh devices;
    dim_t devices_per_node;

    FTT_HOST_DEVICE constexpr communication_domain domain(dim_t from, dim_t to) const noexcept {
        detail::require(devices_per_node > 0 && from >= 0 && to >= 0 &&
                        size_t(from) < devices.size() && size_t(to) < devices.size());
        if (from == to) {
            return communication_domain::same_device;
        }
        return from / devices_per_node == to / devices_per_node
            ? communication_domain::same_node : communication_domain::inter_node;
    }
};
template <class Mesh> topology(Mesh, dim_t) -> topology<Mesh>;
} // namespace ftt::distributed
