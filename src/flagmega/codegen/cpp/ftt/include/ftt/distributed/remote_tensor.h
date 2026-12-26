/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../tensor.h"

namespace ftt::distributed {
// The handle carries a placement and a global region. A transport supplied by
// the caller turns the handle into a transfer.
template <class Region> struct remote_tensor {
    dim_t device_id;
    Region region;

    template <class Transport, class Local>
    FTT_HOST_DEVICE decltype(auto) read(Transport &transport, Local &&destination) const {
        return transport.read(device_id, region, static_cast<Local &&>(destination));
    }
    template <class Transport, class Local>
    FTT_HOST_DEVICE decltype(auto) write(Transport &transport, const Local &source) const {
        return transport.write(device_id, region, source);
    }
};
} // namespace ftt::distributed
