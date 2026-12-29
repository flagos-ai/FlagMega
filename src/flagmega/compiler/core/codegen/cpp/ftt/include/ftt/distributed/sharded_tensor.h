/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "remote_tensor.h"
#include "sharding.h"

namespace ftt::distributed {
template <class T, class TShape, class TSharding, class TLocalShape,
          class LocalStrides = decltype(default_strides(TLocalShape{}))>
class sharded_tensor_view : public detail::shape_storage<TShape> {
    using dimensions = detail::shape_storage<TShape>;

  public:
    using element_type = T;
    using shape_type = TShape;
    using local_tensor_type = tensor_view<T, TLocalShape, LocalStrides>;
    using sharding_type = TSharding;
    using dimensions::shape;

    FTT_HOST_DEVICE constexpr sharded_tensor_view(local_tensor_type local, TShape shape, TSharding partition,
                                                  dim_t device) noexcept
        : dimensions(shape), local_(local), sharding_(partition), device_(device) {
        const auto region = sharding_.local_region(shape, sharding_.devices().coordinate(device_));
        detail::require(local_.shape() == region.shape);
    }
    FTT_HOST_DEVICE constexpr const TSharding &sharding() const noexcept { return sharding_; }
    FTT_HOST_DEVICE constexpr const local_tensor_type &local() const noexcept { return local_; }
    FTT_HOST_DEVICE constexpr dim_t device_id() const noexcept { return device_; }

    template <class I>
    FTT_HOST_DEVICE constexpr auto remote(const I &index) const noexcept {
        const auto device = sharding_.devices().device_id(index);
        auto region = sharding_.local_region(shape(), sharding_.devices().coordinate(device));
        return remote_tensor<decltype(region)>{device, region};
    }

  private:
    local_tensor_type local_;
    TSharding sharding_;
    dim_t device_;
};

template <class T, class S, class Sharding, class L, class St>
FTT_HOST_DEVICE constexpr auto make_sharded_tensor_view(tensor_view<T, L, St> local, const S &shape,
                                                        const Sharding &partition, dim_t device) noexcept {
    return sharded_tensor_view<T, S, Sharding, L, St>(local, shape, partition, device);
}
template <class T, class S, class Sharding>
FTT_HOST_DEVICE constexpr auto make_sharded_tensor_view_from_address(T *data, const S &shape,
                                                                     const Sharding &partition, dim_t device) noexcept {
    const auto region = partition.local_region(shape, partition.devices().coordinate(device));
    return make_sharded_tensor_view(make_tensor_view_from_address(data, region.shape), shape, partition, device);
}
} // namespace ftt::distributed
