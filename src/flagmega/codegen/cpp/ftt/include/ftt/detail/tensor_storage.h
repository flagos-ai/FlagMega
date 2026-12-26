/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../std_containers.h"

namespace ftt::detail {
template <class T, size_t MaxSize, bool IsView> class tensor_storage;

template <class T, size_t MaxSize> class tensor_storage<T, MaxSize, false> {
  public:
    using buffer_type = array<T, MaxSize>;
    FTT_HOST_DEVICE constexpr tensor_storage() noexcept = default;
    FTT_HOST_DEVICE constexpr tensor_storage(in_place_t, buffer_type buffer) noexcept : buffer_(buffer) {}
    FTT_HOST_DEVICE constexpr buffer_type &buffer() noexcept { return buffer_; }
    FTT_HOST_DEVICE constexpr const buffer_type &buffer() const noexcept { return buffer_; }
    FTT_HOST_DEVICE constexpr auto elements() noexcept { return span<T, MaxSize>(buffer_.data()); }
    FTT_HOST_DEVICE constexpr auto elements() const noexcept { return span<const T, MaxSize>(buffer_.data()); }

  private:
    buffer_type buffer_{};
};

template <class T> class tensor_storage<T, dynamic_extent, false> {
    static_assert(sizeof(T) == 0, "Owned dynamic tensors require allocation. Use tensor_view over static workspace or scratch.");
};

template <class T, size_t MaxSize> class tensor_storage<T, MaxSize, true> {
  public:
    using buffer_type = span<T, MaxSize>;
    FTT_HOST_DEVICE constexpr tensor_storage(in_place_t, buffer_type buffer) noexcept : buffer_(buffer) {}
    FTT_HOST_DEVICE constexpr buffer_type buffer() const noexcept { return buffer_; }
    FTT_HOST_DEVICE constexpr buffer_type elements() const noexcept { return buffer_; }

  private:
    buffer_type buffer_;
};
} // namespace ftt::detail
