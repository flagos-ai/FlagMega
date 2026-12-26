/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../std_containers.h"

namespace ftt::memory {
enum class address_space { global, local };

template <class T, address_space Space> class address_ptr {
  public:
    using element_type = T;
    static constexpr auto space = Space;

    FTT_HOST_DEVICE constexpr explicit address_ptr(T *ptr = nullptr) noexcept : ptr_(ptr) {}
    FTT_HOST_DEVICE constexpr T *get() const noexcept { return ptr_; }
    FTT_HOST_DEVICE constexpr explicit operator bool() const noexcept { return ptr_ != nullptr; }
    FTT_HOST_DEVICE constexpr T &operator[](size_t i) const noexcept { return ptr_[i]; }
    FTT_HOST_DEVICE constexpr address_ptr operator+(size_t offset) const noexcept {
        return address_ptr(offset ? ptr_ + offset : ptr_);
    }

  private:
    T *ptr_;
};
template <class T> using global_ptr = address_ptr<T, address_space::global>;
template <class T> using local_ptr = address_ptr<T, address_space::local>;
template <class T, size_t N> using reg_tile = array<T, N>;
} // namespace ftt::memory
