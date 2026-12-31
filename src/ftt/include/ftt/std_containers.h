/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "compiler_defs.h"
#include <stddef.h>
#include <type_traits>

namespace ftt {

struct in_place_t { FTT_HOST_DEVICE explicit constexpr in_place_t() noexcept {} };
inline constexpr in_place_t in_place{};

namespace detail {
FTT_HOST_DEVICE constexpr void require(bool valid) noexcept {
    if (!valid) {
#if defined(__CUDA_ARCH__)
        __trap();
#else
        __builtin_trap();
#endif
    }
}
} // namespace detail

template <class T, size_t N> struct array {
    T elements[N ? N : 1];
    FTT_HOST_DEVICE constexpr T &operator[](size_t i) noexcept { return elements[i]; }
    FTT_HOST_DEVICE constexpr const T &operator[](size_t i) const noexcept { return elements[i]; }
    FTT_HOST_DEVICE constexpr T *data() noexcept { return elements; }
    FTT_HOST_DEVICE constexpr const T *data() const noexcept { return elements; }
    FTT_HOST_DEVICE static constexpr size_t size() noexcept { return N; }
    FTT_HOST_DEVICE constexpr T *begin() noexcept { return data(); }
    FTT_HOST_DEVICE constexpr const T *begin() const noexcept { return data(); }
    FTT_HOST_DEVICE constexpr T *end() noexcept { return data() + N; }
    FTT_HOST_DEVICE constexpr const T *end() const noexcept { return data() + N; }
};

inline constexpr size_t dynamic_extent = size_t(-1);
template <class T, size_t Extent = dynamic_extent> class span {
  public:
    using element_type = T;
    FTT_HOST_DEVICE constexpr T &front() const noexcept { return data_[0]; }
    FTT_HOST_DEVICE constexpr bool empty() const noexcept { return size() == 0; }
    FTT_HOST_DEVICE constexpr span() noexcept {}
    FTT_HOST_DEVICE constexpr explicit span(T *data) noexcept : data_(data) {}
    FTT_HOST_DEVICE constexpr span(T *data, size_t size) noexcept : data_(data) {
        detail::require(size == Extent);
    }
    FTT_HOST_DEVICE constexpr T *data() const noexcept { return data_; }
    FTT_HOST_DEVICE static constexpr size_t size() noexcept { return Extent; }
    FTT_HOST_DEVICE constexpr size_t size_bytes() const noexcept { return Extent * sizeof(T); }
    FTT_HOST_DEVICE constexpr T &operator[](size_t i) const noexcept { return data_[i]; }
    FTT_HOST_DEVICE constexpr T *begin() const noexcept { return data_; }
    FTT_HOST_DEVICE constexpr T *end() const noexcept { return Extent ? data_ + Extent : data_; }

  private:
    T *data_ = nullptr;
};

template <class T> class span<T, dynamic_extent> {
  public:
    using element_type = T;
    FTT_HOST_DEVICE constexpr T &front() const noexcept { return data_[0]; }
    FTT_HOST_DEVICE constexpr bool empty() const noexcept { return size() == 0; }
    FTT_HOST_DEVICE constexpr span() noexcept {}
    FTT_HOST_DEVICE constexpr span(T *data, size_t size) noexcept : data_(data), size_(size) {}
    template<class U, size_t Extent, std::enable_if_t<std::is_convertible_v<U (*)[], T (*)[]>, int> = 0>
    FTT_HOST_DEVICE constexpr span(span<U, Extent> other) noexcept : span(other.data(), other.size()) {}
    FTT_HOST_DEVICE constexpr span first(size_t count) const noexcept { return subspan(0, count); }
    FTT_HOST_DEVICE constexpr span subspan(size_t offset, size_t count = dynamic_extent) const noexcept {
        detail::require(offset <= size_);
        if (count == dynamic_extent) count = size_ - offset;
        detail::require(count <= size_ - offset);
        return {offset == 0 ? data_ : data_ + offset, count};
    }
    FTT_HOST_DEVICE constexpr T *data() const noexcept { return data_; }
    FTT_HOST_DEVICE constexpr size_t size() const noexcept { return size_; }
    FTT_HOST_DEVICE constexpr size_t size_bytes() const noexcept { return size_ * sizeof(T); }
    FTT_HOST_DEVICE constexpr T &operator[](size_t i) const noexcept { return data_[i]; }
    FTT_HOST_DEVICE constexpr T *begin() const noexcept { return data_; }
    FTT_HOST_DEVICE constexpr T *end() const noexcept { return size_ ? data_ + size_ : data_; }

  private:
    T *data_ = nullptr;
    size_t size_ = 0;
};

} // namespace ftt
