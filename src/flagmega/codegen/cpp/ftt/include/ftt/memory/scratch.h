/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "address_space.h"
#include <stdint.h>

namespace ftt::memory {
class scratch_arena {
  public:
    FTT_HOST_DEVICE constexpr scratch_arena(void *memory, size_t capacity) noexcept
        : data_(static_cast<unsigned char *>(memory)), capacity_(capacity) {}
    FTT_HOST_DEVICE constexpr size_t mark() const noexcept { return used_; }
    FTT_HOST_DEVICE constexpr size_t remaining() const noexcept { return capacity_ - used_; }
    FTT_HOST_DEVICE constexpr void reset(size_t mark = 0) noexcept {
        detail::require(mark <= used_);
        used_ = mark;
    }
    FTT_HOST_DEVICE void *allocate_bytes(size_t bytes, size_t alignment = 1) noexcept {
        if (!data_ || !alignment || (alignment & (alignment - 1))) {
            return nullptr;
        }
        const auto address = reinterpret_cast<uintptr_t>(data_ + used_);
        const size_t padding = (uintptr_t(0) - address) & (alignment - 1);
        if (padding > remaining() || bytes > remaining() - padding) {
            return nullptr;
        }
        used_ += padding;
        auto *result = data_ + used_;
        used_ += bytes;
        return result;
    }
    // Returns aligned storage. The caller controls the lifetime of objects in it.
    template <class T>
    FTT_HOST_DEVICE T *allocate(size_t count = 1) noexcept {
        if (count > remaining() / sizeof(T)) {
            return nullptr;
        }
        return static_cast<T *>(allocate_bytes(count * sizeof(T), alignof(T)));
    }

  private:
    unsigned char *data_;
    size_t capacity_;
    size_t used_ = 0;
};
} // namespace ftt::memory
