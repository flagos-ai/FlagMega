#pragma once
/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <memory>
#include "../std_containers.h"

namespace ftt::memory {
// Keep the high-water allocation on its owning worker. Callers initialize
// exactly the live elements, including when a smaller bucket follows prefill.
template<class T>
class host_scratch {
public:
    ftt::span<T> get(std::size_t size) {
        if (size > capacity_) {
            data_ = std::unique_ptr<T[]>(new T[size]);
            capacity_ = size;
        }
        return {data_.get(), size};
    }

private:
    std::unique_ptr<T[]> data_;
    std::size_t capacity_ = 0;
};
}
