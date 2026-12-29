/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "primitive_ops.h"
#include "../../memory/address_space.h"

namespace ftt::memory {
template <class T>
FTT_DEVICE_INLINE local_ptr<T> lds_at(local_ptr<unsigned char> arena, size_t offset) noexcept {
    return local_ptr<T>(reinterpret_cast<T *>(arena.get() + offset));
}
} // namespace ftt::memory
