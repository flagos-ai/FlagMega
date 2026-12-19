/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../../compiler_defs.h"

namespace ftt::arch {
FTT_DEVICE_INLINE constexpr dim_t thread_id() { return 0; }
FTT_DEVICE_INLINE constexpr dim_t block_id() { return 0; }
FTT_DEVICE_INLINE void cta_sync() {}

template <int Size>
FTT_DEVICE_INLINE constexpr float lane_group_reduce_sum(float value) {
    static_assert(Size == 1);
    return value;
}
} // namespace ftt::arch
