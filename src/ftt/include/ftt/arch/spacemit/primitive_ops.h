#pragma once
/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cmath>
#include <cstring>

#include "../../compiler_defs.h"

namespace ftt::arch {
FTT_DEVICE_INLINE constexpr dim_t thread_id() { return 0; }
FTT_DEVICE_INLINE constexpr dim_t block_id() { return 0; }
FTT_DEVICE_INLINE void cta_sync() {}
FTT_DEVICE_INLINE float fma_f32(float a, float b, float c) { return std::fma(a, b, c); }

template <unsigned Count, class T>
FTT_DEVICE_INLINE void load_run(T (&destination)[Count], const T *source) {
    std::memcpy(destination, source, Count * sizeof(T));
}

inline float load_half(const void *source) {
    _Float16 value;
    std::memcpy(&value, source, sizeof(value));
    return static_cast<float>(value);
}
}

#include "quant_codec.h"
