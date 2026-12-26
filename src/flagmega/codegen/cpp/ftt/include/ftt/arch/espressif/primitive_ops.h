/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <bit>
#include <cstdint>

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

FTT_DEVICE_INLINE float fma_f32(float a, float b, float c) {
#if defined(__riscv_flen) && (__riscv_flen >= 32)
    return __builtin_fmaf(a, b, c);
#else
    return a * b + c;
#endif
}

#if defined(__riscv_flen) && (__riscv_flen >= 32)
FTT_DEVICE_INLINE float elu_f32(float x) {
    if (!(x < 0.0f)) {
        return x;  // Preserve both signed zeros, positive values, and NaN.
    }
    if (x <= -18.0f) {
        return -1.0f;  // exp(x) is less than half an FP32 step above -1.
    }

    // Cody-Waite reduction to |r| <= ln(2)/2 for the degree-six expm1 polynomial.
    constexpr float inv_ln2 = 0x1.715476p+0f;
    constexpr float neg_ln2_hi = -0x1.62e430p-1f;
    constexpr float neg_ln2_lo = 0x1.05c610p-29f;
    constexpr float c2 = 0x1.000000p-1f;
    constexpr float c3 = 0x1.55549ep-3f;
    constexpr float c4 = 0x1.5554e6p-5f;
    constexpr float c5 = 0x1.1230e4p-7f;
    constexpr float c6 = 0x1.6d4dbap-10f;

    const int32_t k = static_cast<int32_t>(fma_f32(x, inv_ln2, -0.5f));
    const float kf = static_cast<float>(k);
    float r = fma_f32(kf, neg_ln2_hi, x);
    r = fma_f32(kf, neg_ln2_lo, r);

    const float r2 = r * r;
    const float t0 = fma_f32(c3, r, c2);
    const float t1 = fma_f32(c5, r, c4);
    const float t2 = fma_f32(c6, r2, t1);
    const float q = fma_f32(t2, r2, t0);
    const float p = fma_f32(q, r2, r);

    // Construct 2^k directly. When k is zero, the reconstruction preserves p.
    const float scale = std::bit_cast<float>(static_cast<uint32_t>(k + 127) << 23);
    return fma_f32(scale, p, scale - 1.0f);
}

FTT_DEVICE_INLINE void elu_f32_contiguous(const float *src, float *dst, int32_t count) {
    // Allow the input and output to share storage.
    for (int32_t i = 0; i < count; ++i) {
        dst[i] = elu_f32(src[i]);
    }
}
#endif

} // namespace ftt::arch

#include "ukernels.h"
