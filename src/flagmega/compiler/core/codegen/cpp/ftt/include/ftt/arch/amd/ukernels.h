/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "arch_types.h"
#include "../../ukernels/u_packed_dot.h"

namespace ftt::arch::rdna {
using half16 = _Float16 __attribute__((ext_vector_type(16)));
using float8 = float __attribute__((ext_vector_type(8)));

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) \
    || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
#define FTT_AMD_RDNA3_WMMA 1
#endif

#if !defined(FTT_DEVICE_PASS) || defined(FTT_AMD_RDNA3_WMMA)
FTT_DEVICE_INLINE float8 wmma_f16(half16 lhs, half16 rhs, float8 acc) {
#if defined(FTT_DEVICE_PASS)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lhs, rhs, acc);
#else
    (void)lhs;
    (void)rhs;
    return acc;
#endif
}
#endif
} // namespace ftt::arch::rdna

namespace ftt::ukernels {
template <> struct u_packed_s8_dot<arch::amd_rdna> {
    FTT_HOST_DEVICE static int apply(unsigned lhs, unsigned rhs, int acc) noexcept {
#if defined(FTT_DEVICE_PASS)
        return __builtin_amdgcn_sudot4(true, lhs, true, rhs, acc, false);
#else
        return u_packed_s8_dot<void>::apply(lhs, rhs, acc);
#endif
    }
};
} // namespace ftt::ukernels
