/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "arch_types.h"
#include "../../ukernels/u_packed_dot.h"

namespace ftt::ukernels {
template <> struct u_packed_s8_dot<arch::nvidia> {
    FTT_HOST_DEVICE static int apply(unsigned lhs, unsigned rhs, int acc) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
        return __dp4a(int(lhs), int(rhs), acc);
#else
        return u_packed_s8_dot<void>::apply(lhs, rhs, acc);
#endif
    }
};

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
// m16n8k16 fragments use the documented warp-lane register layout.
FTT_DEVICE_INLINE void mma_f16_nvidia(const unsigned (&lhs)[4], const unsigned (&rhs)[2], float (&acc)[4]) {
#if defined(__CUDA_ARCH__)
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(lhs[0]), "r"(lhs[1]), "r"(lhs[2]), "r"(lhs[3]), "r"(rhs[0]), "r"(rhs[1]));
#else
    (void)lhs;
    (void)rhs;
    (void)acc;
#endif
}
#endif
} // namespace ftt::ukernels
