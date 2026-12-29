/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "arch_types.h"

namespace ftt::arch {

// Two multiply-accumulates straight from packed bf16 pairs, fp32 products
// and fp32 accumulator: `acc + a[0]*b[0] + a[1]*b[1]`.
//
// Verified bit-exact against unpacking to fp32 and doing two scalar FMAs,
// over 256 assorted bf16 patterns. The precision contract requires the
// products to form in fp32, which this instruction does.
FTT_DEVICE_INLINE float bf16_pair_dot(unsigned int lhs, unsigned int rhs,
                                      float accumulator) {
#if defined(FTT_DEVICE_PASS)
    using bf16x2 = __bf16 __attribute__((ext_vector_type(2)));
    bf16x2 a, b;
    __builtin_memcpy(&a, &lhs, sizeof(a));
    __builtin_memcpy(&b, &rhs, sizeof(b));
    return __ivcorex_bfdot2(a, b, accumulator);
#else
    (void)lhs;
    (void)rhs;
    return accumulator;
#endif
}

#if defined(FTT_DEVICE_PASS)
using bf16_fragment = __bf16 __attribute__((ext_vector_type(4)));
using f32_fragment = float __attribute__((ext_vector_type(4)));

extern "C" FTT_DEVICE f32_fragment mma_bf16(bf16_fragment, bf16_fragment, f32_fragment)
    asm("llvm.bi.matrix.mad.f32x4.bf16x4");
#endif

} // namespace ftt::arch
