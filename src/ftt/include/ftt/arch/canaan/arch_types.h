/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#if defined(FLAGMEGA_K230_FAST_MATH) && defined(FLAGMEGA_FAST_MATH)
#  if (FLAGMEGA_K230_FAST_MATH != 0) != (FLAGMEGA_FAST_MATH != 0)
#    error "Conflicting FLAGMEGA_K230_FAST_MATH and FLAGMEGA_FAST_MATH definitions."
#  endif
#endif
#if defined(FLAGMEGA_K230_FAST_MATH) && FLAGMEGA_K230_FAST_MATH
#  if defined(FTT_RISCV64_ARCH_TYPES_INCLUDED) && !FTT_RISCV64_FAST_MATH_ACTIVE
#    error "FLAGMEGA_K230_FAST_MATH=1 requires -DFLAGMEGA_FAST_MATH=1 when <ftt/arch/riscv64/arch_types.h> is included first."
#  endif
#  if defined(FTT_RVV_GDN_INCLUDED) && !FTT_RVV_GDN_FAST_MATH_ACTIVE
#    error "FLAGMEGA_K230_FAST_MATH=1 requires -DFLAGMEGA_FAST_MATH=1 when <ftt/ops/recurrent/platforms/riscv64/rvv/gdn.h> is included first."
#  endif
#  if !defined(FLAGMEGA_FAST_MATH)
#    define FLAGMEGA_FAST_MATH 1
#  endif
#endif

#include "../../vector_traits.h"
#include "../riscv64/arch_types.h"

namespace ftt::arch {

struct canaan_k230 : riscv64_rvv {
    static constexpr const char *name = "canaan-k230";
    static constexpr int vlen_bits = 128;
    static constexpr bool has_zvfh = true;
};

} // namespace ftt::arch

namespace ftt::canaan {

#if (defined(FLAGMEGA_K230_FAST_MATH) && FLAGMEGA_K230_FAST_MATH) || \
    (defined(FLAGMEGA_FAST_MATH) && FLAGMEGA_FAST_MATH)
inline constexpr math_policy k230_math_policy = math_policy::fast;
#else
inline constexpr math_policy k230_math_policy = math_policy::exact;
#endif

} // namespace ftt::canaan
