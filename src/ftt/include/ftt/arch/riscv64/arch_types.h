/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../../compiler_defs.h"
#include "../../vector_traits.h"
#include <type_traits>

namespace ftt::arch {

// Base architecture tag for RISC-V Vector (RVV 1.0) targets.
// Concrete vendor targets inherit from riscv64_rvv so shared RVV ukernels
// specialize once for the entire ISA family.
struct riscv64_rvv {
    static constexpr const char *name = "riscv64-rvv";
    static constexpr int warp_size = 1;
    static constexpr bool has_flat_sme_count_wait = false;
};

template <class Arch>
inline constexpr bool is_rvv_arch_v = std::is_base_of_v<riscv64_rvv, Arch>;

} // namespace ftt::arch

namespace ftt::riscv64 {

#define FTT_RISCV64_ARCH_TYPES_INCLUDED 1
#if defined(FLAGMEGA_FAST_MATH) && FLAGMEGA_FAST_MATH
#define FTT_RISCV64_FAST_MATH_ACTIVE 1
inline constexpr math_policy rvv_math_policy = math_policy::fast;
#else
#define FTT_RISCV64_FAST_MATH_ACTIVE 0
inline constexpr math_policy rvv_math_policy = math_policy::exact;
#endif

} // namespace ftt::riscv64
