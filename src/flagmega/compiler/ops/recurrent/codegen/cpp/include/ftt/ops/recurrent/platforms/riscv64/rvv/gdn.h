// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#if defined(__riscv_vector) && defined(__riscv_zvfh)
#include <riscv_vector.h>
#include <ftt/arch/riscv64/arch_types.h>
#include <ftt/arch/riscv64/primitive_ops_math.h>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <unordered_map>
#include <vector>

#define FTT_RVV_GDN_INCLUDED 1
#if defined(FLAGMEGA_FAST_MATH) && FLAGMEGA_FAST_MATH
#define FTT_RVV_GDN_FAST_MATH_ACTIVE 1
#else
#define FTT_RVV_GDN_FAST_MATH_ACTIVE 0
#endif

namespace ftt::ops::recurrent::rvv {

#if defined(__riscv_vector) && defined(__riscv_zvfh)
#if FTT_RVV_GDN_FAST_MATH_ACTIVE
inline constexpr ftt::math_policy gdn_math_policy = ftt::math_policy::fast;
#else
inline constexpr ftt::math_policy gdn_math_policy = ftt::math_policy::exact;
#endif
#endif

#include "gdn/nonlinearity.h"
#include "gdn/four_tap.h"
#include "gdn/reference.h"
#include "gdn/rvv_step.h"
#include "gdn/rvv_transpose.h"
#include "gdn/rvv_prefill.h"
#include "gdn/rvv_chunks.h"
#include "gdn/rvv_dispatch.h"
#include "gdn/output.h"

} // namespace ftt::ops::recurrent::rvv
