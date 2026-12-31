/* Copyright 2025- FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

// FTT -- FlagMega Tensor Template.
//
// Dimension, shape and vector infrastructure for FTT (see THIRD-PARTY-LICENSE).
// Tensor views use caller-owned storage from the generated buffer plan.

#include "apply.h"
#include "compiler_defs.h"
#include "shape.h"
#include "tensor.h"
#include "utility.h"
#include "vector_ops.h"

#include "detail/arch_primitives.h"

#if defined(FTT_ARCH_CPU)
#include "arch/cpu/ukernels.h"
#include "arch/cpu/vector.h"
#elif defined(FTT_ARCH_HEXAGON)
#include "arch/hexagon/vector.h"
#elif defined(FTT_ARCH_SPACEMIT_K3)
#include "arch/spacemit/vector_ops.h"
#endif

// Opt in from existing codegen, or include <ftt/ftt_v2.h> directly.
#if defined(FTT_ENABLE_V2)
#include "ftt_v2.h"
#endif
