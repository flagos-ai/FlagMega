/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../dimension.h"

namespace ftt {
struct generic_arch {};

template <class Arch = generic_arch> struct exec_context {
    using arch_type = Arch;
    dim_t team_id = 0;
    dim_t team_size = 1; // Number of teams sharing this dispatch.
    dim_t lane_id = 0;
    dim_t lane_count = 1;
    void *scratch_base = nullptr;
};
} // namespace ftt
