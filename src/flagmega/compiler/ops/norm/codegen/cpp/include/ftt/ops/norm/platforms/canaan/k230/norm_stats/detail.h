// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <ftt/ops/norm/platforms/riscv64/rvv/rms_norm.h>
#include <cstddef>
#include <cstdint>

namespace flagmega_k230_cpu {

namespace {

inline float mean_square_row(const float * input, int64_t columns) {
    return ftt::ops::riscv64_rvv::mean_square_row_f32(input, static_cast<size_t>(columns));
}

} // namespace

} // namespace flagmega_k230_cpu
