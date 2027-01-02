// Copyright 2026 FlagOS Contributors
// Portions Copyright (c) 2023-2026 The ggml authors
// SPDX-License-Identifier: MIT
// Numerical source: ggml CPU ops.cpp and vec.h (MIT, ggml authors).
#include <ftt/ops/elementwise/platforms/canaan/k230/elementwise/add.h>
#include <ftt/ops/elementwise/platforms/riscv64/rvv/add.h>
#include <flagmega/platforms/canaan/k230/validation.h>

namespace flagmega_k230_cpu {

void add_f32(const float * lhs, const float * rhs, int64_t elements, float * output) {
    matrix_shape(1, elements);
    require(lhs && rhs && output, "K230 CPU missing add input/output");
    ftt::ops::riscv64_rvv::add_f32(lhs, rhs, static_cast<size_t>(elements), output);
}

} // namespace flagmega_k230_cpu
