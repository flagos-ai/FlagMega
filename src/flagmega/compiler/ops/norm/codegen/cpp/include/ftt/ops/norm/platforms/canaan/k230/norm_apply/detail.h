// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <flagmega/platforms/canaan/k230/validation.h>
#include <cmath>

namespace flagmega_k230_cpu {

namespace {

float normalized(float value, float inverse, float weight) {
    const float numerator = value * inverse;
    return numerator * weight;
}

void check_epsilon(float epsilon) {
    require(std::isfinite(epsilon) && epsilon > 0.0f, "K230 CPU invalid normalization epsilon");
}

} // namespace

} // namespace flagmega_k230_cpu
