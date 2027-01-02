// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <ftt/ops/attention/platforms/canaan/k230/cache.h>
#include <cstddef>

namespace flagmega_k230_cpu {

void rotary_f32(const CacheView & state, const CacheConfig & config, float theta,
                float * cosine, float * sine);

} // namespace flagmega_k230_cpu
