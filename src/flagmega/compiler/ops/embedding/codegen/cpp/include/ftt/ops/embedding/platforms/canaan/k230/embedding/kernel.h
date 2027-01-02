// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <cstddef>

namespace flagmega_k230_cpu {

void embedding_iq4_f32(const void * weights, size_t weight_bytes, int64_t vocabulary, int64_t columns,
                       const int32_t * ids, int64_t tokens, float * output);

} // namespace flagmega_k230_cpu
