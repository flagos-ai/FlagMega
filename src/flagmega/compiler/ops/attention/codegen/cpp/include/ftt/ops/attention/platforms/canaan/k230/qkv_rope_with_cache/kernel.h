// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <ftt/ops/attention/platforms/canaan/k230/cache.h>
#include <cstddef>

namespace flagmega_k230_cpu {

// Q/K/V and scalar query use contiguous [1, heads, head_dim]; RoPE covers the full head.
void qkv_rope_cache_f32(const float * query, const float * key, const float * value,
                        const float * query_scale, const float * key_scale,
                        const float * query_bias, const float * key_bias,
                        const float * cosine, const float * sine,
                        const float * query_stats, const float * key_stats,
                        const CacheView & state, const CacheConfig & config,
                        int64_t query_heads, int32_t layer_id, bool advance_sequence,
                        float query_epsilon, float key_epsilon, float * query_output);

} // namespace flagmega_k230_cpu
