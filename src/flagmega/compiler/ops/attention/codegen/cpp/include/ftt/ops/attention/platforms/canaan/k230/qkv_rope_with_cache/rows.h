// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <ftt/ops/attention/platforms/canaan/k230/qkv_rope_with_cache/kernel.h>
#include <ftt/ops/attention/platforms/canaan/k230/cache_rows.h>

namespace flagmega_k230_cpu {

namespace {

// Row i writes K/V at seq_lens[0] + i. The chunk then holds query_start_loc=[0,rows],
// slot_mapping=[base] and, only when advancing, seq_lens=[base+rows].
void qkv_rope_cache_rows_f32(const float * query, const float * key, const float * value,
                             const float * query_scale, const float * key_scale,
                             const float * query_bias, const float * key_bias,
                             const float * cosine, const float * sine,
                             const float * query_stats, const float * key_stats,
                             const CacheView & state, const CacheConfig & config, int64_t rows,
                             int64_t query_heads, int32_t layer_id, bool advance_sequence,
                             float query_epsilon, float key_epsilon, float * query_output) {
    require(state.seq_lens && state.query_start_loc && state.slot_mapping && query && key && value
            && query_scale && key_scale && query_bias && key_bias && cosine && sine && query_stats && key_stats
            && query_output, "K230 CPU missing QKV row input/output");
    const int64_t base = state.seq_lens[0];
    validate_rows(state, config, base, rows);
    matrix_shape(query_heads, config.head_dim);
    const size_t query_stride = product(size_t(query_heads), size_t(config.head_dim));
    const size_t kv_stride = product(size_t(config.num_kv_heads), size_t(config.head_dim));
    for (int64_t row = 0; row < rows; ++row) {
        RowView current(state, base + row);
        qkv_rope_cache_f32(query + row * query_stride, key + row * kv_stride, value + row * kv_stride,
            query_scale, key_scale, query_bias, key_bias, cosine + row * config.head_dim, sine + row * config.head_dim,
            query_stats + row * query_heads, key_stats + row * config.num_kv_heads, current.view, config,
            query_heads, layer_id, false, query_epsilon, key_epsilon, query_output + row * query_stride);
    }
    state.query_start_loc[0] = 0;
    state.query_start_loc[1] = int32_t(rows);
    state.slot_mapping[0] = base;
    if (advance_sequence) { state.seq_lens[0] = int32_t(base + rows); }
}

} // namespace

} // namespace flagmega_k230_cpu
