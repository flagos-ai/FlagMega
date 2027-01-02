// Copyright 2026 FlagOS Contributors
// Portions Copyright (c) 2023-2026 The ggml authors
// SPDX-License-Identifier: MIT
// Numerical source: ggml CPU ops.cpp and vec.h (MIT, ggml authors).
#include <ftt/ops/attention/platforms/canaan/k230/qkv_rope_with_cache/kernel.h>
#include <flagmega/platforms/canaan/k230/validation.h>
#include <ftt/arch/riscv64/primitive_ops.h>
#include <ftt/ops/attention/platforms/canaan/k230/cache_detail.h>
#include <ftt/ops/norm/platforms/canaan/k230/norm_apply/detail.h>
#include <ftt/ops/attention/platforms/riscv64/rvv/qkv_rope.h>
#include <cmath>

namespace flagmega_k230_cpu {

void qkv_rope_cache_f32(const float * query, const float * key, const float * value,
                        const float * query_scale, const float * key_scale,
                        const float * query_bias, const float * key_bias,
                        const float * cosine, const float * sine,
                        const float * query_stats, const float * key_stats,
                        const CacheView & state, const CacheConfig & config,
                        int64_t query_heads, int32_t layer_id, bool advance_sequence,
                        float query_epsilon, float key_epsilon, float * query_output) {
    require(state.seq_lens, "K230 CPU missing cache sequence length");
    const int64_t position = state.seq_lens[0];
    validate_state(state, config, position + 1);
    require(layer_id >= 0 && layer_id < config.num_layers && query_heads > 0
            && query_heads % config.num_kv_heads == 0, "K230 CPU incompatible QKV heads or layer");
    matrix_shape(query_heads, config.head_dim);
    require(query && key && value && query_scale && key_scale && query_bias && key_bias
            && cosine && sine && query_stats && key_stats && query_output, "K230 CPU missing QKV cache input/output");
    check_epsilon(query_epsilon);
    check_epsilon(key_epsilon);
    const int64_t width = config.head_dim;
    const size_t half = static_cast<size_t>(width / 2);
    for (int64_t i = 0; i < width; ++i) {
        require(query_bias[i] == 0.0f && key_bias[i] == 0.0f, "K230 CPU native QK norm requires zero bias");
    }
    uint16_t * key_output = state.kv_caches + cache_row(state, config, layer_id, 0, position);
    uint16_t * value_output = state.kv_caches + cache_row(state, config, layer_id, 1, position);
    for (int64_t head = 0; head < query_heads; ++head) {
        const float inverse = 1.0f / sqrtf(query_stats[head] + query_epsilon);
        ftt::ops::riscv64_rvv::normalize_and_rotate_f32(
            query + head * width, query_scale, cosine, sine, half, inverse, query_output + head * width);
    }
    for (int64_t head = 0; head < config.num_kv_heads; ++head) {
        const float inverse = 1.0f / sqrtf(key_stats[head] + key_epsilon);
        ftt::ops::riscv64_rvv::normalize_and_rotate_f32(
            key + head * width, key_scale, cosine, sine, half, inverse, key_output + head * width);
    }
    ftt::riscv64::narrow_f16_row(value, value_output, static_cast<size_t>(config.num_kv_heads * width));
    state.slot_mapping[0] = position;
    state.query_start_loc[0] = 0;
    state.query_start_loc[1] = 1;
    if (advance_sequence) { state.seq_lens[0] = int32_t(position + 1); }
}

} // namespace flagmega_k230_cpu
