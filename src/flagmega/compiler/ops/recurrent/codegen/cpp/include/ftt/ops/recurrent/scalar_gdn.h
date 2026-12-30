// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ftt/ftt.h>

namespace ftt::kernels {

// Packed [head, value, key/4, 4] state is a contiguous row per value. Keep the
// original scalar division, recurrence and storage rounding boundaries.
template <int KeyDim, int KeyHeads, bool NormAdd, bool RoundQK, bool RoundCore, class Input, class State>
FTT_DEVICE_INLINE float scalar_gdn_core(
    const Input *ftt_gdn_qkv, State *ftt_gdn_state, dim_t key_head, dim_t global_value,
    float beta, float decay, float epsilon, float query_scale) {
    const ftt::dim_t query_base = key_head * KeyDim;
    const ftt::dim_t key_base = KeyHeads * KeyDim + query_base;
    float query_square_sum = 0.0f;
    float key_square_sum = 0.0f;
    FTT_NO_UNROLL
    for (ftt::dim_t k = 0; k < KeyDim; ++k) {
        const float query = ftt::to_float(ftt_gdn_qkv[query_base + k]);
        const float key = ftt::to_float(ftt_gdn_qkv[key_base + k]);
        query_square_sum += query * query;
        key_square_sum += key * key;
    }
    const auto norm = [epsilon](float square_sum) {
        if constexpr (NormAdd) return __builtin_sqrtf(square_sum + epsilon);
        return ftt::max(__builtin_sqrtf(square_sum), epsilon);
    };
    const float query_norm = norm(query_square_sum), key_norm = norm(key_square_sum);
    // Canonical packed state [head,value,key/4,4] is a contiguous key
    // row. The input pointer already selects the state layer.
    const ftt::dim_t state_base = global_value * KeyDim;
    float recalled = 0.0f;
    FTT_NO_UNROLL
    for (ftt::dim_t k = 0; k < KeyDim; ++k) {
        float key = ftt::to_float(ftt_gdn_qkv[key_base + k]) / key_norm;
    if constexpr (RoundQK) {
        key = ftt::to_float(ftt::to_bfloat16(key));
    }
        recalled += (ftt::to_float(ftt_gdn_state[state_base + k]) * decay) * key;
    }
    const float target = ftt::to_float(ftt_gdn_qkv[2 * KeyHeads * KeyDim + global_value]);
    const float delta = (target - recalled) * beta;
    float core = 0.0f;
    FTT_NO_UNROLL
    for (ftt::dim_t k = 0; k < KeyDim; ++k) {
        float key = ftt::to_float(ftt_gdn_qkv[key_base + k]) / key_norm;
        float query = ftt::to_float(ftt_gdn_qkv[query_base + k]) / query_norm;
    if constexpr (RoundQK) {
        key = ftt::to_float(ftt::to_bfloat16(key));
        query = ftt::to_float(ftt::to_bfloat16(query));
    }
        query *= query_scale;
        const float updated = ftt::to_float(ftt_gdn_state[state_base + k]) * decay + key * delta;
        ftt_gdn_state[state_base + k] = ftt::store_as(ftt_gdn_state, updated);
        core += updated * query;
    }
    if constexpr (RoundCore) {
    core = ftt::to_float(ftt::to_bfloat16(core));
    }
    return core;
}

template <int Width, class Value>
FTT_DEVICE_INLINE float gdn_inverse_rms(const Value *head, float epsilon) {
    float square = 0.0f;
    FTT_NO_UNROLL
    for (dim_t i = 0; i < Width; ++i) {
        const float value = ftt::to_float(head[i]);
        square += value * value;
    }
    return ftt::rsqrt(square / float(Width) + epsilon);
}

template <bool Sigmoid, bool Accurate>
FTT_DEVICE_INLINE float gdn_apply_output_gate(float value, float inverse_rms, float weight, float gate) {
    float activation;
    if constexpr (Sigmoid) activation = 1.0f / (1.0f + __builtin_expf(-gate));
    else if constexpr (Accurate) activation = gate / (1.0f + __builtin_expf(-gate));
    else activation = ftt::silu(gate);
    return ((value * inverse_rms) * weight) * activation;
}

} // namespace ftt::kernels
