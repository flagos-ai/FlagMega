// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ftt/ftt.h>

namespace ftt::kernels {

// Each warp owns a packed state row. The multi-token form stages its
// normalized queries, keys and gates, keeping only state rows in registers.
template <int Tokens, int Warps, int KeyDim, int ValueDim, int KeyHeads, int ValueHeads, int ProjectionDim, int Rows,
          int UpdateCapacity, int UpdateRecord, class WeightB, class WeightA, class Bias, class Log, class State,
          class Scratch, class QueryAt, class ProjectionAt, class Store, class Publish, class Sync, class StageBarrier,
          class Reduce>
FTT_DEVICE_INLINE void warp_gdn(int thread, dim_t first_value, dim_t key_head, const WeightB *weight_b,
                                const WeightA *weight_a, const Log *a_log, const Bias *dt_bias, State *state_base,
                                Scratch *scratch, float (&partial)[Tokens][Warps][2], void *arena, float *updates,
                                float qk_epsilon, float query_scale, float epsilon, QueryAt qkv_at,
                                ProjectionAt projection_at, Store store, Publish publish, Sync sync,
                                StageBarrier stage_barrier, Reduce reduce) {
    constexpr int lanes = 32;
    constexpr int elements = KeyDim / lanes;
    struct alignas(16) run {
        float at[elements];
    };
    const int lane = thread % lanes;
    const int warp = thread / lanes;
    const dim_t value_head = first_value / ValueDim;
    run query_regs[Tokens], key_regs[Tokens];
    float beta_regs[Tokens], decay_regs[Tokens];
    auto *const query = Tokens > 1 ? static_cast<run *>(arena) + lane : query_regs;
    auto *const key = Tokens > 1 ? query + Tokens * lanes : key_regs;
    auto *const beta = Tokens > 1 ? reinterpret_cast<float *>(key - lane + Tokens * lanes) : beta_regs;
    auto *const decay = Tokens > 1 ? beta + Tokens : decay_regs;
    constexpr int stride = Tokens > 1 ? lanes : 1;
    constexpr int value_base = 2 * KeyHeads * KeyDim;
    constexpr dim_t update_stride = ValueHeads * UpdateRecord;

    int pending = 0;
    if constexpr (UpdateCapacity > 0) {
        while (pending < UpdateCapacity && updates[pending * update_stride + KeyDim + ValueDim + 2] != 0.0f)
            ++pending;
    }

    const auto normalize = [&](int token, const float *qkv) {
        run q = *reinterpret_cast<const run *>(qkv + key_head * KeyDim + lane * elements);
        run k = *reinterpret_cast<const run *>(qkv + KeyHeads * KeyDim + key_head * KeyDim + lane * elements);
        float q_square = 0.0f, k_square = 0.0f;
        FTT_UNROLL
        for (int i = 0; i < elements; ++i) {
            q_square += q.at[i] * q.at[i];
            k_square += k.at[i] * k.at[i];
        }
        const float q_scale = ftt::rsqrt(reduce(q_square) + qk_epsilon) * query_scale;
        const float k_scale = ftt::rsqrt(reduce(k_square) + qk_epsilon);
        FTT_UNROLL
        for (int i = 0; i < elements; ++i) {
            q.at[i] *= q_scale;
            k.at[i] *= k_scale;
        }
        query[token * stride] = q;
        key[token * stride] = k;
    };
    if constexpr (Tokens > 1) sync();
    const float *qkv[Tokens];
    FTT_UNROLL
    for (int token = 0; token < Tokens; ++token) {
        qkv[token] = qkv_at(token);
        auto *input = projection_at(token);
        float projection[2] = {0.0f, 0.0f};
        for (int k = thread; k < ProjectionDim; k += Warps * lanes) {
            const float value = ftt::to_float(input[k]);
            projection[0] += ftt::to_float(weight_b[value_head * ProjectionDim + k]) * value;
            projection[1] += ftt::to_float(weight_a[value_head * ProjectionDim + k]) * value;
        }
        FTT_UNROLL
        for (int item = 0; item < 2; ++item) {
            projection[item] = reduce(projection[item]);
            if (lane == 0) partial[token][warp][item] = projection[item];
        }
        if constexpr (Tokens == 1) normalize(token, qkv[token]);
    }
    if constexpr (Tokens > 1)
        for (int token = warp; token < Tokens; token += Warps)
            normalize(token, qkv[token]);
    sync();
    const int first_gate = Tokens > 1 ? thread : 0;
    const int end_gate = Tokens > 1 ? ftt::min(thread + 1, Tokens) : Tokens;
    for (int token = first_gate; token < end_gate; ++token) {
        float projection[2] = {0.0f, 0.0f};
        FTT_UNROLL
        for (int w = 0; w < Warps; ++w) {
            projection[0] += partial[token][w][0];
            projection[1] += partial[token][w][1];
        }
        beta[token] = ftt::sigmoid(ftt::to_float(ftt::to_bfloat16(projection[0])));
        const float decay_input = ftt::to_float(ftt::to_bfloat16(projection[1])) + ftt::to_float(dt_bias[value_head]);
        const float softplus = decay_input > 20.0f ? decay_input : __builtin_log1pf(__builtin_expf(decay_input));
        decay[token] = __builtin_expf(-__builtin_expf(ftt::to_float(a_log[value_head])) * softplus);
    }
    if constexpr (Tokens > 1) sync();

    const auto advance = [&](run &state, const run &k, float value, float gain, float retention) {
        float recalled = 0.0f;
        FTT_UNROLL
        for (int i = 0; i < elements; ++i) {
            state.at[i] *= retention;
            recalled += state.at[i] * k.at[i];
        }
        const float delta = (value - reduce(recalled)) * gain;
        FTT_UNROLL
        for (int i = 0; i < elements; ++i)
            state.at[i] += k.at[i] * delta;
    };
    const auto calculate_core = [&](run &state, int token, dim_t value) {
        advance(state, key[token * stride], ftt::to_float(qkv[token][value_base + value]), beta[token], decay[token]);
        const run q = query[token * stride];
        float core = 0.0f;
        FTT_UNROLL
        for (int k = 0; k < elements; ++k)
            core += state.at[k] * q.at[k];
        core = reduce(core);
        if (lane == 0) scratch[token * ValueHeads * ValueDim + value] = ftt::store_as(scratch, core);
    };
    for (int row = warp; row < Rows; row += Warps) {
        const dim_t value = first_value + row;
        auto *destination = reinterpret_cast<run *>(state_base + value * KeyDim + lane * elements);
        run state = *destination;
        if constexpr (UpdateCapacity > 0) {
            for (int token = 0; token < pending; ++token) {
                const float *record = updates + token * update_stride;
                advance(state, *reinterpret_cast<const run *>(record + lane * elements),
                        record[KeyDim + value % ValueDim], record[KeyDim + ValueDim], record[KeyDim + ValueDim + 1]);
            }
            if (pending != 0) *destination = state;
        }
        if constexpr (Tokens > 1) {
            FTT_NO_UNROLL
            for (int token = 0; token < Tokens; ++token)
                calculate_core(state, token, value);
        } else {
            FTT_UNROLL
            for (int token = 0; token < Tokens; ++token)
                calculate_core(state, token, value);
        }
        if constexpr (UpdateCapacity == 0) *destination = state;
    }

    // Publish all core values before any owner reads the head for RMS.
    stage_barrier();
    if constexpr (UpdateCapacity > 0) {
        FTT_UNROLL
        for (int token = 0; token < Tokens; ++token) {
            float *record = updates + token * update_stride;
            if (thread < Rows)
                record[KeyDim + (first_value + thread) % ValueDim] =
                    ftt::to_float(qkv[token][value_base + first_value + thread]);
            if (first_value % ValueDim == 0 && warp == 0) {
                *reinterpret_cast<run *>(record + lane * elements) = key[token * stride];
                if (lane == 0) {
                    record[KeyDim + ValueDim] = beta[token];
                    record[KeyDim + ValueDim + 1] = decay[token];
                    record[KeyDim + ValueDim + 2] = 1.0f;
                }
            }
        }
        if constexpr (Tokens < UpdateCapacity) {
            if (first_value % ValueDim == 0 && thread == 0)
                updates[Tokens * update_stride + KeyDim + ValueDim + 2] = 0.0f;
        }
    }
    FTT_UNROLL
    for (int token = 0; token < Tokens; ++token) {
        const auto *core = scratch + token * ValueHeads * ValueDim;
        float square = 0.0f;
        FTT_UNROLL
        for (int v = 0; v < ValueDim / lanes; ++v) {
            const float value = ftt::to_float(core[value_head * ValueDim + v * lanes + lane]);
            square += value * value;
        }
        const float inverse = ftt::rsqrt(reduce(square) / float(ValueDim) + epsilon);
        if (thread < Rows) {
            const dim_t value = first_value + thread;
            store(token, thread, value, ftt::to_float(core[value]) * inverse);
        }
        publish(token);
    }
}

} // namespace ftt::kernels
