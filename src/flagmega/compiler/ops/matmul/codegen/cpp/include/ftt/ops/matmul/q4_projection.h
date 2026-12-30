// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ftt/ops/matmul/q4_0x8.h>

#if defined(FTT_ARCH_AMD)
namespace ftt::kernels {

template <int K>
FTT_DEVICE_INLINE q4_0x8::Activation load_q8_projection(const unsigned char *base, int token, int pair) {
    const auto *words = reinterpret_cast<const int *>(base + dim_t(token) * (K * 5 / 4));
    const auto *scales = reinterpret_cast<const float *>(words + K / 4);
    return q4_0x8::load_activation(words, scales, scales + K / 32, pair);
}

template <int Batch, int Tokens, bool Stream, class Address, class Active, class Load, class Store>
FTT_DEVICE_INLINE void q4_projection_tree(
    dim_t slot, dim_t slots, dim_t columns, int first_token, int lane, int pair,
    Address address, Active active, Load load, Store store) {
    const int result_token = q4_0x8::reduced_index<Tokens>(lane);
    for (dim_t first = slot; first < columns; first += slots * Batch) {
        q4_0x8::Payload rows[Batch];
        bool any[Batch]{};
        FTT_UNROLL
        for (int b = 0; b < Batch; ++b) {
            const dim_t row = first + b * slots;
            if (row < columns) {
                FTT_UNROLL
                for (int t = 0; t < Tokens; ++t)
                    any[b] = any[b] || active(first_token + t, row);
            }
            if (any[b]) rows[b] = q4_0x8::load_payload(address(row), pair);
        }
        if constexpr (Stream) {
            float values[Batch][Tokens];
            FTT_NO_UNROLL
            for (int t = 0; t < Tokens; ++t) {
                const auto activation = load(t);
                FTT_UNROLL
                for (int b = 0; b < Batch; ++b)
                    if (any[b]) values[b][t] = q4_0x8::dot(rows[b], activation);
            }
            FTT_UNROLL
            for (int b = 0; b < Batch; ++b) {
                const dim_t row = first + b * slots;
                if (!any[b]) continue;
                const float value = q4_0x8::warp_reduce_sums(values[b]);
                if (lane % (32 / Tokens) == 0 && active(first_token + result_token, row))
                    store(first_token + result_token, row, value);
            }
        } else {
            FTT_UNROLL
            for (int b = 0; b < Batch; ++b) {
                const dim_t row = first + b * slots;
                if (!any[b]) continue;
                float values[Tokens];
                FTT_UNROLL
                for (int t = 0; t < Tokens; ++t) values[t] = q4_0x8::dot(rows[b], load(t));
                const float value = q4_0x8::warp_reduce_sums(values);
                if (lane % (32 / Tokens) == 0 && active(first_token + result_token, row))
                    store(first_token + result_token, row, value);
            }
        }
    }
}

template <int Batch, int Tokens, int TestedTokens, bool Stream,
          class Address, class Active, class Load, class Finish, class Store>
FTT_DEVICE_INLINE void q4_projection_rows(
    dim_t slot, dim_t slots, dim_t columns, int first_token, int pair, bool writer,
    Address address, Active active, Load load, Finish finish, Store store) {
    for (dim_t first = slot; first < columns; first += slots * Batch) {
        q4_0x8::Payload rows[Batch];
        bool any[Batch]{};
        FTT_UNROLL
        for (int b = 0; b < Batch; ++b) {
            const dim_t row = first + b * slots;
            if (row < columns) {
                FTT_UNROLL
                for (int t = 0; t < TestedTokens; ++t)
                    any[b] = any[b] || active(t, row);
            }
            if (any[b]) rows[b] = q4_0x8::load_payload(address(row), pair);
        }
        FTT_UNROLL
        for (int b = 0; b < Batch; ++b) {
            const dim_t row = first + b * slots;
            if (!any[b]) continue;
            const auto project = [&](int t) {
                const float value = finish(t, q4_0x8::dot(rows[b], load(t)));
                if (writer && active(first_token + t, row)) store(first_token + t, row, value);
            };
            if constexpr (Stream) {
                FTT_NO_UNROLL
                for (int t = 0; t < Tokens; ++t) project(t);
            } else {
                FTT_UNROLL
                for (int t = 0; t < Tokens; ++t) project(t);
            }
        }
    }
}

template <int K, int Warps, int Tokens, class Input, class Sync>
FTT_DEVICE_INLINE void stage_q8_projection(
    dim_t block, int warp, int lane, int blocks, unsigned char *buffer, Input input, Sync sync) {
    constexpr int groups = K / 32;
    for (int task = int(block) * Warps + warp; task < Tokens * groups; task += blocks * Warps) {
        const int token = task / groups, group = task % groups;
        q4_0x8::publish_group<K>(ftt::to_float(input(token)[group * 32 + lane]),
                                 buffer + token * (K * 5 / 4), group);
    }
    sync();
}

} // namespace ftt::kernels
#endif
