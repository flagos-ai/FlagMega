// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ftt/quantized_ops.h>

#include <algorithm>

namespace ftt::kernels {

template <quantized::encoding Codec, class Prepared, class Store>
void quantized_weight_row(const Prepared *const *tokens, dim_t count, const unsigned char *weights,
                          dim_t k, Store store) {
    for (dim_t first = 0; first < count; first += 8) {
        const int tile = static_cast<int>(ftt::min<dim_t>(8, count - first));
        float output[8];
        quantized::dot_tile<Codec, 1>(tokens + first, tile, weights, 0, k, output);
        for (int i = 0; i < tile; ++i) store(first + i, output[i]);
    }
}

// Contiguous groups reuse one weight decode across every prepared token.
// A non-affine group, or one with disabled rows, uses exact per-row dots.
template <quantized::encoding Codec, int Group, dim_t Capacity, bool BF16, class Prepared,
          class Active, class Weight, class Store>
void quantized_weight_group(
    dim_t first_row, dim_t tokens, dim_t k, const Prepared *const *prepared, const uint16_t *bf16_packed,
    const quantized::detail_relaxed_pairs &pairs, Active active, Weight weight, Store store) {
    const unsigned char *rows[Group];
    bool live[Group];
    for (int i = 0; i < Group; ++i) {
        live[i] = active(first_row + i);
        rows[i] = weight(first_row + i);
    }
    const dim_t stride = rows[1] - rows[0];
    bool uniform = true;
    for (int i = 0; i < Group; ++i)
        uniform = uniform && live[i] && (i == 0 || rows[i] - rows[i - 1] == stride);
    float output[Group * Capacity];
    if constexpr (BF16) {
        uniform = uniform && quantized::bf16_rows8<Codec>(
            rows[0], stride, bf16_packed, tokens, k, output, tokens);
    } else {
        quantized::prefetch_bytes(rows[0] + quantized::prefetch_distance());
        if (uniform) {
            if constexpr (Group == 8)
                quantized::relaxed_rows8<Codec>(pairs, prepared, rows[0], stride, k, output, int(tokens));
            else
                quantized::relaxed_rows4<Codec>(pairs, prepared, rows[0], stride, k, output, int(tokens));
        }
    }
    for (int i = 0; i < Group; ++i) {
        if (!live[i]) continue;
        if (!uniform) {
            quantized_weight_row<Codec>(prepared, tokens, rows[i], k, [&](dim_t token, float dot) {
                output[i * tokens + token] = dot;
            });
        }
        for (dim_t token = 0; token < tokens; ++token)
            store(token, first_row + i, output[i * tokens + token]);
    }
}

template <quantized::encoding Codec, dim_t Rows, dim_t Columns, dim_t K, dim_t Tile,
          class Source, class Active, class Weight, class Store, class Sync>
void worker_quantized_prefill(dim_t thread, dim_t threads, Source source, Active active,
                              Weight weight, Store store, Sync sync) {
    using prepared_type = decltype(quantized::prepare_slot<Codec>(source(0), K, 0, 1));
    if constexpr (Tile > 0) {
        constexpr dim_t tiles = (Rows + Tile - 1) / Tile;
        if (quantized::prefill_relaxed() && (Columns % 8 != 0 || !quantized::prefill_bf16())) {
#if defined(_OPENMP)
#pragma omp for schedule(static) nowait
            for (dim_t tile = 0; tile < tiles; ++tile) {
#else
            for (dim_t tile = thread; tile < tiles; tile += threads) {
#endif
                const dim_t first = tile * Tile;
                const dim_t count = ftt::min(Tile, Rows - first);
                prepared_type prepared[Tile];
                const prepared_type *tokens[Tile];
                for (dim_t i = 0; i < count; ++i) {
                    prepared[i] = quantized::prepare_slot<Codec>(source(first + i), K, i, count);
                    tokens[i] = &prepared[i];
                }
                const auto pairs = [&] {
                    if constexpr (Codec == quantized::encoding::q4_1)
                        return quantized::detail_relaxed_pairs{{}, int(count)};
                    else
                        return quantized::relaxed_tokens<Codec, 4>(tokens, int(count), K);
                }();
                const auto tile_store = [&](dim_t token, dim_t row, float dot) { store(first + token, row, dot); };
                for (dim_t row = 0; row < Columns; row += 8) {
                    if (row + 8 <= Columns)
                        quantized_weight_group<Codec, 8, Tile, false>(row, count, K, tokens, nullptr, pairs,
                                                                     active, weight, tile_store);
                    else if constexpr (Columns % 8 != 0)
                        quantized_weight_group<Codec, 4, Tile, false>(row, count, K, tokens, nullptr, pairs,
                                                                     active, weight, tile_store);
                }
            }
            return;
        }
    }

    static prepared_type prepared[Rows];
    const prepared_type *tokens[Rows];
    const dim_t token_tile = (Rows + threads - 1) / threads;
    const dim_t end = ftt::min((thread + 1) * token_tile, Rows);
    for (dim_t token = thread * token_tile; token < end; ++token)
        prepared[token] = quantized::prepare_slot<Codec>(source(token), K, token - thread * token_tile, token_tile);
    sync();
    for (dim_t token = 0; token < Rows; ++token) tokens[token] = &prepared[token];

    if constexpr (Columns % 8 == 0 && (Codec == quantized::encoding::q4_0 || Codec == quantized::encoding::q8_0)) {
        if (quantized::prefill_bf16()) {
            const auto *first = source(0);
            const dim_t stride = source(1) - first;
            const uint16_t *packed = quantized::bf16_pack_tokens(first, stride, Rows, K);
#if defined(_OPENMP)
#pragma omp for schedule(static) nowait
            for (dim_t group = 0; group < Columns / 8; ++group) {
#else
            for (dim_t group = thread; group < Columns / 8; group += threads) {
#endif
                quantized_weight_group<Codec, 8, Rows, true>(
                    group * 8, Rows, K, tokens, packed, {}, active, weight, store);
            }
            return;
        }
    }
    if constexpr (Columns % 4 == 0) {
        if (quantized::prefill_relaxed()) {
            const auto pairs = quantized::relaxed_tokens<Codec, 4>(tokens, Rows, K);
            constexpr dim_t group_size = Columns % 8 == 0 ? 8 : 4;
#if defined(_OPENMP)
#pragma omp for schedule(static) nowait
            for (dim_t group = 0; group < Columns / group_size; ++group) {
#else
            for (dim_t group = thread; group < Columns / group_size; group += threads) {
#endif
                quantized_weight_group<Codec, group_size, Rows, false>(
                    group * group_size, Rows, K, tokens, nullptr, pairs, active, weight, store);
            }
            return;
        }
    }
#if defined(_OPENMP)
#pragma omp for schedule(static) nowait
    for (dim_t row = 0; row < Columns; ++row) {
#else
    for (dim_t row = thread; row < Columns; row += threads) {
#endif
        if (!active(row)) continue;
        const auto *weights = weight(row);
        quantized::prefetch_bytes(weights + quantized::prefetch_distance());
        quantized_weight_row<Codec>(tokens, Rows, weights, K,
                                    [&](dim_t token, float dot) { store(token, row, dot); });
    }
}

} // namespace ftt::kernels
