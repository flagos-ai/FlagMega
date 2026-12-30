// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ftt/ftt.h>

namespace ftt::kernels {

template <int Streams, class Sum = float, bool FoldSingle = false, class Accumulate>
FTT_DEVICE_INLINE Sum stream_projection(dim_t groups, Accumulate accumulate) {
    Sum partial[Streams]{};
    for (dim_t base = 0; base < groups; base += Streams) {
        FTT_UNROLL
        for (int stream = 0; stream < Streams; ++stream)
            accumulate(base + stream, partial[stream]);
    }
    if constexpr (Streams == 1 && !FoldSingle) {
        return partial[0];
    } else {
        Sum sum{};
        FTT_UNROLL
        for (int stream = 0; stream < Streams; ++stream)
            sum += partial[stream];
        return sum;
    }
}

// Walk packed weights in physical order. Each group of lanes owns a row,
// and the one lane at the row origin publishes the folded result.
template <int Lane, int Chunk, int Streams, class Active, class Accumulate, class Reduce, class Store>
FTT_DEVICE_INLINE void packed_projection(dim_t thread, dim_t threads, dim_t count, dim_t groups, Active active,
                                         Accumulate accumulate, Reduce reduce, Store store) {
    for (dim_t item = thread; item < count; item += threads) {
        const dim_t row = item * Chunk / Lane;
        const dim_t in_lane = item * Chunk % Lane;
        if (!active(row)) continue;
        const float partial = stream_projection<Streams, float, true>(
            groups, [&](dim_t group, float &sum) { accumulate(row, group * Lane + in_lane, sum); });
        const float sum = reduce(partial);
        if (in_lane == 0) store(row, sum);
    }
}

// Batch independent rows across one group to amortize host rendezvous.
// Padding keeps every participant in the same group converged on the fold.
template <int Lane, int Streams, int Batch, int Chunk = 1, bool FullStep = false, class Active, class Accumulate,
          class Reduce, class Store>
FTT_DEVICE_INLINE void packed_projection_batch(dim_t thread, dim_t threads, dim_t count, dim_t groups, Active active,
                                               Accumulate accumulate, Reduce reduce, Store store) {
    const dim_t first = FullStep ? 0 : thread * Chunk / Lane * Lane / Chunk;
    const dim_t lane = (thread * Chunk) % Lane;
    const dim_t steps = (count - first + threads - 1) / threads;
    for (dim_t step = 0; step < steps; step += Batch) {
        dim_t rows[Batch];
        bool live[Batch]{};
        FTT_UNROLL
        for (int slot = 0; slot < Batch; ++slot) {
            const dim_t payload = first + lane + (step + slot) * threads;
            rows[slot] = payload * Chunk / Lane;
            live[slot] = payload < count && active(rows[slot]);
        }
        float sums[Batch]{};
        for (int slot = 0; slot < Batch; ++slot) {
            if (!live[slot]) continue;
            sums[slot] = stream_projection<Streams, float, true>(
                groups, [&](dim_t group, float &sum) { accumulate(rows[slot], group * Lane + lane, sum); });
        }
        reduce(sums);
        if (lane == 0) {
            for (int slot = 0; slot < Batch; ++slot)
                if (live[slot]) store(rows[slot], sums[slot]);
        }
    }
}

// A register tile of output rows shares its activation loads. Each row
// retains its own stream partials and uses the scalar walk's fold order.
template <int Lane, int Tile, int Streams, class Active, class Activation, class Weight, class Reduce, class Store>
FTT_DEVICE_INLINE void hoisted_projection(dim_t thread, dim_t threads, dim_t count, dim_t groups, Active active,
                                          Activation activation, Weight weight, Reduce reduce, Store store) {
    for (dim_t base = thread; base < count; base += threads * Tile) {
        const dim_t lane = base % Lane;
        dim_t rows[Tile];
        bool live[Tile];
        FTT_UNROLL
        for (int i = 0; i < Tile; ++i) {
            const dim_t payload = base + i * threads;
            rows[i] = payload / Lane;
            live[i] = payload < count && active(rows[i]);
        }
        float partial[Tile][Streams]{};
        for (dim_t group = 0; group < groups; group += Streams) {
            float input[Streams];
            FTT_UNROLL
            for (int k = 0; k < Streams; ++k)
                input[k] = activation((group + k) * Lane + lane);
            FTT_UNROLL
            for (int i = 0; i < Tile; ++i) {
                if (!live[i]) continue;
                FTT_UNROLL
                for (int k = 0; k < Streams; ++k)
                    partial[i][k] += weight(rows[i], (group + k) * Lane + lane) * input[k];
            }
        }
        FTT_UNROLL
        for (int i = 0; i < Tile; ++i) {
            if (!live[i]) continue;
            float sum = 0.0f;
            FTT_UNROLL
            for (int k = 0; k < Streams; ++k)
                sum += partial[i][k];
            sum = reduce(sum);
            if (lane == 0) store(rows[i], sum);
        }
    }
}

} // namespace ftt::kernels
