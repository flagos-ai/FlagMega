// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ftt/ops/matmul/matmul_partition.h>

namespace ftt::kernels {

struct gated_projection {
    float gate = 0.0f, up = 0.0f;

    FTT_DEVICE_INLINE gated_projection &operator+=(gated_projection other) {
        gate += other.gate;
        up += other.up;
        return *this;
    }
};

template <bool Round, class Out>
FTT_DEVICE_INLINE auto finish_gated_projection(const Out *result, gated_projection sum) {
    const float gate = to_float(store_as(result, sum.gate));
    const float up = to_float(store_as(result, sum.up));
    float activated = gate * sigmoid(gate);
    if constexpr (Round) activated = to_float(store_as(result, activated));
    return store_as(result, activated * up);
}

template <int Lane, int Streams, int Batch, bool Batched, class Active, class Accumulate, class Reduce, class Store>
FTT_DEVICE_INLINE void packed_gated_projection(dim_t thread, dim_t threads, dim_t count, dim_t groups, Active active,
                                               Accumulate accumulate, Reduce reduce, Store store) {
    const dim_t in_lane = thread % Lane;
    if constexpr (Batched) {
        const dim_t steps = (count + threads - 1) / threads;
        for (dim_t step = 0; step < steps; step += Batch) {
            dim_t rows[Batch];
            bool live[Batch]{};
            for (int i = 0; i < Batch; ++i) {
                const dim_t payload = thread + (step + i) * threads;
                rows[i] = payload / Lane;
                live[i] = payload < count && active(rows[i]);
            }
            float sums[2 * Batch]{};
            for (int i = 0; i < Batch; ++i) {
                if (!live[i]) continue;
                const auto sum = stream_projection<Streams, gated_projection, true>(
                    groups,
                    [&](dim_t group, gated_projection &value) { accumulate(rows[i], group * Lane + in_lane, value); });
                sums[2 * i] = sum.gate;
                sums[2 * i + 1] = sum.up;
            }
            reduce(sums);
            if (in_lane == 0) {
                for (int i = 0; i < Batch; ++i)
                    if (live[i]) store(rows[i], gated_projection{sums[2 * i], sums[2 * i + 1]});
            }
        }
    } else {
        for (dim_t payload = thread; payload < count; payload += threads) {
            const dim_t row = payload / Lane;
            if (!active(row)) continue;
            const dim_t lane = payload % Lane;
            auto sum = stream_projection<Streams, gated_projection, true>(
                groups, [&](dim_t group, gated_projection &value) { accumulate(row, group * Lane + lane, value); });
            reduce(sum);
            if (lane == 0) store(row, sum);
        }
    }
}

// Each lane reuses one activation run across the entire register tile and
// issues the packed weight loads before entering the dot-product chains.
template <int Lane, int Chunk, int KSlice, int Tile, int Depth, class Active, class Activation, class Load,
          class Reduce, class Store>
FTT_DEVICE_INLINE void tile_gated_projection(dim_t thread, dim_t threads, dim_t items, dim_t groups, Active active,
                                             Activation activation, Load load, Reduce reduce, Store store) {
    for (dim_t item = thread; item < items; item += threads * Tile) {
        const dim_t slice = item % KSlice;
        const dim_t lane = (item / KSlice * Chunk) % Lane;
        dim_t rows[Tile];
        bool live[Tile];
        FTT_UNROLL
        for (int i = 0; i < Tile; ++i) {
            const dim_t slot = item + i * threads;
            rows[i] = (slot / KSlice * Chunk) / Lane;
            live[i] = slot < items && active(rows[i]);
        }
        gated_projection partial[Tile]{};
        for (dim_t base = 0; base < groups / KSlice; base += Depth) {
            using run = decltype(activation(0));
            run source[Depth], weights[Tile][Depth][2];
            FTT_UNROLL
            for (int k = 0; k < Depth; ++k)
                source[k] = activation(((base + k) * KSlice + slice) * Lane + lane);
            FTT_UNROLL
            for (int i = 0; i < Tile; ++i)
                FTT_UNROLL
            for (int k = 0; k < Depth; ++k)
                load(rows[i], ((base + k) * KSlice + slice) * Lane + lane, weights[i][k]);
            FTT_UNROLL
            for (int i = 0; i < Tile; ++i) {
                gated_projection sums;
                FTT_UNROLL
                for (int k = 0; k < Depth; ++k) {
                    sums.gate = dot_run(weights[i][k][0], source[k], sums.gate);
                    sums.up = dot_run(weights[i][k][1], source[k], sums.up);
                }
                partial[i] += sums;
            }
        }
        FTT_UNROLL
        for (int i = 0; i < Tile; ++i) {
            auto sum = partial[i];
            reduce(sum);
            if (live[i] && lane == 0 && slice == 0) store(rows[i], sum);
        }
    }
}

} // namespace ftt::kernels
