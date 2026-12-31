// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ftt/ftt.h>

namespace ftt::kernels {

struct norm_partial {
    float square = 0.0f, sum = 0.0f;
};

template <bool Mean, class Read>
FTT_DEVICE_INLINE norm_partial norm_gather(dim_t count, Read partial_at) {
    norm_partial sum;
    for (dim_t i = 0; i < count; ++i) {
        const norm_partial value = partial_at(i);
        sum.square += value.square;
        if constexpr (Mean) sum.sum += value.sum;
    }
    return sum;
}

template <bool Mean, class Active, class Read, class Reduce>
FTT_DEVICE_INLINE norm_partial norm_thread_partial(dim_t lane, dim_t lanes, dim_t capacity, Active active, Read read,
                                                   Reduce reduce) {
    norm_partial result;
    for (dim_t column = lane; column < capacity; column += lanes) {
        if (!active(column)) continue;
        const float value = read(column);
        result.square += value * value;
        if constexpr (Mean) result.sum += value;
    }
    result.square = reduce(result.square);
    if constexpr (Mean) result.sum = reduce(result.sum);
    return result;
}

// Use one scratch slot per warp. Keep the lane-0 partial in a register
// while combining the other warps in ascending order.
template <int WarpSize, bool Mean, class Sync, class Store>
FTT_DEVICE_INLINE void norm_cta_fold(dim_t thread, dim_t threads, norm_partial value, float *squares, float *sums,
                                     Sync sync, Store store) {
    if (thread % WarpSize == 0) {
        squares[thread / WarpSize] = value.square;
        if constexpr (Mean) sums[thread / WarpSize] = value.sum;
    }
    sync();
    if (thread == 0) {
        for (dim_t warp = 1; warp < threads / WarpSize; ++warp) {
            value.square += squares[warp];
            if constexpr (Mean) value.sum += sums[warp];
        }
        store(value);
    }
    sync();
}

template <bool Mean, dim_t Rows, dim_t Width, class Math, class Src, class Read, class RowActive, class Active,
          class Offset, class Result, class Store>
bool try_dense_norm_stats(const Src *source, Read read, RowActive row_active, Active active, Offset offset,
                          Result result_at, Store store) {
    if constexpr (!std::is_same_v<Src, float>) {
        return false;
    } else {
        static int dense = 0;
        static dim_t base, stride;
        static dim_t offsets[Rows][Mean ? 2 : 1];
        if (dense == 0) {
            base = offset(0, 0);
            stride = Rows > 1 ? offset(1, 0) - base : Width;
            bool ok = true;
            for (dim_t row = 0; ok && row < Rows; ++row) {
                ok = read(row) == source && row_active(row);
                for (dim_t column = 0; ok && column < Width; ++column)
                    ok = active(row, column) && offset(row, column) == base + row * stride + column;
                offsets[row][0] = result_at(row, 0);
                if constexpr (Mean) offsets[row][1] = result_at(row, 1);
            }
            dense = ok ? 1 : -1;
        }
        if (dense < 0) return false;
        Math::for_ranges(Rows, [&](dim_t first, dim_t last) {
            const auto fetch = [&](dim_t row) {
                if (row < last)
                    Math::prefetch_rows(source + base + row * stride, Width, stride, ftt::min<dim_t>(last - row, 8));
            };
            fetch(first);
            for (dim_t row = first; row < last; ++row) {
                if ((row - first) % 8 == 0) fetch(row + 8);
                const auto values = Math::template statistics<Mean>(source + base + row * stride, Width);
                store(offsets[row], values);
            }
        });
        return true;
    }
}

} // namespace ftt::kernels
