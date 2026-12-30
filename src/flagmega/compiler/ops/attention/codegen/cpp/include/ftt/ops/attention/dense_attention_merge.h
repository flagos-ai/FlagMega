// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ftt/ftt.h>
#include <stdint.h>

namespace ftt::kernels {

template <dim_t Width, class Policy, class Result, class Sum, class Acc, class Offset, class Active>
bool try_dense_attention_merge(
    dim_t capacity, Result *result, const Sum *sum, const Acc *acc, Offset offset, Active active) {
    static int dense;
    static dim_t result_base, sum_base, acc_base;
    if (dense == 0) {
        bool ok = capacity % Width == 0;
        offset(0, result_base, sum_base, acc_base);
        for (dim_t i = 0; ok && i < capacity; ++i) {
            dim_t dst_at, sum_at, acc_at;
            offset(i, dst_at, sum_at, acc_at);
            ok = active(i) && dst_at == result_base + i && acc_at == acc_base + i && sum_at == sum_base + i / Width;
        }
        dense = ok ? 1 : -1;
    }
    if (dense < 0) return false;
    auto *dst = result + result_base;
    const auto *src = acc + acc_base;
    constexpr bool vector = Width % 32 == 0 && std::is_same_v<Result, float> && std::is_same_v<Acc, float>;
    const bool aligned = !((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src) | (Width * 4)) & 127);
    const bool non_temporal = aligned && capacity * 4 > 2 * 1024 * 1024;
    Policy::for_ranges(capacity / Width, [&](dim_t first, dim_t last) {
        const auto prefetch = [&](dim_t row) {
            if (row < last)
                Policy::prefetch(src + row * Width, uint64_t(ftt::min<dim_t>(last - row, 8) * Width) * sizeof(Acc));
        };
        prefetch(first);
        for (dim_t row = first; row < last; ++row) {
            if ((row - first) % 8 == 0) prefetch(row + 8);
            const float total = ftt::to_float(sum[sum_base + row]);
            if constexpr (vector) {
                Policy::template normalize<Width>(src + row * Width, dst + row * Width, total, aligned, non_temporal);
            } else {
                for (dim_t d = 0; d < Width; ++d) {
                    const dim_t i = row * Width + d;
                    dst[i] = ftt::store_as(dst, ftt::to_float(src[i]) / total);
                }
            }
        }
    });
    return true;
}

} // namespace ftt::kernels
