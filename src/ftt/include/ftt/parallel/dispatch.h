/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "context.h"
#include "../std_containers.h"

namespace ftt {
// The portable policy maps independent work across caller-provided teams and
// lanes. Specialized policies supply hardware collective operations.
template <class Arch> struct parallel_policy {
    template <class T>
    FTT_HOST_DEVICE static constexpr T reduce_sum(const exec_context<Arch> &ctx, T value) noexcept {
        detail::require(ctx.lane_count == 1);
        return value;
    }
    template <class T>
    FTT_HOST_DEVICE static constexpr T reduce_max(const exec_context<Arch> &ctx, T value) noexcept {
        detail::require(ctx.lane_count == 1);
        return value;
    }
    FTT_HOST_DEVICE static constexpr void barrier(const exec_context<Arch> &ctx) noexcept {
        detail::require(ctx.lane_count == 1);
    }
};

template <class Arch, class F>
FTT_HOST_DEVICE constexpr void parallel_for_1d(const exec_context<Arch> &ctx, dim_t count, F &&body) {
    detail::require(ctx.team_id >= 0 && ctx.team_id < ctx.team_size &&
                    ctx.lane_id >= 0 && ctx.lane_id < ctx.lane_count && count >= 0);
    const auto workers = ctx.team_size * ctx.lane_count;
    for (dim_t i = ctx.team_id * ctx.lane_count + ctx.lane_id; i < count;) {
        body(i);
        if (workers >= count - i) {
            break;
        }
        i += workers;
    }
}

template <class Arch, class F>
FTT_HOST_DEVICE constexpr void parallel_for_2d(const exec_context<Arch> &ctx, dim_t rows, dim_t cols, F &&body) {
    detail::require(rows >= 0 && cols >= 0);
    parallel_for_1d(ctx, rows * cols, [&](dim_t i) { body(i / cols, i % cols); });
}
template <class Arch, class T>
FTT_HOST_DEVICE constexpr T warp_reduce_sum(const exec_context<Arch> &ctx, T value) noexcept {
    return parallel_policy<Arch>::reduce_sum(ctx, value);
}
template <class Arch, class T>
FTT_HOST_DEVICE constexpr T warp_reduce_max(const exec_context<Arch> &ctx, T value) noexcept {
    return parallel_policy<Arch>::reduce_max(ctx, value);
}
template <class Arch>
FTT_HOST_DEVICE constexpr void block_barrier(const exec_context<Arch> &ctx) noexcept {
    parallel_policy<Arch>::barrier(ctx);
}
} // namespace ftt
