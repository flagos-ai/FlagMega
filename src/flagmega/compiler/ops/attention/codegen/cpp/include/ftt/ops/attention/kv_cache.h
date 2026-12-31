/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/parallel/dispatch.h>
#include <ftt/tensor_ops.h>

namespace ftt::kernels {
template <class PageTable>
FTT_HOST_DEVICE constexpr dim_t paged_slot(const PageTable &pages, dim_t page_size, dim_t sequence,
                                            dim_t position) noexcept {
    ftt::detail::require(position >= 0 && page_size > 0 &&
                         sequence >= 0 && sequence < pages.extent(0) && position / page_size < pages.extent(1));
    const dim_t page = pages(sequence, position / page_size);
    ftt::detail::require(page >= 0);
    return page * page_size + position % page_size;
}

// Tokens map to distinct physical slots. A negative slot masks a token.
// Cache shape is [pages, page_size, ...] and tokens are [tokens, ...].
template <class Arch, class Tokens, class Slots, class Cache>
FTT_HOST_DEVICE void kv_cache_update(const exec_context<Arch> &ctx, const Tokens &tokens, const Slots &slots,
                                     Cache &&cache) {
    ftt::detail::require(cache.extent(1) > 0 && tokens.extent(0) == slots.extent(0));
    parallel_for_1d(ctx, tokens.extent(0), [&](dim_t token) {
        const dim_t slot = slots(token);
        if (slot >= 0) {
            const auto page = slot / cache.extent(1);
            ftt::detail::require(page < cache.extent(0));
            tcopy<Arch>(tokens.row(token), cache.view(make_dims(page, slot % cache.extent(1))));
        }
    });
}
template <class Arch, class K, class V, class Slots, class KC, class VC>
FTT_HOST_DEVICE void kv_cache_update(const exec_context<Arch> &ctx, const K &keys, const V &values,
                                     const Slots &slots, KC &&key_cache, VC &&value_cache) {
    kv_cache_update(ctx, keys, slots, key_cache);
    kv_cache_update(ctx, values, slots, value_cache);
}
} // namespace ftt::kernels
