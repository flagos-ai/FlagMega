// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <ftt/ops/attention/platforms/canaan/k230/cache_detail.h>

namespace flagmega_k230_cpu {

namespace {

constexpr int64_t max_chunk_rows = 8;

// One chunk row seen through a private single-token scheduler view.
struct RowView {
    int32_t query[2] = {0, 1};
    int32_t sequence[1] = {0};
    int64_t slot[1] = {0};
    CacheView view;

    RowView(const CacheView & state, int64_t position) :
        view{state.kv_caches, query, sequence, slot, state.block_table} {
        require(position >= 0 && position <= INT32_MAX, "K230 CPU row position exceeds the scalar ABI");
        sequence[0] = int32_t(position);
        slot[0] = position;
    }
    RowView(const RowView &) = delete;
    RowView & operator=(const RowView &) = delete;
};

// Check all chunk rows before the first row reads or writes the cache.
void validate_rows(const CacheView & state, const CacheConfig & config, int64_t base, int64_t rows) {
    require(rows > 0 && rows <= max_chunk_rows, "K230 CPU chunk row count is unsupported");
    require(base >= 0 && base <= capacity(config) - rows, "K230 CPU chunk rows exceed cache capacity");
    validate_state(state, config, base + rows);
}

} // namespace

} // namespace flagmega_k230_cpu
