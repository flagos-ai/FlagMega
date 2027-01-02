// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <ftt/ops/attention/platforms/canaan/k230/cache.h>
#include <flagmega/platforms/canaan/k230/validation.h>

namespace flagmega_k230_cpu {

namespace {

int64_t capacity(const CacheConfig & config) {
    require(config.num_layers > 0 && config.num_kv_heads > 0 && config.head_dim > 0 && config.head_dim % 2 == 0
            && config.block_size > 0 && config.num_blocks > 0, "K230 CPU invalid cache configuration");
    const size_t count = product(size_t(config.block_size), size_t(config.num_blocks));
    require(count <= INT32_MAX && config.num_layers <= INT32_MAX && config.num_kv_heads <= INT32_MAX
            && config.head_dim <= INT32_MAX, "K230 CPU cache dimensions exceed the scalar ABI");
    product(product(product(product(count, size_t(config.num_layers)), 2), size_t(config.num_kv_heads)),
            product(size_t(config.head_dim), sizeof(uint16_t)));
    return int64_t(count);
}

void validate_state(const CacheView & state, const CacheConfig & config, int64_t length) {
    const int64_t limit = capacity(config);
    require(state.kv_caches && state.query_start_loc && state.seq_lens && state.slot_mapping && state.block_table,
            "K230 CPU missing cache field");
    require(length >= 0 && length <= limit && state.seq_lens[0] >= 0 && state.seq_lens[0] <= limit,
            "K230 CPU sequence length exceeds cache capacity");
    const int64_t active = (length + config.block_size - 1) / config.block_size;
    for (int64_t i = 0; i < config.num_blocks; ++i) {
        require(state.block_table[i] >= 0 && state.block_table[i] < config.num_blocks,
                "K230 CPU physical page is out of bounds");
        if (i < active) {
            for (int64_t j = 0; j < i; ++j) {
                require(state.block_table[j] != state.block_table[i], "K230 CPU active pages alias");
            }
        }
    }
}

size_t cache_row(const CacheView & state, const CacheConfig & config, int32_t layer, int kind, int64_t position) {
    const int64_t page = state.block_table[position / config.block_size];
    return size_t((((page * config.num_layers + layer) * 2 + kind) * config.block_size
                   + position % config.block_size) * config.num_kv_heads * config.head_dim);
}

int64_t effective_length(const CacheView & state, const CacheConfig & config) {
    require(state.slot_mapping && state.query_start_loc && state.seq_lens, "K230 CPU missing scheduler field");
    const int64_t base = state.slot_mapping[0];
    require(base >= 0 && base < capacity(config) && state.query_start_loc[0] == 0 && state.query_start_loc[1] == 1,
            "K230 CPU attention requires one logical query position");
    require(state.seq_lens[0] == base || state.seq_lens[0] == base + 1,
            "K230 CPU query position disagrees with sequence advancement");
    validate_state(state, config, base + 1);
    return base + 1;
}

} // namespace

} // namespace flagmega_k230_cpu
