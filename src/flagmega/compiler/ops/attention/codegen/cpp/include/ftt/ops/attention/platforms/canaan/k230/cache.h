// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

namespace flagmega_k230_cpu {

struct CacheConfig {
    int64_t num_layers;
    int64_t num_kv_heads;
    int64_t head_dim;
    int64_t block_size;
    int64_t num_blocks;
};

struct CacheView {
    uint16_t * kv_caches;
    int32_t * query_start_loc;
    int32_t * seq_lens;
    int64_t * slot_mapping;
    int32_t * block_table;
};

} // namespace flagmega_k230_cpu
