// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <ftt/ops/attention/platforms/canaan/k230/cache.h>
#include <cstddef>
#include <memory>

namespace flagmega_k230_cpu {

class AttentionRows;

class Attention {
public:
    static constexpr size_t workspace_alignment = 64;
    Attention(CacheConfig config, int64_t query_heads, float scale, int64_t rows = 1);
    ~Attention();
    Attention(const Attention &) = delete;
    Attention & operator=(const Attention &) = delete;

    size_t workspace_bytes() const;
    size_t staging_bytes() const;
    size_t metadata_bytes() const;
    int64_t padded_kv_length(const CacheView & state) const;
    void ensure_rows(int64_t rows, int64_t query_heads);
    const AttentionRows & rows_for(int64_t rows) const;

    void run(const float * query, const CacheView & state, int32_t layer_id, float * output,
             void * workspace, size_t workspace_size);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Multi-row entry for the verify-N graph. Row r matches Attention::run at position base + r.
void attention_rows_f32(Attention & attention, const float * query, int64_t rows, int64_t query_heads,
                        const CacheView & state, const CacheConfig & config, int32_t layer_id,
                        float * output, void * workspace, size_t workspace_size);

} // namespace flagmega_k230_cpu
