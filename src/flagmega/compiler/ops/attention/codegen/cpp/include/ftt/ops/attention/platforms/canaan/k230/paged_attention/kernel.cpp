// Copyright 2026 FlagOS Contributors
// Portions Copyright (c) 2023-2026 The ggml authors
// SPDX-License-Identifier: MIT
// Numerical source: ggml CPU ops.cpp and vec.h (MIT, ggml authors).
#include <ftt/ops/attention/platforms/canaan/k230/paged_attention/kernel.h>
#include <ftt/ops/attention/platforms/canaan/k230/paged_attention/rows.h>
#include <flagmega/platforms/canaan/k230/validation.h>
#include <ftt/ops/attention/platforms/canaan/k230/cache_detail.h>
#include <algorithm>
#include <cmath>
#include <memory>

namespace flagmega_k230_cpu {

struct Attention::Impl {
    CacheConfig config;
    int64_t query_heads;
    float scale_value = 0.0f;
    std::unique_ptr<AttentionRows> rows;
    int64_t rows_max = 0;

    Impl(CacheConfig cfg, int64_t heads, float scale, int64_t compiled_rows)
        : config(cfg), query_heads(heads), scale_value(scale) {
        require(compiled_rows >= 1, "K230 CPU attention requires at least one row");
        rows = std::make_unique<AttentionRows>(config, query_heads, scale, compiled_rows);
        rows_max = compiled_rows;
    }
};

Attention::Attention(CacheConfig config, int64_t query_heads, float scale, int64_t rows)
    : impl_(new Impl(config, query_heads, scale, rows)) {}
Attention::~Attention() = default;

void Attention::ensure_rows(int64_t rows, int64_t query_heads) {
    require(query_heads == impl_->query_heads, "K230 multi-row attention head count mismatch");
    if (!impl_->rows || impl_->rows_max < rows) {
        impl_->rows = std::make_unique<AttentionRows>(impl_->config, impl_->query_heads,
                                                      impl_->scale_value, rows);
        impl_->rows_max = rows;
    }
}

const AttentionRows & Attention::rows_for(int64_t rows) const {
    require(impl_->rows && impl_->rows_max >= rows, "K230 multi-row attention kernel missing");
    return *impl_->rows;
}

size_t Attention::workspace_bytes() const {
    return impl_->rows ? impl_->rows->workspace_bytes() : 0;
}
size_t Attention::staging_bytes() const { return 0; }
size_t Attention::metadata_bytes() const {
    return sizeof(Impl) + sizeof(Attention) + (impl_->rows ? sizeof(AttentionRows) : 0);
}

int64_t Attention::padded_kv_length(const CacheView & state) const {
    const int64_t length = effective_length(state, impl_->config);
    return std::min(capacity(impl_->config), ((length + 255) / 256) * 256);
}

void Attention::run(const float * query, const CacheView & state, int32_t layer_id, float * output,
                    void * workspace, size_t workspace_size) {
    impl_->rows->run(query, state, layer_id, 1, output, workspace, workspace_size,
#if FTT_K230_ATTENTION_FAST
                     AttentionRows::Kernel::fast);
#else
                     AttentionRows::Kernel::library);
#endif
}

void attention_rows_f32(Attention & attention, const float * query, int64_t rows, int64_t query_heads,
                        const CacheView & state, const CacheConfig & config, int32_t layer_id,
                        float * output, void * workspace, size_t workspace_size) {
    (void) config;
    require(rows >= 1, "K230 multi-row attention needs at least one row");
    if (rows == 1) {
        attention.run(query, state, layer_id, output, workspace, workspace_size);
        return;
    }
    attention.ensure_rows(rows, query_heads);
    const AttentionRows & kernel = attention.rows_for(rows);
    require(workspace_size >= kernel.workspace_bytes(), "K230 multi-row attention workspace too small");
    kernel.run(query, state, layer_id, rows, output, workspace, workspace_size,
               AttentionRows::Kernel::library);
}

} // namespace flagmega_k230_cpu
