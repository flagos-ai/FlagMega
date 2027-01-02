// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <ftt/ops/attention/platforms/canaan/k230/cache.h>
#include <cstddef>
#include <cstdint>

namespace flagmega_k230_cpu {

// Exact multi-row form of Attention::run (profile ggml_cpu_f16_1t_v1, ggml CPU flash attention, 1 thread).
// Row r of query/output ([rows, query_heads, head_dim] F32) is at position base + r and sees cache positions
// [0, base + r]. Each row is bitwise equal to Attention::run with the private view slot = base + r,
// seq_lens = base + r or base + r + 1, query_start_loc = {0, 1}, including the padded-length split rule.
// Scheduler view: slot_mapping[0] = base, query_start_loc = {0, rows}, seq_lens[0] in {base, base + rows}.
// K/V are read in place from the paged cache; the cache and the view are not modified.
class AttentionRows {
public:
    enum class Kernel { library, fast };
    static constexpr size_t workspace_alignment = 64;
    AttentionRows(CacheConfig config, int64_t query_heads, float scale, int64_t max_rows);

    size_t workspace_bytes() const { return total_; }
    int64_t max_rows() const { return max_rows_; }
    void run(const float * query, const CacheView & state, int32_t layer_id, int64_t rows, float * output,
             void * workspace, size_t workspace_size, Kernel kernel = Kernel::fast) const;

private:
    void run_scalar(const float * query, const CacheView & state, int32_t layer_id, int64_t base, int64_t rows,
                    float * output, uint8_t * workspace) const;
#if defined(__riscv_vector) && defined(__riscv_zvfh)
    void run_library(const float * query, const CacheView & state, int32_t layer_id, int64_t base, int64_t rows,
                     float * output, uint8_t * workspace) const;
    void run_fast(const float * query, const CacheView & state, int32_t layer_id, int64_t base, int64_t rows,
                  float * output, uint8_t * workspace) const;
#endif

    CacheConfig config_;
    int64_t query_heads_, max_rows_, capacity_;
    float scale_;
    size_t queries_, accumulators_, widened_, scalars_, scores_, rows_, total_;
};

} // namespace flagmega_k230_cpu
