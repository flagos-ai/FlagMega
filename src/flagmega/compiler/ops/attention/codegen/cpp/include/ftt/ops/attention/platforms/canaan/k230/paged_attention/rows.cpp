// Copyright 2026 FlagOS Contributors
// Portions Copyright (c) 2023-2026 The ggml authors
// SPDX-License-Identifier: MIT
// Numerical source: ggml CPU ops.cpp (flash_attn_ext f16 one_chunk, reduce_partials) and vec.h/vec.cpp (MIT, ggml authors).
#include <ftt/ops/attention/platforms/canaan/k230/paged_attention/rows.h>
#include <flagmega/platforms/canaan/k230/validation.h>
#include <ftt/ops/attention/platforms/canaan/k230/cache_detail.h>
#include <ftt/arch/canaan/arch_types.h>
#include <ftt/dtype.h>
#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__riscv_vector) && defined(__riscv_zvfh)
#include <ftt/ops/attention/platforms/riscv64/rvv/paged_attention_blocks.h>
#include <ftt/arch/riscv64/primitive_ops.h>
#include <riscv_vector.h>
#if FTT_K230_VECTOR_EXPF && !defined(FTT_RVV_VECTOR_EXPF)
#define FTT_RVV_VECTOR_EXPF 1
#endif
#if FTT_RVV_VECTOR_EXPF
#include <ftt/arch/riscv64/primitive_ops_math.h>
#endif
#include <ftt/arch/riscv64/vector.h>
#endif

#if FTT_K230_ROWS_PROFILE
#include <chrono>
uint64_t ftt_k230_rows_profile[4];
static inline uint64_t ftt_rows_now() {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}
#define FTT_ROWS_MARK(slot) do { const uint64_t t_ = ftt_rows_now(); ftt_k230_rows_profile[slot] += t_ - mark_; mark_ = t_; } while (0)
#define FTT_ROWS_BEGIN() uint64_t mark_ = ftt_rows_now()
#else
#define FTT_ROWS_MARK(slot) do {} while (0)
#define FTT_ROWS_BEGIN() do {} while (0)
#endif

namespace flagmega_k230_cpu {

namespace {

#if defined(__riscv_vector) && defined(__riscv_zvfh)
using ftt::ops::attention::rvv::accumulate_block;
using ftt::ops::attention::rvv::dot_block;
using ftt::ops::attention::rvv::finish_head;
using ftt::ops::attention::rvv::rounded;

constexpr int64_t rvv_head_dim = ftt::ops::attention::rvv::paged_attention_head_dim;
constexpr int64_t max_pairs_per_block = ftt::ops::attention::rvv::paged_attention_max_pairs_per_block;
constexpr int64_t max_total_pairs = ftt::ops::attention::rvv::paged_attention_max_total_pairs;
#endif

// Start loading the cache lines of [row, row + bytes) without waiting for them.
inline void touch_lines(const void * row, int64_t bytes) {
#if FTT_K230_ROWS_TOUCH && defined(__riscv)
    const char * p = static_cast<const char *>(row);
    for (int64_t i = 0; i < bytes; i += 64) { __asm__ volatile("lw x0, 0(%0)" : : "r"(p + i) : "memory"); }
#else
    (void) row;
    (void) bytes;
#endif
}

int64_t padded_length(const CacheConfig & config, int64_t length) {
    return std::min(capacity(config), ((length + 255) / 256) * 256);
}

inline float round_scalar(float value) {
    return value;
}

} // namespace

AttentionRows::AttentionRows(CacheConfig config, int64_t query_heads, float scale, int64_t max_rows)
    : config_(config), query_heads_(query_heads), max_rows_(max_rows), capacity_(capacity(config)), scale_(scale) {
    require(config.head_dim > 0 && query_heads > 0 && query_heads <= INT32_MAX && query_heads % config.num_kv_heads == 0
            && max_rows > 0 && max_rows <= capacity_
            && std::isfinite(scale) && scale > 0.0f,
            "K230 CPU invalid multi-row attention configuration");
    const size_t hd = size_t(config.head_dim);
    const size_t pairs = product(size_t(query_heads), size_t(max_rows));
    const size_t cap = size_t(capacity_);
    size_t offset = 0;
    const auto take = [&](size_t bytes) { const size_t at = offset; offset = aligned(offset + bytes); return at; };
    queries_ = take(product(product(size_t(max_rows), size_t(query_heads)), hd * sizeof(uint16_t)));
    accumulators_ = take(product(pairs, hd * sizeof(uint16_t)));
    widened_ = take(product(size_t(query_heads), hd * sizeof(float)));
    scalars_ = take(product(pairs, 2 * sizeof(float) + sizeof(int64_t)));
    scores_ = take(product(product(pairs, cap), sizeof(float) + 2 * sizeof(uint16_t) + 1));
    rows_ = take(product(cap, 2 * sizeof(void *)));
    total_ = offset;
}

void AttentionRows::run(const float * query, const CacheView & state, int32_t layer_id, int64_t rows, float * output,
                        void * workspace, size_t workspace_size, Kernel kernel) const {
    require(query && output && workspace && workspace_size >= total_
            && reinterpret_cast<uintptr_t>(workspace) % workspace_alignment == 0,
            "K230 CPU multi-row attention workspace or input/output is invalid");
    require(layer_id >= 0 && layer_id < config_.num_layers, "K230 CPU attention layer is out of bounds");
    require(rows > 0 && rows <= max_rows_, "K230 CPU multi-row attention row count is invalid");
    require(state.slot_mapping && state.query_start_loc && state.seq_lens && state.kv_caches && state.block_table,
            "K230 CPU missing scheduler field");
    const int64_t base = state.slot_mapping[0];
    require(base >= 0 && base <= capacity_ - rows && state.query_start_loc[0] == 0 && state.query_start_loc[1] == rows
            && (state.seq_lens[0] == base || state.seq_lens[0] == base + rows),
            "K230 CPU multi-row attention scheduler is inconsistent");
    validate_state(state, config_, base + rows);
    auto * bytes = static_cast<uint8_t *>(workspace);
#if defined(__riscv_vector) && defined(__riscv_zvfh)
    if (config_.head_dim == rvv_head_dim) {
        if (kernel == Kernel::library || query_heads_ * rows > max_total_pairs) {
            run_library(query, state, layer_id, base, rows, output, bytes);
        } else {
            run_fast(query, state, layer_id, base, rows, output, bytes);
        }
        return;
    }
#else
    (void) kernel;
#endif
    run_scalar(query, state, layer_id, base, rows, output, bytes);
}

void AttentionRows::run_scalar(const float * query, const CacheView & state, int32_t layer_id, int64_t base, int64_t rows,
                               float * output, uint8_t * workspace) const {
    const int64_t hd = config_.head_dim;
    const int64_t heads = query_heads_, group = heads / config_.num_kv_heads;
    auto * q16 = reinterpret_cast<uint16_t *>(workspace + queries_);
    auto * acc = reinterpret_cast<uint16_t *>(workspace + accumulators_);
    for (int64_t row = 0; row < rows; ++row) {
        const int64_t length = base + row + 1;
        const bool split = padded_length(config_, length) >= 512;
        for (int64_t head = 0; head < heads; ++head) {
            const int64_t kv_head = head / group;
            const float * q_in = query + (row * heads + head) * hd;
            for (int64_t d = 0; d < hd; ++d) { q16[d] = ftt::f32_to_f16(q_in[d]); }
            std::memset(acc, 0, size_t(hd) * sizeof(uint16_t));
            float sum = 0.0f;
            float maximum = -INFINITY;
            for (int64_t position = 0; position < length; ++position) {
                const uint16_t * key = state.kv_caches + cache_row(state, config_, layer_id, 0, position) + kv_head * hd;
                const uint16_t * value = state.kv_caches + cache_row(state, config_, layer_id, 1, position) + kv_head * hd;
                double dot = 0.0;
                for (int64_t d = 0; d < hd; ++d) {
                    dot += double(ftt::f16_to_f32(key[d])) * double(ftt::f16_to_f32(q16[d]));
                }
                const float s = round_scalar((float(dot) + 0.0f) * scale_) + 0.0f;
                const float previous = maximum;
                float ms = 1.0f;
                float vs = 1.0f;
                if (s > maximum) {
                    maximum = s;
                    ms = std::exp(previous - maximum);
                    for (int64_t d = 0; d < hd; ++d) {
                        acc[d] = ftt::f32_to_f16(ftt::f16_to_f32(acc[d]) * ms);
                    }
                } else {
                    vs = std::exp(s - maximum);
                }
                for (int64_t d = 0; d < hd; ++d) {
                    acc[d] = ftt::f32_to_f16(ftt::f16_to_f32(acc[d]) + ftt::f16_to_f32(value[d]) * vs);
                }
                sum = std::fma(ms, sum, vs);
            }
            float * dst = output + (row * heads + head) * hd;
            const float inv = (sum == 0.0f || std::isnan(sum)) ? 0.0f : (1.0f / sum);
            if (split && sum > 0.0f) {
                const float scale_out = std::exp(maximum - maximum) * inv;
                for (int64_t d = 0; d < hd; ++d) { dst[d] = ftt::f16_to_f32(acc[d]) * scale_out; }
            } else {
                for (int64_t d = 0; d < hd; ++d) { dst[d] = ftt::f16_to_f32(acc[d]) * inv; }
            }
        }
    }
}

#if defined(__riscv_vector) && defined(__riscv_zvfh)

// Same per-head sequence as the one_chunk online-softmax kernel, operating directly on cache rows.
void AttentionRows::run_library(const float * query, const CacheView & state, int32_t layer_id, int64_t base, int64_t rows,
                                float * output, uint8_t * workspace) const {
    constexpr int64_t head_dim = rvv_head_dim;
    const int64_t heads = query_heads_, group = heads / config_.num_kv_heads;
    auto * q16 = reinterpret_cast<uint16_t *>(workspace + queries_);
    auto * acc = reinterpret_cast<_Float16 *>(workspace + accumulators_);
    for (int64_t row = 0; row < rows; ++row) {
        const int64_t length = base + row + 1;
        const bool split = padded_length(config_, length) >= 512;
        for (int64_t head = 0; head < heads; ++head) {
            const int64_t kv_head = head / group;
            ftt::riscv64::narrow_f16_row_rvv(query + (row * heads + head) * head_dim, q16, head_dim);
            std::memset(acc, 0, head_dim * sizeof(uint16_t));
            float sum = 0.0f;
            float maximum = -INFINITY;
            for (int64_t position = 0; position < length; ++position) {
                const uint16_t * key = state.kv_caches + cache_row(state, config_, layer_id, 0, position) + kv_head * head_dim;
                const uint16_t * value = state.kv_caches + cache_row(state, config_, layer_id, 1, position) + kv_head * head_dim;
#if FTT_K230_KV_PREFETCH
                if (position + 1 < length) {
                    const uint16_t * nk = state.kv_caches
                        + cache_row(state, config_, layer_id, 0, position + 1) + kv_head * head_dim;
                    const uint16_t * nv = state.kv_caches
                        + cache_row(state, config_, layer_id, 1, position + 1) + kv_head * head_dim;
                    for (int64_t off = 0; off < head_dim * 2; off += 64) {
                        __builtin_prefetch(reinterpret_cast<const char *>(nk) + off, 0, 3);
                        __builtin_prefetch(reinterpret_cast<const char *>(nv) + off, 0, 3);
                    }
                }
#endif
                const float dot = ftt::riscv64::widening_dot_f16(reinterpret_cast<const _Float16 *>(key),
                                                                 reinterpret_cast<const _Float16 *>(q16),
                                                                 int(head_dim));
                const float s = rounded((dot + 0.0f) * scale_) + 0.0f;
                const float previous = maximum;
                float ms = 1.0f;
                float vs = 1.0f;
                if (s > maximum) {
                    maximum = s;
                    ms = expf(previous - maximum);
                    ftt::riscv64::scale_f16_rvv(acc, ms, head_dim);
                } else {
                    vs = expf(s - maximum);
                }
                ftt::riscv64::mad_f16_rvv(acc, reinterpret_cast<const _Float16 *>(value), vs, head_dim);
                sum = __builtin_fmaf(ms, sum, vs);
            }
            finish_head(acc, maximum, sum, split,
                        output + (row * heads + head) * head_dim);
        }
    }
}

void AttentionRows::run_fast(const float * query, const CacheView & state, int32_t layer_id, int64_t base, int64_t rows,
                             float * output, uint8_t * workspace) const {
    constexpr int64_t head_dim = rvv_head_dim;
    const int64_t heads = query_heads_, kv = config_.num_kv_heads, group = heads / kv, pairs = group * rows;
    const int64_t total = kv * pairs, end = base + rows;
    const size_t cap = size_t(capacity_);
    auto * q16 = reinterpret_cast<_Float16 *>(workspace + queries_);
    auto * acc = reinterpret_cast<_Float16 *>(workspace + accumulators_);
    auto * sums = reinterpret_cast<float *>(workspace + scalars_);
    auto * maxima = sums + total;
    auto * limits = reinterpret_cast<int64_t *>(maxima + total);
    auto * scores = reinterpret_cast<float *>(workspace + scores_);
    auto * vs16 = reinterpret_cast<_Float16 *>(scores + total * cap);
    auto * ms16 = vs16 + total * cap;
    auto * events = reinterpret_cast<uint8_t *>(ms16 + total * cap);
    auto ** keys = reinterpret_cast<const uint16_t **>(workspace + rows_);
    auto ** values = keys + cap;
    const _Float16 * qrows[max_total_pairs];
    _Float16 * accs[max_total_pairs];
    const _Float16 * vsp[max_total_pairs];
    const _Float16 * msp[max_total_pairs];
    const uint8_t * evp[max_total_pairs];

    FTT_ROWS_BEGIN();
    ftt::riscv64::narrow_f16_row_rvv(query, reinterpret_cast<uint16_t *>(q16), rows * heads * head_dim);
    for (int64_t position = 0; position < end; ++position) {
        keys[position] = state.kv_caches + cache_row(state, config_, layer_id, 0, position);
        values[position] = state.kv_caches + cache_row(state, config_, layer_id, 1, position);
    }
    for (int64_t h = 0; h < kv; ++h) {
        for (int64_t j = 0; j < pairs; ++j) {
            const int64_t J = h * pairs + j, row = j / group, head = h * group + j % group;
            qrows[J] = q16 + (row * heads + head) * head_dim;
            limits[J] = base + row + 1;
            accs[J] = acc + J * head_dim;
        }
    }
    const int64_t row_bytes = kv * head_dim * int64_t(sizeof(uint16_t));

    // Phase A: scores for all positions, position blocks over all KV heads.
    const int64_t step = pairs >= 4 ? 3 : 5;
    const int64_t block = step * (pairs >= 4 ? 3 : 2);
    for (int64_t i = 0; i < std::min(block, end); ++i) { touch_lines(keys[i], row_bytes); }
    for (int64_t p0 = 0; p0 < end; p0 += block) {
        const int64_t pb = std::min(block, end - p0);
        const int64_t n0 = p0 + block, n1 = std::min(p0 + 2 * block, end);
        for (int64_t h = 0; h < kv; ++h) {
            for (int64_t i = n0; i < n1; ++i) { touch_lines(keys[i] + h * head_dim, head_dim * int64_t(sizeof(uint16_t))); }
            const _Float16 * krows[8];
            for (int64_t s0 = 0; s0 < pb; s0 += step) {
                const int64_t sb = std::min(step, pb - s0);
                for (int64_t i = 0; i < sb; ++i) {
                    krows[i] = reinterpret_cast<const _Float16 *>(keys[p0 + s0 + i] + h * head_dim);
                }
                for (int64_t j0 = 0; j0 < pairs;) {
                    const int64_t qb = pairs - j0 >= 4 ? 4 : pairs - j0 >= 2 ? 2 : 1;
                    dot_block(sb, qb, krows, qrows + h * pairs + j0, scale_, scores + (h * pairs + j0) * cap + p0 + s0, cap);
                    j0 += qb;
                }
            }
        }
    }
    FTT_ROWS_MARK(0);
    // Phase B: online-softmax control flow of one_chunk; expf arguments first, then libm expf.
    for (int64_t J = 0; J < total; ++J) {
        float * argument = scores + J * cap;
        uint8_t * event = events + J * cap;
        const int64_t limit = limits[J];
        float maximum = -INFINITY;
        for (int64_t p = 0; p < limit; ++p) {
            const float s = argument[p];
            const float previous = maximum;
            if (s > maximum) {
                maximum = s;
                argument[p] = previous - maximum;
                event[p] = 1;
            } else {
                argument[p] = s - maximum;
                event[p] = 0;
            }
        }
        maxima[J] = maximum;
#if FTT_RVV_VECTOR_EXPF
        ftt::riscv64::expf_rows_rvv<ftt::canaan::k230_math_policy>(argument, argument, size_t(limit));
#else
        for (int64_t p = 0; p < limit; ++p) { argument[p] = expf(argument[p]); }
#endif
        float sum = 0.0f;
        _Float16 * vs = vs16 + J * cap;
        _Float16 * ms = ms16 + J * cap;
        for (int64_t p = 0; p < limit; ++p) {
            const float e = argument[p];
            if (event[p]) {
                ms[p] = _Float16(e);
                vs[p] = _Float16(1.0f);
                sum = __builtin_fmaf(e, sum, 1.0f);
            } else {
                vs[p] = _Float16(e);
                sum = __builtin_fmaf(1.0f, sum, e);
            }
        }
        sums[J] = sum;
        vsp[J] = vs;
        msp[J] = ms;
        evp[J] = event;
    }
    FTT_ROWS_MARK(1);
    // Phase C: f16 V accumulation, position blocks over all KV heads.
    std::memset(acc, 0, size_t(total * head_dim) * sizeof(_Float16));
    constexpr int64_t vblock = 8;
    for (int64_t i = 0; i < std::min(vblock, end); ++i) { touch_lines(values[i], row_bytes); }
    for (int64_t p0 = 0; p0 < end; p0 += vblock) {
        const int64_t p1 = std::min(p0 + vblock, end);
        const int64_t n0 = p0 + vblock, n1 = std::min(p0 + 2 * vblock, end);
        for (int64_t h = 0; h < kv; ++h) {
            for (int64_t i = n0; i < n1; ++i) { touch_lines(values[i] + h * head_dim, head_dim * int64_t(sizeof(uint16_t))); }
            for (int64_t chunk = 0; chunk < head_dim; chunk += 32) {
                for (int64_t j0 = 0; j0 < pairs; j0 += max_pairs_per_block) {
                    const int64_t n = std::min(max_pairs_per_block, pairs - j0), J0 = h * pairs + j0;
                    _Float16 * chunk_acc[max_pairs_per_block];
                    for (int64_t i = 0; i < n; ++i) { chunk_acc[i] = accs[J0 + i] + chunk; }
                    accumulate_block(n, values, size_t(h * head_dim + chunk), p0, p1, limits + J0,
                                     vsp + J0, msp + J0, evp + J0, chunk_acc);
                }
            }
        }
    }
    FTT_ROWS_MARK(2);
    for (int64_t J = 0; J < total; ++J) {
        const int64_t h = J / pairs, j = J % pairs, row = j / group, head = h * group + j % group;
        finish_head(accs[J], maxima[J], sums[J], padded_length(config_, limits[J]) >= 512,
                    output + (row * heads + head) * head_dim);
    }
    FTT_ROWS_MARK(3);
}

#endif // defined(__riscv_vector) && defined(__riscv_zvfh)

} // namespace flagmega_k230_cpu
