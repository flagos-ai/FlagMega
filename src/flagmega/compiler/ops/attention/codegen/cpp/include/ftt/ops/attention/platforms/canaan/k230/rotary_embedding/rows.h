// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <ftt/ops/attention/platforms/canaan/k230/rotary_embedding/kernel.h>
#include <ftt/ops/attention/platforms/canaan/k230/cache_rows.h>

namespace flagmega_k230_cpu {

namespace {

// Row i uses position seq_lens[0] + i; cosine and sine are [rows, 1, head_dim].
void rotary_rows_f32(const CacheView & state, const CacheConfig & config, float theta, int64_t rows,
                     float * cosine, float * sine) {
    require(state.seq_lens && cosine && sine, "K230 CPU missing rotary row input/output");
    const int64_t base = state.seq_lens[0];
    validate_rows(state, config, base, rows);
    for (int64_t row = 0; row < rows; ++row) {
        RowView current(state, base + row);
        rotary_f32(current.view, config, theta, cosine + row * config.head_dim, sine + row * config.head_dim);
    }
}

} // namespace

} // namespace flagmega_k230_cpu
