/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <stdint.h>

namespace ftt::hexagon {

// Scratch retained by the legacy HMX product epilogue.
struct row_stats_board {
    const float *source;
    long long rows, columns;
};
inline row_stats_board g_row_stats_board;
constexpr int64_t stream_rows_max = 8192;
alignas(128) inline float g_row_stats[stream_rows_max];

// Single-row Decode norm_apply -> projection int16_block32 activation cache:
// norm_apply (rows == 1) publishes its output pointer and clears ready; the first
// downstream projection (e.g. in_proj_qkv, q.packed, shared_gate_up) populates
// codes/scales/sums once and subsequent sibling projections (in_proj_z, in_proj_a/b,
// k.packed, v.packed, routed_experts) reuse them bit-identically with zero extra barriers.
struct norm_i16_act_cache {
    const float *source;
    int64_t k;
    bool ready;
    alignas(128) int16_t codes[8192];
    alignas(128) float scales[8192 / 32];
    alignas(128) float sums[8192 / 32];
    alignas(128) int32_t bias16[8192 / 16];
};
inline norm_i16_act_cache g_norm_i16_act;

inline void norm_i16_act_publish(const float *ptr, int64_t n) {
    g_norm_i16_act.source = (n > 0 && n <= 8192 && (n % 64) == 0) ? ptr : nullptr;
    g_norm_i16_act.k = n;
    g_norm_i16_act.ready = false;
}

inline void norm_i16_act_invalidate() {
    g_norm_i16_act.source = nullptr;
    g_norm_i16_act.ready = false;
}

} // namespace ftt::hexagon
