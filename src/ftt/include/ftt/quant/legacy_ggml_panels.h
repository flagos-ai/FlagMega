/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "codec.h"

namespace ftt::quant {
// Packed Q8_0 and Q6_K weight views retained for shared embedding tables
// supplied by older FastRPC programs.
inline float q8_0_panel_value(const unsigned char *base, int64_t k, int64_t row, int64_t feature) {
    const unsigned char *panel = base + (row / 32) * (k / 32 * 34) * 32;
    const int64_t block = feature / 32, lane = feature % 32, column = row % 32;
    const unsigned char *tiles = panel + (block / 2) * 2176;
    const signed char q = static_cast<signed char>(
        tiles[(block % 2) * 1024 + (lane / 2) * 64 + 2 * column + (lane % 2)]);
    return detail::read_f16(tiles + 2 * 1024 + (2 * column + block % 2) * 2) * static_cast<float>(q);
}

inline void q6_k_panel_row(const uint8_t *base, int64_t k, int64_t row, float *out) {
        const unsigned char *panel = base + (row / 32) * (k / 256 * 210) * 32;
        const int c = static_cast<int>(row % 32);
        for (int64_t u = 0; u < k / 512; ++u) {
            const unsigned char *unit = panel + u * 13440;
            for (int b = 0; b < 2; ++b) {
                const unsigned char *blk = unit + b * 6656;
                const float d = detail::read_f16(unit + 13312 + (2 * c + b) * 2);
                // d times each 16-column group's int8 scale (the product decode<F> forms per value)
                float ds[16];
                for (int g = 0; g < 16; ++g)
                    ds[g] = d * static_cast<float>(static_cast<signed char>(blk[6144 + g * 32 + c]));
                float *dst = out + (2 * u + b) * 256;
                for (int t = 0; t < 4; ++t) {
                    for (int v = 0; v < 8; ++v) {
                        // columns j = 4v..4v+3 of this 64-column quarter: lanes 2c, 2c+1, 64+2c, 64+2c+1
                        const unsigned char *nb = blk + t * 1024 + v * 128 + 2 * c;
                        const unsigned char *hb = blk + 4096 + t * 512 + (v / 2) * 128 + 2 * c;
                        const int shift = 4 * (v % 2);
                        static constexpr int lane[4] = {0, 1, 64, 65};
                        for (int q = 0; q < 4; ++q) {
                            const unsigned nib = nb[lane[q]];
                            const unsigned hi = (hb[lane[q]] >> shift) & 15;
                            const int col_a = 64 * t + 4 * v + q, col_h = col_a + 32;
                            dst[col_a] = ds[col_a / 16] * static_cast<float>(static_cast<int>((nib & 15) | ((hi & 3) << 4)) - 32);
                            dst[col_h] = ds[col_h / 16] * static_cast<float>(static_cast<int>((nib >> 4) | ((hi >> 2) << 4)) - 32);
                        }
                    }
                }
            }
        }
}

} // namespace ftt::quant
