/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "codec.h"
#include "../vector_ops.h"

namespace ftt::quant {

// A panel of independent Q4_K blocks, transposed into eight K groups. The
// nibble pair within each byte represents consecutive features in that group.
template <class Half, int Rows>
struct alignas(64) q4_group_panel {
    static_assert(sizeof(Half) == 2 && Rows > 0);
    Half d[Rows];
    Half dmin[Rows];
    uint8_t scale[8][Rows];
    uint8_t min[8][Rows];
    uint8_t qs[8][Rows][16];
};

template <class Half, int Rows, int GroupRows>
struct alignas(64) q8_split_panel {
    static_assert(sizeof(Half) == 2 && Rows > 0 && GroupRows > 0 && Rows % GroupRows == 0);
    Half scale[Rows];
    int8_t qs[Rows / GroupRows][2][GroupRows][16];
};

template <class Half, int Rows>
FTT_HOST_DEVICE void pack_q4(q4_group_panel<Half, Rows> &out, const uint8_t *input,
                             int64_t stride, int lanes) {
    ftt::detail::require(lanes >= 0 && lanes <= Rows);
    if (lanes < Rows) out = {};
    for (int row = 0; row < lanes; ++row) {
        const auto *block = input + row * stride;
        __builtin_memcpy(out.d + row, block, 2);
        __builtin_memcpy(out.dmin + row, block + 2, 2);
        for (size_t group = 0; group < 8; ++group) {
            const auto [scale, minimum] = detail::decode_group_scale_min(block + 4, group);
            out.scale[group][row] = uint8_t(scale);
            out.min[group][row] = uint8_t(minimum);
            const auto *codes = block + 16 + group / 2 * 32;
            for (size_t i = 0; i < 16; ++i) {
                out.qs[group][row][i] = uint8_t(detail::nibble(codes[2 * i], group % 2) |
                                              (detail::nibble(codes[2 * i + 1], group % 2) << 4));
            }
        }
    }
}

template <class Half, int Rows, int GroupRows>
FTT_HOST_DEVICE void pack_q8(q8_split_panel<Half, Rows, GroupRows> &out, const uint8_t *input,
                             int64_t stride, int lanes) {
    ftt::detail::require(lanes >= 0 && lanes <= Rows);
    out = {};
    for (int row = 0; row < lanes; ++row) {
        const auto *block = input + row * stride;
        __builtin_memcpy(out.scale + row, block, 2);
        __builtin_memcpy(out.qs[row / GroupRows][0][row % GroupRows], block + 2, 16);
        __builtin_memcpy(out.qs[row / GroupRows][1][row % GroupRows], block + 18, 16);
    }
}

// Q8 weights divide by the stored half-precision scale, then round ties to
// even. This differs from the Q8 activation convention using an FP32 scale.
template <class Weight, class Half>
FTT_HOST_DEVICE bool quantize_dense_q8_weight(const Weight *source, Half &scale, int8_t *codes) {
    float values[32], peak = 0.0f;
    for (int i = 0; i < 32; ++i) {
        if constexpr (std::is_same_v<Weight, uint16_t>) {
            values[i] = bf16_to_f32(source[i]);
        } else {
            values[i] = float(source[i]);
        }
        if (!__builtin_isfinite(values[i])) return false;
        peak = ftt::max(peak, __builtin_fabsf(values[i]));
    }
    if (peak / 127.0f > 65504.0f) return false;
    scale = static_cast<Half>(peak / 127.0f);
    const float rounded_scale = float(scale);
    for (int i = 0; i < 32; ++i) {
        const float magnitude = rounded_scale ? ftt::min(127.0f, __builtin_fabsf(values[i]) / rounded_scale) : 0.0f;
        const int whole = static_cast<int>(magnitude);
        const float fraction = magnitude - whole;
        const int rounded = whole + (fraction > 0.5f || (fraction == 0.5f && (whole & 1)));
        codes[i] = static_cast<int8_t>(values[i] < 0.0f ? -rounded : rounded);
    }
    return true;
}

template <class Half, int Rows, int GroupRows, class Weight>
FTT_HOST_DEVICE bool pack_dense_q8_tile(q8_split_panel<Half, Rows, GroupRows> *panels,
                                       const Weight *source, int64_t width, int lanes) {
    ftt::detail::require(lanes >= 0 && lanes <= Rows);
    for (int64_t block = 0; block < width / 32; ++block) {
        auto &panel = panels[block];
        panel = {};
        for (int row = 0; row < lanes; ++row) {
            int8_t codes[32];
            if (!quantize_dense_q8_weight(source + row * width + block * 32, panel.scale[row], codes)) return false;
            __builtin_memcpy(panel.qs[row / GroupRows][0][row % GroupRows], codes, 16);
            __builtin_memcpy(panel.qs[row / GroupRows][1][row % GroupRows], codes + 16, 16);
        }
    }
    return true;
}

template <class Half, int Rows, int GroupRows>
FTT_HOST_DEVICE void pack_dense_q8_tail(uint8_t *out, const q8_split_panel<Half, Rows, GroupRows> *panels,
                                        int64_t lanes, int64_t blocks) {
    ftt::detail::require(lanes >= 0 && lanes <= Rows);
    for (int64_t row = 0; row < lanes; ++row) {
        for (int64_t block = 0; block < blocks; ++block, out += q8_0::block_bytes) {
            const auto &panel = panels[block];
            __builtin_memcpy(out, panel.scale + row, 2);
            __builtin_memcpy(out + 2, panel.qs[row / GroupRows][0][row % GroupRows], 16);
            __builtin_memcpy(out + 18, panel.qs[row / GroupRows][1][row % GroupRows], 16);
        }
    }
}
} // namespace ftt::quant
