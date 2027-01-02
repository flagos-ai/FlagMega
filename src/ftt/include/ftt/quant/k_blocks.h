/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <cstdint>

namespace ftt::quant {

inline constexpr int k_block_elements = 256;
inline constexpr int k_scale_bytes = 12;
inline constexpr int q8_0_block_elements = 32;
inline constexpr int q4_0_block_elements = 32;

struct block_q4_0 {
    uint16_t d;
    uint8_t qs[q4_0_block_elements / 2];
};
static_assert(sizeof(block_q4_0) == 18, "Unexpected block_q4_0 layout");

struct block_iq4_nl {
    uint16_t d;
    uint8_t qs[q4_0_block_elements / 2];
};
static_assert(sizeof(block_iq4_nl) == 18, "Unexpected block_iq4_nl layout");

struct block_q8_0 {
    uint16_t d;
    int8_t qs[q8_0_block_elements];
};
static_assert(sizeof(block_q8_0) == 34, "Unexpected block_q8_0 layout");

struct block_q8_K {
    float d;
    int8_t qs[k_block_elements];
    int16_t bsums[k_block_elements / 16];
};
static_assert(sizeof(block_q8_K) == 292, "Unexpected block_q8_K layout");
static_assert(alignof(block_q8_K) >= alignof(uint32_t), "block_q8_K must be 4-byte aligned");
static_assert(offsetof(block_q8_K, qs) % alignof(uint32_t) == 0, "block_q8_K::qs must be 4-byte aligned");

struct block_iq4_xs {
    uint16_t d;
    uint16_t scales_h;
    uint8_t scales_l[k_block_elements / 64];
    uint8_t qs[k_block_elements / 2];
};
static_assert(sizeof(block_iq4_xs) == 136, "Unexpected block_iq4_xs layout");

struct block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[k_scale_bytes];
    uint8_t qs[k_block_elements / 2];
};
static_assert(sizeof(block_q4_K) == 144, "Unexpected block_q4_K layout");

struct block_q5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[k_scale_bytes];
    uint8_t qh[k_block_elements / 8];
    uint8_t qs[k_block_elements / 2];
};
static_assert(sizeof(block_q5_K) == 176, "Unexpected block_q5_K layout");

struct block_q6_K {
    uint8_t ql[k_block_elements / 2];
    uint8_t qh[k_block_elements / 4];
    int8_t scales[k_block_elements / 16];
    uint16_t d;
};
static_assert(sizeof(block_q6_K) == 210, "Unexpected block_q6_K layout");

} // namespace ftt::quant
