// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../ftt.h"
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace ftt::arch::cpu {

struct attention_rows {
    template <int Width, class KV> static float score(const float *query, const KV *row) {
        float score = 0.0f;
        ftt::dim_t dimension = 0;
#if defined(__ARM_NEON)
        const auto *key = reinterpret_cast<const unsigned short *>(row);
        float32x4_t even = vdupq_n_f32(0.0f);
        float32x4_t odd = vdupq_n_f32(0.0f);
        for (; dimension + 8 <= Width; dimension += 8) {
            const uint16x8_t packed = vld1q_u16(key + dimension);
            even = vaddq_f32(even, vmulq_f32(vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(packed), 16)),
                                             vld1q_f32(query + dimension)));
            odd = vaddq_f32(
                odd, vmulq_f32(vreinterpretq_f32_u32(vshll_high_n_u16(packed, 16)), vld1q_f32(query + dimension + 4)));
        }
        score = vaddvq_f32(vaddq_f32(even, odd));
#endif
        for (; dimension < Width; ++dimension)
            score += ftt::to_float(row[dimension]) * query[dimension];
        return score;
    }

    template <int Width, class KV>
    static void accumulate(float *accumulator, const KV *row, float scale, float probability) {
        ftt::dim_t dimension = 0;
#if defined(__ARM_NEON)
        const auto *value = reinterpret_cast<const unsigned short *>(row);
        const float32x4_t scale_vector = vdupq_n_f32(scale);
        const float32x4_t probability_vector = vdupq_n_f32(probability);
        for (; dimension + 8 <= Width; dimension += 8) {
            const uint16x8_t packed = vld1q_u16(value + dimension);
            for (int part = 0; part < 2; ++part) {
                const float32x4_t widened =
                    vreinterpretq_f32_u32(part ? vshll_high_n_u16(packed, 16) : vshll_n_u16(vget_low_u16(packed), 16));
                float *const lane = accumulator + dimension + part * 4;
                vst1q_f32(lane,
                          vaddq_f32(vmulq_f32(vld1q_f32(lane), scale_vector), vmulq_f32(probability_vector, widened)));
            }
        }
#endif
        for (; dimension < Width; ++dimension)
            accumulator[dimension] = accumulator[dimension] * scale + probability * ftt::to_float(row[dimension]);
    }
};

} // namespace ftt::arch::cpu
