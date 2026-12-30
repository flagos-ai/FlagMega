/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "ukernels_i8mm.h"

#if defined(FTT_QUANTIZED_INT8)
namespace ftt::quantized::detail {

// ---- BF16 prefill GEMM (FTT_PREFILL_RELAXED=2): weights dequantized once per call, no per-block epilogue ----
// The Hexagon v73 W8A16 form on an i8mm/bf16 CPU: a group of 8 weight rows is dequantized to bf16(q * d) once per
// call into a row-pair interleaved tile, the call's token rows are packed once into token-pair interleaved bf16, and
// BFMMLA (2x2 outputs over 4 k per instruction, f32 accumulation) runs the plain GEMM.
#if defined(__clang__)
#define FTT_TARGET_BF16 __attribute__((target("bf16")))
#elif defined(__GNUC__)
#define FTT_TARGET_BF16 __attribute__((target("+bf16")))
#else
#define FTT_TARGET_BF16
#endif

FTT_DEVICE_INLINE bool bf16_available() {
#if defined(__linux__) && defined(__aarch64__)
    return (getauxval(AT_HWCAP2) & (1UL << 14)) != 0;  // HWCAP2_BF16
#elif defined(__APPLE__)
    int value = 0;
    size_t size = sizeof(value);
    return sysctlbyname("hw.optional.arm.FEAT_BF16", &value, &size, nullptr, 0) == 0 && value != 0;
#else
    return false;
#endif
}

// round-to-nearest-even f32 -> bf16 bits, scalar
FTT_DEVICE_INLINE uint16_t bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu)) return static_cast<uint16_t>((u >> 16) | 0x40);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// 4 f32 -> 4 bf16 bits (RNE; dequantized weights are finite)
FTT_DEVICE_INLINE uint16x4_t bf16_bits4(float32x4_t v) {
    uint32x4_t u = vreinterpretq_u32_f32(v);
    const uint32x4_t lsb = vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1));
    u = vaddq_u32(u, vaddq_u32(vdupq_n_u32(0x7fffu), lsb));
    return vmovn_u32(vshrq_n_u32(u, 16));
}

// one 32-element block of a Q4_0 / Q8_0 row as f32 q * d, 8 vectors in element order
template <encoding Format>
FTT_DEVICE_INLINE void dequant_block(const unsigned char *block, float32x4_t *out) {
    const float d = static_cast<float>(*reinterpret_cast<const __fp16 *>(block));
    int8x16_t low, high;
    block_codes<Format>(block, low, high);
    const int16x8_t parts[4] = {vmovl_s8(vget_low_s8(low)), vmovl_s8(vget_high_s8(low)),
                                vmovl_s8(vget_low_s8(high)), vmovl_s8(vget_high_s8(high))};
    for (int i = 0; i < 4; ++i) {
        out[2 * i] = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(parts[i]))), d);
        out[2 * i + 1] = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(parts[i]))), d);
    }
}

// 8 weight rows -> tile[rp][k / 4][8] bf16: [row 2rp k..k+3 | row 2rp+1 k..k+3]
template <encoding Format>
FTT_DEVICE_INLINE void dequant_rows8(const unsigned char *rows, dim_t row_stride, dim_t k, uint16_t *tile) {
    const dim_t blocks = k / 32;
    for (int rp = 0; rp < 4; ++rp) {
        uint16_t *dst = tile + rp * (k / 4) * 8;
        for (dim_t b = 0; b < blocks; ++b) {
            float32x4_t r0[8], r1[8];
            dequant_block<Format>(rows + (2 * rp) * row_stride + b * block_bytes<Format>(), r0);
            dequant_block<Format>(rows + (2 * rp + 1) * row_stride + b * block_bytes<Format>(), r1);
            for (int g = 0; g < 8; ++g)
                vst1q_u16(dst + (b * 8 + g) * 8, vcombine_u16(bf16_bits4(r0[g]), bf16_bits4(r1[g])));
        }
    }
}

// token rows [m][k] (bf16 or f32) -> packed[mp][k / 4][8]: [token 2mp k..k+3 | token 2mp+1 k..k+3]; an odd tail
// pairs the last token with itself
template <class T>
FTT_DEVICE_INLINE void pack_tokens_bf16(const T *source, dim_t source_stride, dim_t m, dim_t k, uint16_t *packed) {
    for (dim_t mp = 0; mp < (m + 1) / 2; ++mp) {
        const T *t0 = source + (2 * mp) * source_stride;
        const T *t1 = source + (2 * mp + 1 < m ? 2 * mp + 1 : 2 * mp) * source_stride;
        uint16_t *dst = packed + mp * (k / 4) * 8;
        for (dim_t j = 0; j < k / 4; ++j)
            for (int i = 0; i < 4; ++i) {
                if constexpr (std::is_same_v<std::remove_cv_t<T>, float>) {
                    dst[j * 8 + i] = bf16_bits(t0[j * 4 + i]);
                    dst[j * 8 + 4 + i] = bf16_bits(t1[j * 4 + i]);
                } else {
                    static_assert(sizeof(T) == 2, "bf16 token rows");
                    std::memcpy(dst + j * 8 + i, t0 + j * 4 + i, 2);
                    std::memcpy(dst + j * 8 + 4 + i, t1 + j * 4 + i, 2);
                }
            }
    }
}

FTT_TARGET_BF16
FTT_DEVICE_INLINE float32x4_t neon_bfmmla(float32x4_t acc, uint16x8_t a, uint16x8_t b) {
    __asm__("bfmmla %0.4s, %1.8h, %2.8h" : "+w"(acc) : "w"(a), "w"(b));
    return acc;
}

// 8 tile rows x the 4 tokens of pairs mp0, mp0 + 1; acc_out[(rp * 2 + tp) * 4 ..] = [r0t0, r0t1, r1t0, r1t1]
FTT_TARGET_BF16
inline void bf16_kernel_8x4(const uint16_t *tile, const uint16_t *packed, dim_t mp0, dim_t k, float *acc_out) {
    float32x4_t acc[4][2];
    for (int i = 0; i < 4; ++i)
        acc[i][0] = acc[i][1] = vdupq_n_f32(0.0f);
    const dim_t steps = k / 4;
    const uint16_t *x0 = packed + mp0 * steps * 8;
    const uint16_t *x1 = x0 + steps * 8;
    for (dim_t j = 0; j < steps; ++j) {
        const uint16x8_t b0 = vld1q_u16(x0 + j * 8), b1 = vld1q_u16(x1 + j * 8);
        for (int rp = 0; rp < 4; ++rp) {
            const uint16x8_t a = vld1q_u16(tile + (rp * steps + j) * 8);
            acc[rp][0] = neon_bfmmla(acc[rp][0], a, b0);
            acc[rp][1] = neon_bfmmla(acc[rp][1], a, b1);
        }
    }
    for (int rp = 0; rp < 4; ++rp)
        for (int tp = 0; tp < 2; ++tp)
            vst1q_f32(acc_out + (rp * 2 + tp) * 4, acc[rp][tp]);
}

} // namespace ftt::quantized::detail
#endif
