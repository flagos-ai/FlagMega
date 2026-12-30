/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "ukernels_neon.h"

#if defined(FTT_QUANTIZED_INT8)
namespace ftt::quantized::detail {

// ---- relaxed prefill tile (FTT_PREFILL_RELAXED=1): i8mm, not bit-identical to dot() ----
//
// 4 weight rows x 4 token activations per call. Per 32-element block the int32 total of each (row, token) pair comes
// from four SMMLA (2x2 pairs, 8 elements each); one float conversion and one fma then serve four pairs. dot() keeps
// four per-lane partial sums in float instead, so the results differ in the last bits (summation order only).
#if defined(__clang__)
#define FTT_TARGET_I8MM __attribute__((target("i8mm")))
#elif defined(__GNUC__)
#define FTT_TARGET_I8MM __attribute__((target("+i8mm")))
#else
#define FTT_TARGET_I8MM
#endif

FTT_DEVICE_INLINE bool i8mm_available() {
#if defined(__linux__) && defined(__aarch64__)
    return (getauxval(AT_HWCAP2) & (1UL << 13)) != 0;  // HWCAP2_I8MM
#elif defined(__APPLE__)
    int value = 0;
    size_t size = sizeof(value);
    return sysctlbyname("hw.optional.arm.FEAT_I8MM", &value, &size, nullptr, 0) == 0 && value != 0;
#else
    return false;
#endif
}

FTT_TARGET_I8MM
FTT_DEVICE_INLINE int32x4_t neon_smmla(int32x4_t acc, int8x16_t a, int8x16_t b) {
    __asm__("smmla %0.4s, %1.16b, %2.16b" : "+w"(acc) : "w"(a), "w"(b));
    return acc;
}

// One block's 16 codes per half (elements 0-15 and 16-31) of a Q4_0 / Q8_0 row.
template <encoding Format>
FTT_DEVICE_INLINE void block_codes(const unsigned char *block, int8x16_t &low, int8x16_t &high) {
    if constexpr (Format == encoding::q4_0) {
        const uint8x16_t packed = vld1q_u8(block + 2);
        low = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, vdupq_n_u8(15))), vdupq_n_s8(8));
        high = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), vdupq_n_s8(8));
    } else {
        low = vld1q_s8(reinterpret_cast<const signed char *>(block + 2));
        high = vld1q_s8(reinterpret_cast<const signed char *>(block + 18));
    }
}

template <encoding Format>
FTT_TARGET_I8MM
void mmla_tile_4x4(const unsigned char *rows, dim_t row_stride, const signed char *const *values,
                   const float *const *scales, dim_t k, float *out) {
    // acc[rp][tp]: rows 2rp, 2rp+1 x tokens 2tp, 2tp+1 as [r0t0, r0t1, r1t0, r1t1]
    float32x4_t acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = vdupq_n_f32(0.0f);
    const dim_t blocks = k / 32;
    for (dim_t b = 0; b < blocks; ++b) {
        int8x16_t w[2][4];  // per row pair: the four 8-element groups, 2 rows x 8 bytes each
        float d[4];
        for (int rp = 0; rp < 2; ++rp) {
            int8x16_t low0, high0, low1, high1;
            const unsigned char *b0 = rows + (2 * rp) * row_stride + b * block_bytes<Format>();
            const unsigned char *b1 = b0 + row_stride;
            block_codes<Format>(b0, low0, high0);
            block_codes<Format>(b1, low1, high1);
            w[rp][0] = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(low0), vreinterpretq_s64_s8(low1)));
            w[rp][1] = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(low0), vreinterpretq_s64_s8(low1)));
            w[rp][2] = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(high0), vreinterpretq_s64_s8(high1)));
            w[rp][3] = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(high0), vreinterpretq_s64_s8(high1)));
            d[2 * rp] = static_cast<float>(*reinterpret_cast<const __fp16 *>(b0));
            d[2 * rp + 1] = static_cast<float>(*reinterpret_cast<const __fp16 *>(b1));
        }
        for (int tp = 0; tp < 2; ++tp) {
            const signed char *v0 = values[2 * tp] + b * 32;
            const signed char *v1 = values[2 * tp + 1] + b * 32;
            const int8x16_t first0 = vld1q_s8(v0), second0 = vld1q_s8(v0 + 16);
            const int8x16_t first1 = vld1q_s8(v1), second1 = vld1q_s8(v1 + 16);
            int8x16_t x[4];
            x[0] = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(first0), vreinterpretq_s64_s8(first1)));
            x[1] = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(first0), vreinterpretq_s64_s8(first1)));
            x[2] = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(second0), vreinterpretq_s64_s8(second1)));
            x[3] = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(second0), vreinterpretq_s64_s8(second1)));
            const float s0 = scales[2 * tp][b], s1 = scales[2 * tp + 1][b];
            for (int rp = 0; rp < 2; ++rp) {
                int32x4_t sum = vdupq_n_s32(0);
                for (int g = 0; g < 4; ++g)
                    sum = neon_smmla(sum, w[rp][g], x[g]);
                const float32x4_t scale = {d[2 * rp] * s0, d[2 * rp] * s1, d[2 * rp + 1] * s0, d[2 * rp + 1] * s1};
                acc[rp][tp] = vfmaq_f32(acc[rp][tp], vcvtq_f32_s32(sum), scale);
            }
        }
    }
    for (int rp = 0; rp < 2; ++rp)
        for (int tp = 0; tp < 2; ++tp) {
            out[(2 * rp) * 4 + 2 * tp] = vgetq_lane_f32(acc[rp][tp], 0);
            out[(2 * rp) * 4 + 2 * tp + 1] = vgetq_lane_f32(acc[rp][tp], 1);
            out[(2 * rp + 1) * 4 + 2 * tp] = vgetq_lane_f32(acc[rp][tp], 2);
            out[(2 * rp + 1) * 4 + 2 * tp + 1] = vgetq_lane_f32(acc[rp][tp], 3);
        }
}

// ---- relaxed tile v2: activations interleaved per token pair once, 4 weight rows x up to 8 tokens ----
// Per token pair and 32-element block: the four SMMLA operands (8 elements of each token side by side, 64 bytes) and
// the scales as [s0, s1, s0, s1]. Same products, sums and fma order as mmla_tile_4x4: results are bit-identical to
// it; only the operand preparation moves out of the row loop.
struct relaxed_pairs {
    const signed char *codes = nullptr;  // [pair][block][64]
    const float *scales = nullptr;       // [pair][block][4]
    dim_t blocks = 0;
    int pairs = 0;
    const float *scaled_sums = nullptr;  // [pair][block][4]: s * (block sum of the int8 values), the Q4_1 min term
};

// The pair layout of nt prepared token rows into caller storage: codes [pairs][k / 32][64], scales [pairs][k / 32][4].
FTT_DEVICE_INLINE relaxed_pairs fill_pairs(const signed char *const *values, const float *const *scales, int nt, dim_t k,
                                          signed char *codes, float *pair_scales,
                                          const int32_t *const *sums = nullptr, float *scaled_sums = nullptr) {
    const dim_t blocks = k / 32;
    const int pairs = (nt + 1) / 2;
    for (int pr = 0; pr < pairs; ++pr) {
        const int t0 = 2 * pr, t1 = 2 * pr + 1 < nt ? 2 * pr + 1 : 2 * pr;  // an odd tail pairs the last token with itself
        for (dim_t b = 0; b < blocks; ++b) {
            const signed char *v0 = values[t0] + b * 32, *v1 = values[t1] + b * 32;
            const int8x16_t first0 = vld1q_s8(v0), second0 = vld1q_s8(v0 + 16);
            const int8x16_t first1 = vld1q_s8(v1), second1 = vld1q_s8(v1 + 16);
            signed char *dst = codes + (pr * blocks + b) * 64;
            vst1q_s8(dst, vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(first0), vreinterpretq_s64_s8(first1))));
            vst1q_s8(dst + 16, vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(first0), vreinterpretq_s64_s8(first1))));
            vst1q_s8(dst + 32, vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(second0), vreinterpretq_s64_s8(second1))));
            vst1q_s8(dst + 48, vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(second0), vreinterpretq_s64_s8(second1))));
            float *sc = pair_scales + (pr * blocks + b) * 4;
            sc[0] = scales[t0][b];
            sc[1] = scales[t1][b];
            sc[2] = scales[t0][b];
            sc[3] = scales[t1][b];
            if (scaled_sums != nullptr) {
                float *ss = scaled_sums + (pr * blocks + b) * 4;
                ss[0] = ss[2] = scales[t0][b] * static_cast<float>(sums[t0][b]);
                ss[1] = ss[3] = scales[t1][b] * static_cast<float>(sums[t1][b]);
            }
        }
    }
    return {codes, pair_scales, blocks, pairs, scaled_sums};
}

template <int Pool>
FTT_DEVICE_INLINE relaxed_pairs build_pairs(const signed char *const *values, const float *const *scales, int nt, dim_t k) {
    thread_local std::vector<signed char> codes;
    thread_local std::vector<float> pair_scales;
    const dim_t blocks = k / 32;
    const int pairs = (nt + 1) / 2;
    if (codes.size() < static_cast<size_t>(pairs * blocks * 64)) {
        codes.resize(static_cast<size_t>(pairs * blocks * 64));
        pair_scales.resize(static_cast<size_t>(pairs * blocks * 4));
    }
    return fill_pairs(values, scales, nt, k, codes.data(), pair_scales.data());
}

template <int Pool>
FTT_DEVICE_INLINE relaxed_pairs build_pairs_with_sums(const signed char *const *values, const float *const *scales,
                                                      const int32_t *const *sums, int nt, dim_t k) {
    thread_local std::vector<signed char> codes;
    thread_local std::vector<float> pair_scales;
    thread_local std::vector<float> scaled_sums;
    const dim_t blocks = k / 32;
    const int pairs = (nt + 1) / 2;
    if (codes.size() < static_cast<size_t>(pairs * blocks * 64)) {
        codes.resize(static_cast<size_t>(pairs * blocks * 64));
        pair_scales.resize(static_cast<size_t>(pairs * blocks * 4));
        scaled_sums.resize(static_cast<size_t>(pairs * blocks * 4));
    }
    return fill_pairs(values, scales, nt, k, codes.data(), pair_scales.data(), sums, scaled_sums.data());
}

// out[r * 8 + t] for 4 rows and the 2 * np tokens of pairs [p0, p0 + np), np <= 4.
template <encoding Format, int NP>
FTT_TARGET_I8MM
void mmla_rows4_pairs(const unsigned char *rows, dim_t row_stride, const relaxed_pairs &pairs, int p0, dim_t k,
                      float *out) {
    float32x4_t acc[2][NP];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < NP; ++j)
            acc[i][j] = vdupq_n_f32(0.0f);
    const dim_t blocks = k / 32;
    for (dim_t b = 0; b < blocks; ++b) {
        int8x16_t w[2][4];
        float32x4_t dvec[2];
        for (int rp = 0; rp < 2; ++rp) {
            int8x16_t low0, high0, low1, high1;
            const unsigned char *b0 = rows + (2 * rp) * row_stride + b * block_bytes<Format>();
            const unsigned char *b1 = b0 + row_stride;
            block_codes<Format>(b0, low0, high0);
            block_codes<Format>(b1, low1, high1);
            w[rp][0] = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(low0), vreinterpretq_s64_s8(low1)));
            w[rp][1] = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(low0), vreinterpretq_s64_s8(low1)));
            w[rp][2] = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(high0), vreinterpretq_s64_s8(high1)));
            w[rp][3] = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(high0), vreinterpretq_s64_s8(high1)));
            const float d0 = static_cast<float>(*reinterpret_cast<const __fp16 *>(b0));
            const float d1 = static_cast<float>(*reinterpret_cast<const __fp16 *>(b1));
            dvec[rp] = (float32x4_t){d0, d0, d1, d1};
        }
        for (int j = 0; j < NP; ++j) {
            const signed char *x = pairs.codes + ((p0 + j) * pairs.blocks + b) * 64;
            const int8x16_t x0 = vld1q_s8(x), x1 = vld1q_s8(x + 16), x2 = vld1q_s8(x + 32), x3 = vld1q_s8(x + 48);
            const float32x4_t svec = vld1q_f32(pairs.scales + ((p0 + j) * pairs.blocks + b) * 4);
            for (int rp = 0; rp < 2; ++rp) {
                int32x4_t sum = neon_smmla(vdupq_n_s32(0), w[rp][0], x0);
                sum = neon_smmla(sum, w[rp][1], x1);
                sum = neon_smmla(sum, w[rp][2], x2);
                sum = neon_smmla(sum, w[rp][3], x3);
                acc[rp][j] = vfmaq_f32(acc[rp][j], vcvtq_f32_s32(sum), vmulq_f32(dvec[rp], svec));
            }
        }
    }
    for (int rp = 0; rp < 2; ++rp)
        for (int j = 0; j < NP; ++j) {
            out[(2 * rp) * 8 + 2 * j] = vgetq_lane_f32(acc[rp][j], 0);
            out[(2 * rp) * 8 + 2 * j + 1] = vgetq_lane_f32(acc[rp][j], 1);
            out[(2 * rp + 1) * 8 + 2 * j] = vgetq_lane_f32(acc[rp][j], 2);
            out[(2 * rp + 1) * 8 + 2 * j + 1] = vgetq_lane_f32(acc[rp][j], 3);
        }
}

// ---- relaxed tile v3: 8 weight rows decoded once into the SMMLA operand layout, then 8 rows x 4 tokens per pass ----
// v2 decodes a row group's blocks again for every 4 token pairs; v3 decodes them once per call (codes as the four
// row-pair-interleaved SMMLA operands, scales as [d0, d0, d1, d1]) and runs a 4 row pair x 2 token pair register
// tile. Per (row, token) the block int32 totals and the block-ordered fma are mmla_rows4_pairs's: bit-identical to v2.
struct predecoded_rows8 {
    const signed char *codes = nullptr;  // [block][row pair][4][16]
    const float *scales = nullptr;       // [block][row pair][4]: d (Q6_K: the first 16 elements' d * scale)
    const float *scales_high = nullptr;  // Q6_K: [block][row pair][4], the second 16 elements' d * scale
    const float *mins = nullptr;         // Q4_1: [block][row pair][4], m
    dim_t blocks = 0;
};

template <encoding Format>
constexpr bool predecode_supported() {
    return Format == encoding::q4_0 || Format == encoding::q8_0 || Format == encoding::q4_1
        || Format == encoding::q5_0 || Format == encoding::q6_k;
}

// One 32-element block of a row as signed int8 codes (elements 0-15, 16-31), its scale(s) and min. The values are
// d * code (+ m for Q4_1); Q6_K's two 16-element halves have their own d * scale.
template <encoding Format>
FTT_DEVICE_INLINE void decode_block_int8(const unsigned char *row, dim_t b, int8x16_t &low, int8x16_t &high, float &d,
                                         float &d_high, float &m) {
    d_high = 0.0f;
    m = 0.0f;
    if constexpr (Format == encoding::q6_k) {
        const unsigned char *super = row + (b / 8) * 210;
        const int bb = static_cast<int>(b % 8), half = bb / 4, sub = bb % 4;
        const unsigned char *ql = super + half * 64 + (sub % 2) * 32;
        uint8x16_t l0 = vld1q_u8(ql), l1 = vld1q_u8(ql + 16);
        if (sub / 2) {
            l0 = vshrq_n_u8(l0, 4);
            l1 = vshrq_n_u8(l1, 4);
        }
        l0 = vandq_u8(l0, vdupq_n_u8(15));
        l1 = vandq_u8(l1, vdupq_n_u8(15));
        const int8x16_t shift = vdupq_n_s8(static_cast<signed char>(-2 * sub));
        const unsigned char *qh = super + 128 + half * 32;
        const uint8x16_t h0 = vandq_u8(vshlq_u8(vld1q_u8(qh), shift), vdupq_n_u8(3));
        const uint8x16_t h1 = vandq_u8(vshlq_u8(vld1q_u8(qh + 16), shift), vdupq_n_u8(3));
        low = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(l0, vshlq_n_u8(h0, 4))), vdupq_n_s8(32));
        high = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(l1, vshlq_n_u8(h1, 4))), vdupq_n_s8(32));
        const float dd = static_cast<float>(*reinterpret_cast<const __fp16 *>(super + 208));
        d = dd * static_cast<float>(static_cast<signed char>(super[192 + 2 * bb]));
        d_high = dd * static_cast<float>(static_cast<signed char>(super[192 + 2 * bb + 1]));
    } else {
        const unsigned char *block = row + b * block_bytes<Format>();
        d = static_cast<float>(*reinterpret_cast<const __fp16 *>(block));
        if constexpr (Format == encoding::q4_0 || Format == encoding::q8_0) {
            block_codes<Format>(block, low, high);
        } else if constexpr (Format == encoding::q4_1) {
            const uint8x16_t packed = vld1q_u8(block + 4);
            low = vreinterpretq_s8_u8(vandq_u8(packed, vdupq_n_u8(15)));
            high = vreinterpretq_s8_u8(vshrq_n_u8(packed, 4));
            m = static_cast<float>(*reinterpret_cast<const __fp16 *>(block + 2));
        } else {  // q5_0
            const uint8x16_t packed = vld1q_u8(block + 6);
            low = vsubq_s8(vreinterpretq_s8_u8(vaddq_u8(vandq_u8(packed, vdupq_n_u8(15)),
                                                        vshlq_n_u8(q5_high_bits(block + 2, 0), 4))), vdupq_n_s8(16));
            high = vsubq_s8(vreinterpretq_s8_u8(vaddq_u8(vshrq_n_u8(packed, 4),
                                                         vshlq_n_u8(q5_high_bits(block + 2, 1), 4))), vdupq_n_s8(16));
        }
    }
}

template <encoding Format>
FTT_DEVICE_INLINE predecoded_rows8 predecode_rows8(const unsigned char *rows, dim_t row_stride, dim_t k) {
    thread_local std::vector<signed char> codes;
    thread_local std::vector<float> scales;
    const dim_t blocks = k / 32;
    constexpr bool split = Format == encoding::q6_k, with_min = Format == encoding::q4_1;
    const size_t per = static_cast<size_t>(blocks * 4 * 4);
    if (codes.size() < static_cast<size_t>(blocks * 4 * 64)) codes.resize(static_cast<size_t>(blocks * 4 * 64));
    if (scales.size() < 3 * per) scales.resize(3 * per);
    float *sc_low = scales.data(), *sc_high = scales.data() + per, *sc_min = scales.data() + 2 * per;
    for (dim_t b = 0; b < blocks; ++b) {
        for (int rp = 0; rp < 4; ++rp) {
            int8x16_t low0, high0, low1, high1;
            float d0, d0h, m0, d1, d1h, m1;
            decode_block_int8<Format>(rows + (2 * rp) * row_stride, b, low0, high0, d0, d0h, m0);
            decode_block_int8<Format>(rows + (2 * rp + 1) * row_stride, b, low1, high1, d1, d1h, m1);
            signed char *dst = codes.data() + (b * 4 + rp) * 64;
            vst1q_s8(dst, vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(low0), vreinterpretq_s64_s8(low1))));
            vst1q_s8(dst + 16, vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(low0), vreinterpretq_s64_s8(low1))));
            vst1q_s8(dst + 32, vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(high0), vreinterpretq_s64_s8(high1))));
            vst1q_s8(dst + 48, vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(high0), vreinterpretq_s64_s8(high1))));
            const dim_t at = (b * 4 + rp) * 4;
            sc_low[at] = sc_low[at + 1] = d0;
            sc_low[at + 2] = sc_low[at + 3] = d1;
            if constexpr (split) {
                sc_high[at] = sc_high[at + 1] = d0h;
                sc_high[at + 2] = sc_high[at + 3] = d1h;
            }
            if constexpr (with_min) {
                sc_min[at] = sc_min[at + 1] = m0;
                sc_min[at + 2] = sc_min[at + 3] = m1;
            }
        }
    }
    return {codes.data(), sc_low, split ? sc_high : nullptr, with_min ? sc_min : nullptr, blocks};
}

// out tile[(rp * 2 + j) * 4 + lane] = [r0t0, r0t1, r1t0, r1t1] of row pair rp and token pair p0 + j, NP <= 2. Split:
// the two 16-element halves of a block are scaled separately (Q6_K). Min: + m * s * (block sum) per block (Q4_1).
template <int NP, bool Split, bool Min>
FTT_TARGET_I8MM
inline void mmla_pre8_pairs(const predecoded_rows8 &w, const relaxed_pairs &pairs, int p0, float *tile) {
    float32x4_t acc[4][NP];
    for (int rp = 0; rp < 4; ++rp)
        for (int j = 0; j < NP; ++j)
            acc[rp][j] = vdupq_n_f32(0.0f);
    const dim_t blocks = w.blocks;
    for (dim_t b = 0; b < blocks; ++b) {
        const signed char *wb = w.codes + b * 4 * 64;
        const signed char *xb[NP];
        for (int j = 0; j < NP; ++j)
            xb[j] = pairs.codes + ((p0 + j) * pairs.blocks + b) * 64;
        int32x4_t sum[4][NP];
        int32x4_t sum_high[Split ? 4 : 1][Split ? NP : 1];
        for (int rp = 0; rp < 4; ++rp)
            for (int j = 0; j < NP; ++j) {
                sum[rp][j] = vdupq_n_s32(0);
                if constexpr (Split) sum_high[rp][j] = vdupq_n_s32(0);
            }
        for (int g = 0; g < 4; ++g) {
            int8x16_t x[NP];
            for (int j = 0; j < NP; ++j)
                x[j] = vld1q_s8(xb[j] + g * 16);
            for (int rp = 0; rp < 4; ++rp) {
                const int8x16_t wv = vld1q_s8(wb + rp * 64 + g * 16);
                for (int j = 0; j < NP; ++j) {
                    if constexpr (Split) {
                        if (g < 2) sum[rp][j] = neon_smmla(sum[rp][j], wv, x[j]);
                        else sum_high[rp][j] = neon_smmla(sum_high[rp][j], wv, x[j]);
                    } else {
                        sum[rp][j] = neon_smmla(sum[rp][j], wv, x[j]);
                    }
                }
            }
        }
        for (int j = 0; j < NP; ++j) {
            const float32x4_t svec = vld1q_f32(pairs.scales + ((p0 + j) * pairs.blocks + b) * 4);
            for (int rp = 0; rp < 4; ++rp) {
                const dim_t at = (b * 4 + rp) * 4;
                acc[rp][j] = vfmaq_f32(acc[rp][j], vcvtq_f32_s32(sum[rp][j]), vmulq_f32(vld1q_f32(w.scales + at), svec));
                if constexpr (Split)
                    acc[rp][j] = vfmaq_f32(acc[rp][j], vcvtq_f32_s32(sum_high[rp][j]),
                                           vmulq_f32(vld1q_f32(w.scales_high + at), svec));
                if constexpr (Min)
                    acc[rp][j] = vfmaq_f32(acc[rp][j], vld1q_f32(w.mins + at),
                                           vld1q_f32(pairs.scaled_sums + ((p0 + j) * pairs.blocks + b) * 4));
            }
        }
    }
    for (int rp = 0; rp < 4; ++rp)
        for (int j = 0; j < NP; ++j)
            vst1q_f32(tile + (rp * 2 + j) * 4, acc[rp][j]);
}

} // namespace ftt::quantized::detail
#endif
