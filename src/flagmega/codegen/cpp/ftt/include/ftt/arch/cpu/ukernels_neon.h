/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../../kernels/quantized_dot.h"

#if defined(FTT_QUANTIZED_INT8)
namespace ftt::quantized::detail {

// q8_0: one scale and one signed byte per element in every 32-element block.
// The quantization of one row into caller storage (k values, k / 32 scales and sums, k / 4 corrections).
template <class T>
FTT_DEVICE_INLINE void quantize_into(const T *source, dim_t k, signed char *values_out, float *scales_out,
                                     int32_t *sums_out, int32_t *corrections_out) {
    for (dim_t block = 0; block < k / 32; ++block) {
        const float32x4x4_t first = neon_source<T>::load(source + block * 32);
        const float32x4x4_t second = neon_source<T>::load(source + block * 32 + 16);
        float32x4_t magnitude = vabsq_f32(first.val[0]);
        for (int quarter = 1; quarter < 4; ++quarter)
            magnitude = vmaxq_f32(magnitude, vabsq_f32(first.val[quarter]));
        for (int quarter = 0; quarter < 4; ++quarter)
            magnitude = vmaxq_f32(magnitude, vabsq_f32(second.val[quarter]));
        const float largest = vmaxvq_f32(magnitude);
        const float inverse = largest > 0.0f ? 127.0f / largest : 0.0f;
        scales_out[block] = largest / 127.0f;
        sums_out[block] = 0;
        const int32x4_t narrow[4][2] = {
            {vcvtnq_s32_f32(vmulq_n_f32(first.val[0], inverse)), vcvtnq_s32_f32(vmulq_n_f32(first.val[1], inverse))},
            {vcvtnq_s32_f32(vmulq_n_f32(first.val[2], inverse)), vcvtnq_s32_f32(vmulq_n_f32(first.val[3], inverse))},
            {vcvtnq_s32_f32(vmulq_n_f32(second.val[0], inverse)), vcvtnq_s32_f32(vmulq_n_f32(second.val[1], inverse))},
            {vcvtnq_s32_f32(vmulq_n_f32(second.val[2], inverse)), vcvtnq_s32_f32(vmulq_n_f32(second.val[3], inverse))},
        };
        // narrow[quarter][half] is elements quarter * 8 + half * 4, so the
        // correction lands at its element group's index.
        for (int quarter = 0; quarter < 4; ++quarter) {
            for (int half = 0; half < 2; ++half)
                corrections_out[block * 8 + quarter * 2 + half] = -32 * vaddvq_s32(narrow[quarter][half]);
            sums_out[block] += vaddvq_s32(narrow[quarter][0]) + vaddvq_s32(narrow[quarter][1]);
        }
        for (int half = 0; half < 2; ++half) {
            const int8x16_t bytes = vcombine_s8(
                vqmovn_s16(vcombine_s16(vqmovn_s32(narrow[2 * half][0]), vqmovn_s32(narrow[2 * half][1]))),
                vqmovn_s16(vcombine_s16(vqmovn_s32(narrow[2 * half + 1][0]), vqmovn_s32(narrow[2 * half + 1][1]))));
            vst1q_s8(values_out + block * 32 + half * 16, bytes);
        }
    }
}

template <class T>
FTT_DEVICE_INLINE prepared_source<T> quantize_row(const T *source, dim_t k) {
    thread_local std::vector<signed char> values;
    thread_local std::vector<float> scales;
    thread_local std::vector<int32_t> block_sums;
    // Q6_K only: -32 times each 4-lane activation sum, one entry per lane.
    thread_local std::vector<int32_t> corrections;
    values.resize(static_cast<size_t>(k));
    scales.resize(static_cast<size_t>(k / 32));
    block_sums.resize(static_cast<size_t>(k / 32));
    corrections.resize(static_cast<size_t>(k / 4));
    quantize_into(source, k, values.data(), scales.data(), block_sums.data(), corrections.data());
    return {source, values.data(), scales.data(), block_sums.data(), corrections.data()};
}

// Row `slot` of a multi-row call (prefill): its own storage, so `rows` prepared activations coexist; each row is
// quantized exactly as quantize_row quantizes it (a prefill row computes what the decode step of its token does).
template <int Pool, class T>
FTT_DEVICE_INLINE prepared_source<T> quantize_row_slot(const T *source, dim_t k, dim_t slot, dim_t rows) {
    thread_local std::vector<signed char> values;
    thread_local std::vector<float> scales;
    thread_local std::vector<int32_t> block_sums;
    thread_local std::vector<int32_t> corrections;
    if (values.size() < static_cast<size_t>(rows * k)) {
        values.resize(static_cast<size_t>(rows * k));
        scales.resize(static_cast<size_t>(rows * (k / 32)));
        block_sums.resize(static_cast<size_t>(rows * (k / 32)));
        corrections.resize(static_cast<size_t>(rows * (k / 4)));
    }
    signed char *v = values.data() + slot * k;
    float *s = scales.data() + slot * (k / 32);
    int32_t *b = block_sums.data() + slot * (k / 32);
    int32_t *c = corrections.data() + slot * (k / 4);
    quantize_into(source, k, v, s, b, c);
    return {source, v, s, b, c};
}

FTT_DEVICE_INLINE bool sdot_available() {
#if defined(__ARM_FEATURE_DOTPROD)
    return true;
#elif defined(__linux__)
    return (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#elif defined(__APPLE__)
    uint32_t value = 0;
    size_t size = sizeof(value);
    return sysctlbyname("hw.optional.arm.FEAT_DotProd", &value, &size, nullptr, 0) == 0
        && value != 0;
#else
    return false;
#endif
}

// The int8 product functions are compiled for the dotprod extension: clang and
// gcc only accept the SDOT encoding, and only inline it, inside a function
// carrying the target attribute, so the whole always-inline chain carries it.
// The non-SDOT instance calls no dotprod intrinsic and LLVM/GCC emit none on
// their own, so it still runs on a plain armv8-a host; the dispatcher calls the
// SDOT instance only on a host that advertises the feature. SDOT keeps the lane
// grouping of neon_widen_dot and is exact in int32: both give bit-identical
// sums.
#if defined(__clang__)
#define FTT_TARGET_DOTPROD __attribute__((target("dotprod")))
#elif defined(__GNUC__)
// GCC emits the attribute as `.arch`; GNU as (2.40) takes dotprod only on an
// armv8.2-a base, so "+dotprod" on the armv8-a default is refused there.
#define FTT_TARGET_DOTPROD __attribute__((target("arch=armv8.2-a+dotprod")))
#else
#define FTT_TARGET_DOTPROD
#endif

FTT_TARGET_DOTPROD
FTT_DEVICE_INLINE int32x4_t neon_sdot(int32x4_t sum, int8x16_t codes, int8x16_t values) {
    __asm__("sdot %0.4s, %1.16b, %2.16b" : "+w"(sum) : "w"(codes), "w"(values));
    return sum;
}

template <bool Sdot>
FTT_TARGET_DOTPROD
FTT_DEVICE_INLINE int32x4_t neon_product(int32x4_t sum, int8x16_t codes, int8x16_t values) {
    if constexpr (Sdot) return neon_sdot(sum, codes, values);
    else return neon_widen_dot(sum, codes, values);
}

// The 16 codes of one Q6_K part: element i takes its low nibble from ql[i]
// and its high two bits from qh[i], shifted down by 2*Sub. The codes stay
// unsigned (0..63); the signed product follows from the per-lane correction
// (-32 times each lane's activation sum), which the dot product takes as its
// initial accumulator. `high_bytes` is the part's 16 qh bytes, shared by the
// four Sub.
template <int Sub, bool Sdot>
FTT_TARGET_DOTPROD
FTT_DEVICE_INLINE int32x4_t q6_part(const unsigned char *low, uint8x16_t high_bytes,
                                    const signed char *values, const int32_t *correction) {
    const uint8x16_t low_bytes = vld1q_u8(low);
    // Sub selects the ql offset (Sub % 2), the ql nibble (Sub / 2) and the
    // 2-bit qh field at bits 2*Sub; the field is isolated before it moves up
    // to bits 4-5 so its neighbours cannot leak into the code.
    const uint8x16_t low_shifted = vshrq_n_u8(low_bytes, 4);
    const uint8x16_t high_shifted = vshrq_n_u8(high_bytes, 2);
    uint8x16_t code_bytes;
    if constexpr (Sub == 0)
        code_bytes = vsliq_n_u8(vandq_u8(low_bytes, vdupq_n_u8(15)), vandq_u8(high_bytes, vdupq_n_u8(3)), 4);
    else if constexpr (Sub == 1)
        code_bytes = vsliq_n_u8(vandq_u8(low_bytes, vdupq_n_u8(15)), vandq_u8(high_shifted, vdupq_n_u8(3)), 4);
    else if constexpr (Sub == 2)
        code_bytes = vsliq_n_u8(low_shifted, vandq_u8(vshrq_n_u8(high_shifted, 2), vdupq_n_u8(3)), 4);
    else
        code_bytes = vsliq_n_u8(low_shifted, vshrq_n_u8(high_bytes, 6), 4);
    const int8x16_t codes = vreinterpretq_s8_u8(code_bytes);
    const int8x16_t x = vld1q_s8(values);
    const int32x4_t correction_vector = vld1q_s32(correction);
    int32x4_t products = neon_product<Sdot>(Sdot ? correction_vector : vdupq_n_s32(0), codes, x);
    if constexpr (!Sdot)
        products = vaddq_s32(products, correction_vector);
    return products;
}

// One 32-element group's products times its sign byte. The two parts share d
// and the activation scale, and their sign bytes are exact small integers,
// so the parts combine in int32: Part 0 starts the sum, Part 1 adds to it.
template <int Sub, int Part, bool Sdot>
FTT_TARGET_DOTPROD
FTT_DEVICE_INLINE void q6_signed(const unsigned char *block, int half, const signed char *values,
                                  uint8x16_t high_bytes, const int32_t *corrections,
                                  int32x4_t &combined) {
    const int32x4_t group = q6_part<Sub, Sdot>(block + half * 64 + (Sub % 2) * 32 + Part * 16, high_bytes,
                                               values + Sub * 32 + Part * 16, corrections + Sub * 8 + Part * 4);
    const signed char sign = reinterpret_cast<const signed char *>(block + 192 + half * 8)[Sub * 2 + Part];
    if constexpr (Part == 0)
        combined = vmulq_n_s32(group, sign);
    else
        combined = vmlaq_n_s32(combined, group, sign);
}

// One half (128 elements) of a superblock: `combined[Sub]` accumulates the
// four groups across the two calls (Part 0, then Part 1).
template <int Part, bool Sdot>
FTT_TARGET_DOTPROD
FTT_DEVICE_INLINE void q6_half(const unsigned char *block, int half, const signed char *values,
                               const int32_t *corrections, int32x4_t (&combined)[4]) {
    const uint8x16_t high_bytes = vld1q_u8(block + 128 + half * 32 + Part * 16);
    q6_signed<0, Part, Sdot>(block, half, values, high_bytes, corrections, combined[0]);
    q6_signed<1, Part, Sdot>(block, half, values, high_bytes, corrections, combined[1]);
    q6_signed<2, Part, Sdot>(block, half, values, high_bytes, corrections, combined[2]);
    q6_signed<3, Part, Sdot>(block, half, values, high_bytes, corrections, combined[3]);
}

// One Q4 block's contribution, folded into the per-lane accumulator. The two
// halves share d and the activation scale, so one float scale serves both.
// d and the bias convert with the vector fp16 instruction: it is exact for
// every input load_f16 accepts, including subnormals.
template <encoding Format, bool Sdot>
FTT_TARGET_DOTPROD
FTT_DEVICE_INLINE float32x4_t q4_accumulate(float32x4_t sums, const unsigned char *block,
                                            const signed char *values, const float *scales,
                                            const int32_t *block_sums) {
    constexpr bool Add = Format == encoding::q4_1;
    constexpr int header = Format == encoding::q4_0 ? 2 : 4;
    const int8x16_t offset = vdupq_n_s8(Add ? 0 : 8);
    const uint8x16_t packed = vld1q_u8(block + header);
    const int8x16_t low = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, vdupq_n_u8(15))), offset);
    const int8x16_t high = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), offset);
    const int8x16_t first = vld1q_s8(values);
    const int8x16_t second = vld1q_s8(values + 16);
    const float scale = scales[0];
    int32x4_t products = neon_product<Sdot>(vdupq_n_s32(0), low, first);
    products = neon_product<Sdot>(products, high, second);
    // Only d: the vector conversion of a plain load would also convert the
    // payload halfwords behind it into the other lanes.
    const float32x4_t weight = vmulq_n_f32(vcvt_f32_f16(vld1_dup_f16(reinterpret_cast<const __fp16 *>(block))), scale);
    float32x4_t value = vcvtq_f32_s32(products);
    if constexpr (Add) {
        // The bias sums the activations only, so it is shared by every weight
        // row and was computed once by quantize_row. Q4_1 adds it after the
        // weight scale, so it must not be scaled by d, and it is a block
        // total, so it enters one lane only.
        sums = vfmaq_f32(sums, value, weight);
        const float32x4_t bias = vmulq_n_f32(vcvt_f32_f16(vld1_dup_f16(reinterpret_cast<const __fp16 *>(block + 2))), scale);
        value = vcvtq_f32_s32(vsetq_lane_s32(block_sums[0], vdupq_n_s32(0), 0));
        return vfmaq_f32(sums, value, bias);
    }
    return vfmaq_f32(sums, value, weight);
}

// Q5_0/Q8_0's decoded levels are signed int8 (-16..15 / -128..127) with one
// fp32 scale per 32-element block, so the SDOT products combine exactly like
// Q4_0's: int32 dot, then d * activation scale.
template <encoding Format, bool Sdot>
FTT_TARGET_DOTPROD
FTT_DEVICE_INLINE float32x4_t q5_q8_accumulate(float32x4_t sums, const unsigned char *block,
                                               const signed char *values, const float *scales) {
    int8x16_t codes_low;
    int8x16_t codes_high;
    if constexpr (Format == encoding::q8_0) {
        codes_low = vld1q_s8(reinterpret_cast<const signed char *>(block + 2));
        codes_high = vld1q_s8(reinterpret_cast<const signed char *>(block + 18));
    } else {
        const uint8x16_t high_low = q5_high_bits(block + 2, 0);
        const uint8x16_t high_high = q5_high_bits(block + 2, 1);
        const uint8x16_t packed = vld1q_u8(block + 6);
        codes_low = vsubq_s8(vreinterpretq_s8_u8(vaddq_u8(
            vandq_u8(packed, vdupq_n_u8(15)), vshlq_n_u8(high_low, 4))), vdupq_n_s8(16));
        codes_high = vsubq_s8(vreinterpretq_s8_u8(vaddq_u8(
            vshrq_n_u8(packed, 4), vshlq_n_u8(high_high, 4))), vdupq_n_s8(16));
    }
    const int8x16_t first = vld1q_s8(values);
    const int8x16_t second = vld1q_s8(values + 16);
    int32x4_t products = neon_product<Sdot>(vdupq_n_s32(0), codes_low, first);
    products = neon_product<Sdot>(products, codes_high, second);
    const float32x4_t weight = vmulq_n_f32(
        vcvt_f32_f16(vld1_dup_f16(reinterpret_cast<const __fp16 *>(block))), scales[0]);
    return vfmaq_f32(sums, vcvtq_f32_s32(products), weight);
}

// Exact int32 products per block, one fp32 scale per block. The k tail (only
// reachable for Q6_K) falls back to the scalar decode times the int8 value.
template <encoding Format, bool Sdot>
FTT_TARGET_DOTPROD
FTT_DEVICE_INLINE float dot_int8_products(const signed char *values, const float *scales,
                                          const int32_t *block_sums, const int32_t *corrections,
                                          const unsigned char *row, dim_t k) {
    dim_t feature = 0;
    // Every block ends in a scalar float chain (horizontal add, convert, two
    // multiplies, one add) whose latency, not its instruction count, bounds the
    // kernel. Independent per-lane accumulators break that chain; they are
    // reduced once at the end.
    float32x4_t sums[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
    int slot = 0;
    if constexpr (Format == encoding::q4_0 || Format == encoding::q4_1) {
        for (; feature + 64 <= k; feature += 64) {
            const unsigned char *block = row + (feature / 32) * block_bytes<Format>();
            sums[0] = q4_accumulate<Format, Sdot>(sums[0], block, values + feature,
                                                  scales + feature / 32, block_sums + feature / 32);
            sums[1] = q4_accumulate<Format, Sdot>(sums[1], block + block_bytes<Format>(), values + feature + 32,
                                                  scales + feature / 32 + 1, block_sums + feature / 32 + 1);
        }
        for (; feature < k; feature += 32) {
            const unsigned char *block = row + (feature / 32) * block_bytes<Format>();
            sums[0] = q4_accumulate<Format, Sdot>(sums[0], block, values + feature,
                                                  scales + feature / 32, block_sums + feature / 32);
        }
    } else if constexpr (Format == encoding::q5_0 || Format == encoding::q8_0) {
        for (; feature + 64 <= k; feature += 64) {
            for (int part = 0; part < 2; ++part, slot ^= 1)
                sums[slot] = q5_q8_accumulate<Format, Sdot>(sums[slot], row + (feature / 32) * block_bytes<Format>()
                                                                + part * block_bytes<Format>(),
                                                            values + feature + part * 32,
                                                            scales + feature / 32 + part);
        }
        for (; feature < k; feature += 32, slot ^= 1) {
            sums[slot] = q5_q8_accumulate<Format, Sdot>(sums[slot], row + (feature / 32) * block_bytes<Format>(),
                                                        values + feature, scales + feature / 32);
        }
    } else {
        static_assert(Format == encoding::q6_k, "int8 activations serve Q4_0, Q4_1 and Q6_K");
        for (; feature + 256 <= k; feature += 256) {
            const unsigned char *block = row + (feature / 256) * 210;
            const float32x4_t d = vcvt_f32_f16(vld1_dup_f16(reinterpret_cast<const __fp16 *>(block + 208)));
            for (int half = 0; half < 2; ++half) {
                int32x4_t combined[4];
                const signed char *half_values = values + feature + half * 128;
                const int32_t *half_corrections = corrections + feature / 4 + half * 32;
                q6_half<0, Sdot>(block, half, half_values, half_corrections, combined);
                q6_half<1, Sdot>(block, half, half_values, half_corrections, combined);
                const float *block_scales = scales + feature / 32 + half * 4;
                for (int sub = 0; sub < 4; ++sub, slot ^= 1)
                    sums[slot] = vfmaq_f32(sums[slot], vcvtq_f32_s32(combined[sub]),
                                           vmulq_n_f32(d, block_scales[sub]));
            }
        }
    }
    float accumulator = vaddvq_f32(sums[0]) + vaddvq_f32(sums[1]);
    for (; feature < k; ++feature)
        accumulator += decode<Format>(row, feature)
                     * (scales[feature / 32] * static_cast<float>(values[feature]));
    return accumulator;
}

template <encoding Format>
FTT_TARGET_DOTPROD
float dot_int8_sdot(const signed char *values, const float *scales, const int32_t *block_sums,
                    const int32_t *corrections, const unsigned char *row, dim_t k) {
    return dot_int8_products<Format, true>(values, scales, block_sums, corrections, row, k);
}

template <encoding Format>
FTT_TARGET_DOTPROD
inline float dot_int8(const signed char *values, const float *scales, const int32_t *block_sums,
                       const int32_t *corrections, const unsigned char *row, dim_t k) {
    static const bool sdot = sdot_available();
    return sdot ? dot_int8_sdot<Format>(values, scales, block_sums, corrections, row, k)
                : dot_int8_products<Format, false>(values, scales, block_sums, corrections, row, k);
}

// dot() against R consecutive same-stride weight rows at once, e.g. the 4-row
// groups of the multi-row MoE kernels. The rows interleave inside the block
// loop, so R independent per-lane accumulator chains overlap where one row's
// serial chain exposed the block's latency, and every activation load serves
// R rows. Per row the block order, the two per-lane fp32 accumulators and the
// final horizontal reduce are exactly dot_int8_products's, so each row's
// result is bit-identical to calling dot() on that row alone.
template <encoding Format, int R, bool Sdot>
FTT_TARGET_DOTPROD
FTT_DEVICE_INLINE void dot_rows_products(const signed char *values, const float *scales,
                                         const int32_t *block_sums, const unsigned char *rows,
                                         dim_t row_stride, dim_t k, float *out) {
    float32x4_t sums[R][2];
    for (int r = 0; r < R; ++r) {
        sums[r][0] = vdupq_n_f32(0.0f);
        sums[r][1] = vdupq_n_f32(0.0f);
    }
    dim_t feature = 0;
    for (; feature + 64 <= k; feature += 64) {
        for (int r = 0; r < R; ++r) {
            const unsigned char *block = rows + r * row_stride + (feature / 32) * block_bytes<Format>();
            sums[r][0] = q4_accumulate<Format, Sdot>(sums[r][0], block, values + feature,
                                                     scales + feature / 32, block_sums + feature / 32);
            sums[r][1] = q4_accumulate<Format, Sdot>(sums[r][1], block + block_bytes<Format>(),
                                                     values + feature + 32, scales + feature / 32 + 1,
                                                     block_sums + feature / 32 + 1);
        }
    }
    for (; feature < k; feature += 32) {
        for (int r = 0; r < R; ++r) {
            const unsigned char *block = rows + r * row_stride + (feature / 32) * block_bytes<Format>();
            sums[r][0] = q4_accumulate<Format, Sdot>(sums[r][0], block, values + feature,
                                                     scales + feature / 32, block_sums + feature / 32);
        }
    }
    for (int r = 0; r < R; ++r)
        out[r] = vaddvq_f32(sums[r][0]) + vaddvq_f32(sums[r][1]);
}

template <encoding Format, int R>
FTT_TARGET_DOTPROD
void dot_rows_sdot(const signed char *values, const float *scales, const int32_t *block_sums,
                   const unsigned char *rows, dim_t row_stride, dim_t k, float *out) {
    dot_rows_products<Format, R, true>(values, scales, block_sums, rows, row_stride, k, out);
}

// dot() against R same-stride Q6_K weight rows at once, the Q6_K counterpart of
// dot_rows_products: the rows interleave inside the superblock loop, so R
// independent chains overlap where one row's serial chain exposed the
// superblock's latency, and every activation load serves R rows. Per row the
// superblock order, the two per-lane fp32 accumulators and the final reduce are
// exactly dot_int8_products's (sub's parity picks the lane, which is what the
// sequential slot alternation resolves to: eight accumulations per superblock
// keep the parity in step), so each row's result is bit-identical to dot() on
// that row alone.
template <int R, bool Sdot>
FTT_TARGET_DOTPROD
FTT_DEVICE_INLINE void dot_rows_q6(const signed char *values, const float *scales,
                                   const int32_t *block_sums, const int32_t *corrections,
                                   const unsigned char *rows, dim_t row_stride, dim_t k, float *out) {
    float32x4_t sums[R][2];
    for (int r = 0; r < R; ++r)
        sums[r][0] = sums[r][1] = vdupq_n_f32(0.0f);
    dim_t feature = 0;
    for (; feature + 256 <= k; feature += 256) {
        for (int r = 0; r < R; ++r) {
            const unsigned char *block = rows + r * row_stride + (feature / 256) * 210;
            const float32x4_t d = vcvt_f32_f16(vld1_dup_f16(reinterpret_cast<const __fp16 *>(block + 208)));
            for (int half = 0; half < 2; ++half) {
                int32x4_t combined[4];
                const signed char *half_values = values + feature + half * 128;
                const int32_t *half_corrections = corrections + feature / 4 + half * 32;
                q6_half<0, Sdot>(block, half, half_values, half_corrections, combined);
                q6_half<1, Sdot>(block, half, half_values, half_corrections, combined);
                const float *block_scales = scales + feature / 32 + half * 4;
                for (int sub = 0; sub < 4; ++sub)
                    sums[r][sub & 1] = vfmaq_f32(sums[r][sub & 1], vcvtq_f32_s32(combined[sub]),
                                                 vmulq_n_f32(d, block_scales[sub]));
            }
        }
    }
    for (int r = 0; r < R; ++r) {
        float accumulator = vaddvq_f32(sums[r][0]) + vaddvq_f32(sums[r][1]);
        for (dim_t tail = feature; tail < k; ++tail)
            accumulator += decode<encoding::q6_k>(rows + r * row_stride, tail)
                         * (scales[tail / 32] * static_cast<float>(values[tail]));
        out[r] = accumulator;
    }
}

template <encoding Format, int R>
FTT_TARGET_DOTPROD
inline void dot_rows_int8(const signed char *values, const float *scales, const int32_t *block_sums,
                          const int32_t *corrections, const unsigned char *rows, dim_t row_stride,
                          dim_t k, float *out) {
    if constexpr (Format == encoding::q4_0 || Format == encoding::q4_1) {
        static const bool sdot = sdot_available();
        if (sdot)
            dot_rows_sdot<Format, R>(values, scales, block_sums, rows, row_stride, k, out);
        else
            dot_rows_products<Format, R, false>(values, scales, block_sums, rows, row_stride, k, out);
    } else if constexpr (Format == encoding::q6_k) {
        static const bool sdot = sdot_available();
        if (sdot)
            dot_rows_q6<R, true>(values, scales, block_sums, corrections, rows, row_stride, k, out);
        else
            dot_rows_q6<R, false>(values, scales, block_sums, corrections, rows, row_stride, k, out);
    } else {
        for (int r = 0; r < R; ++r)
            out[r] = dot_int8<Format>(values, scales, block_sums, corrections,
                                      rows + r * row_stride, k);
    }
}

// R weight rows (one stride) against NT prepared activations (prefill token rows): each weight block is decoded
// once and applied to every activation. Per (row, activation) the block order, the int32 products, the scale
// multiply, the two per-lane fp32 accumulators (block b into sums[b % 2]) and the final reduce are exactly
// dot_int8_products's, so every result is bit-identical to dot() of that pair alone.
template <encoding Format, int R, int NT, bool Sdot>
FTT_TARGET_DOTPROD
FTT_DEVICE_INLINE void dot_tile_products(const signed char *const *values, const float *const *scales,
                                         const int32_t *const *block_sums, const unsigned char *rows,
                                         dim_t row_stride, dim_t k, float *out) {
    static_assert(Format == encoding::q4_0 || Format == encoding::q4_1 || Format == encoding::q5_0
                  || Format == encoding::q8_0, "dot_tile serves the 32-element int8 block formats");
    float32x4_t sums[R][NT][2];
    for (int r = 0; r < R; ++r)
        for (int t = 0; t < NT; ++t)
            sums[r][t][0] = sums[r][t][1] = vdupq_n_f32(0.0f);
    const dim_t blocks = k / 32;
    for (dim_t b = 0; b < blocks; ++b) {
        int8x16_t codes_low[R], codes_high[R];
        float32x4_t d[R];
        float32x4_t m[R];
        for (int r = 0; r < R; ++r) {
            const unsigned char *block = rows + r * row_stride + b * block_bytes<Format>();
            if constexpr (Format == encoding::q4_0 || Format == encoding::q4_1) {
                constexpr int header = Format == encoding::q4_0 ? 2 : 4;
                const int8x16_t offset = vdupq_n_s8(Format == encoding::q4_1 ? 0 : 8);
                const uint8x16_t packed = vld1q_u8(block + header);
                codes_low[r] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, vdupq_n_u8(15))), offset);
                codes_high[r] = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), offset);
                if constexpr (Format == encoding::q4_1)
                    m[r] = vcvt_f32_f16(vld1_dup_f16(reinterpret_cast<const __fp16 *>(block + 2)));
            } else if constexpr (Format == encoding::q8_0) {
                codes_low[r] = vld1q_s8(reinterpret_cast<const signed char *>(block + 2));
                codes_high[r] = vld1q_s8(reinterpret_cast<const signed char *>(block + 18));
            } else {
                const uint8x16_t high_low = q5_high_bits(block + 2, 0);
                const uint8x16_t high_high = q5_high_bits(block + 2, 1);
                const uint8x16_t packed = vld1q_u8(block + 6);
                codes_low[r] = vsubq_s8(vreinterpretq_s8_u8(vaddq_u8(
                    vandq_u8(packed, vdupq_n_u8(15)), vshlq_n_u8(high_low, 4))), vdupq_n_s8(16));
                codes_high[r] = vsubq_s8(vreinterpretq_s8_u8(vaddq_u8(
                    vshrq_n_u8(packed, 4), vshlq_n_u8(high_high, 4))), vdupq_n_s8(16));
            }
            d[r] = vcvt_f32_f16(vld1_dup_f16(reinterpret_cast<const __fp16 *>(block)));
        }
        const int slot = static_cast<int>(b & 1);
        for (int t = 0; t < NT; ++t) {
            const int8x16_t first = vld1q_s8(values[t] + b * 32);
            const int8x16_t second = vld1q_s8(values[t] + b * 32 + 16);
            const float scale = scales[t][b];
            for (int r = 0; r < R; ++r) {
                int32x4_t products = neon_product<Sdot>(vdupq_n_s32(0), codes_low[r], first);
                products = neon_product<Sdot>(products, codes_high[r], second);
                const float32x4_t weight = vmulq_n_f32(d[r], scale);
                sums[r][t][slot] = vfmaq_f32(sums[r][t][slot], vcvtq_f32_s32(products), weight);
                if constexpr (Format == encoding::q4_1) {
                    const float32x4_t bias = vmulq_n_f32(m[r], scale);
                    const float32x4_t value = vcvtq_f32_s32(vsetq_lane_s32(block_sums[t][b], vdupq_n_s32(0), 0));
                    sums[r][t][slot] = vfmaq_f32(sums[r][t][slot], value, bias);
                }
            }
        }
    }
    for (int r = 0; r < R; ++r)
        for (int t = 0; t < NT; ++t)
            out[r * NT + t] = vaddvq_f32(sums[r][t][0]) + vaddvq_f32(sums[r][t][1]);
}

template <encoding Format, int R, int NT>
FTT_TARGET_DOTPROD
void dot_tile_sdot(const signed char *const *values, const float *const *scales, const int32_t *const *block_sums,
                   const unsigned char *rows, dim_t row_stride, dim_t k, float *out) {
    dot_tile_products<Format, R, NT, true>(values, scales, block_sums, rows, row_stride, k, out);
}

} // namespace ftt::quantized::detail
#endif
