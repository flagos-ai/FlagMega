/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

// Inner loop of the cpu-worker packed k-major GEMV kernels.
//
// Default: the lane dot.  One row at a time, k along the vector lanes (fp32
// FMLA on armv8-a, BFDOT on an SVE2/BF16 build), lanes summed at the end.
// Every product is still exact; only the addition order differs from the
// scalar model, so the result passes the Artifact's tolerance gate but is not
// bit for bit equal to the oneDNN BF16 matmul.
//
// -DFTT_CPU_DOT_RNO makes the scalar model (`cpu_bf16_dot_pair_rno`) the
// contract again: every k pair is multiply, round-to-odd pair add,
// round-to-odd accumulate, in ascending k.  The vector paths keep that serial
// chain per row and put the *rows* in the lanes instead: lane i is row
// `row + i`, one step is one k pair, so every lane adds the same values in the
// same order as the scalar model.
//
//   * NEON reproduces the model bit for bit (exact fp32 products, 2Sum, odd
//     rounding, denormal flushes) on the default armv8-a build.
//   * SVE BF16 hands the pair to `BFDOT`.  Hardware rounds a subnormal pair
//     sum where the model flushes it, so that path is only equal while no
//     product falls below the bf16 normal range.
//
// Both need four rows at a stride of one k run and one contiguous k run,
// checked against the kernel's own offset expression per k group.  Groups
// that do not match, and every tail, take the scalar path.

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#if defined(FTT_CPU_SVE_DOT)
#include <arm_sve.h>
#endif

namespace ftt {
namespace cpu_detail {

#if defined(FTT_CPU_DOT_RNO)

namespace packed_dot_neon {

FTT_DEVICE_INLINE uint32x4_t flush(uint32x4_t value) {
    const uint32x4_t denormal =
        vceqq_u32(vandq_u32(value, vdupq_n_u32(0x7f800000u)), vdupq_n_u32(0u));
    return vandq_u32(value, vorrq_u32(vdupq_n_u32(0x80000000u), vmvnq_u32(denormal)));
}

// `cpu_bf16_add_rno` for flushed finite inputs.
FTT_DEVICE_INLINE uint32x4_t add_rno(uint32x4_t left, uint32x4_t right) {
    const float32x4_t a = vreinterpretq_f32_u32(left);
    const float32x4_t b = vreinterpretq_f32_u32(right);
    const float32x4_t sum = vaddq_f32(a, b);
    // 2Sum: `error` is exact for every finite `sum`, subnormals included.
    const float32x4_t virtual_b = vsubq_f32(sum, a);
    const float32x4_t error = vaddq_f32(vsubq_f32(a, vsubq_f32(sum, virtual_b)),
                                        vsubq_f32(b, virtual_b));
    const uint32x4_t sum_bits = vreinterpretq_u32_f32(sum);
    const uint32x4_t error_bits = vreinterpretq_u32_f32(error);
    const uint32x4_t magnitude = vbicq_u32(sum_bits, vdupq_n_u32(0x80000000u));
    const uint32x4_t nonfinite = vcgeq_u32(magnitude, vdupq_n_u32(0x7f800000u));
    const uint32x4_t inexact = vmvnq_u32(vceqq_u32(vbicq_u32(error_bits, vdupq_n_u32(0x80000000u)),
                                                  vdupq_n_u32(0u)));
    // The exact value lies beyond `sum` (away from zero) unless the error
    // pulls it back, so this is the truncation of the exact value.
    const uint32x4_t back = vandq_u32(inexact, vtstq_u32(veorq_u32(error_bits, sum_bits),
                                                         vdupq_n_u32(0x80000000u)));
    const uint32x4_t away_from_zero = vorrq_u32(vshrq_n_u32(sum_bits, 31), vdupq_n_u32(1u));
    const uint32x4_t truncated = vsubq_u32(sum_bits, vandq_u32(back, away_from_zero));
    // Round-to-odd of a non-representable value is its truncation with the
    // least significant bit set; `truncated | 1` is also right when the
    // truncation is already odd-adjacent from below.
    const uint32x4_t rounded = vbslq_u32(inexact, vorrq_u32(truncated, vdupq_n_u32(1u)),
                                         truncated);
    const uint32x4_t flush_result = vcltq_u32(vbicq_u32(rounded, vdupq_n_u32(0x80000000u)),
                                              vdupq_n_u32(0x00800000u));
    const uint32x4_t flushed = vbslq_u32(flush_result, vandq_u32(sum_bits, vdupq_n_u32(0x80000000u)),
                                         rounded);
    const uint32x4_t finite = vbslq_u32(nonfinite, sum_bits, flushed);
    const uint32x4_t nan = vcgtq_u32(magnitude, vdupq_n_u32(0x7f800000u));
    return vbslq_u32(nan, vdupq_n_u32(0x7fc00000u), finite);
}

FTT_DEVICE_INLINE uint32x4_t multiply(uint32x4_t left, uint32x4_t right) {
    return flush(vreinterpretq_u32_f32(vmulq_f32(vreinterpretq_f32_u32(left),
                                                vreinterpretq_f32_u32(right))));
}

FTT_DEVICE_INLINE uint16x8_t flush_bf16(uint16x8_t value) {
    const uint16x8_t denormal = vceqq_u16(vandq_u16(value, vdupq_n_u16(0x7f80u)),
                                          vdupq_n_u16(0u));
    return vbslq_u16(denormal, vandq_u16(value, vdupq_n_u16(0x8000u)), value);
}

FTT_DEVICE_INLINE unsigned int flush_pair(unsigned int word) {
    if ((word & 0x00007f80u) == 0u) {
        word &= 0xffff7fffu;
    }
    if ((word & 0x7f800000u) == 0u) {
        word &= 0x7fffffffu;
    }
    return word;
}

// One k run of four rows -> per pair, lanes [row0 pair, row1 pair, row2 pair, row3 pair].
FTT_DEVICE_INLINE void interleave(const uint32x4_t (&rows)[4], uint32x4_t (&pairs)[4]) {
    // A64 TRN and ZIP both interleave (TRN even/odd lanes, ZIP low/high
    // halves), so rows 0/2 and 1/3 pair up first and the two pairs merge second.
    const uint32x4_t even02 = vtrn1q_u32(rows[0], rows[2]);
    const uint32x4_t even13 = vtrn1q_u32(rows[1], rows[3]);
    const uint32x4_t odd02 = vtrn2q_u32(rows[0], rows[2]);
    const uint32x4_t odd13 = vtrn2q_u32(rows[1], rows[3]);
    pairs[0] = vzip1q_u32(even02, even13);
    pairs[1] = vzip1q_u32(odd02, odd13);
    pairs[2] = vzip2q_u32(even02, even13);
    pairs[3] = vzip2q_u32(odd02, odd13);
}

FTT_DEVICE_INLINE uint32x4_t load_run(const bfloat16_t *row) {
    return vreinterpretq_u32_u16(flush_bf16(
        vld1q_u16(reinterpret_cast<const unsigned short *>(row))));
}

} // namespace packed_dot_neon

#else

// The default lane dot.  `load_source` widens (NEON) or copies (SVE) a block
// of the activation once for four rows; `accumulate` walks one weight run of
// one row with k in the lanes, over two accumulators so that consecutive
// steps do not wait on each other.
namespace packed_dot_lanes {

constexpr dim_t block = 64;

#if defined(FTT_CPU_SVE_DOT)
using Accumulator = svfloat32_t;
using Source = bfloat16_t;
// Every k length is legal: the predicated loads fill a short run with zeros.
constexpr dim_t granule = 1;
#elif defined(__ARM_NEON)
using Accumulator = float32x4_t;
using Source = float;
constexpr dim_t granule = 8;
#else
// No vector unit (a scalar reference build): four fused lanes in the NEON
// lane order, so the sums are the ones the NEON form computes.
struct Accumulator {
    float lane[4];
};
using Source = float;
constexpr dim_t granule = 8;

// bf16 is the top half of fp32: the same 16-bit shift as vshll_n_u16(_, 16).
FTT_DEVICE_INLINE float widen_bits(unsigned short bits) {
    const unsigned int word = static_cast<unsigned int>(bits) << 16;
    float value;
    __builtin_memcpy(&value, &word, sizeof(value));
    return value;
}

FTT_DEVICE_INLINE void fma_lanes(Accumulator &sum, const unsigned short *weight, const float *source) {
    for (int lane = 0; lane < 4; ++lane) {
        sum.lane[lane] = __builtin_fmaf(widen_bits(weight[lane]), source[lane], sum.lane[lane]);
    }
}
#endif

FTT_DEVICE_INLINE Accumulator zero() {
#if defined(FTT_CPU_SVE_DOT)
    return svdup_f32(0.0f);
#elif defined(__ARM_NEON)
    return vdupq_n_f32(0.0f);
#else
    return Accumulator{{0.0f, 0.0f, 0.0f, 0.0f}};
#endif
}

#if defined(FTT_CPU_SVE_DOT)
FTT_DEVICE_INLINE const __bf16 *bf16_ptr(const void *address) {
    return reinterpret_cast<const __bf16 *>(address);
}
#endif

// `source` holds `count` contiguous active elements.  bf16 is the top half of
// fp32, so widening is a 16-bit shift.
FTT_DEVICE_INLINE void load_source(Source *scratch, const bfloat16_t *source, dim_t count) {
#if defined(FTT_CPU_SVE_DOT)
    for (dim_t k = 0; k < count; k += svcnth()) {
        const svbool_t active = svwhilelt_b16(static_cast<unsigned long long>(k),
                                             static_cast<unsigned long long>(count));
        svst1_bf16(active, reinterpret_cast<__bf16 *>(scratch + k),
                   svld1_bf16(active, bf16_ptr(source + k)));
    }
#elif defined(__ARM_NEON)
    const unsigned short *packed = reinterpret_cast<const unsigned short *>(source);
    for (dim_t k = 0; k < count; k += 8) {
        const uint16x8_t words = vld1q_u16(packed + k);
        vst1q_f32(scratch + k, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(words), 16)));
        vst1q_f32(scratch + k + 4, vreinterpretq_f32_u32(vshll_high_n_u16(words, 16)));
    }
#else
    const unsigned short *packed = reinterpret_cast<const unsigned short *>(source);
    for (dim_t k = 0; k < count; k += 8) {  // whole 8-element runs, as the NEON form
        for (int lane = 0; lane < 8; ++lane) {
            scratch[k + lane] = widen_bits(packed[k + lane]);
        }
    }
#endif
}

// One element, for an activation whose address is not one affine run.
FTT_DEVICE_INLINE void store_source(Source *scratch, dim_t k, bfloat16_t value) {
#if defined(FTT_CPU_SVE_DOT)
    scratch[k] = value;
#else
    scratch[k] = to_float(value);
#endif
}

FTT_DEVICE_INLINE void accumulate(Accumulator &even, Accumulator &odd, const bfloat16_t *weight,
                                 const Source *source, dim_t count) {
#if defined(FTT_CPU_SVE_DOT)
    const dim_t lanes = svcnth();
    dim_t k = 0;
    for (; k + 2 * lanes <= count; k += 2 * lanes) {
        even = svbfdot_f32_m(svptrue_b32(), even, svld1_bf16(svptrue_b16(), bf16_ptr(weight + k)),
                             svld1_bf16(svptrue_b16(), bf16_ptr(source + k)));
        odd = svbfdot_f32_m(svptrue_b32(), odd, svld1_bf16(svptrue_b16(), bf16_ptr(weight + k + lanes)),
                            svld1_bf16(svptrue_b16(), bf16_ptr(source + k + lanes)));
    }
    if (k < count) {
        const svbool_t active = svwhilelt_b16(static_cast<unsigned long long>(k),
                                             static_cast<unsigned long long>(count));
        even = svbfdot_f32_m(svptrue_b32(), even, svld1_bf16(active, bf16_ptr(weight + k)),
                            svld1_bf16(active, bf16_ptr(source + k)));
    }
#elif defined(__ARM_NEON)
    const unsigned short *packed = reinterpret_cast<const unsigned short *>(weight);
    dim_t k = 0;
    for (; k + 16 <= count; k += 16) {
        const uint16x8_t first = vld1q_u16(packed + k);
        const uint16x8_t second = vld1q_u16(packed + k + 8);
        even = vfmaq_f32(even, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(first), 16)),
                         vld1q_f32(source + k));
        odd = vfmaq_f32(odd, vreinterpretq_f32_u32(vshll_high_n_u16(first, 16)),
                        vld1q_f32(source + k + 4));
        odd = vfmaq_f32(odd, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(second), 16)),
                        vld1q_f32(source + k + 8));
        even = vfmaq_f32(even, vreinterpretq_f32_u32(vshll_high_n_u16(second, 16)),
                         vld1q_f32(source + k + 12));
    }
    if (k < count) {
        const uint16x8_t words = vld1q_u16(packed + k);
        even = vfmaq_f32(even, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(words), 16)),
                         vld1q_f32(source + k));
        odd = vfmaq_f32(odd, vreinterpretq_f32_u32(vshll_high_n_u16(words, 16)),
                        vld1q_f32(source + k + 4));
    }
#else
    const unsigned short *packed = reinterpret_cast<const unsigned short *>(weight);
    dim_t k = 0;
    for (; k + 16 <= count; k += 16) {
        fma_lanes(even, packed + k, source + k);
        fma_lanes(odd, packed + k + 4, source + k + 4);
        fma_lanes(odd, packed + k + 8, source + k + 8);
        fma_lanes(even, packed + k + 12, source + k + 12);
    }
    if (k < count) {
        fma_lanes(even, packed + k, source + k);
        fma_lanes(odd, packed + k + 4, source + k + 4);
    }
#endif
}

FTT_DEVICE_INLINE float reduce(Accumulator even, Accumulator odd) {
#if defined(FTT_CPU_SVE_DOT)
    return svaddv_f32(svptrue_b32(), svadd_f32_x(svptrue_b32(), even, odd));
#elif defined(__ARM_NEON)
    return vaddvq_f32(vaddq_f32(even, odd));
#else
    // FADDP order of vaddvq_f32: (l0 + l1) + (l2 + l3).
    float sum[4];
    for (int lane = 0; lane < 4; ++lane) {
        sum[lane] = even.lane[lane] + odd.lane[lane];
    }
    return (sum[0] + sum[1]) + (sum[2] + sum[3]);
#endif
}

} // namespace packed_dot_lanes

#endif

} // namespace cpu_detail
} // namespace ftt
