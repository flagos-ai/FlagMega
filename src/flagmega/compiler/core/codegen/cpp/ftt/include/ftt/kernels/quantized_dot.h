/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../quant/compat_encoding.h"

namespace ftt::quantized {

// Decode one packed 32-element block into `out`: out[i] is exactly
// decode<Format>(row, feature + i). The q4_0 vector path widens the same
// nibble-minus-8 ints to fp32 and multiplies by the same d, so every element
// converts and rounds exactly like the scalar decode. Other formats (and
// non-NEON builds) keep the scalar element loop.
template <encoding Format>
FTT_DEVICE_INLINE void decode_block(const unsigned char *row, dim_t feature, float *out) {
#if defined(FTT_QUANTIZED_NEON)
    if constexpr (Format == encoding::q4_0) {
        const unsigned char *block = row + (feature / 32) * block_bytes<Format>();
        const float d = load_f16(block);
        const uint8x16_t packed = vld1q_u8(block + 2);
        const int8x16_t low = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, vdupq_n_u8(15))), vdupq_n_s8(8));
        const int8x16_t high = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), vdupq_n_s8(8));
        const float32x4_t d4 = vdupq_n_f32(d);
        const int16x8_t l16 = vmovl_s8(vget_low_s8(low));
        const int16x8_t h16 = vmovl_s8(vget_high_s8(low));
        const int16x8_t l16b = vmovl_s8(vget_low_s8(high));
        const int16x8_t h16b = vmovl_s8(vget_high_s8(high));
        vst1q_f32(out + 0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l16))), d4));
        vst1q_f32(out + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l16))), d4));
        vst1q_f32(out + 8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h16))), d4));
        vst1q_f32(out + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h16))), d4));
        vst1q_f32(out + 16, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l16b))), d4));
        vst1q_f32(out + 20, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l16b))), d4));
        vst1q_f32(out + 24, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h16b))), d4));
        vst1q_f32(out + 28, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h16b))), d4));
        return;
    }
#endif
    for (int i = 0; i < 32; ++i)
        out[i] = decode<Format>(row, feature + static_cast<dim_t>(i));
}

namespace detail {

// Assemble bytes without imposing alignment on the packed row. Named words
// keep the low/high nibble cache in registers rather than an indexed array.
FTT_DEVICE_INLINE unsigned int load_u32(const unsigned char *p) {
    return load_u16(p) | (load_u16(p + 2) << 16);
}

// Construct once inside the valid complete256-block prefix guard. Offsets used
// below are multiples of four and each span stays inside that complete prefix;
// row/block strides136 preserve the base alignment. This does not upgrade the
// public alignment-one UINT8 ABI or infer allocation bounds from address space.
class iq4_row_reader {
    const unsigned char *row_;
#if defined(FTT_ARCH_NVIDIA) && defined(FTT_DEVICE_PASS)
    unsigned long long global_address_ = 0;
    bool global_words_;
#endif
public:
    FTT_DEVICE_INLINE explicit iq4_row_reader(const unsigned char *row) : row_(row)
#if defined(FTT_ARCH_NVIDIA) && defined(FTT_DEVICE_PASS)
        , global_words_(arch::try_aligned_global_u32_address(row, global_address_))
#endif
    {}

    FTT_DEVICE_INLINE bool uses_global_words() const {
#if defined(FTT_ARCH_NVIDIA) && defined(FTT_DEVICE_PASS)
        return global_words_;
#else
        return false;
#endif
    }

    FTT_DEVICE_INLINE unsigned int word(dim_t byte_offset) const {
#if defined(FTT_ARCH_NVIDIA) && defined(FTT_DEVICE_PASS)
        if (global_words_)
            return arch::load_global_u32(global_address_ + static_cast<size_type>(byte_offset));
#endif
        return load_u32(row_ + byte_offset);
    }
};

FTT_DEVICE_INLINE int iq4_value(unsigned int code) {
    const unsigned int word = code < 8
        ? (code < 4 ? 0xbfad9881u : 0xf6eaddcfu)
        : (code < 12 ? 0x26190d01u : 0x71594535u);
    const unsigned int value = (word >> (8 * (code & 3))) & 255;
    return static_cast<int>(value) - static_cast<int>((value & 128) << 1);
}

#if defined(FTT_ARCH_NVIDIA)
template <int Nibble>
FTT_DEVICE_INLINE unsigned int iq4_lut4(unsigned int packed) {
    static_assert(Nibble == 0 || Nibble == 4, "IQ4 has low and high nibble passes.");
    const unsigned int q = (packed >> Nibble) & 0x0f0f0f0fu;
    // Compact the four code nibbles, then clear every PRMT sign-selector bit.
    const unsigned int pairs = (q | (q >> 4)) & 0x00ff00ffu;
    const unsigned int selector = (pairs | (pairs >> 8)) & 0x7777u;
    const unsigned int high = (q >> 3) & 0x01010101u;
    const unsigned int mask = high * 255u;
    const unsigned int lo = arch::byte_permute_default(0xbfad9881u, 0xf6eaddcfu, selector);
    const unsigned int hi = arch::byte_permute_default(0x26190d01u, 0x71594535u, selector);
    return (lo & ~mask) | (hi & mask);
}

template <int Nibble, class T>
FTT_DEVICE_INLINE float iq4_nibble_dot_grouped(const T *source, unsigned int word0,
                                             unsigned int word1, unsigned int word2,
                                             unsigned int word3, float factor,
                                             float accumulator) {
    // One decoded quad dies after four ascending scalar updates. All low quads
    // are called before any high quad; no source vector load or extra accumulator.
    FTT_NO_UNROLL
    for (int quad = 0; quad < 4; ++quad) {
        const unsigned int packed = quad < 2
            ? (quad == 0 ? word0 : word1) : (quad == 2 ? word2 : word3);
        const unsigned int levels = iq4_lut4<Nibble>(packed);
        const T *values = source + quad * 4;
        float weight = factor * static_cast<float>(arch::signed_byte_extract<0>(levels));
        accumulator += weight * to_float(values[0]);
        weight = factor * static_cast<float>(arch::signed_byte_extract<1>(levels));
        accumulator += weight * to_float(values[1]);
        weight = factor * static_cast<float>(arch::signed_byte_extract<2>(levels));
        accumulator += weight * to_float(values[2]);
        weight = factor * static_cast<float>(arch::signed_byte_extract<3>(levels));
        accumulator += weight * to_float(values[3]);
    }
    return accumulator;
}
#endif

template <int Nibble, class T>
FTT_DEVICE_INLINE float iq4_nibble_dot(const T *source, unsigned int word0,
                                     unsigned int word1, unsigned int word2,
                                     unsigned int word3, float factor,
                                     float accumulator) {
#if defined(FTT_ARCH_NVIDIA) && defined(FTT_DEVICE_PASS)
    return iq4_nibble_dot_grouped<Nibble>(source, word0, word1, word2, word3, factor, accumulator);
#else
    // Explicit register selection avoids an indexed local cache. Do not
    // unroll the recurrence: it is reused by every native dot call body.
    FTT_NO_UNROLL
    for (int lane = 0; lane < 16; ++lane) {
        const unsigned int packed = lane < 8
            ? (lane < 4 ? word0 : word1) : (lane < 12 ? word2 : word3);
        const unsigned int code = (packed >> (8 * (lane & 3) + Nibble)) & 15;
        const float weight = factor * static_cast<float>(iq4_value(code));
        accumulator += weight * to_float(source[lane]);
    }
    return accumulator;
#endif
}

} // namespace detail

#if defined(FTT_QUANTIZED_NEON)
namespace detail {

template <class T> struct neon_source {
    static constexpr bool supported = false;
};

template <> struct neon_source<float> {
    static constexpr bool supported = true;
    static FTT_DEVICE_INLINE float32x4x4_t load(const float *source) {
        return vld1q_f32_x4(source);
    }
};

template <> struct neon_source<bfloat16_t> {
    static constexpr bool supported = true;
    // bf16 is the top half of fp32.
    static FTT_DEVICE_INLINE float32x4_t widen(uint16x4_t halves) {
        return vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(halves), 16));
    }
    static FTT_DEVICE_INLINE float32x4x4_t load(const bfloat16_t *source) {
        const uint16x8x2_t halves = vld1q_u16_x2(
            reinterpret_cast<const unsigned short *>(source));
        return {widen(vget_low_u16(halves.val[0])), widen(vget_high_u16(halves.val[0])),
                widen(vget_low_u16(halves.val[1])), widen(vget_high_u16(halves.val[1]))};
    }
};

// `codes` holds 16 signed levels; `scale * level + bias` is each weight.
template <bool Add>
FTT_DEVICE_INLINE float32x4_t neon_accumulate(float32x4_t sum, int8x16_t codes,
                                              const float32x4x4_t &values,
                                              float scale, float bias) {
    const int16x8_t halves[2] = {vmovl_s8(vget_low_s8(codes)), vmovl_high_s8(codes)};
    for (int quarter = 0; quarter < 4; ++quarter) {
        const int32x4_t narrow = quarter & 1 ? vmovl_high_s16(halves[quarter >> 1])
                                              : vmovl_s16(vget_low_s16(halves[quarter >> 1]));
        float32x4_t weight = vmulq_n_f32(vcvtq_f32_s32(narrow), scale);
        if constexpr (Add) {
            weight = vaddq_f32(weight, vdupq_n_f32(bias));
        }
        sum = vaddq_f32(sum, vmulq_f32(weight, values.val[quarter]));
    }
    return sum;
}

FTT_DEVICE_INLINE float neon_finish(float32x4_t sum) {
    return vaddvq_f32(sum);
}

// Exact int32 sum of 16 int8 products per lane group.
FTT_DEVICE_INLINE int32x4_t neon_widen_dot(int32x4_t sum, int8x16_t codes, int8x16_t values) {
    const int16x8_t low_codes = vmovl_s8(vget_low_s8(codes));
    const int16x8_t low_values = vmovl_s8(vget_low_s8(values));
    const int16x8_t high_codes = vmovl_high_s8(codes);
    const int16x8_t high_values = vmovl_high_s8(values);
    sum = vmlal_s16(sum, vget_low_s16(low_codes), vget_low_s16(low_values));
    sum = vmlal_high_s16(sum, low_codes, low_values);
    sum = vmlal_s16(sum, vget_low_s16(high_codes), vget_low_s16(high_values));
    return vmlal_high_s16(sum, high_codes, high_values);
}

} // namespace detail
#endif

template <encoding Format, class T>
FTT_DEVICE_INLINE float dot(const T *source, const unsigned char *row, dim_t k) {
    float accumulator = 0.0f;
    dim_t feature = 0;
    if constexpr (Format == encoding::q8_0) {
        // Whole blocks: the FP16 scale multiplies each decoded code, as decode().
        const dim_t complete = k > 0 ? k - k % 32 : 0;
        FTT_NO_UNROLL
        for (; feature < complete; feature += 32) {
            const unsigned char *block = row + (feature / 32) * 34;
            const float d = load_f16(block);
            FTT_NO_UNROLL
            for (int lane = 0; lane < 32; ++lane)
                accumulator += (d * static_cast<float>(static_cast<signed char>(block[2 + lane])))
                             * to_float(source[feature + lane]);
        }
    }
    if constexpr (Format == encoding::iq4_xs) {
        // k<=0 must touch neither pointer. A complete prefix also avoids
        // signed overflow in the block bound/increment and any tail preload.
        const dim_t complete = k > 0 ? k - k % 256 : 0;
        if (complete > 0) {
        const detail::iq4_row_reader reader(row);
        FTT_NO_UNROLL
        for (; feature < complete; feature += 256) {
            const dim_t block_offset = (feature / 256) * 136;
            const unsigned char *block = row + block_offset;
            const float d = load_f16(block);
            const unsigned int high = load_u16(block + 2);
            const unsigned int low = reader.word(block_offset + 4);
            FTT_NO_UNROLL
            for (int group = 0; group < 8; ++group) {
                const unsigned int scale_bits = ((low >> (4 * group)) & 15)
                    | (((high >> (2 * group)) & 3) << 4);
                const int scale = static_cast<int>(scale_bits) - 32;
                const float factor = d * static_cast<float>(scale);
                const dim_t payload = block_offset + 8 + group * 16;
                const unsigned int word0 = reader.word(payload);
                const unsigned int word1 = reader.word(payload + 4);
                const unsigned int word2 = reader.word(payload + 8);
                const unsigned int word3 = reader.word(payload + 12);
                const T *values = source + feature + group * 32;
                // GGML stores low features0..15 then high features16..31.
                // Reuse every payload byte without interleaving those halves
                // or moving the factor into the activation product.
                accumulator = detail::iq4_nibble_dot<0>(values, word0, word1, word2, word3, factor, accumulator);
                accumulator = detail::iq4_nibble_dot<4>(values + 16, word0, word1, word2, word3, factor, accumulator);
            }
            }
        }
    }
    if constexpr (Format == encoding::q4_0 || Format == encoding::q4_1) {
        const dim_t complete = k > 0 ? k - k % 32 : 0;
        if (complete > 0) {
            constexpr int header = Format == encoding::q4_0 ? 2 : 4;
#if defined(FTT_QUANTIZED_NEON)
            if constexpr (detail::neon_source<T>::supported) {
                constexpr bool Add = Format == encoding::q4_1;
                // GGML packs features 0..15 in the low nibbles, 16..31 in the high.
                const int8x16_t offset = vdupq_n_s8(Add ? 0 : 8);
                float32x4_t sum = vdupq_n_f32(0.0f);
                for (; feature < complete; feature += 32) {
                    const unsigned char *block = row + (feature / 32) * block_bytes<Format>();
                    const uint8x16_t packed = vld1q_u8(block + header);
                    const int8x16_t low = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, vdupq_n_u8(15))), offset);
                    const int8x16_t high = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), offset);
                    const float32x4x4_t first = detail::neon_source<T>::load(source + feature);
                    const float32x4x4_t second = detail::neon_source<T>::load(source + feature + 16);
                    const float d = load_f16(block);
                    const float bias = Add ? load_f16(block + 2) : 0.0f;
                    sum = detail::neon_accumulate<Add>(sum, low, first, d, bias);
                    sum = detail::neon_accumulate<Add>(sum, high, second, d, bias);
                }
                accumulator += detail::neon_finish(sum);
            } else
#endif
            {
            FTT_NO_UNROLL
            for (; feature < complete; feature += 32) {
                const unsigned char *block = row + (feature / 32) * block_bytes<Format>();
                const float d = load_f16(block);
                const unsigned char *payload = block + header;
                for (int lane = 0; lane < 32; ++lane) {
                    const unsigned int code = nibble(payload, lane);
                    if constexpr (Format == encoding::q4_0) {
                        accumulator += (d * static_cast<float>(static_cast<int>(code) - 8))
                                     * to_float(source[feature + lane]);
                    } else {
                        accumulator += (d * static_cast<float>(code) + load_f16(block + 2))
                                     * to_float(source[feature + lane]);
                    }
                }
            }
            }
        }
    }
    if constexpr (Format == encoding::q5_0 || Format == encoding::q8_0) {
#if defined(FTT_QUANTIZED_NEON)
        if constexpr (detail::neon_source<T>::supported) {
            const dim_t complete = k > 0 ? k - k % 32 : 0;
            float32x4_t sum = vdupq_n_f32(0.0f);
            for (; feature < complete; feature += 32) {
                const unsigned char *block = row + (feature / 32) * block_bytes<Format>();
                const float d = load_f16(block);
                const float32x4x4_t first = detail::neon_source<T>::load(source + feature);
                const float32x4x4_t second = detail::neon_source<T>::load(source + feature + 16);
                if constexpr (Format == encoding::q8_0) {
                    const int8x16_t codes_low = vld1q_s8(reinterpret_cast<const signed char *>(block + 2));
                    const int8x16_t codes_high = vld1q_s8(reinterpret_cast<const signed char *>(block + 18));
                    sum = detail::neon_accumulate<false>(sum, codes_low, first, d, 0.0f);
                    sum = detail::neon_accumulate<false>(sum, codes_high, second, d, 0.0f);
                } else {
                    const uint8x16_t high_low = q5_high_bits(block + 2, 0);
                    const uint8x16_t high_high = q5_high_bits(block + 2, 1);
                    const uint8x16_t packed = vld1q_u8(block + 6);
                    const int8x16_t codes_low = vsubq_s8(vreinterpretq_s8_u8(vaddq_u8(
                        vandq_u8(packed, vdupq_n_u8(15)), vshlq_n_u8(high_low, 4))), vdupq_n_s8(16));
                    const int8x16_t codes_high = vsubq_s8(vreinterpretq_s8_u8(vaddq_u8(
                        vshrq_n_u8(packed, 4), vshlq_n_u8(high_high, 4))), vdupq_n_s8(16));
                    sum = detail::neon_accumulate<false>(sum, codes_low, first, d, 0.0f);
                    sum = detail::neon_accumulate<false>(sum, codes_high, second, d, 0.0f);
                }
            }
            accumulator += detail::neon_finish(sum);
        }
#endif
    }
    if constexpr (Format == encoding::q6_k) {
        const dim_t complete = k > 0 ? k - k % 256 : 0;
        if (complete > 0) {
#if defined(FTT_QUANTIZED_NEON)
            if constexpr (detail::neon_source<T>::supported) {
                float32x4_t sum = vdupq_n_f32(0.0f);
                for (; feature < complete; feature += 256) {
                    const unsigned char *block = row + (feature / 256) * 210;
                    const float d = load_f16(block + 208);
                    for (int half = 0; half < 2; ++half) {
                        for (int sub = 0; sub < 4; ++sub) {
                            const int low_shift = -4 * (sub / 2);
                            const int high_shift = -2 * sub;
                            for (int part = 0; part < 2; ++part) {
                                // ql: 64 low nibbles then 64 high per 128-wide half;
                                // qh holds the top two bits.
                                const uint8x16_t low = vandq_u8(vshlq_u8(vld1q_u8(
                                    block + half * 64 + (sub % 2) * 32 + part * 16),
                                    vdupq_n_s8(low_shift)), vdupq_n_u8(15));
                                const uint8x16_t high = vandq_u8(vshlq_u8(vld1q_u8(
                                    block + 128 + half * 32 + part * 16),
                                    vdupq_n_s8(high_shift)), vdupq_n_u8(3));
                                const int8x16_t codes = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(
                                    low, vshlq_u8(high, vdupq_n_s8(4)))), vdupq_n_s8(32));
                                const float factor = d * static_cast<float>(static_cast<signed char>(
                                    block[192 + half * 8 + sub * 2 + part]));
                                const float32x4x4_t values = detail::neon_source<T>::load(
                                    source + feature + half * 128 + sub * 32 + part * 16);
                                sum = detail::neon_accumulate<false>(sum, codes, values, factor, 0.0f);
                            }
                        }
                    }
                }
                accumulator += detail::neon_finish(sum);
            } else
#endif
            {
            FTT_NO_UNROLL
            for (; feature < complete; feature += 256) {
                const unsigned char *block = row + (feature / 256) * 210;
                const float d = load_f16(block + 208);
                for (int half = 0; half < 2; ++half) {
                    for (int sub = 0; sub < 4; ++sub) {
                        const int shift = 4 * (sub / 2);
                        const unsigned char *low = block + half * 64 + (sub % 2) * 32;
                        const unsigned char *high = block + 128 + half * 32;
                        for (int part = 0; part < 2; ++part) {
                            const float factor = d * static_cast<float>(static_cast<signed char>(
                                block[192 + half * 8 + sub * 2 + part]));
                            const T *values = source + feature + half * 128 + sub * 32 + part * 16;
                            for (int i = 0; i < 16; ++i) {
                                const int code = ((low[part * 16 + i] >> shift) & 15)
                                               | (((high[part * 16 + i] >> (2 * sub)) & 3) << 4);
                                accumulator += (factor * static_cast<float>(code - 32)) * to_float(values[i]);
                            }
                        }
                    }
                }
            }
            }
        }
    }
    // Q4 and the IQ4 partial block retain the exact scalar access/arithmetic
    // path. Full reductions stay FP32, with the target's original contraction.
    FTT_NO_UNROLL
    for (; feature < k; ++feature)
        accumulator += decode<Format>(row, feature) * to_float(source[feature]);
    return accumulator;
}

// A source row as a kernel hands it to many weight rows: the fp32 values, or
// their int8 form once `prepare` quantized them (values is then non-null;
// block_sums then holds each 32-element block's exact int8 sum, and
// corrections Q6_K's per-lane offsets).
template <class T>
struct prepared_source {
    const T *source;
    const signed char *values;
    const float *scales;
    const int32_t *block_sums;
    const int32_t *corrections;
};

} // namespace ftt::quantized
