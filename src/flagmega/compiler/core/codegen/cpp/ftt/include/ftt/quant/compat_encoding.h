/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../ftt.h"
#include "block_view.h"

#include <cstdlib>
#include <cstring>
#include <type_traits>

// Q4_0/Q4_1/Q6_K rows decode in NEON vectors on an ARM host. Every weight
// and product rounds exactly as the scalar loop does (multiply, then add);
// only the summation order changes, so the formats under the ordered
// bit-exact contract (IQ4_XS, Q4_K) stay scalar.
#if defined(__ARM_NEON) && !defined(FTT_DEVICE_PASS)
#define FTT_QUANTIZED_NEON 1
#include <arm_neon.h>
#endif

// An opt-in CPU build quantizes each activation row to int8 in 32-element
// blocks (the GGML q8_0 scheme) and accumulates exact int32 products. It is
// the llama.cpp numerics, not the fp32 reference.
#if defined(FTT_CPU_INT8_ACTIVATIONS) && defined(FTT_QUANTIZED_NEON)
#define FTT_QUANTIZED_INT8 1
#include <vector>
#if defined(__linux__)
#include <sys/auxv.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#endif

// The artifact's rdata lives in a 19 GiB file mapping, so a 2 MiB page stride
// never forms and every 4 KiB page costs a TLB walk that the hardware
// prefetcher cannot trigger ahead of use. Board measurement (2026-12-01,
// O6N): the same MoE access pattern streams at ~41 GB/s from anonymous THP
// memory but only ~25 GB/s from a file mapping; one prefetch issued ~8 KiB
// ahead recovers the full 41 GB/s. The walks are issued every 1 KiB of row
// progress, far ahead of the 4 KiB boundaries; PRFM faults are ignored by
// the architecture, so overshooting a row end is safe.
#if defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64)) && !defined(FTT_DEVICE_PASS)
#define FTT_CPU_PREFETCH 1
#ifndef FTT_CPU_PREFETCH_BYTES
#define FTT_CPU_PREFETCH_BYTES 8192
#endif
#define FTT_PF(addr) __builtin_prefetch((addr), 0, 1)
#else
#define FTT_PF(addr) ((void)(addr))
#endif

namespace ftt::quantized {

enum class encoding { iq4_xs, q4_k, q4_0, q4_1, q5_0, q5_k, q6_k, q8_0 };

template <encoding Format> struct codec_encoding;
template <> struct codec_encoding<encoding::iq4_xs> { using type = quant::iq4_xs; };
template <> struct codec_encoding<encoding::q4_k> { using type = quant::q4_k; };
template <> struct codec_encoding<encoding::q4_0> { using type = quant::q4_0; };
template <> struct codec_encoding<encoding::q4_1> { using type = quant::detail::q4_1; };
template <> struct codec_encoding<encoding::q5_0> { using type = quant::detail::q5_0; };
template <> struct codec_encoding<encoding::q5_k> { using type = quant::q5_k; };
template <> struct codec_encoding<encoding::q6_k> { using type = quant::q6_k; };
template <> struct codec_encoding<encoding::q8_0> { using type = quant::q8_0; };

template <encoding Format> using codec_encoding_t = typename codec_encoding<Format>::type;

FTT_DEVICE_INLINE unsigned int load_u16(const unsigned char *bytes) {
    return quant::detail::read_u16(bytes);
}

FTT_DEVICE_INLINE float load_f16(const unsigned char *bytes) {
    return quant::detail::read_f16(bytes);
}

template <encoding Format> FTT_DEVICE_INLINE constexpr int block_bytes() {
    return quant::encoding_traits<codec_encoding_t<Format>>::block_bytes;
}

template <encoding Format> FTT_DEVICE_INLINE constexpr int block_elements() {
    return quant::encoding_traits<codec_encoding_t<Format>>::block_elements;
}

template <encoding Format>
FTT_DEVICE_INLINE float decode(const unsigned char *row, dim_t feature) {
    const auto *block = row + feature / block_elements<Format>() * block_bytes<Format>();
    return quant::quant_codec<codec_encoding_t<Format>>::decode_element(block, feature % block_elements<Format>());
}

FTT_DEVICE_INLINE float decode_q5_0(const unsigned char *row, dim_t feature) {
    return decode<encoding::q5_0>(row, feature);
}

#if defined(FTT_QUANTIZED_NEON)
// Q5_0 packs the top bit of every 32-wide element group into four qh bytes:
// element 8*j+i takes bit i of qh[j]. Lane i of the result is that bit as 0/1
// (pair 0 serves elements 0..15, pair 1 elements 16..31).
FTT_DEVICE_INLINE uint8x16_t q5_high_bits(const unsigned char *qh, int pair) {
    static const int8x16_t shifts = {0, -1, -2, -3, -4, -5, -6, -7,
                                     0, -1, -2, -3, -4, -5, -6, -7};
    const uint8x16_t bytes = vcombine_u8(vdup_n_u8(qh[2 * pair]), vdup_n_u8(qh[2 * pair + 1]));
    return vandq_u8(vshlq_u8(bytes, shifts), vdupq_n_u8(1));
}
#endif

// GGML packs features 0..15 of a 32-wide group in the low nibbles, 16..31 in the high.
FTT_DEVICE_INLINE unsigned int nibble(const unsigned char *payload, int lane) {
    return lane < 16 ? (static_cast<unsigned int>(payload[lane]) & 15)
                     : (static_cast<unsigned int>(payload[lane - 16]) >> 4);
}

} // namespace ftt::quantized
