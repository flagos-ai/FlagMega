/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../../quant/codec.h"
#include <cstdint>
#include <utility>

namespace ftt::quantized {
enum class GGML { Q4_K, Q8_0, Q6_K, Q5_K, IQ4_NL, Q4_0 };

template <GGML Encoding> struct ggml_codec;
template <> struct ggml_codec<GGML::Q4_K> { using type = quant::q4_k; };
template <> struct ggml_codec<GGML::Q8_0> { using type = quant::q8_0; };
template <> struct ggml_codec<GGML::Q6_K> { using type = quant::q6_k; };
template <> struct ggml_codec<GGML::Q5_K> { using type = quant::q5_k; };
template <> struct ggml_codec<GGML::IQ4_NL> { using type = quant::detail::iq4_nl; };
template <> struct ggml_codec<GGML::Q4_0> { using type = quant::q4_0; };
template <GGML Encoding> using ggml_encoding = typename ggml_codec<Encoding>::type;

template <GGML Encoding> inline constexpr int block_elements = ggml_encoding<Encoding>::block_elements;
template <GGML Encoding> inline constexpr int block_bytes = ggml_encoding<Encoding>::block_bytes;

inline std::pair<int, int> k_scale_min(const std::uint8_t *scales, int group) {
    if (group < 4) return {scales[group] & 63, scales[group + 4] & 63};
    return {
        (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4),
        (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4),
    };
}

template <GGML Encoding>
inline void decode_block(const std::uint8_t *source, float *destination) {
    quant::quant_codec<ggml_encoding<Encoding>>::dequant_block(source, destination);
}

template <GGML Encoding>
inline void decode_row(const std::uint8_t *source, float *destination, int width) {
    for (int i = 0; i < width; i += block_elements<Encoding>) {
        decode_block<Encoding>(source, destination + i);
        source += block_bytes<Encoding>;
    }
}
}
