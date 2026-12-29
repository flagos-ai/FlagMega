/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../dtype.h"
#include "../parallel/context.h"
#include "../std_containers.h"
#include "../ukernels/u_packed_dot.h"
#include "encoding.h"
#include <type_traits>

namespace ftt::quant {
using q8_block = quant_block<q8_1>;

namespace detail {
// Legacy GGML formats retained for native artifacts that use these blocks.
struct q4_1 { static constexpr size_t block_elements = 32, block_bytes = 20; };
struct q5_0 { static constexpr size_t block_elements = 32, block_bytes = 22; };
struct iq4_nl { static constexpr size_t block_elements = 32, block_bytes = 18; };


FTT_HOST_DEVICE constexpr uint16_t read_u16(const uint8_t *data) noexcept {
    return uint16_t(data[0]) | (uint16_t(data[1]) << 8);
}
FTT_HOST_DEVICE constexpr void write_u16(uint8_t *data, uint16_t value) noexcept {
    data[0] = uint8_t(value);
    data[1] = uint8_t(value >> 8);
}
FTT_HOST_DEVICE inline float read_f16(const uint8_t *data) noexcept { return f16_to_f32(read_u16(data)); }
FTT_HOST_DEVICE inline float read_f32(const uint8_t *data) noexcept {
    return ftt::detail::copy_bits<float>(uint32_t(read_u16(data)) | (uint32_t(read_u16(data + 2)) << 16));
}
FTT_HOST_DEVICE constexpr int signed_code(unsigned code, unsigned midpoint) noexcept {
    return int(code) - (code >= midpoint ? int(2 * midpoint) : 0);
}
FTT_HOST_DEVICE constexpr int nibble(uint8_t packed, size_t high) noexcept {
    return (packed >> (4 * high)) & 15;
}

FTT_HOST_DEVICE constexpr int iq4_level(unsigned index) noexcept {
    constexpr int levels[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                   1,   13,  25,  38,  53,  69,  89, 113};
    return levels[index];
}

struct group_scale_min {
    int scale;
    int minimum;
};

FTT_HOST_DEVICE constexpr group_scale_min decode_group_scale_min(const uint8_t *scales,
                                                                  size_t group) noexcept {
    const auto pair = group % 4;
    const int low_scale = scales[pair];
    const int low_min = scales[4 + pair];
    const int high = scales[8 + pair];
    return {
        group < 4 ? low_scale & 63 : (high & 15) | ((low_scale >> 2) & 48),
        group < 4 ? low_min & 63 : (high >> 4) | ((low_min >> 2) & 48),
    };
}

template <class Encoding>
FTT_HOST_DEVICE inline float decode(const uint8_t *b, size_t i) noexcept {
    if constexpr (std::is_same_v<Encoding, q4_0>) {
        return read_f16(b) * (nibble(b[2 + i % 16], i / 16) - 8);
    } else if constexpr (std::is_same_v<Encoding, q4_1>) {
        return read_f16(b) * nibble(b[4 + i % 16], i / 16) + read_f16(b + 2);
    } else if constexpr (std::is_same_v<Encoding, q5_0>) {
        const int high = ((b[2 + i / 8] >> (i % 8)) & 1) << 4;
        return read_f16(b) * ((nibble(b[6 + i % 16], i / 16) | high) - 16);
    } else if constexpr (std::is_same_v<Encoding, q4_k> || std::is_same_v<Encoding, q5_k>) {
        const auto group = i / 32;
        const auto lane = i % 32;
        const auto [scale, minimum] = decode_group_scale_min(b + 4, group);
        constexpr bool q5 = std::is_same_v<Encoding, q5_k>;
        int code = nibble(b[(q5 ? 48 : 16) + i / 64 * 32 + lane], group % 2);
        if constexpr (q5) {
            code |= ((b[16 + lane] >> group) & 1) << 4;
        }
        return (read_f16(b) * scale) * code - read_f16(b + 2) * minimum;
    } else if constexpr (std::is_same_v<Encoding, q6_k>) {
        const auto half = i / 128;
        const auto part = i % 128 / 32;
        const auto lane = i % 32;
        const int low = nibble(b[half * 64 + part % 2 * 32 + lane], part / 2);
        const int high = (b[128 + half * 32 + lane] >> (2 * part)) & 3;
        return (read_f16(b + 208) * signed_code(b[192 + i / 16], 128)) * ((low | (high << 4)) - 32);
    } else if constexpr (std::is_same_v<Encoding, iq4_xs>) {
        const auto group = i / 32;
        const auto lane = i % 32;
        const auto high = (read_u16(b + 2) >> (2 * group)) & 3;
        const auto low = nibble(b[4 + group / 2], group % 2);
        const auto index = nibble(b[8 + group * 16 + lane % 16], lane / 16);
        return (read_f16(b) * ((low | (high << 4)) - 32)) * iq4_level(index);
    } else if constexpr (std::is_same_v<Encoding, iq4_nl>) {
        return read_f16(b) * iq4_level(nibble(b[2 + i % 16], i / 16));
    } else if constexpr (std::is_same_v<Encoding, q8_0> || std::is_same_v<Encoding, q8_1>) {
        return read_f16(b) * signed_code(b[(std::is_same_v<Encoding, q8_0> ? 2 : 4) + i], 128);
    } else if constexpr (std::is_same_v<Encoding, nvfp4>) {
        return fp8_e4m3_to_f32(b[0]) * fp4_e2m1_to_f32(uint8_t(nibble(b[1 + i / 2], i % 2)));
    } else if constexpr (std::is_same_v<Encoding, block_fp8>) {
        return read_f32(b) * fp8_e4m3_to_f32(b[4 + i]);
    } else {
        static_assert(std::is_same_v<Encoding, int4_gs32>, "Unsupported quantization encoding");
        return read_f16(b) * signed_code(nibble(b[2 + i / 2], i % 2), 8);
    }
}
} // namespace detail

// Specialize on (Encoding, Arch) for a hardware decoder or fused dot product.
// Q8 formats share their signed-byte payload. Select the packed microkernel
// independently of the two wire headers and keep the scalar offset contract.
template <class Encoding, class Arch>
struct q8_packed_codec {
    static_assert(std::is_same_v<Encoding, q8_0> || std::is_same_v<Encoding, q8_1>,
                  "Expected one signed Q8 weight block");

    template <class Q8>
    FTT_HOST_DEVICE static float dot_aligned(const uint8_t *weight, const uint8_t *activation) noexcept {
        static_assert(std::is_same_v<Q8, q8_0> || std::is_same_v<Q8, q8_1>,
                      "Expected one signed Q8 activation block");
        constexpr size_t weight_header = Encoding::block_bytes - Encoding::block_elements;
        constexpr size_t activation_header = Q8::block_bytes - Q8::block_elements;
        int acc = 0;
        for (size_t lane = 0; lane < Encoding::block_elements; lane += 4) {
            const auto *w = weight + weight_header + lane;
            const auto *a = activation + activation_header + lane;
            const unsigned wc = unsigned(detail::read_u16(w)) | (unsigned(detail::read_u16(w + 2)) << 16);
            const unsigned ac = unsigned(detail::read_u16(a)) | (unsigned(detail::read_u16(a + 2)) << 16);
            acc = ukernels::u_packed_s8_dot<Arch>::apply(wc, ac, acc);
        }
        return (detail::read_f16(weight) * detail::read_f16(activation)) * float(acc);
    }
};

template <class Encoding, class Arch = generic_arch> struct quant_codec {
    static constexpr size_t block_elements = Encoding::block_elements;

    FTT_HOST_DEVICE static float decode_element(const uint8_t *block, size_t index) noexcept {
        return detail::decode<Encoding>(block, index);
    }

    FTT_HOST_DEVICE static void dequant_block(const uint8_t *block, float *output) noexcept {
        for (size_t i = 0; i < block_elements; ++i) {
            output[i] = detail::decode<Encoding>(block, i);
        }
    }
    template <class T>
    FTT_HOST_DEVICE static float dot_block(const uint8_t *block, const T *activation, size_t stride = 1) noexcept {
        float acc = 0;
        for (size_t i = 0; i < block_elements; ++i) {
            acc += detail::decode<Encoding>(block, i) * float(activation[i * stride]);
        }
        return acc;
    }
    // Activations use consecutive 32-element blocks. NVFP4 consumes half a
    // block; activation_offset selects a starting lane. The dot uses decoded
    // values with their stored scale. The Q8_1 sum is separate affine metadata.
    template <class Q8 = q8_1>
    FTT_HOST_DEVICE static float dot_q8_block(const uint8_t *weight, const uint8_t *activation,
                                              size_t activation_offset = 0) noexcept {
        static_assert(std::is_same_v<Q8, q8_0> || std::is_same_v<Q8, q8_1>, "Expected Q8 activations");
        ftt::detail::require(activation_offset < Q8::block_elements);
        float acc = 0;
        for (size_t i = 0; i < block_elements; ++i) {
            const auto offset = i + activation_offset;
            const auto *block = activation + offset / Q8::block_elements * Q8::block_bytes;
            acc += detail::decode<Encoding>(weight, i) * detail::decode<Q8>(block, offset % Q8::block_elements);
        }
        return acc;
    }
    FTT_HOST_DEVICE static float dot_q8_block(const uint8_t *weight, const q8_block *activation,
                                              size_t activation_offset = 0) noexcept {
        return dot_q8_block(weight, reinterpret_cast<const uint8_t *>(activation), activation_offset);
    }

    // The weight encoding is independent of the activation encoding. Calling
    // this on a Q8 codec defaults to that codec's wire format.
    template <class Q8 = std::conditional_t<std::is_same_v<Encoding, q8_0>, q8_0, q8_1>, class T>
    FTT_HOST_DEVICE static void quantize_row_q8(const T *input, uint8_t *output, size_t count) noexcept {
        static_assert(std::is_same_v<Q8, q8_0> || std::is_same_v<Q8, q8_1>, "Expected Q8 output");
        ftt::detail::require(count % Q8::block_elements == 0);
        constexpr bool with_sum = std::is_same_v<Q8, q8_1>;
        for (size_t offset = 0; offset < count; offset += Q8::block_elements, output += Q8::block_bytes) {
            float max_abs = 0;
            for (size_t i = 0; i < Q8::block_elements; ++i) {
                const float value = float(input[offset + i]);
                const float magnitude = value < 0 ? -value : value;
                ftt::detail::require(magnitude <= 0x1.fffffep127f);
                max_abs = magnitude > max_abs ? magnitude : max_abs;
            }
            const float scale = max_abs / 127.0f;
            const float inverse = scale == 0 ? 0 : 1.0f / scale;
            detail::write_u16(output, f32_to_f16(scale));
            int sum = 0;
            for (size_t i = 0; i < Q8::block_elements; ++i) {
                const float value = float(input[offset + i]);
                const float scaled = inverse == __builtin_huge_valf() ? (value / max_abs) * 127.0f : value * inverse;
                const float magnitude = scaled < 0 ? -scaled : scaled;
                const int integer = int(magnitude);
                const int rounded = integer + (magnitude - float(integer) >= 0.5f);
                const int code = scaled < 0 ? -rounded : rounded;
                output[(with_sum ? 4 : 2) + i] = uint8_t(code);
                sum += code;
            }
            if constexpr (with_sum) {
                detail::write_u16(output + 2, f32_to_f16(scale * sum));
            }
        }
    }
};
} // namespace ftt::quant
