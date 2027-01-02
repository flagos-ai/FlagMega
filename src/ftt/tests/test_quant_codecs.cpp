/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <ftt/ftt_v2.h>
#include <ftt/quant/k_blocks.h>
#include <ftt/quant/packed_blocks.h>
#include <cassert>

using namespace ftt;
using namespace ftt::quant;

static void close(float actual, float expected, float tolerance = 0.0f) {
    assert(__builtin_fabsf(actual - expected) <= tolerance);
}

template <class E, size_t Elements, size_t Bytes, class Expected>
static void verify(const uint8_t (&code)[Bytes], Expected &&expected) {
    static_assert(E::block_elements == Elements && E::block_bytes == Bytes);
    static_assert(sizeof(quant_block<E>) == Bytes);
    float decoded[Elements]{};
    float activation[2 * Elements]{};
    constexpr size_t q8_count = (Elements + 31) / 32 * 32;
    q8_block packed[q8_count / 32]{};
    uint8_t packed_q8_0[q8_count / 32 * q8_0::block_bytes]{};
    float activation_q8[q8_count]{};

    for (size_t i = 0; i < q8_count; ++i) {
        activation_q8[i] = i % 2 ? -127.0f : 127.0f;
    }
    quant_codec<E>::template quantize_row_q8<q8_1>(activation_q8, reinterpret_cast<uint8_t *>(&packed), q8_count);
    quant_codec<E>::template quantize_row_q8<q8_0>(activation_q8, packed_q8_0, q8_count);
    quant_codec<E>::dequant_block(code, decoded);

    float dot = 0;
    float dot_q8 = 0;
    for (size_t i = 0; i < Elements; ++i) {
        const auto value = expected(i);
        close(decoded[i], value);
        activation[2 * i] = float(int(i % 11) - 5);
        dot += value * activation[2 * i];
        dot_q8 += value * activation_q8[i];
    }
    close(quant_codec<E>::dot_block(code, activation, 2), dot);
    close(quant_codec<E>::dot_q8_block(code, packed), dot_q8);
    close(quant_codec<E>::template dot_q8_block<q8_0>(code, packed_q8_0), dot_q8);
    if constexpr (Elements == 16) {
        close(quant_codec<E>::dot_q8_block(code, packed, 1), -dot_q8);
    }
}

static void ggml_blocks() {
    uint8_t block_q4_0[18] = {0x00, 0x38}; // FP16 scale 0.5.
    for (size_t i = 0; i < 16; ++i) {
        block_q4_0[2 + i] = uint8_t((15 - i) << 4 | i);
    }
    verify<q4_0, 32>(block_q4_0, [](size_t i) { return 0.5f * (i < 16 ? int(i) - 8 : 23 - int(i)); });

    uint8_t block_q4_k[144] = {0x00, 0x38, 0x00, 0x34};
    uint8_t block_q5_k[176] = {0x00, 0x38, 0x00, 0x34};
    const int scales[8] = {3, 4, 6, 7, 37, 18, 51, 60};
    const int minima[8] = {1, 2, 3, 4, 22, 35, 49, 63};
    for (int i = 0; i < 4; ++i) {
        block_q4_k[4 + i] = uint8_t(scales[i] | ((scales[i + 4] >> 4) << 6));
        block_q4_k[8 + i] = uint8_t(minima[i] | ((minima[i + 4] >> 4) << 6));
        block_q4_k[12 + i] = uint8_t((scales[i + 4] % 16) | ((minima[i + 4] % 16) << 4));
    }
    for (int i = 4; i < 16; ++i) {
        block_q5_k[i] = block_q4_k[i];
    }
    for (size_t lane = 0; lane < 32; ++lane) {
        block_q5_k[16 + lane] = lane % 2 ? 0xa5 : 0x5a;
        for (size_t group = 0; group < 4; ++group) {
            const auto byte = uint8_t((lane % 16) | ((15 - (lane + group) % 16) << 4));
            block_q4_k[16 + group * 32 + lane] = byte;
            block_q5_k[48 + group * 32 + lane] = byte;
        }
    }
    const auto q4 = [](size_t i) { return (i / 32) % 2 ? 15 - (i % 32 + i / 64) % 16 : i % 16; };
    verify<q4_k, 256>(block_q4_k, [&](size_t i) {
        return 0.5f * scales[i / 32] * q4(i) - 0.25f * minima[i / 32];
    });
    verify<q5_k, 256>(block_q5_k, [&](size_t i) {
        const auto high = ((i % 2 ? 0xa5 : 0x5a) >> (i / 32)) & 1;
        return 0.5f * scales[i / 32] * (q4(i) + 16 * high) - 0.25f * minima[i / 32];
    });

    uint8_t block_q6_k[210]{};
    block_q6_k[209] = 0x38;
    const auto q6 = [](size_t i) { return (52 + 7 * i + i / 32) % 64; };
    for (size_t i = 0; i < 256; ++i) {
        const auto half = i / 128;
        const auto part = i % 128 / 32;
        block_q6_k[half * 64 + part % 2 * 32 + i % 32] |= uint8_t((q6(i) % 16) << (4 * (part / 2)));
        block_q6_k[128 + half * 32 + i % 32] |= uint8_t((q6(i) / 16) << (2 * part));
    }
    for (int i = 0; i < 16; ++i) {
        block_q6_k[192 + i] = uint8_t(i - 8);
    }
    verify<q6_k, 256>(block_q6_k, [&](size_t i) {
        return 0.5f * (int(i / 16) - 8) * (int(q6(i)) - 32);
    });

    uint8_t block_iq4[136] = {0, 0x38, 0x1b, 0xe4, 0xf0, 0x81, 0xc3, 0x7e};
    const int iq_scales[8] = {16, 15, -15, -24, -29, -4, 14, 23};
    const int levels[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    for (size_t i = 0; i < 128; ++i) {
        block_iq4[8 + i] = uint8_t((15 - i % 16) << 4 | i % 16);
    }
    verify<iq4_xs, 256>(block_iq4, [&](size_t i) {
        const auto code = i % 32 < 16 ? i % 16 : 15 - i % 16;
        return 0.5f * iq_scales[i / 32] * levels[code];
    });

    uint8_t block_q8_0[34] = {0, 0x38};
    uint8_t block_q8_1[36] = {0, 0x38, 0x00, 0x51}; // Sum header is not a decode operand.
    for (size_t i = 0; i < 32; ++i) {
        block_q8_0[i + 2] = block_q8_1[i + 4] = uint8_t(int(i) * 8 - 128);
    }
    verify<q8_0, 32>(block_q8_0, [](size_t i) { return 0.5f * (int(i) * 8 - 128); });
    verify<q8_1, 32>(block_q8_1, [](size_t i) { return 0.5f * (int(i) * 8 - 128); });
}

static void portable_blocks() {
    uint8_t block_nvfp4[9] = {0x40, 0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe};
    const float levels[16] = {0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6};
    verify<nvfp4, 16>(block_nvfp4, [&](size_t i) { return 2 * levels[i]; });

    uint8_t fp8[132] = {0, 0, 0, 0x3f}; // FP32 scale 0.5.
    const uint8_t fp8_codes[] = {0x00, 0x38, 0xb8, 0x7e, 0xfe, 0x01, 0x08, 0xc4};
    const float fp8_values[] = {0, 1, -1, 448, -448, 0x1p-9f, 0x1p-6f, -3};
    for (size_t i = 0; i < 128; ++i) {
        fp8[4 + i] = fp8_codes[i % 8];
    }
    verify<block_fp8, 128>(fp8, [&](size_t i) { return 0.5f * fp8_values[i % 8]; });

    uint8_t int4[18] = {0, 0x40};
    for (size_t i = 0; i < 16; ++i) {
        int4[i + 2] = uint8_t(((2 * i + 1) % 16) << 4 | ((2 * i) % 16));
    }
    verify<int4_gs32, 32>(int4, [](size_t i) { return 2.0f * (int(i % 16 + 8) % 16 - 8); });
}

template <class Q8> static void roundtrip() {
    float input[64]{};
    uint8_t packed[Q8::block_bytes * 2]{};
    float decoded[64]{};
    for (size_t i = 0; i < 32; ++i) {
        input[32 + i] = float(i) * 0.133f - 0.2f;
    }
    quant_codec<Q8>::quantize_row_q8(input, packed, 64);
    quant_codec<Q8>::dequant_block(packed, decoded);
    quant_codec<Q8>::dequant_block(packed + Q8::block_bytes, decoded + 32);
    float sum = 0;
    for (size_t i = 0; i < 32; ++i) {
        close(decoded[i], 0);
        close(decoded[32 + i], input[32 + i], 0.017f);
        sum += decoded[32 + i];
    }
    if constexpr (std::is_same_v<Q8, q8_1>) {
        const auto *header = packed + Q8::block_bytes;
        close(f16_to_f32(uint16_t(header[2] | (header[3] << 8))), sum, 0.05f);
    }
}

static void packed_signed_products() {
    uint8_t weight[q8_0::block_bytes] = {0x00, 0x38};
    uint8_t activation[q8_1::block_bytes] = {0x00, 0x40, 0x11, 0x22};
    int expected = 0;
    for (unsigned lane = 0; lane < q8_0::block_elements; ++lane) {
        const int w = lane % 2 ? -128 : 127;
        const int a = int(lane) - 16;
        weight[2 + lane] = uint8_t(w);
        activation[4 + lane] = uint8_t(a);
        expected += w * a;
    }
    close(q8_packed_codec<q8_0, generic_arch>::dot_aligned<q8_1>(weight, activation), float(expected));
}

static void float_formats() {
    for (unsigned bits = 0; bits < 65536; ++bits) {
        const auto half = uint16_t(bits);
        const auto expected = (half & 0x7fff) > 0x7c00 ? uint16_t(half | 0x0200) : half;
        assert(f32_to_f16(f16_to_f32(half)) == expected);
    }
    assert(f32_to_f16(0x1p-25f) == 0);
    assert(f32_to_f16(0x1.01p-25f) == 1);
    assert(f32_to_f16(65520.0f) == 0x7c00);
    assert(f32_to_bf16(1.00390625f) == 0x3f80);
    assert(f32_to_bf16(1.01171875f) == 0x3f82);
    assert(__builtin_signbit(bf16_to_f32(0x8000)));
    assert(__builtin_isnan(fp8_e4m3_to_f32(0x7f)));
    assert(__builtin_isinf(fp8_e5m2_to_f32(0x7c)));
    assert(fp8_e5m2_to_f32(1) == 0x1p-16f);
    assert(__builtin_signbit(fp4_e2m1_to_f32(8)));
}

static void test_prepacked_q8() {
    using Panel = ftt::quant::q8_split_panel<ftt::f16, 4, 2>;
    Panel panel[1]{};
    float weights[3 * 32]{};
    weights[0] = 127.0f;
    weights[2 * 32 + 16] = -254.0f;
    weights[2 * 32 + 17] = -5.0f;
    assert(ftt::quant::pack_dense_q8_tile(panel, weights, 32, 3));
    assert(float(panel[0].scale[2]) == 2.0f);
    assert(panel[0].qs[1][1][0][0] == -127);
    assert(panel[0].qs[1][1][0][1] == -2);
    assert(panel[0].scale[3].bits == 0);
    uint8_t bytes[3 * 34];
    ftt::quant::pack_dense_q8_tail(bytes, panel, 3, 1);
    Panel restored{};
    ftt::quant::pack_q8(restored, bytes, 34, 3);
    assert(restored.scale[0].bits == panel[0].scale[0].bits);
    assert(restored.scale[2].bits == panel[0].scale[2].bits);
    assert(restored.qs[1][1][0][0] == panel[0].qs[1][1][0][0]);
    assert(restored.qs[1][1][0][1] == panel[0].qs[1][1][0][1]);
}

static void test_k_block_layouts() {
    static_assert(sizeof(ftt::quant::block_q4_0) == 18);
    static_assert(sizeof(ftt::quant::block_iq4_nl) == 18);
    static_assert(sizeof(ftt::quant::block_q8_0) == 34);
    static_assert(sizeof(ftt::quant::block_q8_K) == 292);
    static_assert(sizeof(ftt::quant::block_iq4_xs) == 136);
    static_assert(sizeof(ftt::quant::block_q4_K) == 144);
    static_assert(sizeof(ftt::quant::block_q5_K) == 176);
    static_assert(sizeof(ftt::quant::block_q6_K) == 210);
}

extern "C" int main() {
    test_prepacked_q8();
    test_k_block_layouts();
    ggml_blocks();
    portable_blocks();
    roundtrip<q8_0>();
    roundtrip<q8_1>();
    packed_signed_products();
    float_formats();
    return 0;
}
