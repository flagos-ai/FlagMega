/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <ftt/ops/matmul/quantized_matmul_native.h>
#include <ftt/ops/norm/rms_norm.h>

#include <cassert>
#include <cstdint>

namespace {

bool near(float actual, float expected, float tolerance = 1e-5f) {
    return __builtin_fabsf(actual - expected) <= tolerance;
}

uint16_t encode_f16(float value) {
    const _Float16 half = static_cast<_Float16>(value);
    uint16_t bits = 0;
    __builtin_memcpy(&bits, &half, sizeof(bits));
    return bits;
}

void test_rms_norm_row_and_composition() {
    const float input[4] = {1.0f, -2.0f, 3.0f, 0.0f};
    const float weight[4] = {0.5f, 1.5f, -0.5f, 2.0f};
    float output[4] = {-1.0f, -1.0f, -1.0f, -1.0f};

    // Active mask skips index 3; normalization_size = 3.0f, weight_bias = 1.0f.
    ftt::ops::rms_norm_row(
        4, 3.0f, 1e-5f, 1.0f,
        [](ftt::dim_t i) { return i < 3; },
        [&](ftt::dim_t i) { return input[i]; },
        [&](ftt::dim_t i) { return weight[i]; },
        [&](ftt::dim_t i) { return output + i; });

    const float inv = 1.0f / __builtin_sqrtf((1.0f + 4.0f + 9.0f) / 3.0f + 1e-5f);
    assert(near(output[0], input[0] * inv * (weight[0] + 1.0f)));
    assert(near(output[1], input[1] * inv * (weight[1] + 1.0f)));
    assert(near(output[2], input[2] * inv * (weight[2] + 1.0f)));
    assert(output[3] == -1.0f);

    // Composable epilogue: rms_norm_contiguous + composed bias_add & silu.
    const float bias_data[4] = {0.25f, -0.5f, 0.75f, 0.125f};
    auto bias = ftt::make_tensor_view(bias_data, ftt::make_shape(ftt::dim_t{4}));
    float composed[4] = {};
    auto epilogue = ftt::post_ops::compose(ftt::post_ops::bias_add(bias), ftt::post_ops::silu{});
    ftt::ops::rms_norm_contiguous(1, 4, input, weight, composed, 1e-5f, 0.0f, epilogue);

    const float inv4 = 1.0f / __builtin_sqrtf((1.0f + 4.0f + 9.0f) / 4.0f + 1e-5f);
    for (int i = 0; i < 4; ++i) {
        const float normed = input[i] * inv4 * weight[i] + bias_data[i];
        const float expected = normed / (1.0f + __builtin_expf(-normed));
        assert(near(composed[i], expected, 1e-5f));
    }

    // Rank-2 residual_add epilogue across two distinct rows verifies (row, col) coordinates.
    const float input2[8] = {1.0f, -2.0f, 3.0f, 0.0f, 2.0f, 2.0f, -1.0f, 1.0f};
    const float residual2_data[8] = {10.0f, 20.0f, 30.0f, 40.0f, -5.0f, -6.0f, -7.0f, -8.0f};
    auto residual2 = ftt::make_tensor_view(residual2_data, ftt::make_shape(ftt::dim_t{2}, ftt::dim_t{4}));
    float out2[8] = {};
    ftt::ops::rms_norm_contiguous(2, 4, input2, weight, out2, 1e-5f, 0.0f, ftt::post_ops::residual_add(residual2));
    const float inv_row1 = 1.0f / __builtin_sqrtf((4.0f + 4.0f + 1.0f + 1.0f) / 4.0f + 1e-5f);
    for (int col = 0; col < 4; ++col) {
        assert(near(out2[col], input2[col] * inv4 * weight[col] + residual2_data[col], 1e-5f));
        assert(near(out2[4 + col], input2[4 + col] * inv_row1 * weight[col] + residual2_data[4 + col], 1e-5f));
    }
}

void test_quantized_matmul_native_and_epilogue() {
    // One Q8_0 block = 2-byte fp16 scale + 32 int8 codes = 34 bytes.
    constexpr ftt::dim_t kWidth = 2;
    constexpr ftt::dim_t kK = 32;
    unsigned char weights[kWidth][34] = {};
    const uint16_t scale0 = encode_f16(0.5f);
    const uint16_t scale1 = encode_f16(0.25f);
    __builtin_memcpy(weights[0], &scale0, 2);
    __builtin_memcpy(weights[1], &scale1, 2);

    float input[kK] = {};
    float expected0 = 0.0f;
    float expected1 = 0.0f;
    for (int i = 0; i < kK; ++i) {
        input[i] = static_cast<float>(i - 16) * 0.125f;
        const int8_t q0 = static_cast<int8_t>((i % 7) - 3);
        const int8_t q1 = static_cast<int8_t>(5 - (i % 9));
        weights[0][2 + i] = static_cast<unsigned char>(q0);
        weights[1][2 + i] = static_cast<unsigned char>(q1);
        expected0 += input[i] * (0.5f * static_cast<float>(q0));
        expected1 += input[i] * (0.25f * static_cast<float>(q1));
    }

    // 1. Decode path (UseBlockDot = false) with identity epilogue.
    float out_decode[kWidth] = {};
    ftt::ops::quantized_matmul_rows<ftt::quantized::encoding::q8_0, false>(
        1, kWidth, kK,
        [&](ftt::dim_t) { return input; },
        [&](ftt::dim_t, ftt::dim_t col) { return weights[col]; },
        [&](ftt::dim_t, ftt::dim_t col) { return out_decode + col; },
        [](const auto *, const unsigned char *, ftt::dim_t) { return 0.0f; },
        [](ftt::dim_t width, auto &&body) {
            for (ftt::dim_t col = 0; col < width; ++col) {
                body(col);
            }
        });
    assert(near(out_decode[0], expected0, 1e-4f));
    assert(near(out_decode[1], expected1, 1e-4f));

    // 2. Block-dot path (UseBlockDot = true) composed with bias_add epilogue.
    const float bias_data[kWidth] = {1.25f, -0.75f};
    auto bias = ftt::make_tensor_view(bias_data, ftt::make_shape(kWidth));
    float out_composed[kWidth] = {};
    ftt::ops::quantized_matmul_rows<ftt::quantized::encoding::q8_0, true>(
        1, kWidth, kK,
        [&](ftt::dim_t) { return input; },
        [&](ftt::dim_t, ftt::dim_t col) { return weights[col]; },
        [&](ftt::dim_t, ftt::dim_t col) { return out_composed + col; },
        [](const float *src, const unsigned char *row, ftt::dim_t k_len) {
            return ftt::ops::quantized_dot_decode<ftt::quantized::encoding::q8_0>(src, row, k_len);
        },
        [](ftt::dim_t width, auto &&body) {
            for (ftt::dim_t col = 0; col < width; ++col) {
                body(col);
            }
        },
        ftt::post_ops::bias_add(bias));
    assert(near(out_composed[0], expected0 + bias_data[0], 1e-4f));
    assert(near(out_composed[1], expected1 + bias_data[1], 1e-4f));
}

}  // namespace

extern "C" int main() {
    test_rms_norm_row_and_composition();
    test_quantized_matmul_native_and_epilogue();
    return 0;
}
