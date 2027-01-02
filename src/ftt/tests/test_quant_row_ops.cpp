// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#include <ftt/quant/k_blocks.h>
#include <ftt/quant/row_ops.h>

#include <cassert>
#include <cmath>
#include <cstdint>
#include <stdexcept>

int main() {
    float input[256];
    for (int i = 0; i < 256; ++i) {
        input[i] = float((i % 29) - 14) * 0.25f;
    }
    ftt::quant::block_q8_K q8k{};
    ftt::quant::quantize_row_q8_K(input, &q8k, 256);
    assert(q8k.d != 0.0f);
    for (int g = 0; g < 16; ++g) {
        int sum = 0;
        for (int l = 0; l < 16; ++l) { sum += q8k.qs[g * 16 + l]; }
        assert(q8k.bsums[g] == sum);
    }

    ftt::quant::block_q8_0 q80[8]{};
    ftt::quant::quantize_row_q8_0(input, q80, 256);
    float dq[256]{};
    ftt::quant::dequantize_row(ftt::quantized::GGML::Q8_0, q80, dq, 256);
    const float self_q80 = ftt::quant::vec_dot(ftt::quantized::GGML::Q8_0, 256, q80, q80);
    float ref_dq = 0.0f;
    for (int i = 0; i < 256; ++i) { ref_dq += dq[i] * dq[i]; }
    assert(std::fabs(self_q80 - ref_dq) < 1e-2f);

    uint16_t half[32]{};
    float roundtrip_f32[32]{};
    ftt::quant::f32_to_f16_row(input, half, 32);
    ftt::quant::f16_to_f32_row(half, roundtrip_f32, 32);
    for (int i = 0; i < 32; ++i) {
        assert(roundtrip_f32[i] == input[i]);
    }

    // Q8_0 activation rounding must preserve RVV ties-to-even semantics for signed half-integers.
    float tie_input[32]{};
    tie_input[0] = 127.0f;
    tie_input[1] = 0.5f;
    tie_input[2] = -0.5f;
    tie_input[3] = 1.5f;
    tie_input[4] = -1.5f;
    tie_input[5] = 2.5f;
    tie_input[6] = -2.5f;
    ftt::quant::block_q8_0 tie_q80{};
    ftt::quant::quantize_row_q8_0(tie_input, &tie_q80, 32);
    assert(tie_q80.qs[0] == 127);
    assert(tie_q80.qs[1] == 0 && tie_q80.qs[2] == 0);
    assert(tie_q80.qs[3] == 2 && tie_q80.qs[4] == -2);
    assert(tie_q80.qs[5] == 2 && tie_q80.qs[6] == -2);

    // Invalid (unaligned, negative, or oversized > INT_MAX) row widths must be rejected consistently.
    auto expect_invalid = [](auto fn) {
        bool threw = false;
        try { fn(); } catch (const std::invalid_argument &) { threw = true; }
        assert(threw);
    };
    const int64_t oversized = (int64_t(1) << 32) + 32;
    expect_invalid([&] { ftt::quant::dequantize_row(ftt::quantized::GGML::Q8_0, q80, dq, 33); });
    expect_invalid([&] { ftt::quant::dequantize_row(ftt::quantized::GGML::Q8_0, q80, dq, -32); });
    expect_invalid([&] { ftt::quant::dequantize_row(ftt::quantized::GGML::Q8_0, q80, dq, oversized); });
    expect_invalid([&] { (void)ftt::quant::vec_dot(ftt::quantized::GGML::Q8_0, 33, q80, q80); });
    expect_invalid([&] { (void)ftt::quant::vec_dot(ftt::quantized::GGML::Q8_0, -32, q80, q80); });
    expect_invalid([&] { (void)ftt::quant::vec_dot(ftt::quantized::GGML::Q8_0, oversized, q80, q80); });
    return 0;
}
