// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

// Eight rows per panel, with eight groups of four signed bytes per block.
// All 32-byte groups are word-aligned, and each panel block begins at 64B alignment.
inline constexpr int lstm_q8_panel_rows = 8;

inline void lstm_quantize_q8(const float *x, int blocks, int8_t *q, float *scales) {
    for (int block = 0; block < blocks; ++block, x += 32, q += 32) {
        float maximum = 0.0f;
#if defined(__riscv_vector)
        for (size_t j = 0; j < 32;) {
            const size_t vl = __riscv_vsetvl_e32m8(32 - j);
            const auto v = __riscv_vfabs_v_f32m8(__riscv_vle32_v_f32m8(x + j, vl), vl);
            const auto start = __riscv_vfmv_v_f_f32m1(maximum, 1);
            maximum = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m8_f32m1(v, start, vl));
            j += vl;
        }
#else
        for (int j = 0; j < 32; ++j) { maximum = std::max(maximum, std::abs(x[j])); }
#endif
        scales[block] = maximum * (1.0f / 127.0f);
        const float inverse = maximum == 0.0f ? 0.0f : 127.0f / maximum;
        if (std::isfinite(inverse)) {
#if defined(__riscv_vector)
            for (size_t j = 0; j < 32;) {
                const size_t vl = __riscv_vsetvl_e32m8(32 - j);
                const auto v = __riscv_vfmul_vf_f32m8(__riscv_vle32_v_f32m8(x + j, vl), inverse, vl);
                const auto integer = __riscv_vfcvt_x_f_v_i32m8(v, vl);
                const auto narrow = __riscv_vncvt_x_x_w_i16m4(integer, vl);
                __riscv_vse8_v_i8m2(q + j, __riscv_vncvt_x_x_w_i8m2(narrow, vl), vl);
                j += vl;
            }
#else
            for (int j = 0; j < 32; ++j) {
                q[j] = static_cast<int8_t>(std::nearbyint(x[j] * inverse));
            }
#endif
        } else {
            for (int j = 0; j < 32; ++j) {
                q[j] = static_cast<int8_t>(std::nearbyint((x[j] / maximum) * 127.0f));
            }
        }
    }
}

inline int lstm_q8_dot(const int8_t *x, const uint8_t *row) {
#if defined(__riscv_vector)
    if ((reinterpret_cast<uintptr_t>(row) & 3) == 0 &&
        __riscv_vsetvl_e8m2(32) == 32) {
        const auto words = __riscv_vlse32_v_i32m2(reinterpret_cast<const int32_t *>(row), 32, 8);
        const auto w = __riscv_vreinterpret_v_i32m2_i8m2(words);
        const auto product = __riscv_vwmul_vv_i16m4(__riscv_vle8_v_i8m2(x, 32), w, 32);
        const auto zero = __riscv_vmv_v_x_i32m1(0, 1);
        return __riscv_vmv_x_s_i32m1_i32(__riscv_vwredsum_vs_i16m4_i32m1(product, zero, 32));
    }
#endif
    int dot = 0;
    for (int group = 0; group < 8; ++group) {
        for (int j = 0; j < 4; ++j) {
            dot += int(x[4 * group + j]) * static_cast<int8_t>(row[32 * group + j]);
        }
    }
    return dot;
}

inline void lstm_q8_gates(const int8_t *x, const float *xd, const uint8_t *quants, const uint16_t *scales,
                          const float *bias, float *gates, int rows, int blocks) {
    for (int panel = 0; panel < rows; panel += lstm_q8_panel_rows) {
        for (int row = 0; row < lstm_q8_panel_rows; ++row) {
            float sum = bias[panel + row];
            for (int k = 0; k < blocks; ++k) {
                const int dot = lstm_q8_dot(x + 32 * k, quants + 256 * k + 4 * row);
                sum += float(dot) * (xd[k] * speech_half_to_float(scales[8 * k + row]));
            }
            gates[panel + row] = sum;
        }
        quants += size_t(blocks) * 256;
        scales += size_t(blocks) * lstm_q8_panel_rows;
    }
}

template <class GatesFn>
inline void lstm_decoder_q8_0_with_gates(const float *x, const float *h, const float *c,
                                         const uint8_t *quants, const uint16_t *scales, const float *bias,
                                         const float *head, const float *head_bias, float *probability,
                                         float *new_h, float *new_c, int inner, int hidden,
                                         GatesFn &&gates_fn) {
    alignas(64) float float_stack[1024];
    alignas(64) int8_t quant_stack[512];
    const size_t width = size_t(inner) + hidden;
    const int blocks = width / 32;
    const size_t floats = std::max(width, size_t(4) * hidden) + blocks;
    std::vector<float> float_overflow;
    std::vector<int8_t> quant_overflow;
    float *scratch = float_stack;
    int8_t *q = quant_stack;
    if (floats > std::size(float_stack)) {
        float_overflow.resize(floats);
        scratch = float_overflow.data();
    }
    if (width > std::size(quant_stack)) {
        quant_overflow.resize(width);
        q = quant_overflow.data();
    }
    float *xd = scratch;
    float *gates = scratch + blocks;
    std::copy_n(x, inner, gates);
    std::copy_n(h, hidden, gates + inner);
    lstm_quantize_q8(gates, blocks, q, xd);
    gates_fn(q, xd, quants, scales, bias, gates, 4 * hidden, blocks);

    const float *forget = gates + hidden;
    const float *candidate = forget + hidden;
    const float *output = candidate + hidden;
#if defined(__riscv_vector)
    const size_t lanes = __riscv_vsetvl_e32m2(hidden);
    auto logits = __riscv_vfmv_v_f_f32m2(0.0f, lanes);
    for (int cell = 0; cell < hidden; cell += lanes) {
        const size_t vl = std::min(lanes, size_t(hidden - cell));
        const auto i = sigmoid_m2(__riscv_vle32_v_f32m2(gates + cell, vl), vl);
        const auto g = tanh_m2(__riscv_vle32_v_f32m2(candidate + cell, vl), vl);
        const auto f = sigmoid_m2(__riscv_vle32_v_f32m2(forget + cell, vl), vl);
        const auto next_c = __riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(i, g, vl), f,
                                                     __riscv_vle32_v_f32m2(c + cell, vl), vl);
        __riscv_vse32_v_f32m2(new_c + cell, next_c, vl);
        const auto o = sigmoid_m2(__riscv_vle32_v_f32m2(output + cell, vl), vl);
        const auto next_h = __riscv_vfmul_vv_f32m2(o, tanh_m2(next_c, vl), vl);
        __riscv_vse32_v_f32m2(new_h + cell, next_h, vl);
        const auto relu = __riscv_vfmax_vf_f32m2(next_h, 0.0f, vl);
        logits = __riscv_vfmacc_vv_f32m2_tu(logits, relu, __riscv_vle32_v_f32m2(head + cell, vl), vl);
    }
    const float logit = reduce_f32m2(logits, lanes) + head_bias[0];
    const auto prob = sigmoid_m2(__riscv_vfmv_v_f_f32m2(logit, 1), 1);
    __riscv_vse32_v_f32m2(probability, prob, 1);
#else
    float logit = head_bias[0];
    for (int cell = 0; cell < hidden; ++cell) {
        const float next_c = sigmoid(forget[cell]) * c[cell] + sigmoid(gates[cell]) * std::tanh(candidate[cell]);
        const float next_h = sigmoid(output[cell]) * std::tanh(next_c);
        new_c[cell] = next_c;
        new_h[cell] = next_h;
        logit += std::max(0.0f, next_h) * head[cell];
    }
    probability[0] = sigmoid(logit);
#endif
}

inline void lstm_decoder_q8_0(const float *x, const float *h, const float *c,
                             const uint8_t *quants, const uint16_t *scales, const float *bias,
                             const float *head, const float *head_bias, float *probability,
                             float *new_h, float *new_c, int inner, int hidden) {
    lstm_decoder_q8_0_with_gates(x, h, c, quants, scales, bias, head, head_bias, probability,
                                 new_h, new_c, inner, hidden, lstm_q8_gates);
}
