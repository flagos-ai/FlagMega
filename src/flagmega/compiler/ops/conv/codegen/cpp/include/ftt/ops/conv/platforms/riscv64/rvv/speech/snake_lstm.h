// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#if defined(__riscv_vector)
template<bool biased>
[[gnu::noinline]] int snake_beta_row_rvv(const float *x, const float *bias, const float *alpha,
                                         const float *inv_beta, float *y, int c, int channels) {
    while (c < channels) {
        const size_t vl = __riscv_vsetvl_e32m4(channels - c);
        auto value = __riscv_vle32_v_f32m4(x + c, vl);
        if constexpr (biased) {
            value = __riscv_vfadd_vv_f32m4(value, __riscv_vle32_v_f32m4(bias + c, vl), vl);
        }
        const auto phase = __riscv_vfmul_vv_f32m4(value, __riscv_vle32_v_f32m4(alpha + c, vl), vl);
        const auto small = __riscv_vmfle_vf_f32m4_b8(__riscv_vfabs_v_f32m4(phase, vl), 65536.0f, vl);
        if (__builtin_expect(__riscv_vcpop_m_b8(small, vl) != vl, 0)) { break; }
        const auto turns = __riscv_vfcvt_x_f_v_i32m4(__riscv_vfmul_vf_f32m4(phase, 0x1.45f306p-2f, vl), vl);
        const auto q = __riscv_vfcvt_f_x_v_f32m4(turns, vl);
        auto r = __riscv_vfnmsac_vf_f32m4(phase, 0x1.921fb6p+1f, q, vl);
        r = __riscv_vfnmsac_vf_f32m4(r, -0x1.777a5cp-24f, q, vl);
        const auto t = __riscv_vfmul_vv_f32m4(r, r, vl);
        // Minimax sin² on the range reduced to [-pi/2, pi/2].
        auto poly = __riscv_vfmacc_vf_f32m4(__riscv_vfmv_v_f_f32m4(-3.101281589e-3f, vl), 1.129964148e-4f, t, vl);
        poly = __riscv_vfmadd_vv_f32m4(poly, t, __riscv_vfmv_v_f_f32m4(4.435611516e-2f, vl), vl);
        poly = __riscv_vfmadd_vv_f32m4(poly, t, __riscv_vfmv_v_f_f32m4(-3.332865834e-1f, vl), vl);
        poly = __riscv_vfmadd_vv_f32m4(poly, t, __riscv_vfmv_v_f_f32m4(9.999919534e-1f, vl), vl);
        const auto square = __riscv_vfmul_vv_f32m4(t, poly, vl);
        __riscv_vse32_v_f32m4(y + c, __riscv_vfmacc_vv_f32m4(
            value, square, __riscv_vle32_v_f32m4(inv_beta + c, vl), vl), vl);
        c += vl;
    }
    return c;
}
#endif

inline void snake_beta(const float *x, const float *bias, const float *alpha, const float *inverse_beta,
                       float *y, int rows, int channels) {
#if defined(__riscv_vector)
    const ftt::riscv64::scoped_rvv_rne nearest;
#endif
    for (int t = 0; t < rows; ++t) {
        const size_t offset = size_t(t) * channels;
        for (int c = 0; c < channels;) {
#if defined(__riscv_vector)
            c = bias ? snake_beta_row_rvv<true>(x + offset, bias, alpha, inverse_beta, y + offset, c, channels)
                     : snake_beta_row_rvv<false>(x + offset, nullptr, alpha, inverse_beta, y + offset, c, channels);
            const int end = c + __riscv_vsetvl_e32m4(channels - c);
#else
            const int end = channels;
#endif
            for (; c < end; ++c) {
                const float value = x[offset + c] + affine(bias, c, 0.0f);
                const float wave = std::sin(value * alpha[c]);
                y[offset + c] = value + (wave * wave) * inverse_beta[c];
            }
        }
    }
}

inline void affine_snake_row_scalar(const float *x, const float *scale, const float *bias,
                                    const float *alpha, const float *inv_beta, float frame,
                                    float *y, unsigned channels) {
    if (frame == 0.0f) {
        std::fill_n(y, channels, 0.0f);
        return;
    }
    for (unsigned c = 0; c < channels; ++c) {
        float value = x[c];
        if (scale) { value *= scale[c]; }
        if (bias) { value += bias[c]; }
        const float wave = std::sin(value * alpha[c]);
        y[c] = (value + (wave * wave) * inv_beta[c]) * frame;
    }
}

#if defined(__riscv_vector)
[[gnu::noinline]] inline int affine_snake_row_rvv(const float *x, const float *scale, const float *bias,
                                                  const float *alpha, const float *inv_beta, float frame,
                                                  float *y, int c, int channels) {
    while (c < channels) {
        const size_t vl = __riscv_vsetvl_e32m4(channels - c);
        auto value = __riscv_vle32_v_f32m4(x + c, vl);
        if (scale && bias) {
            value = __riscv_vfmacc_vv_f32m4(__riscv_vle32_v_f32m4(bias + c, vl),
                                           value, __riscv_vle32_v_f32m4(scale + c, vl), vl);
        } else if (scale) {
            value = __riscv_vfmul_vv_f32m4(value, __riscv_vle32_v_f32m4(scale + c, vl), vl);
        } else if (bias) {
            value = __riscv_vfadd_vv_f32m4(value, __riscv_vle32_v_f32m4(bias + c, vl), vl);
        }
        const auto phase = __riscv_vfmul_vv_f32m4(value, __riscv_vle32_v_f32m4(alpha + c, vl), vl);
        const auto small = __riscv_vmfle_vf_f32m4_b8(__riscv_vfabs_v_f32m4(phase, vl), 65536.0f, vl);
        if (__builtin_expect(__riscv_vcpop_m_b8(small, vl) != vl, 0)) { break; }
        const auto turns = __riscv_vfcvt_x_f_v_i32m4(__riscv_vfmul_vf_f32m4(phase, 0x1.45f306p-2f, vl), vl);
        const auto q = __riscv_vfcvt_f_x_v_f32m4(turns, vl);
        auto r = __riscv_vfnmsac_vf_f32m4(phase, 0x1.921fb6p+1f, q, vl);
        r = __riscv_vfnmsac_vf_f32m4(r, -0x1.777a5cp-24f, q, vl);
        const auto t = __riscv_vfmul_vv_f32m4(r, r, vl);
        // Minimax sin² on the range reduced to [-pi/2, pi/2].
        auto poly = __riscv_vfmacc_vf_f32m4(__riscv_vfmv_v_f_f32m4(-3.101281589e-3f, vl), 1.129964148e-4f, t, vl);
        poly = __riscv_vfmadd_vv_f32m4(poly, t, __riscv_vfmv_v_f_f32m4(4.435611516e-2f, vl), vl);
        poly = __riscv_vfmadd_vv_f32m4(poly, t, __riscv_vfmv_v_f_f32m4(-3.332865834e-1f, vl), vl);
        poly = __riscv_vfmadd_vv_f32m4(poly, t, __riscv_vfmv_v_f_f32m4(9.999919534e-1f, vl), vl);
        const auto square = __riscv_vfmul_vv_f32m4(t, poly, vl);
        auto result = __riscv_vfmacc_vv_f32m4(value, square, __riscv_vle32_v_f32m4(inv_beta + c, vl), vl);
        if (frame != 1.0f) { result = __riscv_vfmul_vf_f32m4(result, frame, vl); }
        __riscv_vse32_v_f32m4(y + c, result, vl);
        c += vl;
    }
    return c;
}
#endif

inline void affine_snake(const float *x, const float *scale, const float *bias, const float *alpha,
                         const float *inverse_beta, const float *mask, float *y, int rows, int channels) {
#if defined(__riscv_vector)
    const ftt::riscv64::scoped_rvv_rne nearest;
#endif
    for (int t = 0; t < rows; ++t) {
        const size_t offset = size_t(t) * channels;
        const float frame = mask ? mask[t] : 1.0f;
        if (frame == 0.0f) {
            std::fill_n(y + offset, channels, 0.0f);
            continue;
        }
        for (int c = 0; c < channels;) {
#if defined(__riscv_vector)
            c = affine_snake_row_rvv(x + offset, scale, bias, alpha, inverse_beta, frame, y + offset, c, channels);
            const int width = __riscv_vsetvl_e32m4(channels - c);
#else
            const int width = channels;
#endif
            if (!width) { break; }
            affine_snake_row_scalar(x + offset + c, scale ? scale + c : nullptr, bias ? bias + c : nullptr,
                                    alpha + c, inverse_beta + c, frame, y + offset + c, width);
            c += width;
        }
    }
}

inline void lstm(const float *x, const float *h, const float *c, const float *wi, const float *wh,
                 const float *bi, const float *bh, float *new_h, float *new_c, int inner, int hidden) {
    alignas(64) float stack[2048];
    std::vector<float> overflow;
    const size_t rows = 4 * size_t(hidden);
    float *gates = stack;
    if (rows > std::size(stack)) {
        overflow.resize(rows);
        gates = overflow.data();
    }
    // Finish both projections before updating h or c. State operands may alias their outputs.
    float *forget = gates + hidden;
    float *candidate = forget + hidden;
    float *output = candidate + hidden;
#if defined(__riscv_vector)
    lstm_gemv(x, wi, bi, gates, inner, rows, false);
    lstm_gemv(h, wh, bh, gates, hidden, rows, true);
    lstm_activate<false>(gates, 2 * size_t(hidden));
    lstm_activate<true>(candidate, hidden);
    lstm_activate<false>(output, hidden);
    for (size_t cell = 0; cell < size_t(hidden);) {
        const size_t vl = __riscv_vsetvl_e32m2(size_t(hidden) - cell);
        const auto i = __riscv_vle32_v_f32m2(gates + cell, vl);
        const auto f = __riscv_vle32_v_f32m2(forget + cell, vl);
        const auto g = __riscv_vle32_v_f32m2(candidate + cell, vl);
        const auto old_c = __riscv_vle32_v_f32m2(c + cell, vl);
        const auto next_c = __riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(i, g, vl), f, old_c, vl);
        const auto next_h = __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(output + cell, vl),
                                                tanh_m2(next_c, vl), vl);
        __riscv_vse32_v_f32m2(new_c + cell, next_c, vl);
        __riscv_vse32_v_f32m2(new_h + cell, next_h, vl);
        cell += vl;
    }
#else
    for (size_t row = 0; row < rows; ++row) {
        gates[row] = dot(x, wi + row * inner, inner) + (bi ? bi[row] : 0.0f);
    }
    for (size_t row = 0; row < rows; ++row) {
        gates[row] += dot(h, wh + row * hidden, hidden) + (bh ? bh[row] : 0.0f);
    }
    for (int cell = 0; cell < hidden; ++cell) {
        const float next_c = sigmoid(forget[cell]) * c[cell] + sigmoid(gates[cell]) * std::tanh(candidate[cell]);
        new_c[cell] = next_c;
        new_h[cell] = sigmoid(output[cell]) * std::tanh(next_c);
    }
#endif
}
