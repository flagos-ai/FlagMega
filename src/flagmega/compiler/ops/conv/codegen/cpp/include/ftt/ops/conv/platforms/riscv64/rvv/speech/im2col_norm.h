// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

#if defined(__riscv_vector)
[[gnu::noinline]] inline void lstm_gemv(const float *__restrict__ x, const float *__restrict__ w,
                                       const float *bias, float *__restrict__ gates, size_t width,
                                       size_t rows, bool accumulate) {
    const size_t vl = speech_m2_lanes();
    const size_t bulk = width / vl * vl;
    // The IFGO matrix has four rows per hidden unit.
    for (size_t row = 0; row < rows; row += 4) {
        const float *w0 = w + row * width;
        const float *w1 = w0 + width, *w2 = w1 + width, *w3 = w2 + width;
        auto g0 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        auto g1 = g0, g2 = g0, g3 = g0;
        for (size_t j = 0; j < bulk; j += vl) {
            const auto input = __riscv_vle32_v_f32m2(x + j, vl);
            g0 = __riscv_vfmacc_vv_f32m2(g0, input, __riscv_vle32_v_f32m2(w0 + j, vl), vl);
            g1 = __riscv_vfmacc_vv_f32m2(g1, input, __riscv_vle32_v_f32m2(w1 + j, vl), vl);
            g2 = __riscv_vfmacc_vv_f32m2(g2, input, __riscv_vle32_v_f32m2(w2 + j, vl), vl);
            g3 = __riscv_vfmacc_vv_f32m2(g3, input, __riscv_vle32_v_f32m2(w3 + j, vl), vl);
        }
        float sums[4] = {reduce_f32m2(g0, vl), reduce_f32m2(g1, vl),
                         reduce_f32m2(g2, vl), reduce_f32m2(g3, vl)};
        for (size_t j = bulk; j < width; ++j) {
            sums[0] += x[j] * w0[j];
            sums[1] += x[j] * w1[j];
            sums[2] += x[j] * w2[j];
            sums[3] += x[j] * w3[j];
        }
        for (size_t lane = 0; lane < 4; ++lane) {
            const size_t index = row + lane;
            const float value = sums[lane] + (bias ? bias[index] : 0.0f);
            gates[index] = accumulate ? gates[index] + value : value;
        }
    }
}

// Cody-Waite reduction for exp(x) on x <= 0. Values below -87 are
// negligible for the state activations and would need subnormal scaling.
[[gnu::always_inline]] inline vfloat32m2_t exp_negative_m2(vfloat32m2_t x, size_t vl) {
    const auto tiny = __riscv_vmflt_vf_f32m2_b16(x, -87.0f, vl);
    x = __riscv_vfmerge_vfm_f32m2(x, -87.0f, tiny, vl);
    const auto shift = __riscv_vfmv_v_f_f32m2(0x1.8p23f, vl);
    const auto shifted = __riscv_vfmacc_vf_f32m2(shift, 0x1.715476p+0f, x, vl);
    const auto n = __riscv_vfsub_vv_f32m2(shifted, shift, vl);
    auto r = __riscv_vfnmsac_vf_f32m2(x, 0x1.62e4p-1f, n, vl);
    r = __riscv_vfnmsac_vf_f32m2(r, 0x1.7f7d1cp-20f, n, vl);
    auto exponent = __riscv_vsll_vx_u32m2(__riscv_vreinterpret_v_f32m2_u32m2(shifted), 23, vl);
    exponent = __riscv_vadd_vx_u32m2(exponent, 0x3f800000, vl);

    // Degree-six Taylor polynomial on |r| <= log(2) / 2.
    auto p = __riscv_vfmv_v_f_f32m2(1.0f / 720, vl);
    p = __riscv_vfmadd_vv_f32m2(p, r, __riscv_vfmv_v_f_f32m2(1.0f / 120, vl), vl);
    p = __riscv_vfmadd_vv_f32m2(p, r, __riscv_vfmv_v_f_f32m2(1.0f / 24, vl), vl);
    p = __riscv_vfmadd_vv_f32m2(p, r, __riscv_vfmv_v_f_f32m2(1.0f / 6, vl), vl);
    p = __riscv_vfmadd_vv_f32m2(p, r, __riscv_vfmv_v_f_f32m2(0.5f, vl), vl);
    const auto one = __riscv_vfmv_v_f_f32m2(1.0f, vl);
    p = __riscv_vfmadd_vv_f32m2(p, r, one, vl);
    p = __riscv_vfmadd_vv_f32m2(p, r, one, vl);
    const auto value = __riscv_vfmul_vv_f32m2(p, __riscv_vreinterpret_v_u32m2_f32m2(exponent), vl);
    return __riscv_vfmerge_vfm_f32m2(value, 0.0f, tiny, vl);
}

[[gnu::always_inline]] inline vfloat32m2_t reciprocal_m2(vfloat32m2_t denominator, size_t vl) {
    const auto two = __riscv_vfmv_v_f_f32m2(2.0f, vl);
    auto r = __riscv_vfrec7_v_f32m2(denominator, vl);
    r = __riscv_vfmul_vv_f32m2(r, __riscv_vfnmsac_vv_f32m2(two, denominator, r, vl), vl);
    return __riscv_vfmul_vv_f32m2(r, __riscv_vfnmsac_vv_f32m2(two, denominator, r, vl), vl);
}

[[gnu::always_inline]] inline vfloat32m2_t sigmoid_m2(vfloat32m2_t x, size_t vl) {
    const auto negative = __riscv_vmflt_vf_f32m2_b16(x, 0.0f, vl);
    const auto e = exp_negative_m2(__riscv_vfneg_v_f32m2(__riscv_vfabs_v_f32m2(x, vl), vl), vl);
    const auto r = reciprocal_m2(__riscv_vfadd_vf_f32m2(e, 1.0f, vl), vl);
    return __riscv_vmerge_vvm_f32m2(r, __riscv_vfmul_vv_f32m2(e, r, vl), negative, vl);
}

[[gnu::always_inline]] inline vfloat32m2_t tanh_m2(vfloat32m2_t x, size_t vl) {
    const auto e = exp_negative_m2(__riscv_vfmul_vf_f32m2(__riscv_vfabs_v_f32m2(x, vl), -2.0f, vl), vl);
    const auto r = reciprocal_m2(__riscv_vfadd_vf_f32m2(e, 1.0f, vl), vl);
    const auto magnitude = __riscv_vfmul_vv_f32m2(__riscv_vfrsub_vf_f32m2(e, 1.0f, vl), r, vl);
    // Use x directly near zero to avoid cancellation in 1 - exp(-2*abs(x)).
    const auto small = __riscv_vmflt_vf_f32m2_b16(__riscv_vfabs_v_f32m2(x, vl), 0.001f, vl);
    return __riscv_vmerge_vvm_f32m2(__riscv_vfsgnj_vv_f32m2(magnitude, x, vl), x, small, vl);
}

template<bool tanh>
[[gnu::noinline]] void lstm_activate(float *gates, size_t count) {
    for (size_t i = 0; i < count;) {
        const size_t vl = __riscv_vsetvl_e32m2(count - i);
        auto gate = __riscv_vle32_v_f32m2(gates + i, vl);
        if constexpr (tanh) {
            gate = tanh_m2(gate, vl);
        } else {
            gate = sigmoid_m2(gate, vl);
        }
        __riscv_vse32_v_f32m2(gates + i, gate, vl);
        i += vl;
    }
}
#endif

inline void masked_channel_join(const float *lhs, const float *rhs, const float *mask,
                                float *y, int rows, int left, int right) {
    for (int t = 0; t < rows; ++t) {
        float *row = y + size_t(t) * (left + right);
        const float m = mask[t];
        for (int c = 0; c < left; ++c) { row[c] = lhs[size_t(t) * left + c] * m; }
        for (int c = 0; c < right; ++c) { row[left + c] = rhs[size_t(t) * right + c] * m; }
    }
}

inline void im2col_copy(const float *source, float *dest, int count) {
#if defined(__riscv_vector)
    for (int c = 0; c < count;) {
        const size_t vl = __riscv_vsetvl_e32m4(count - c);
        const auto data = source ? __riscv_vle32_v_f32m4(source + c, vl)
                                 : __riscv_vfmv_v_f_f32m4(0.0f, vl);
        __riscv_vse32_v_f32m4(dest + c, data, vl);
        c += vl;
    }
#else
    if (source) { std::copy_n(source, count, dest); }
    else { std::fill_n(dest, count, 0.0f); }
#endif
}

inline void conv1d_im2col(const float *x, float *y, int rows, int channels, int output_rows,
                          int output_columns, int kernel, int stride, int left, int tap_offset, int dilation = 1) {
    for (int t = 0; t < output_rows; ++t) {
        float *patch = y + size_t(t) * output_columns;
        for (int tap = 0; tap < kernel; ++tap) {
            const int64_t s = int64_t(t) * stride - left + tap_offset + int64_t(tap) * dilation;
            im2col_copy(s >= 0 && s < rows ? x + size_t(s) * channels : nullptr, patch, channels);
            patch += channels;
        }
        im2col_copy(nullptr, patch, output_columns - kernel * channels);
    }
}

inline void conv1d_im2col(const float *x, float *y, int rows, int channels) {
    conv1d_im2col(x, y, rows, channels, rows, 3 * channels, 3, 1, 1, 0);
}

#if defined(__riscv_vector)
[[gnu::always_inline]] inline vfloat32m4_t exp2_negative_m4(vfloat32m4_t x, size_t vl) {
    const auto z = __riscv_vfmax_vf_f32m4(x, -80.0f, vl);
    const auto n = __riscv_vfcvt_x_f_v_i32m4(z, vl);
    const auto f = __riscv_vfsub_vv_f32m4(z, __riscv_vfcvt_f_x_v_f32m4(n, vl), vl);
    const auto exponent = __riscv_vreinterpret_v_i32m4_f32m4(
        __riscv_vsll_vx_i32m4(__riscv_vadd_vx_i32m4(n, 127, vl), 23, vl));
    auto p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vf_f32m4(f, 9.685653262e-3f, vl), 5.592153966e-2f, vl);
    p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, f, vl), 2.402186692e-1f, vl);
    p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, f, vl), 6.931210756e-1f, vl);
    p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, f, vl), 1.000000119f, vl);
    return __riscv_vfmul_vv_f32m4(p, exponent, vl);
}

[[gnu::always_inline]] inline vfloat32m4_t mish_m4(vfloat32m4_t value, size_t vl) {
    const auto e = exp2_negative_m4(__riscv_vfmul_vf_f32m4(
        __riscv_vfabs_v_f32m4(value, vl), -1.4426950408889634f, vl), vl);
    const auto twice = __riscv_vfadd_vv_f32m4(e, e, vl);
    const auto square = __riscv_vfmul_vv_f32m4(e, e, vl);
    const auto negative = __riscv_vmflt_vf_f32m4_b8(value, 0.0f, vl);
    auto num = __riscv_vfadd_vf_f32m4(twice, 1.0f, vl);
    num = __riscv_vfadd_vv_f32m4_mu(negative, num, twice, square, vl);
    const auto den = __riscv_vfadd_vv_f32m4(num, __riscv_vfmerge_vfm_f32m4(
        __riscv_vfadd_vv_f32m4(square, square, vl), 2.0f, negative, vl), vl);
    const auto two = __riscv_vfmv_v_f_f32m4(2.0f, vl);
    auto r = __riscv_vfrec7_v_f32m4(den, vl);
    r = __riscv_vfmul_vv_f32m4(r, __riscv_vfnmsac_vv_f32m4(two, den, r, vl), vl);
    r = __riscv_vfmul_vv_f32m4(r, __riscv_vfnmsac_vv_f32m4(two, den, r, vl), vl);
    return __riscv_vfmul_vv_f32m4(value, __riscv_vfmul_vv_f32m4(num, r, vl), vl);
}

[[gnu::noinline]] inline void group_norm_moments(const float *x, int rows, int channels,
    int groups, float epsilon, float *origin, float *mean, float *rstd) {
    constexpr int lanes = 16;
    alignas(64) float sums[16][lanes]{}, squares[16][lanes]{};
    const int width = channels / groups;
    const float count = float(size_t(rows) * width);
    for (int g = 0; g < groups; ++g) { origin[g] = x[g * width]; }
    for (int t = 0; t < rows; ++t) {
        const float *row = x + size_t(t) * channels;
        for (int g = 0; g < groups; ++g) {
            auto sum = __riscv_vle32_v_f32m4(sums[g], lanes);
            auto square = __riscv_vle32_v_f32m4(squares[g], lanes);
            for (int c = 0; c < width; c += lanes) {
                const auto delta = __riscv_vfsub_vf_f32m4(
                    __riscv_vle32_v_f32m4(row + g * width + c, lanes), origin[g], lanes);
                sum = __riscv_vfadd_vv_f32m4(sum, delta, lanes);
                square = __riscv_vfmacc_vv_f32m4(square, delta, delta, lanes);
            }
            __riscv_vse32_v_f32m4(sums[g], sum, lanes);
            __riscv_vse32_v_f32m4(squares[g], square, lanes);
        }
    }
    for (int g = 0; g < groups; ++g) {
        mean[g] = sum_m4(__riscv_vle32_v_f32m4(sums[g], lanes), lanes) / count;
        const float second = sum_m4(__riscv_vle32_v_f32m4(squares[g], lanes), lanes) / count;
        float variance = std::fma(-mean[g], mean[g], second);
        if (!(variance >= 0.0625f * second) || !std::isfinite(variance)) {
            auto sum = __riscv_vfmv_v_f_f32m4(0.0f, lanes);
            for (int t = 0; t < rows; ++t) {
                const float *row = x + size_t(t) * channels + g * width;
                for (int c = 0; c < width; c += lanes) {
                    auto delta = __riscv_vfsub_vf_f32m4(__riscv_vle32_v_f32m4(row + c, lanes), origin[g], lanes);
                    delta = __riscv_vfsub_vf_f32m4(delta, mean[g], lanes);
                    sum = __riscv_vfmacc_vv_f32m4(sum, delta, delta, lanes);
                }
            }
            variance = sum_m4(sum, lanes) / count;
        }
        rstd[g] = 1.0f / std::sqrt(variance + epsilon);
    }
}

template<bool shifted>
[[gnu::noinline]] void group_norm_mish_rows(const float *x, const float *mask, float *y, int rows, int channels,
    int width, const float *origin, const float *gain, const float *bias) {
    for (int t = 0; t < rows; ++t) {
        const float frame = mask ? mask[t] : 1.0f;
        const size_t row = size_t(t) * channels;
        if (frame == 0.0f) {
            std::memset(y + row, 0, size_t(channels) * sizeof(float));
            continue;
        }
        for (int c = 0; c < channels; c += 16) {
            constexpr size_t vl = 16;
            auto value = __riscv_vle32_v_f32m4(x + row + c, vl);
            if constexpr (shifted) { value = __riscv_vfsub_vf_f32m4(value, origin[c / width], vl); }
            value = __riscv_vfmacc_vv_f32m4(__riscv_vle32_v_f32m4(bias + c, vl), value,
                                          __riscv_vle32_v_f32m4(gain + c, vl), vl);
            auto result = mish_m4(value, vl);
            if (frame != 1.0f) { result = __riscv_vfmul_vf_f32m4(result, frame, vl); }
            __riscv_vse32_v_f32m4(y + row + c, result, vl);
        }
    }
}
#endif

inline void group_norm_mish(const float *x, const float *w, const float *b, const float *mask,
                            float *y, int rows, int channels, int groups, float epsilon) {
#if defined(__riscv_vector)
    const ftt::riscv64::scoped_rvv_rne nearest;
    if (groups && groups <= 16 && channels <= 1024 && (channels / groups) % 16 == 0 && __riscv_vlenb() == 16) {
        float origin[16], mean[16], rstd[16];
        group_norm_moments(x, rows, channels, groups, epsilon, origin, mean, rstd);
        alignas(64) float gain[1024], bias[1024];
        bool shifted = false;
        const int width = channels / groups;
        for (int g = 0; g < groups; ++g) {
            shifted |= std::abs(origin[g] + mean[g]) * rstd[g] > 16.0f;
        }
        for (int c = 0; c < channels; ++c) {
            const int g = c / width;
            gain[c] = rstd[g] * affine(w, c, 1.0f);
            bias[c] = std::fma(-(shifted ? mean[g] : origin[g] + mean[g]), gain[c], affine(b, c, 0.0f));
        }
        if (shifted) { group_norm_mish_rows<true>(x, mask, y, rows, channels, width, origin, gain, bias); }
        else { group_norm_mish_rows<false>(x, mask, y, rows, channels, width, origin, gain, bias); }
        return;
    }
#endif
    const bool normalize = groups != 0;
    if (!groups) { groups = 1; }
    const int width = channels / groups;
    const float count = float(size_t(rows) * width);
    for (int group = 0; group < groups; ++group) {
        const int first = group * width;
#if defined(__riscv_vector)
        float mean = 0.0f;
#else
        double mean = 0.0;
#endif
        float rstd = 1.0f;
        if (normalize) {
#if defined(__riscv_vector)
            const size_t lanes = __riscv_vsetvl_e32m4(width);
            const auto zero = __riscv_vfmv_v_f_f32m4(0.0f, lanes);
            auto sum = zero;
            for (int t = 0; t < rows; ++t) {
                const float *row = x + size_t(t) * channels + first;
                for (int c = 0; c < width; c += lanes) {
                    const size_t vl = __riscv_vsetvl_e32m4(width - c);
                    sum = __riscv_vfadd_vv_f32m4_tu(sum, sum, __riscv_vle32_v_f32m4(row + c, vl), vl);
                }
            }
            mean = sum_m4(sum, lanes) / count;
            auto squares = zero;
            for (int t = 0; t < rows; ++t) {
                const float *row = x + size_t(t) * channels + first;
                for (int c = 0; c < width; c += lanes) {
                    const size_t vl = __riscv_vsetvl_e32m4(width - c);
                    const auto delta = __riscv_vfsub_vf_f32m4(__riscv_vle32_v_f32m4(row + c, vl), mean, vl);
                    squares = __riscv_vfmacc_vv_f32m4_tu(squares, delta, delta, vl);
                }
            }
            rstd = 1.0f / std::sqrt(sum_m4(squares, lanes) / count + epsilon);
#else
            double sum = 0.0, squares = 0.0;
            for (int t = 0; t < rows; ++t) {
                const float *row = x + size_t(t) * channels + first;
                for (int c = 0; c < width; ++c) { sum += row[c]; }
            }
            mean = sum / count;
            for (int t = 0; t < rows; ++t) {
                const float *row = x + size_t(t) * channels + first;
                for (int c = 0; c < width; ++c) {
                    const double delta = row[c] - mean;
                    squares += delta * delta;
                }
            }
            rstd = 1.0f / std::sqrt(float(squares / count) + epsilon);
#endif
        }
        for (int t = 0; t < rows; ++t) {
            const size_t offset = size_t(t) * channels + first;
            const float frame = mask ? mask[t] : 1.0f;
#if defined(__riscv_vector)
            if (frame == 0.0f) {
                std::memset(y + offset, 0, size_t(width) * sizeof(float));
                continue;
            }
            for (int c = 0; c < width;) {
                const size_t vl = __riscv_vsetvl_e32m4(width - c);
                auto value = __riscv_vle32_v_f32m4(x + offset + c, vl);
                if (normalize) {
                    value = __riscv_vfmul_vf_f32m4(__riscv_vfsub_vf_f32m4(value, mean, vl), rstd, vl);
                }
                if (w) { value = __riscv_vfmul_vv_f32m4(value, __riscv_vle32_v_f32m4(w + first + c, vl), vl); }
                if (b) { value = __riscv_vfadd_vv_f32m4(value, __riscv_vle32_v_f32m4(b + first + c, vl), vl); }
                const auto result = mish_m4(value, vl);
                __riscv_vse32_v_f32m4(y + offset + c, __riscv_vfmul_vf_f32m4(result, frame, vl), vl);
                c += vl;
            }
#else
            for (int c = 0; c < width; ++c) {
                float value = x[offset + c];
                if (normalize) { value = (value - mean) * rstd; }
                value = value * affine(w, first + c, 1.0f) + affine(b, first + c, 0.0f);
                const float softplus = std::max(value, 0.0f) + std::log1p(std::exp(-std::abs(value)));
                y[offset + c] = (value * std::tanh(softplus)) * frame;
            }
#endif
        }
    }
}
