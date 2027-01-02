// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

inline float dot(const float *x, const float *w, size_t n) {
#if defined(__riscv_vector)
    if (n == 0) { return 0.0f; }
    const size_t lanes = __riscv_vsetvl_e32m4(n);
    auto accum = __riscv_vfmv_v_f_f32m4(0.0f, lanes);
    for (size_t i = 0; i < n; i += lanes) {
        const size_t vl = __riscv_vsetvl_e32m4(n - i);
        const auto a = __riscv_vle32_v_f32m4(x + i, vl);
        const auto b = __riscv_vle32_v_f32m4(w + i, vl);
        accum = __riscv_vfmacc_vv_f32m4_tu(accum, a, b, vl);
    }
    const auto zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(accum, zero, lanes));
#else
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        sum += x[i] * w[i];
    }
    return sum;
#endif
}

inline float affine(const float *values, int channel, float fallback) {
    return values ? values[channel] : fallback;
}

#if defined(__riscv_vector)
[[gnu::always_inline]] inline size_t speech_m2_lanes() {
#if defined(__riscv_v_fixed_vlen)
    return __riscv_v_fixed_vlen / 16;
#else
    return __riscv_vsetvlmax_e32m2();
#endif
}

[[gnu::always_inline]] inline float reduce_f32m2(vfloat32m2_t sum, size_t vl) {
    const auto zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    if (vl == 8 && __riscv_vlenb() == 16) {
        const auto halves = __riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m2_f32m1(sum, 0),
                                                  __riscv_vget_v_f32m2_f32m1(sum, 1), 4);
        return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(halves, zero, 4));
    }
    return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(sum, zero, vl));
}

[[gnu::always_inline]] inline vfloat32m1_t pack_frames(const float *frames) {
    auto result = __riscv_vfmv_v_f_f32m1(frames[3], 4);
    result = __riscv_vfslide1up_vf_f32m1(result, frames[2], 4);
    result = __riscv_vfslide1up_vf_f32m1(result, frames[1], 4);
    return __riscv_vfslide1up_vf_f32m1(result, frames[0], 4);
}

[[gnu::noinline]] inline void stft_four_frames(const float *__restrict__ x,
                                              const float *__restrict__ w, float *__restrict__ y,
                                              int bins, size_t kernel, size_t stride) {
    const size_t vl = speech_m2_lanes();
    const size_t bulk = kernel / vl * vl;
    for (int b = 0; b < bins; ++b) {
        const float *real = w + size_t(b) * kernel;
        const float *imag = real + size_t(bins) * kernel;
        auto r0 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        auto r1 = r0, r2 = r0, r3 = r0;
        auto i0 = r0, i1 = r0, i2 = r0, i3 = r0;
        for (size_t k = 0; k < bulk; k += vl) {
            const auto x0 = __riscv_vle32_v_f32m2(x + k, vl);
            const auto x1 = __riscv_vle32_v_f32m2(x + k + stride, vl);
            const auto x2 = __riscv_vle32_v_f32m2(x + k + 2 * stride, vl);
            const auto x3 = __riscv_vle32_v_f32m2(x + k + 3 * stride, vl);
            const auto re = __riscv_vle32_v_f32m2(real + k, vl);
            const auto im = __riscv_vle32_v_f32m2(imag + k, vl);
            r0 = __riscv_vfmacc_vv_f32m2(r0, re, x0, vl);
            r1 = __riscv_vfmacc_vv_f32m2(r1, re, x1, vl);
            r2 = __riscv_vfmacc_vv_f32m2(r2, re, x2, vl);
            r3 = __riscv_vfmacc_vv_f32m2(r3, re, x3, vl);
            i0 = __riscv_vfmacc_vv_f32m2(i0, im, x0, vl);
            i1 = __riscv_vfmacc_vv_f32m2(i1, im, x1, vl);
            i2 = __riscv_vfmacc_vv_f32m2(i2, im, x2, vl);
            i3 = __riscv_vfmacc_vv_f32m2(i3, im, x3, vl);
        }
        float re[4] = {reduce_f32m2(r0, vl), reduce_f32m2(r1, vl),
                       reduce_f32m2(r2, vl), reduce_f32m2(r3, vl)};
        float im[4] = {reduce_f32m2(i0, vl), reduce_f32m2(i1, vl),
                       reduce_f32m2(i2, vl), reduce_f32m2(i3, vl)};
        for (size_t k = bulk; k < kernel; ++k) {
            for (size_t t = 0; t < 4; ++t) {
                re[t] += x[t * stride + k] * real[k];
                im[t] += x[t * stride + k] * imag[k];
            }
        }
        const auto rv = pack_frames(re);
        const auto iv = pack_frames(im);
        const auto power = __riscv_vfmacc_vv_f32m1(__riscv_vfmul_vv_f32m1(rv, rv, 4), iv, iv, 4);
        __riscv_vsse32_v_f32m1(y + b, ptrdiff_t(bins) * sizeof(float),
                              __riscv_vfsqrt_v_f32m1(power, 4), 4);
    }
}
#endif

inline void stft_project(const float *padded, const float *w, float *y,
                         int out_time, int bins, int kernel, int stride) {
    int t = 0;
#if defined(__riscv_vector)
    for (; t + 4 <= out_time; t += 4) {
        stft_four_frames(padded + size_t(t) * stride, w, y + size_t(t) * bins, bins, kernel, stride);
    }
#endif
    for (; t < out_time; ++t) {
        const float *frame = padded + size_t(t) * stride;
        for (int b = 0; b < bins; ++b) {
            const float *real = w + size_t(b) * kernel;
            const float re = dot(frame, real, kernel);
            const float im = dot(frame, real + size_t(bins) * kernel, kernel);
            y[size_t(t) * bins + b] = std::sqrt(re * re + im * im);
        }
    }
}

inline void stft_pad(const float *x, float *pad, int time, int left, int right, bool reflect) {
    std::copy_n(x, time, pad + left);
    if (reflect) {
        std::reverse_copy(x + 1, x + 1 + left, pad);
        std::reverse_copy(x + time - 1 - right, x + time - 1, pad + left + time);
    } else {
        std::fill_n(pad, left, 0.0f);
        std::fill_n(pad + left + time, right, 0.0f);
    }
}

[[gnu::noinline]] inline void stft_large_stack(const float *x, const float *w, float *y,
                                               int time, int out_time, int bins, int kernel, int stride,
                                               int left, int right, bool reflect) {
    alignas(64) float padded[2048];
    stft_pad(x, padded, time, left, right, reflect);
    stft_project(padded, w, y, out_time, bins, kernel, stride);
}

inline void stft_magnitude(const float *x, const float *w, float *y,
                           int time, int out_time, int bins, int kernel, int stride,
                           int left, int right, bool reflect) {
    const size_t length = size_t(time) + left + right;
    if (length <= 640) {
        alignas(64) float padded[640];
        stft_pad(x, padded, time, left, right, reflect);
        stft_project(padded, w, y, out_time, bins, kernel, stride);
    } else if (length <= 2048) {
        stft_large_stack(x, w, y, time, out_time, bins, kernel, stride, left, right, reflect);
    } else {
        std::vector<float> padded(length);
        stft_pad(x, padded.data(), time, left, right, reflect);
        stft_project(padded.data(), w, y, out_time, bins, kernel, stride);
    }
}

#if defined(__riscv_vector)
template<int channels, int tile_frames = 8>
[[gnu::noinline]] void linear_panel(const float (*x)[tile_frames], const float *w,
                                   float (*acc)[tile_frames], int inner, int k, int frames) {
    const size_t vl = frames;
    const auto zero = __riscv_vfmv_v_f_f32m2(0.0f, vl);
    auto a0 = zero, a1 = zero, a2 = zero, a3 = zero;
    auto a4 = zero, a5 = zero, a6 = zero, a7 = zero;
    for (int i = 0; i < k; ++i) {
        const auto v = __riscv_vle32_v_f32m2(x[i], vl);
        a0 = __riscv_vfmacc_vf_f32m2(a0, w[i], v, vl);
        if constexpr (channels >= 2) { a1 = __riscv_vfmacc_vf_f32m2(a1, w[inner + i], v, vl); }
        if constexpr (channels >= 4) { a2 = __riscv_vfmacc_vf_f32m2(a2, w[2 * size_t(inner) + i], v, vl); }
        if constexpr (channels >= 4) { a3 = __riscv_vfmacc_vf_f32m2(a3, w[3 * size_t(inner) + i], v, vl); }
        if constexpr (channels == 8) {
            a4 = __riscv_vfmacc_vf_f32m2(a4, w[4 * size_t(inner) + i], v, vl);
            a5 = __riscv_vfmacc_vf_f32m2(a5, w[5 * size_t(inner) + i], v, vl);
            a6 = __riscv_vfmacc_vf_f32m2(a6, w[6 * size_t(inner) + i], v, vl);
            a7 = __riscv_vfmacc_vf_f32m2(a7, w[7 * size_t(inner) + i], v, vl);
        }
    }
    const auto store = [&](int c, vfloat32m2_t value) {
        float *dst = acc[c];
        const auto prior = __riscv_vle32_v_f32m2(dst, vl);
        __riscv_vse32_v_f32m2(dst, __riscv_vfadd_vv_f32m2(prior, value, vl), vl);
    };
    store(0, a0);
    if constexpr (channels >= 2) { store(1, a1); }
    if constexpr (channels >= 4) { store(2, a2); store(3, a3); }
    if constexpr (channels == 8) {
        store(4, a4); store(5, a5); store(6, a6); store(7, a7);
    }
}

[[gnu::noinline]] inline void linear_rvv(const float *x, const float *w, const float *bias, float *y,
                                        int rows, int inner, int outputs) {
    constexpr int frames = 64, strip = 560, kc = 56, nc = 32, mr = 8;
    // Pack activations once per strip. One K panel and one output tile fit in L1D.
    alignas(64) float packed[strip / kc][frames / mr][kc][mr];
    alignas(64) float acc[frames / mr][nc][mr];
    for (int t = 0; t < rows; t += frames) {
        const int live = std::min(frames, rows - t);
        for (int start = 0; start < inner; start += strip) {
            const int depth = std::min(strip, inner - start);
            for (int k = 0; k < depth; k += kc) {
                const int count = std::min(kc, depth - k);
                for (int f = 0; f < live; ++f) {
                    const float *src = x + size_t(t + f) * inner + start + k;
                    auto *dst = packed[k / kc][f / mr];
                    for (int i = 0; i < count;) {
                        const size_t vl = __riscv_vsetvl_e32m4(count - i);
                        __riscv_vsse32_v_f32m4(&dst[i][f % mr], mr * sizeof(float),
                                               __riscv_vle32_v_f32m4(src + i, vl), vl);
                        i += vl;
                    }
                }
            }
            for (int c = 0; c < outputs; c += nc) {
                const int cols = std::min(nc, outputs - c);
                for (int f = 0; f < live; ++f) {
                    for (int n = 0; n < cols; ++n) {
                        acc[f / mr][n][f % mr] = start ? y[size_t(t + f) * outputs + c + n]
                                                      : affine(bias, c + n, 0.0f);
                    }
                }
                for (int k = 0; k < depth; k += kc) {
                    const int count = std::min(kc, depth - k);
                    for (int n = 0; n < cols;) {
                        const int width = cols - n >= 8 ? 8 : cols - n >= 4 ? 4 : 1;
                        const float *weights = w + size_t(c + n) * inner + start + k;
                        for (int f = 0; f < live; f += mr) {
                            const auto *a = packed[k / kc][f / mr];
                            auto *out = acc[f / mr] + n;
                            const int lanes = std::min(mr, live - f);
                            if (width == 8) { linear_panel<8>(a, weights, out, inner, count, lanes); }
                            else if (width == 4) { linear_panel<4>(a, weights, out, inner, count, lanes); }
                            else { linear_panel<1>(a, weights, out, inner, count, lanes); }
                        }
                        n += width;
                    }
                }
                for (int f = 0; f < live; ++f) {
                    for (int n = 0; n < cols; ++n) {
                        y[size_t(t + f) * outputs + c + n] = acc[f / mr][n][f % mr];
                    }
                }
            }
        }
    }
}
#endif

inline void linear(const float *x, const float *w, const float *bias, float *y,
                   int rows, int inner, int outputs) {
#if defined(__riscv_vector)
    if (__riscv_vlenb() == 16 && rows >= 4 && inner >= 4) {
        linear_rvv(x, w, bias, y, rows, inner, outputs);
        return;
    }
#endif
    for (int t = 0; t < rows; ++t) {
        for (int c = 0; c < outputs; ++c) {
            y[size_t(t) * outputs + c] = dot(x + size_t(t) * inner, w + size_t(c) * inner, inner) + affine(bias, c, 0.0f);
        }
    }
}
