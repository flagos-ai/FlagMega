// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#if defined(__riscv_vector)
inline void dense_delay(const float *, const float *, const float *, const float *,
                        float *, int, int, int);
#endif

#if defined(__riscv_vector)
template<bool transposed, bool relu>
[[gnu::noinline]] void convolution_frames(const float *x, const float *w, const float *bias,
                                          float *y, int time, int inner, int out_time, int outputs,
                                          int kernel, int stride, int left, bool reflect) {
    constexpr int frames = 8, panel = 56;
    const int depth = kernel * inner;
    for (int f = 0; f < out_time; f += frames) {
        const int live = std::min(frames, out_time - f);
        for (int c = 0; c < outputs;) {
            const int count = outputs - c >= 8 ? 8 : outputs - c >= 4 ? 4 : 1;
            alignas(64) float acc[8][frames] = {};
            alignas(64) float tile[panel][frames];
            const float *weights = w + size_t(c) * depth;
            for (int k = 0; k < depth; k += panel) {
                const int n = std::min(panel, depth - k);
                for (int t = 0; t < live; ++t) {
                    for (int i = 0; i < n;) {
                        const int tap = (k + i) / inner, first = (k + i) % inner;
                        const auto row = convolution_source<transposed>(f + t, tap, time, stride, left, 1, reflect);
                        const int span = std::min(n - i, inner - first);
                        for (int col = 0; col < span;) {
                            const size_t vl = __riscv_vsetvl_e32m4(span - col);
                            const auto value = row >= 0 && row < time
                                ? __riscv_vle32_v_f32m4(x + row * inner + first + col, vl)
                                : __riscv_vfmv_v_f_f32m4(0.0f, vl);
                            __riscv_vsse32_v_f32m4(&tile[i + col][t], frames * sizeof(float), value, vl);
                            col += vl;
                        }
                        i += span;
                    }
                }
                if (count == 8) { linear_panel<8>(tile, weights + k, acc, depth, n, live); }
                else if (count == 4) { linear_panel<4>(tile, weights + k, acc, depth, n, live); }
                else { linear_panel<1>(tile, weights + k, acc, depth, n, live); }
            }
            for (int t = 0; t < live; ++t) {
                for (int o = 0; o < count; ++o) {
                    y[size_t(f + t) * outputs + c + o] = conv_value<relu>(acc[o][t], affine(bias, c + o, 0.0f));
                }
            }
            c += count;
        }
    }
}
#endif

template<bool transposed, bool relu = false>
void convolution(const float *x, const float *w, const float *bias, float *y,
                 int time, int channels, int out_time, int outputs, int kernel,
                 int stride, int left, int dilation, int groups, bool reflect) {
    const int inner = channels / groups;
    const int per_group = outputs / groups;
#if defined(__riscv_vector)
    if (inner == 1 && per_group == 1) {
        depthwise<transposed, relu>(x, w, bias, y, time, channels, out_time, kernel, stride, left, dilation, reflect);
        return;
    }
    if (__riscv_vlenb() == 16 && groups == 1 && dilation == 1 && inner >= 8 &&
        (time == 32 || time == 64) &&
        (transposed ? kernel == 4 && stride == 2 : (kernel == 3 || kernel == 5) && stride <= 2)) {
        convolution_frames<transposed, relu>(x, w, bias, y, time, inner, out_time, outputs,
                                             kernel, stride, left, reflect);
        return;
    }
    if constexpr (!transposed) {
        if (!relu && groups == 1 && bias && channels == 80 && outputs == 512 && kernel == 7 &&
            stride == 1 && left == 3 && dilation == 1 && !reflect && out_time == time && time >= 6) {
            std::vector<float> padded(size_t(time + 6) * channels);
            std::copy_n(x, size_t(time) * channels, padded.data() + 3 * channels);
            dense_delay(padded.data() + 6 * channels, padded.data(), w, bias, y, time, channels, outputs);
            return;
        }
        if (groups == 1 && !reflect && inner >= 8 && out_time >= 1 && out_time <= 4) {
            int first_channel = 0;
            if (kernel == 3 && stride == 1 && left == 1 && dilation == 1 && time == 4 && out_time == 4) {
                first_channel = conv_four_frames<relu>(x, w, bias, y, inner, outputs);
            }
            conv_short<relu>(x, w, bias, y, time, inner, out_time, outputs, kernel, stride, left,
                             dilation, first_channel);
            return;
        }
    }
#endif
    for (int t = 0; t < out_time; ++t) {
        for (int c = 0; c < outputs; ++c) {
            const int channel = (c / per_group) * inner;
#if defined(__riscv_vector)
            float sum = 0.0f;
#else
            double sum = 0.0;
#endif
            for (int k = 0; k < kernel; ++k) {
                const auto source = convolution_source<transposed>(t, k, time, stride, left, dilation, reflect);
                if (source < 0 || source >= time) { continue; }
                const float *input = x + source * channels + channel;
                const float *weight = w + (size_t(c) * kernel + k) * inner;
#if defined(__riscv_vector)
                sum += inner == 1 ? *input * *weight : dot(input, weight, inner);
#else
                for (int i = 0; i < inner; ++i) {
                    sum += double(input[i]) * weight[i];
                }
#endif
            }
            y[size_t(t) * outputs + c] = conv_value<relu>(sum, affine(bias, c, 0.0f));
        }
    }
}

// The six preceding rows extend the input to a causal seven-tap window.
inline const float *delayed_row(const float *x, const float *history, int row, int channels) {
    return row < 0 ? history + (row + 6) * channels : x + row * channels;
}

#if defined(__riscv_vector)
inline void dense_delay(const float *x, const float *history, const float *w, const float *b,
                        float *y, int rows, int channels, int outputs) {
    // Consecutive taps are one contiguous dot product. Copy the boundary
    // windows once so the four-frame tile shares every filter load.
    std::vector<float> boundary(size_t(12) * channels);
    std::copy_n(history, 6 * channels, boundary.data());
    std::copy_n(x, 6 * channels, boundary.data() + 6 * channels);
    const size_t vl = speech_m2_lanes();
    const size_t width = 7 * channels;
    for (int t = 0; t < rows; t += 4) {
        const int count = std::min(4, rows - t);
        const auto window = [&](int row) {
            return row < 6 ? boundary.data() + row * channels : x + (row - 6) * channels;
        };
        const float *x0 = window(t);
        const float *x1 = count > 1 ? window(t + 1) : x0;
        const float *x2 = count > 2 ? window(t + 2) : x0;
        const float *x3 = count > 3 ? window(t + 3) : x0;
        for (int c = 0; c < outputs; ++c) {
            auto a0 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
            auto a1 = a0, a2 = a0, a3 = a0;
            const float *filter = w + c * width;
            for (size_t i = 0; i < width; i += vl) {
                const size_t n = std::min(vl, width - i);
                const auto k = __riscv_vle32_v_f32m2(filter + i, n);
                a0 = __riscv_vfmacc_vv_f32m2_tu(a0, k, __riscv_vle32_v_f32m2(x0 + i, n), n);
                a1 = __riscv_vfmacc_vv_f32m2_tu(a1, k, __riscv_vle32_v_f32m2(x1 + i, n), n);
                a2 = __riscv_vfmacc_vv_f32m2_tu(a2, k, __riscv_vle32_v_f32m2(x2 + i, n), n);
                a3 = __riscv_vfmacc_vv_f32m2_tu(a3, k, __riscv_vle32_v_f32m2(x3 + i, n), n);
            }
            float *out = y + size_t(t) * outputs + c;
            out[0] = reduce_f32m2(a0, vl) + b[c];
            if (count > 1) { out[outputs] = reduce_f32m2(a1, vl) + b[c]; }
            if (count > 2) { out[2 * outputs] = reduce_f32m2(a2, vl) + b[c]; }
            if (count > 3) { out[3 * outputs] = reduce_f32m2(a3, vl) + b[c]; }
        }
    }
}
#endif

inline void pack_depthwise_delay(const float *w, float *packed, int channels) {
    for (int k = 0; k < 7; ++k) {
        for (int c = 0; c < channels;) {
#if defined(__riscv_vector)
            const size_t vl = __riscv_vsetvl_e32m4(channels - c);
            const auto weights = __riscv_vlse32_v_f32m4(w + size_t(c) * 7 + k, 7 * sizeof(float), vl);
            __riscv_vse32_v_f32m4(packed + size_t(k) * channels + c, weights, vl);
            c += vl;
#else
            packed[size_t(k) * channels + c] = w[size_t(c) * 7 + k];
            ++c;
#endif
        }
    }
}

inline void depthwise_delay_row(const float *x, const float *history, const float *packed, const float *bias,
                                const float *norm_weight, const float *norm_bias, float *out, int t, int channels) {
    const float *window[7];
    for (int k = 0; k < 7; ++k) { window[k] = delayed_row(x, history, t + k - 6, channels); }
    for (int c = 0; c < channels;) {
#if defined(__riscv_vector)
        const size_t vl = __riscv_vsetvl_e32m4(channels - c);
        auto sum = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        for (int k = 0; k < 7; ++k) {
            const auto tap = __riscv_vle32_v_f32m4(packed + size_t(k) * channels + c, vl);
            sum = __riscv_vfmacc_vv_f32m4(sum, tap, __riscv_vle32_v_f32m4(window[k] + c, vl), vl);
        }
        sum = __riscv_vfadd_vv_f32m4(sum, __riscv_vle32_v_f32m4(bias + c, vl), vl);
        __riscv_vse32_v_f32m4(out + c, sum, vl);
        c += vl;
#else
        double sum = 0.0;
        for (int k = 0; k < 7; ++k) { sum += double(packed[size_t(k) * channels + c]) * window[k][c]; }
        out[c] = float(sum + bias[c]);
        ++c;
#endif
    }
    normalize<false>(out, norm_weight, norm_bias, out, 1, channels, 1e-6f);
}

inline void convolution_delay(const float *x, const float *history, const float *w, const float *bias,
                              const float *norm_weight, const float *norm_bias, float *y,
                              int rows, int channels, int outputs, int groups) {
    if (groups == channels && channels == outputs) {
        std::vector<float> packed(size_t(7) * channels);
        pack_depthwise_delay(w, packed.data(), channels);
        for (int t = 0; t < rows; ++t) {
            depthwise_delay_row(x, history, packed.data(), bias, norm_weight, norm_bias,
                                y + size_t(t) * outputs, t, channels);
        }
        return;
    }
#if defined(__riscv_vector)
    dense_delay(x, history, w, bias, y, rows, channels, outputs);
#else
    for (int t = 0; t < rows; ++t) {
        float *out = y + size_t(t) * outputs;
        const float *window[7];
        for (int k = 0; k < 7; ++k) { window[k] = delayed_row(x, history, t + k - 6, channels); }
        for (int c = 0; c < outputs; ++c) {
            double sum = 0.0;
            for (int k = 0; k < 7; ++k) {
                const float *tap = w + (size_t(c) * 7 + k) * channels;
                for (int i = 0; i < channels; ++i) { sum += double(tap[i]) * window[k][i]; }
            }
            out[c] = float(sum + bias[c]);
        }
    }
#endif
    normalize<false>(y, norm_weight, norm_bias, y, rows, outputs, 1e-6f);
}

inline void convnext_delay(const float *value, const float *residual, const float *history,
                           const float *gamma, const float *mask, float *y, int rows, int channels) {
    for (int t = 0; t < rows; ++t) {
        const float *skip = delayed_row(residual, history, t - 3, channels);
        const float *row = value + size_t(t) * channels;
        float *out = y + size_t(t) * channels;
#if defined(__riscv_vector)
        for (int c = 0; c < channels;) {
            const size_t vl = __riscv_vsetvl_e32m4(channels - c);
            auto v = __riscv_vfmul_vv_f32m4(__riscv_vle32_v_f32m4(row + c, vl),
                                           __riscv_vle32_v_f32m4(gamma + c, vl), vl);
            v = __riscv_vfadd_vv_f32m4(v, __riscv_vle32_v_f32m4(skip + c, vl), vl);
            __riscv_vse32_v_f32m4(out + c, __riscv_vfmul_vf_f32m4(v, mask[t], vl), vl);
            c += vl;
        }
#else
        for (int c = 0; c < channels; ++c) { out[c] = (row[c] * gamma[c] + skip[c]) * mask[t]; }
#endif
    }
}
