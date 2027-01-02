// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

template<bool transposed>
int64_t convolution_source(int t, int k, int time, int stride, int left, int dilation, bool reflect) {
    if constexpr (transposed) {
        const auto source = int64_t(t) + left - int64_t(k) * dilation;
        return source < 0 || source % stride != 0 ? -1 : source / stride;
    } else {
        auto source = int64_t(t) * stride - left + int64_t(k) * dilation;
        if (reflect && source < 0) { source = -source; }
        if (reflect && source >= time) { source = 2 * int64_t(time - 1) - source; }
        return source;
    }
}

template<bool relu, typename Sum>
inline float conv_value(Sum sum, float bias) {
    const float value = static_cast<float>(sum + bias);
    if constexpr (relu) { return std::max(value, 0.0f); }
    return value;
}

#if defined(__riscv_vector)
// Each staged row and each packed filter tap occupy one cache line.
template<bool has_bias, bool relu, bool full_vl>
[[gnu::noinline]] void depthwise_sanm_core_m1(const float *__restrict__ x, const float *__restrict__ w,
                                             const float *__restrict__ bias, float *__restrict__ y,
                                             int count, size_t vl_tail) {
    if constexpr (full_vl) {
        asm volatile("vsetivli zero, 4, e32, m1, ta, ma" ::: "memory");
    } else {
        asm volatile("vsetvli zero, %0, e32, m1, ta, ma" :: "r"(vl_tail) : "memory");
    }
    const float *next_x = x;
    const float *next_w = w;
    float *next_y = y;
    int remaining = count;
    // Keep taps in v0-v10 and pending outputs in v11-v20. Rotating the
    // operand names lets each register be reused as soon as its output is stored.
#define FTT_SANM_TAP(W) "vle32.v " #W ", (%[w])\n\taddi %[w], %[w], 64\n\t"
#define FTT_SANM_ROW "vle32.v v21, (%[x])\n\taddi %[x], %[x], 64\n\t"
#define FTT_SANM_FMA(A, W) "vfmacc.vv " #A ", v21, " #W "\n\t"
#define FTT_SANM_MUL(A) "vfmul.vv " #A ", v21, v0\n\t"
#define FTT_SANM_STEP(A, B, C, D, E, F, G, H, I, J) \
    FTT_SANM_ROW FTT_SANM_FMA(A, v10) \
    ".if %[has_bias]\n\tvfadd.vv " #A ", " #A ", v22\n\t.endif\n\t" \
    ".if %[relu]\n\tvfmax.vv " #A ", " #A ", v23\n\t.endif\n\t" \
    "vse32.v " #A ", (%[y])\n\taddi %[y], %[y], 64\n\t" \
    FTT_SANM_FMA(B, v9) FTT_SANM_FMA(C, v8) FTT_SANM_FMA(D, v7) \
    FTT_SANM_FMA(E, v6) FTT_SANM_FMA(F, v5) FTT_SANM_FMA(G, v4) \
    FTT_SANM_FMA(H, v3) FTT_SANM_FMA(I, v2) FTT_SANM_FMA(J, v1) FTT_SANM_MUL(A)
#define FTT_SANM_TAIL "addi %[n], %[n], -1\n\tbeqz %[n], 3f\n\t"
    asm volatile(
        FTT_SANM_TAP(v0) FTT_SANM_TAP(v1) FTT_SANM_TAP(v2) FTT_SANM_TAP(v3)
        FTT_SANM_TAP(v4) FTT_SANM_TAP(v5) FTT_SANM_TAP(v6) FTT_SANM_TAP(v7)
        FTT_SANM_TAP(v8) FTT_SANM_TAP(v9) FTT_SANM_TAP(v10)
        ".if %[has_bias]\n\tvle32.v v22, (%[bias])\n\t.endif\n\t"
        ".if %[relu]\n\tvmv.v.i v23, 0\n\t.endif\n\t"
        FTT_SANM_ROW FTT_SANM_MUL(v11)
        FTT_SANM_ROW FTT_SANM_FMA(v11, v1) FTT_SANM_MUL(v12)
        FTT_SANM_ROW FTT_SANM_FMA(v11, v2) FTT_SANM_FMA(v12, v1) FTT_SANM_MUL(v13)
        FTT_SANM_ROW FTT_SANM_FMA(v11, v3) FTT_SANM_FMA(v12, v2) FTT_SANM_FMA(v13, v1)
        FTT_SANM_MUL(v14)
        FTT_SANM_ROW FTT_SANM_FMA(v11, v4) FTT_SANM_FMA(v12, v3) FTT_SANM_FMA(v13, v2)
        FTT_SANM_FMA(v14, v1) FTT_SANM_MUL(v15)
        FTT_SANM_ROW FTT_SANM_FMA(v11, v5) FTT_SANM_FMA(v12, v4) FTT_SANM_FMA(v13, v3)
        FTT_SANM_FMA(v14, v2) FTT_SANM_FMA(v15, v1) FTT_SANM_MUL(v16)
        FTT_SANM_ROW FTT_SANM_FMA(v11, v6) FTT_SANM_FMA(v12, v5) FTT_SANM_FMA(v13, v4)
        FTT_SANM_FMA(v14, v3) FTT_SANM_FMA(v15, v2) FTT_SANM_FMA(v16, v1) FTT_SANM_MUL(v17)
        FTT_SANM_ROW FTT_SANM_FMA(v11, v7) FTT_SANM_FMA(v12, v6) FTT_SANM_FMA(v13, v5)
        FTT_SANM_FMA(v14, v4) FTT_SANM_FMA(v15, v3) FTT_SANM_FMA(v16, v2) FTT_SANM_FMA(v17, v1)
        FTT_SANM_MUL(v18)
        FTT_SANM_ROW FTT_SANM_FMA(v11, v8) FTT_SANM_FMA(v12, v7) FTT_SANM_FMA(v13, v6)
        FTT_SANM_FMA(v14, v5) FTT_SANM_FMA(v15, v4) FTT_SANM_FMA(v16, v3) FTT_SANM_FMA(v17, v2)
        FTT_SANM_FMA(v18, v1) FTT_SANM_MUL(v19)
        FTT_SANM_ROW FTT_SANM_FMA(v11, v9) FTT_SANM_FMA(v12, v8) FTT_SANM_FMA(v13, v7)
        FTT_SANM_FMA(v14, v6) FTT_SANM_FMA(v15, v5) FTT_SANM_FMA(v16, v4) FTT_SANM_FMA(v17, v3)
        FTT_SANM_FMA(v18, v2) FTT_SANM_FMA(v19, v1) FTT_SANM_MUL(v20)
        "li t0, 10\n\tblt %[n], t0, 2f\n\t1:\n\t"
        FTT_SANM_STEP(v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
        FTT_SANM_STEP(v12, v13, v14, v15, v16, v17, v18, v19, v20, v11)
        FTT_SANM_STEP(v13, v14, v15, v16, v17, v18, v19, v20, v11, v12)
        FTT_SANM_STEP(v14, v15, v16, v17, v18, v19, v20, v11, v12, v13)
        FTT_SANM_STEP(v15, v16, v17, v18, v19, v20, v11, v12, v13, v14)
        FTT_SANM_STEP(v16, v17, v18, v19, v20, v11, v12, v13, v14, v15)
        FTT_SANM_STEP(v17, v18, v19, v20, v11, v12, v13, v14, v15, v16)
        FTT_SANM_STEP(v18, v19, v20, v11, v12, v13, v14, v15, v16, v17)
        FTT_SANM_STEP(v19, v20, v11, v12, v13, v14, v15, v16, v17, v18)
        FTT_SANM_STEP(v20, v11, v12, v13, v14, v15, v16, v17, v18, v19)
        "addi %[n], %[n], -10\n\tbge %[n], t0, 1b\n\t2:\n\tbeqz %[n], 3f\n\t"
        FTT_SANM_STEP(v11, v12, v13, v14, v15, v16, v17, v18, v19, v20) FTT_SANM_TAIL
        FTT_SANM_STEP(v12, v13, v14, v15, v16, v17, v18, v19, v20, v11) FTT_SANM_TAIL
        FTT_SANM_STEP(v13, v14, v15, v16, v17, v18, v19, v20, v11, v12) FTT_SANM_TAIL
        FTT_SANM_STEP(v14, v15, v16, v17, v18, v19, v20, v11, v12, v13) FTT_SANM_TAIL
        FTT_SANM_STEP(v15, v16, v17, v18, v19, v20, v11, v12, v13, v14) FTT_SANM_TAIL
        FTT_SANM_STEP(v16, v17, v18, v19, v20, v11, v12, v13, v14, v15) FTT_SANM_TAIL
        FTT_SANM_STEP(v17, v18, v19, v20, v11, v12, v13, v14, v15, v16) FTT_SANM_TAIL
        FTT_SANM_STEP(v18, v19, v20, v11, v12, v13, v14, v15, v16, v17) FTT_SANM_TAIL
        FTT_SANM_STEP(v19, v20, v11, v12, v13, v14, v15, v16, v17, v18) FTT_SANM_TAIL
        "3:"
        : [x] "+&r"(next_x), [w] "+&r"(next_w), [y] "+&r"(next_y), [n] "+&r"(remaining)
        : [bias] "r"(bias), [has_bias] "i"(has_bias), [relu] "i"(relu)
        : "memory", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
          "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
#undef FTT_SANM_TAIL
#undef FTT_SANM_STEP
#undef FTT_SANM_MUL
#undef FTT_SANM_FMA
#undef FTT_SANM_ROW
#undef FTT_SANM_TAP
}

template<bool has_bias, bool relu>
[[gnu::noinline]] void depthwise_sanm(const float *x, const float *w, const float *bias, float *y,
                                     int time, int channels) {
    constexpr int tb = 48, strip = 16, cblock = 512, taps = 11, pad = 5;
    alignas(64) float packed[cblock / strip][taps][strip];
    alignas(64) float xstrip[tb + taps - 1][strip], ystrip[tb][strip];
    for (int c0 = 0; c0 < channels; c0 += cblock) {
        const int live = std::min(cblock, channels - c0);
        for (int c = 0; c < live; c += strip) {
            const size_t vl = std::min(strip, live - c);
            for (int k = 0; k < taps; ++k) {
                const auto weights = __riscv_vlse32_v_f32m4(w + size_t(c0 + c) * taps + k,
                                                            taps * sizeof(float), vl);
                __riscv_vse32_v_f32m4(packed[c / strip][k], weights, vl);
            }
        }
        for (int t0 = 0; t0 < time; t0 += tb) {
            const int count = std::min(tb, time - t0);
            for (int c = 0; c < live; c += strip) {
                const int width = std::min(strip, live - c);
                const int channel = c0 + c;
                const auto zero = __riscv_vfmv_v_f_f32m4(0, width);
                for (int r = 0; r < count + taps - 1; ++r) {
                    const int t = t0 + r - pad;
                    auto row = zero;
                    if (t >= 0 && t < time) {
                        if (t + 6 < time) { __builtin_prefetch(x + size_t(t + 6) * channels + channel, 0, 1); }
                        row = __riscv_vle32_v_f32m4(x + size_t(t) * channels + channel, width);
                    }
                    __riscv_vse32_v_f32m4(xstrip[r], row, width);
                }
                for (int q = 0; q < width; q += 4) {
                    const float *b = has_bias ? bias + channel + q : nullptr;
                    const auto *wq = &packed[c / strip][0][q];
                    if (width - q >= 4) {
                        depthwise_sanm_core_m1<has_bias, relu, true>(&xstrip[0][q], wq, b, &ystrip[0][q], count, 4);
                    } else {
                        depthwise_sanm_core_m1<has_bias, relu, false>(&xstrip[0][q], wq, b, &ystrip[0][q], count, width - q);
                    }
                }
                for (int r = 0; r < count; ++r) {
                    const auto out = __riscv_vle32_v_f32m4(ystrip[r], width);
                    __riscv_vse32_v_f32m4(y + size_t(t0 + r) * channels + channel, out, width);
                }
            }
        }
    }
}

template<bool transposed, bool relu = false>
void depthwise(const float *x, const float *w, const float *bias, float *y,
               int time, int channels, int out_time, int kernel, int stride, int left,
               int dilation, bool reflect) {
    if constexpr (!transposed) {
        if (__riscv_vlenb() == 16 && kernel == 11 && left == 5 && stride == 1 &&
            dilation == 1 && !reflect && time >= 1 && out_time == time) {
            const auto bytes = size_t(time) * channels * sizeof(float);
            const auto a = reinterpret_cast<uintptr_t>(x), b = reinterpret_cast<uintptr_t>(y);
            if ((a < b ? b - a : a - b) >= bytes) {
                if (bias) { depthwise_sanm<true, relu>(x, w, bias, y, time, channels); }
                else { depthwise_sanm<false, relu>(x, w, nullptr, y, time, channels); }
                return;
            }
        }
    }
    for (int t = 0; t < out_time; ++t) {
        for (int c = 0; c < channels;) {
            const size_t vl = __riscv_vsetvl_e32m4(channels - c);
            auto sum = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            for (int k = 0; k < kernel; ++k) {
                const auto source = convolution_source<transposed>(t, k, time, stride, left, dilation, reflect);
                if (source < 0 || source >= time) { continue; }
                const auto signal = __riscv_vle32_v_f32m4(x + source * channels + c, vl);
                const auto filter = __riscv_vlse32_v_f32m4(w + size_t(c) * kernel + k, kernel * sizeof(float), vl);
                sum = __riscv_vfmacc_vv_f32m4(sum, signal, filter, vl);
            }
            if (bias) {
                sum = __riscv_vfadd_vv_f32m4(sum, __riscv_vle32_v_f32m4(bias + c, vl), vl);
            }
            if constexpr (relu) { sum = __riscv_vfmax_vf_f32m4(sum, 0.0f, vl); }
            __riscv_vse32_v_f32m4(y + size_t(t) * channels + c, sum, vl);
            c += vl;
        }
    }
}

// Returns the first channel that still needs the general path.
template<bool relu>
[[gnu::noinline]] int conv_four_frames(const float *__restrict__ x, const float *__restrict__ w,
                                       const float *bias, float *__restrict__ y, size_t inner, int outputs) {
    const size_t vl = speech_m2_lanes();
    const size_t bulk = inner / vl * vl;
    int c = 0;
    for (; c + 1 < outputs; c += 2) {
        const float *wa = w + size_t(c) * 3 * inner;
        const float *wb = wa + 3 * inner;
        double a[4] = {}, b[4] = {};
        // Short FP32 partial sums limit rounding error when the three taps cancel.
        for (size_t base = 0; base < bulk; base += 4 * vl) {
            const size_t end = std::min(base + 4 * vl, bulk);
            // Rematerialize zero for each block so it does not occupy an RVV register across the tap loop.
            float zero = 0.0f;
            asm volatile("" : "+f"(zero));
            auto a0 = __riscv_vfmv_v_f_f32m2(zero, vl);
            auto a1 = a0, a2 = a0, a3 = a0;
            auto b0 = a0, b1 = a0, b2 = a0, b3 = a0;
            for (size_t i = base; i < end; i += vl) {
                const auto x0 = __riscv_vle32_v_f32m2(x + i, vl);
                const auto x1 = __riscv_vle32_v_f32m2(x + inner + i, vl);
                const auto x2 = __riscv_vle32_v_f32m2(x + 2 * inner + i, vl);
                const auto x3 = __riscv_vle32_v_f32m2(x + 3 * inner + i, vl);
                // Tap 0 skips frame 0, and tap 2 skips frame 3.
                const auto wa0 = __riscv_vle32_v_f32m2(wa + i, vl);
                const auto wb0 = __riscv_vle32_v_f32m2(wb + i, vl);
                a1 = __riscv_vfmacc_vv_f32m2(a1, wa0, x0, vl);
                a2 = __riscv_vfmacc_vv_f32m2(a2, wa0, x1, vl);
                a3 = __riscv_vfmacc_vv_f32m2(a3, wa0, x2, vl);
                b1 = __riscv_vfmacc_vv_f32m2(b1, wb0, x0, vl);
                b2 = __riscv_vfmacc_vv_f32m2(b2, wb0, x1, vl);
                b3 = __riscv_vfmacc_vv_f32m2(b3, wb0, x2, vl);

                const auto wa1 = __riscv_vle32_v_f32m2(wa + inner + i, vl);
                const auto wb1 = __riscv_vle32_v_f32m2(wb + inner + i, vl);
                a0 = __riscv_vfmacc_vv_f32m2(a0, wa1, x0, vl);
                a1 = __riscv_vfmacc_vv_f32m2(a1, wa1, x1, vl);
                a2 = __riscv_vfmacc_vv_f32m2(a2, wa1, x2, vl);
                a3 = __riscv_vfmacc_vv_f32m2(a3, wa1, x3, vl);
                b0 = __riscv_vfmacc_vv_f32m2(b0, wb1, x0, vl);
                b1 = __riscv_vfmacc_vv_f32m2(b1, wb1, x1, vl);
                b2 = __riscv_vfmacc_vv_f32m2(b2, wb1, x2, vl);
                b3 = __riscv_vfmacc_vv_f32m2(b3, wb1, x3, vl);

                const auto wa2 = __riscv_vle32_v_f32m2(wa + 2 * inner + i, vl);
                const auto wb2 = __riscv_vle32_v_f32m2(wb + 2 * inner + i, vl);
                a0 = __riscv_vfmacc_vv_f32m2(a0, wa2, x1, vl);
                a1 = __riscv_vfmacc_vv_f32m2(a1, wa2, x2, vl);
                a2 = __riscv_vfmacc_vv_f32m2(a2, wa2, x3, vl);
                b0 = __riscv_vfmacc_vv_f32m2(b0, wb2, x1, vl);
                b1 = __riscv_vfmacc_vv_f32m2(b1, wb2, x2, vl);
                b2 = __riscv_vfmacc_vv_f32m2(b2, wb2, x3, vl);
            }
            a[0] += reduce_f32m2(a0, vl);
            a[1] += reduce_f32m2(a1, vl);
            a[2] += reduce_f32m2(a2, vl);
            a[3] += reduce_f32m2(a3, vl);
            b[0] += reduce_f32m2(b0, vl);
            b[1] += reduce_f32m2(b1, vl);
            b[2] += reduce_f32m2(b2, vl);
            b[3] += reduce_f32m2(b3, vl);
        }
        for (size_t i = bulk; i < inner; ++i) {
            const float x0 = x[i], x1 = x[inner + i], x2 = x[2 * inner + i], x3 = x[3 * inner + i];
            for (int row = 0; row < 2; ++row) {
                const float *wc = (row == 0 ? wa : wb) + i;
                double *sum = row == 0 ? a : b;
                const double w0 = wc[0], w1 = wc[inner], w2 = wc[2 * inner];
                sum[0] += w1 * x0 + w2 * x1;
                sum[1] += w0 * x0 + w1 * x1 + w2 * x2;
                sum[2] += w0 * x1 + w1 * x2 + w2 * x3;
                sum[3] += w0 * x2 + w1 * x3;
            }
        }
        for (size_t t = 0; t < 4; ++t) {
            y[t * outputs + c] = conv_value<relu>(a[t], affine(bias, c, 0.0f));
            y[t * outputs + c + 1] = conv_value<relu>(b[t], affine(bias, c + 1, 0.0f));
        }
    }
    return c;
}

template<bool relu>
void conv_short(const float *x, const float *w, const float *bias, float *y, int time,
                size_t inner, int out_time, int outputs, int kernel, int stride, int left,
                int dilation, int first_channel) {
    const size_t vl = speech_m2_lanes();
    for (int c = first_channel; c < outputs; ++c) {
        auto a0 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        auto a1 = a0, a2 = a0, a3 = a0;
        for (int k = 0; k < kernel; ++k) {
            const auto base = int64_t(k) * dilation - left;
            const float *input[4] = {};
            for (int t = 0; t < out_time; ++t) {
                const auto s = base + int64_t(t) * stride;
                if (s >= 0 && s < time) { input[t] = x + s * inner; }
            }
            if (!input[0] && !input[1] && !input[2] && !input[3]) { continue; }
            const float *filter = w + (size_t(c) * kernel + k) * inner;
            for (size_t i = 0; i < inner; i += vl) {
                const size_t count = std::min(vl, inner - i);
                const auto weight = __riscv_vle32_v_f32m2(filter + i, count);
                if (input[0]) {
                    a0 = __riscv_vfmacc_vv_f32m2_tu(a0, weight, __riscv_vle32_v_f32m2(input[0] + i, count), count);
                }
                if (input[1]) {
                    a1 = __riscv_vfmacc_vv_f32m2_tu(a1, weight, __riscv_vle32_v_f32m2(input[1] + i, count), count);
                }
                if (input[2]) {
                    a2 = __riscv_vfmacc_vv_f32m2_tu(a2, weight, __riscv_vle32_v_f32m2(input[2] + i, count), count);
                }
                if (input[3]) {
                    a3 = __riscv_vfmacc_vv_f32m2_tu(a3, weight, __riscv_vle32_v_f32m2(input[3] + i, count), count);
                }
            }
        }
        const float offset = affine(bias, c, 0.0f);
        y[c] = conv_value<relu>(reduce_f32m2(a0, vl), offset);
        if (out_time > 1) { y[size_t(outputs) + c] = conv_value<relu>(reduce_f32m2(a1, vl), offset); }
        if (out_time > 2) { y[size_t(2) * outputs + c] = conv_value<relu>(reduce_f32m2(a2, vl), offset); }
        if (out_time > 3) { y[size_t(3) * outputs + c] = conv_value<relu>(reduce_f32m2(a3, vl), offset); }
    }
}
#endif
