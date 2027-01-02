// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

inline float speech_half_to_float(uint16_t value) {
    const uint32_t magnitude = value & 0x7fff;
    const uint32_t sign = uint32_t(value & 0x8000) << 16;
    if (magnitude < 0x0400) {
        const float subnormal = float(magnitude) * 0x1p-24f;
        return sign ? -subnormal : subnormal;
    }
    const uint32_t bits = sign | ((magnitude << 13) + (magnitude >= 0x7c00 ? 0x70000000 : 0x38000000));
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

#if defined(__riscv_vector)
#if defined(__riscv_zvfh)
inline vfloat16m1_t conv_w16_load(const uint16_t *p, size_t vl) {
    return __riscv_vreinterpret_v_u16m1_f16m1(__riscv_vle16_v_u16m1(p, vl));
}

inline vfloat32m2_t conv_w16_macc(vfloat32m2_t sum, vfloat16m1_t x, vfloat16m1_t w, size_t vl) {
    return __riscv_vfwmacc_vv_f32m2_tu(sum, x, w, vl);
}
#endif

template<class Input, int Frames, int Outputs, bool Relu>
[[gnu::noinline]] void conv_w16_tile(const Input *const *samples, const int *taps,
                                    const uint16_t *weight, const float *bias, float *y,
                                    int inner, int channels, int kernel, int active, int count) {
    const size_t lanes = __riscv_vsetvlmax_e32m2();
    for (int o = 0; o < count; o += Outputs) {
        auto a = __riscv_vfmv_v_f_f32m2(0.0f, lanes);
        auto b = a, c = a, d = a;
        for (int k = 0; k < active; ++k) {
            const uint16_t *w = weight + (size_t(o) * kernel + taps[k]) * inner;
            const Input *const *x = samples + k * Frames;
            for (int i = 0; i < inner; i += lanes) {
                const size_t vl = std::min(lanes, size_t(inner - i));
                const auto load_x = [vl](const Input *p) {
#if defined(__riscv_zvfh)
                    if constexpr (sizeof(Input) == 2) {
                        return conv_w16_load(p, vl);
                    } else
#endif
                    {
                        return __riscv_vle32_v_f32m2(p, vl);
                    }
                };
                const auto load_weight = [vl](const uint16_t *p) {
#if defined(__riscv_zvfh)
                    if constexpr (sizeof(Input) == 2) {
                        return conv_w16_load(p, vl);
                    } else
#endif
                    {
                        auto v = __riscv_vzext_vf2_u32m2(__riscv_vle16_v_u16m1(p, vl), vl);
                        const auto sign = __riscv_vsll_vx_u32m2(__riscv_vand_vx_u32m2(v, 0x8000, vl), 16, vl);
                        v = __riscv_vand_vx_u32m2(v, 0x7fff, vl);
                        const auto subnormal = __riscv_vmsltu_vx_u32m2_b16(v, 0x400, vl);
                        const auto special = __riscv_vmsgeu_vx_u32m2_b16(v, 0x7c00, vl);
                        const auto offset = __riscv_vmerge_vxm_u32m2(
                            __riscv_vmv_v_x_u32m2(0x38000000, vl), 0x70000000, special, vl);
                        const auto denorm = __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(v, vl), 0x1p-24f, vl);
                        auto bits = __riscv_vadd_vv_u32m2(__riscv_vsll_vx_u32m2(v, 13, vl), offset, vl);
                        bits = __riscv_vmerge_vvm_u32m2(bits, __riscv_vreinterpret_v_f32m2_u32m2(denorm), subnormal, vl);
                        return __riscv_vreinterpret_v_u32m2_f32m2(__riscv_vor_vv_u32m2(bits, sign, vl));
                    }
                };
                const auto macc = [vl](vfloat32m2_t sum, auto input, auto filter) {
#if defined(__riscv_zvfh)
                    if constexpr (sizeof(Input) == 2) {
                        return conv_w16_macc(sum, input, filter, vl);
                    } else
#endif
                    {
                        return __riscv_vfmacc_vv_f32m2_tu(sum, input, filter, vl);
                    }
                };
                const auto w0 = load_weight(w + i);
                const auto x0 = load_x(x[0] + i);
                a = macc(a, x0, w0);
                if constexpr (Frames >= 2) {
                    b = macc(b, load_x(x[1] + i), w0);
                }
                if constexpr (Frames == 4) {
                    c = macc(c, load_x(x[2] + i), w0);
                    d = macc(d, load_x(x[3] + i), w0);
                }
                if constexpr (Outputs == 2) {
                    const auto w1 = load_weight(w + size_t(kernel) * inner + i);
                    c = macc(c, x0, w1);
                    if constexpr (Frames == 2) {
                        d = macc(d, load_x(x[1] + i), w1);
                    }
                }
            }
        }
        const auto finish = [lanes](vfloat32m2_t accum, float shift) {
            const float value = reduce_f32m2(accum, lanes) + shift;
            return Relu ? std::max(0.0f, value) : value;
        };
        const float b0 = affine(bias, o, 0.0f);
        y[o] = finish(a, b0);
        if constexpr (Frames >= 2) { y[channels + o] = finish(b, b0); }
        if constexpr (Frames == 4) {
            y[2 * channels + o] = finish(c, b0);
            y[3 * channels + o] = finish(d, b0);
        }
        if constexpr (Outputs == 2) {
            const float b1 = affine(bias, o + 1, 0.0f);
            y[o + 1] = finish(c, b1);
            if constexpr (Frames == 2) { y[channels + o + 1] = finish(d, b1); }
        }
    }
}

template<class Input, int Frames, bool Relu>
inline void conv_w16_frames(const Input *x, const uint16_t *w, const float *bias, float *y,
                            int t, int time, int inner, int outputs, int kernel, int stride,
                            int left, int dilation, bool reflect) {
    const Input *sample_stack[Frames * 8];
    int tap_stack[8];
    std::vector<const Input *> sample_overflow;
    std::vector<int> tap_overflow;
    auto *samples = sample_stack;
    auto *taps = tap_stack;
    if (kernel > 8) {
        sample_overflow.resize(size_t(kernel) * Frames);
        tap_overflow.resize(kernel);
        samples = sample_overflow.data();
        taps = tap_overflow.data();
    }
    const Input *zero = x + size_t(time) * inner;
    int active = 0;
    for (int k = 0; k < kernel; ++k) {
        bool any = false;
        for (int frame = 0; frame < Frames; ++frame) {
            const auto row = convolution_source<false>(t + frame, k, time, stride, left, dilation, reflect);
            const bool valid = row >= 0 && row < time;
            samples[active * Frames + frame] = valid ? x + size_t(row) * inner : zero;
            any |= valid;
        }
        if (any) { taps[active++] = k; }
    }
    if constexpr (Frames <= 2) {
        const int pairs = outputs & ~1;
        conv_w16_tile<Input, Frames, 2, Relu>(samples, taps, w, bias, y, inner, outputs, kernel, active, pairs);
        if (pairs == outputs) { return; }
        conv_w16_tile<Input, Frames, 1, Relu>(samples, taps, w + size_t(pairs) * kernel * inner,
                                             bias ? bias + pairs : nullptr, y + pairs,
                                             inner, outputs, kernel, active, 1);
    } else {
        conv_w16_tile<Input, Frames, 1, Relu>(samples, taps, w, bias, y, inner, outputs, kernel, active, outputs);
    }
}

template<class Input, bool Relu>
inline void conv_w16_rvv(const Input *x, const uint16_t *w, const float *bias, float *y,
                        int time, int inner, int frames, int outputs, int kernel, int stride,
                        int left, int dilation, bool reflect) {
    int t = 0;
    for (; t + 4 <= frames; t += 4) {
        conv_w16_frames<Input, 4, Relu>(x, w, bias, y + size_t(t) * outputs, t, time, inner,
                                        outputs, kernel, stride, left, dilation, reflect);
    }
    if (t + 2 <= frames) {
        conv_w16_frames<Input, 2, Relu>(x, w, bias, y + size_t(t) * outputs, t, time, inner,
                                        outputs, kernel, stride, left, dilation, reflect);
        t += 2;
    }
    if (t < frames) {
        conv_w16_frames<Input, 1, Relu>(x, w, bias, y + size_t(t) * outputs, t, time, inner,
                                        outputs, kernel, stride, left, dilation, reflect);
    }
}
#endif

template<bool Relu>
inline void convolution_w16(const float *x, const uint16_t *w, const float *bias, float *y,
                            int time, int input_channels, int frames, int outputs, int kernel,
                            int stride, int left, int dilation, int groups, bool reflect) {
#if defined(__riscv_vector)
    if (groups == 1) {
        const size_t elements = size_t(time) * input_channels;
        const size_t count = elements + input_channels;
#if defined(__riscv_zvfh)
        alignas(64) uint16_t half_stack[1024];
        std::vector<uint16_t> half_overflow;
        auto *half = half_stack;
        if (count > std::size(half_stack)) {
            half_overflow.resize(count);
            half = half_overflow.data();
        }
        bool fits = true;
        for (size_t i = 0; i < elements;) {
            const size_t vl = __riscv_vsetvl_e32m2(elements - i);
            const auto f = __riscv_vle32_v_f32m2(x + i, vl);
            const auto too_large = __riscv_vmfgt_vf_f32m2_b16(__riscv_vfabs_v_f32m2(f, vl), 65504.0f, vl);
            fits &= __riscv_vfirst_m_b16(too_large, vl) < 0;
            const auto h = __riscv_vfncvt_f_f_w_f16m1(f, vl);
            __riscv_vse16_v_u16m1(half + i, __riscv_vreinterpret_v_f16m1_u16m1(h), vl);
            i += vl;
        }
        if (fits) {
            std::fill(half + elements, half + count, uint16_t(0));
            conv_w16_rvv<uint16_t, Relu>(half, w, bias, y, time, input_channels, frames, outputs,
                                         kernel, stride, left, dilation, reflect);
            return;
        }
#endif
        alignas(64) float float_stack[1024];
        std::vector<float> float_overflow;
        auto *padded = float_stack;
        if (count > std::size(float_stack)) {
            float_overflow.resize(count);
            padded = float_overflow.data();
        }
        std::copy_n(x, elements, padded);
        std::fill(padded + elements, padded + count, 0.0f);
        conv_w16_rvv<float, Relu>(padded, w, bias, y, time, input_channels, frames, outputs,
                                  kernel, stride, left, dilation, reflect);
        return;
    }
#endif
    const int inner = input_channels / groups;
    for (int t = 0; t < frames; ++t) {
        for (int o = 0; o < outputs; ++o) {
            const int group = o / (outputs / groups);
            float value = affine(bias, o, 0.0f);
            for (int k = 0; k < kernel; ++k) {
                const auto row = convolution_source<false>(t, k, time, stride, left, dilation, reflect);
                if (row < 0 || row >= time) { continue; }
                const float *sample = x + size_t(row) * input_channels + group * inner;
                const uint16_t *filter = w + (size_t(o) * kernel + k) * inner;
                for (int i = 0; i < inner; ++i) {
                    value += sample[i] * speech_half_to_float(filter[i]);
                }
            }
            y[size_t(t) * outputs + o] = Relu ? std::max(0.0f, value) : value;
        }
    }
}
