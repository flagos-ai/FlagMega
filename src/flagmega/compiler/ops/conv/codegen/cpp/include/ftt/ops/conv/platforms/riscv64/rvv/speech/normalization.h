// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#if defined(__riscv_vector)
inline float sum_m4(vfloat32m4_t value, size_t vl) {
    return __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredusum_vs_f32m4_f32m1(value, __riscv_vfmv_v_f_f32m1(0.0f, 1), vl));
}

template<bool add = false>
inline void layer_norm_row(const float *x, const float *w, const float *b, float *y,
                           size_t width, float epsilon, const float *rhs = nullptr,
                           float *residual = nullptr) {
    const size_t lanes = __riscv_vsetvl_e32m4(width);
    const auto values = [&](size_t i, size_t vl) {
        const auto lhs = __riscv_vle32_v_f32m4(x + i, vl);
        if constexpr (add) {
            return __riscv_vfadd_vv_f32m4(lhs, __riscv_vle32_v_f32m4(rhs + i, vl), vl);
        }
        return lhs;
    };
    // Shift the moments by the first element to keep large common offsets out.
    const float origin = x[0] + (add ? rhs[0] : 0.0f);
    auto sum = __riscv_vfmv_v_f_f32m4(0.0f, lanes);
    auto squares = sum;
    for (size_t i = 0; i < width; i += lanes) {
        const size_t vl = __riscv_vsetvl_e32m4(width - i);
        const auto value = values(i, vl);
        if constexpr (add) {
            if (residual) { __riscv_vse32_v_f32m4(residual + i, value, vl); }
        }
        const auto delta = __riscv_vfsub_vf_f32m4(value, origin, vl);
        sum = __riscv_vfadd_vv_f32m4_tu(sum, sum, delta, vl);
        squares = __riscv_vfmacc_vv_f32m4_tu(squares, delta, delta, vl);
    }
    const float mean = sum_m4(sum, lanes) / width;
    const float second = sum_m4(squares, lanes) / width;
    float variance = std::fma(-mean, mean, second);
    if (!(variance >= 0.0625f * second) || !std::isfinite(variance)) {
        squares = __riscv_vfmv_v_f_f32m4(0.0f, lanes);
        for (size_t i = 0; i < width; i += lanes) {
            const size_t vl = __riscv_vsetvl_e32m4(width - i);
            const auto shifted = __riscv_vfsub_vf_f32m4(values(i, vl), origin, vl);
            const auto delta = __riscv_vfsub_vf_f32m4(shifted, mean, vl);
            squares = __riscv_vfmacc_vv_f32m4_tu(squares, delta, delta, vl);
        }
        variance = sum_m4(squares, lanes) / width;
    }
    const float rstd = 1.0f / std::sqrt(variance + epsilon);
    for (size_t i = 0; i < width; i += lanes) {
        const size_t vl = __riscv_vsetvl_e32m4(width - i);
        const auto value = residual ? __riscv_vle32_v_f32m4(residual + i, vl) : values(i, vl);
        const auto shifted = __riscv_vfsub_vf_f32m4(value, origin, vl);
        const auto delta = __riscv_vfsub_vf_f32m4(shifted, mean, vl);
        auto normalized = __riscv_vfmul_vf_f32m4(delta, rstd, vl);
        if (w) { normalized = __riscv_vfmul_vv_f32m4(normalized, __riscv_vle32_v_f32m4(w + i, vl), vl); }
        if (b) { normalized = __riscv_vfadd_vv_f32m4(normalized, __riscv_vle32_v_f32m4(b + i, vl), vl); }
        __riscv_vse32_v_f32m4(y + i, normalized, vl);
    }
}

inline void instance_norm(const float *x, const float *w, const float *b, float *y,
                          int time, int channels, float epsilon) {
    if (channels == 1) {
        layer_norm_row<false>(x, nullptr, nullptr, y, time, epsilon);
        for (int t = 0; t < time; ++t) { y[t] = y[t] * affine(w, 0, 1.0f) + affine(b, 0, 0.0f); }
        return;
    }
    const auto stride = size_t(channels);
    for (int c = 0; c < channels;) {
        const size_t vl = __riscv_vsetvl_e32m4(channels - c);
        auto sum = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        for (int t = 0; t < time; ++t) {
            sum = __riscv_vfadd_vv_f32m4(sum, __riscv_vle32_v_f32m4(x + t * stride + c, vl), vl);
        }
        const auto mean = __riscv_vfdiv_vf_f32m4(sum, float(time), vl);
        auto variance = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        for (int t = 0; t < time; ++t) {
            const auto delta = __riscv_vfsub_vv_f32m4(__riscv_vle32_v_f32m4(x + t * stride + c, vl), mean, vl);
            variance = __riscv_vfmacc_vv_f32m4(variance, delta, delta, vl);
        }
        variance = __riscv_vfadd_vf_f32m4(__riscv_vfdiv_vf_f32m4(variance, float(time), vl), epsilon, vl);
        auto scale = __riscv_vfrdiv_vf_f32m4(__riscv_vfsqrt_v_f32m4(variance, vl), 1.0f, vl);
        if (w) { scale = __riscv_vfmul_vv_f32m4(scale, __riscv_vle32_v_f32m4(w + c, vl), vl); }
        for (int t = 0; t < time; ++t) {
            const auto delta = __riscv_vfsub_vv_f32m4(__riscv_vle32_v_f32m4(x + t * stride + c, vl), mean, vl);
            auto value = __riscv_vfmul_vv_f32m4(delta, scale, vl);
            if (b) { value = __riscv_vfadd_vv_f32m4(value, __riscv_vle32_v_f32m4(b + c, vl), vl); }
            __riscv_vse32_v_f32m4(y + t * stride + c, value, vl);
        }
        c += vl;
    }
}
#endif

template<bool instance>
void normalize(const float *x, const float *w, const float *b, float *y,
               int time, int channels, float epsilon) {
#if defined(__riscv_vector)
    if constexpr (!instance) {
        for (int t = 0; t < time; ++t) {
            const size_t base = size_t(t) * channels;
            layer_norm_row<false>(x + base, w, b, y + base, channels, epsilon);
        }
    } else {
        instance_norm(x, w, b, y, time, channels, epsilon);
    }
#else
    const int groups = instance ? channels : time;
    const int width = instance ? time : channels;
    const int step = instance ? channels : 1;
    for (int group = 0; group < groups; ++group) {
        const size_t base = instance ? group : size_t(group) * channels;
        float sum = 0.0f;
        for (int i = 0; i < width; ++i) {
            sum += x[base + size_t(i) * step];
        }
        const float mean = sum / width;
        float variance = 0.0f;
        for (int i = 0; i < width; ++i) {
            const float delta = x[base + size_t(i) * step] - mean;
            variance += delta * delta;
        }
        const float rstd = 1.0f / std::sqrt(variance / width + epsilon);
        for (int i = 0; i < width; ++i) {
            const int channel = instance ? group : i;
            const size_t index = base + size_t(i) * step;
            y[index] = (x[index] - mean) * rstd * affine(w, channel, 1.0f) + affine(b, channel, 0.0f);
        }
    }
#endif
}

inline void add_layer_norm(const float *x, const float *rhs, const float *w, const float *b,
                           float *y, float *residual, int rows, int width, float epsilon) {
#if !defined(__riscv_vector)
    std::vector<float> row(residual ? 0 : width);
#endif
    for (int t = 0; t < rows; ++t) {
        const size_t offset = size_t(t) * width;
#if defined(__riscv_vector)
        layer_norm_row<true>(x + offset, w, b, y + offset, width, epsilon, rhs + offset,
                             residual ? residual + offset : nullptr);
#else
        float *sum = residual ? residual + offset : row.data();
        for (int c = 0; c < width; ++c) { sum[c] = x[offset + c] + rhs[offset + c]; }
        double mean = 0.0, variance = 0.0;
        for (int c = 0; c < width; ++c) { mean += sum[c]; }
        mean /= width;
        for (int c = 0; c < width; ++c) {
            const double delta = sum[c] - mean;
            variance += delta * delta;
        }
        const double rstd = 1.0 / std::sqrt(variance / width + epsilon);
        for (int c = 0; c < width; ++c) {
            y[offset + c] = float((sum[c] - mean) * rstd) * affine(w, c, 1.0f) + affine(b, c, 0.0f);
        }
#endif
    }
}
