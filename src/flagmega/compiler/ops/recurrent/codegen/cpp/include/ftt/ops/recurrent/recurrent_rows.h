/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/dtype.h>
#include <ftt/math_ops.h>
#include <ftt/vector_ops.h>
#include <ftt/ops/conv/conv1d.h>

namespace ftt::kernels {

struct gdn_output_norm {
    const float *z, *weight;
    float *result;
    float epsilon;
    bool accurate;
    bool sigmoid_gate = false;
};

template<class Arch>
inline void gdn_normalize(float *result, const float *core, const float *z, const float *weight, dim_t width,
                          float epsilon, bool sigmoid_gate) {
    const float inverse = 1.f / __builtin_sqrtf(Arch::dot_f32(core, core, width) / float(width) + epsilon);
    for (dim_t i = 0; i < width; ++i) {
        const float gate = ftt::sigmoid(z[i]);
        result[i] = (core[i] * inverse) * weight[i] * (sigmoid_gate ? gate : z[i] * gate);
    }
}

template<class Arch, int KeyDim>
void gdn_rows(const float *qkv, float *state, float *core, const float *gates, dim_t value_heads, dim_t key_heads,
              dim_t repeats, dim_t value_dim, bool tiled, float epsilon, bool norm_add, float query_scale,
              const gdn_output_norm *norm = nullptr) {
    Arch::for_ranges(value_heads, [&](dim_t first, dim_t end) {
        for (auto head = first; head < end; ++head) {
            const auto key_head = tiled ? head % key_heads : head / repeats;
            const auto *q = qkv + key_head * KeyDim;
            const auto *k = qkv + key_heads * KeyDim + key_head * KeyDim;
            const auto *v = qkv + 2 * key_heads * KeyDim + head * value_dim;
            const float qq = Arch::dot_f32(q, q, KeyDim), kk = Arch::dot_f32(k, k, KeyDim);
            const float eps2 = epsilon * epsilon;
            const float qs = query_scale / __builtin_sqrtf(norm_add ? qq + epsilon : ftt::max(qq, eps2));
            const float ks = 1.f / __builtin_sqrtf(norm_add ? kk + epsilon : ftt::max(kk, eps2));
            float kn[KeyDim], qn[KeyDim];
            for (int i = 0; i < KeyDim; ++i) {
                kn[i] = k[i] * ks;
                qn[i] = q[i] * qs;
            }
            const float beta = gates[2 * head], decay = gates[2 * head + 1];
            for (dim_t channel = 0; channel < value_dim; ++channel) {
                const auto offset = head * value_dim + channel;
                auto *row = state + offset * KeyDim;
                for (int i = 0; i < KeyDim; ++i) row[i] *= decay;
                const float delta = (v[channel] - Arch::dot_f32(row, kn, KeyDim)) * beta;
                for (int i = 0; i < KeyDim; ++i) row[i] += kn[i] * delta;
                if (core) core[offset] = Arch::dot_f32(row, qn, KeyDim);
            }
            if (norm && core) {
                const auto offset = head * value_dim;
                gdn_normalize<Arch>(norm->result + offset, core + offset, norm->z + offset, norm->weight, value_dim,
                                    norm->epsilon, norm->sigmoid_gate);
            }
        }
    });
}

template<class Arch, int KeyDim>
bool gdn_chunk_rows(const float *qkv, dim_t input_stride, float *state, float *core, dim_t output_stride,
                    const float *gates, dim_t tokens, dim_t value_heads, dim_t key_heads, dim_t repeats,
                    dim_t value_dim, bool tiled, float epsilon, bool norm_add, float query_scale) {
    float step_gates[512];
    if (value_heads > 256) return false;
    for (dim_t t = 0; t < tokens; ++t) {
        for (dim_t h = 0; h < value_heads; ++h) {
            step_gates[2*h] = gates[2*(t*value_heads+h)];
            step_gates[2*h+1] = __builtin_expf(gates[2*(t*value_heads+h)+1]);
        }
        gdn_rows<Arch, KeyDim>(qkv + t * input_stride, state, core ? core + t * output_stride : nullptr, step_gates,
                               value_heads, key_heads, repeats, value_dim, tiled, epsilon, norm_add, query_scale);
    }
    return true;
}

template<class Q, class S, class C>
constexpr bool gdn_dense_types() {
    return std::is_same_v<std::remove_cv_t<std::remove_pointer_t<Q>>, float> &&
           std::is_same_v<S, float *> && std::is_same_v<C, float *>;
}

template<class Arch, int KeyDim, class Q, class S, class C>
bool gdn_delta_rule(const Q *qkv, S *state, C *core, float *gates, dim_t value_heads, dim_t key_heads,
                    dim_t repeats, dim_t value_dim, bool tiled, float epsilon, bool norm_add, float query_scale,
                    const gdn_output_norm *norm = nullptr,
                    void (*gate)(void *, int64_t, float *, float *) = nullptr, void *context = nullptr,
                    bool *norm_fused = nullptr) {
    if constexpr (gdn_dense_types<const Q *, S *, C *>()) {
        if (gate) for (dim_t h = 0; h < value_heads; ++h) gate(context, h, gates + 2*h, gates + 2*h+1);
        gdn_rows<Arch, KeyDim>(qkv, state, core, gates, value_heads, key_heads, repeats, value_dim,
                               tiled, epsilon, norm_add, query_scale, norm);
        if (norm_fused) *norm_fused = norm != nullptr;
        return true;
    } else {
        return false;
    }
}

template<class T>
float gdn_float(T value) {
    if constexpr (std::is_arithmetic_v<T> || std::is_same_v<T, _Float16>) return float(value);
    else return bf16_to_f32(value.bits);
}

template<class Arch, class W, class X>
float gdn_dot(const W *weight, const X *x, dim_t width) {
    if constexpr (std::is_same_v<W, float> && std::is_same_v<X, float>) return Arch::dot_f32(weight, x, width);
    float sum = 0;
    for (dim_t i = 0; i < width; ++i) sum += gdn_float(weight[i]) * gdn_float(x[i]);
    return sum;
}

template<class Arch, dim_t Width, dim_t Rows, class Read, class Weight>
bool gdn_gate_rows_pair(Read source, const Weight *b, const Weight *a, dim_t heads, float *out_b, float *out_a) {
    Arch::for_ranges(heads, [&](dim_t first, dim_t end) {
        for (dim_t h = first; h < end; ++h)
            for (dim_t r = 0; r < Rows; ++r) {
                out_b[r*heads+h] = gdn_dot<Arch>(b + h*Width, source(r), Width);
                out_a[r*heads+h] = gdn_dot<Arch>(a + h*Width, source(r), Width);
            }
    });
    return true;
}

template<class Arch, dim_t Width>
void gdn_norm_gate_rows(float *rows, const float *z, const float *w, dim_t stride, dim_t tokens,
                        dim_t heads, float epsilon, bool, bool sigmoid_gate) {
    Arch::for_ranges(tokens * heads, [&](dim_t first, dim_t end) {
        for (dim_t i = first; i < end; ++i) {
            const auto offset = i / heads * stride + (i % heads) * Width;
            gdn_normalize<Arch>(rows + offset, rows + offset, z + offset, w, Width, epsilon, sigmoid_gate);
        }
    });
}

template<class Arch, dim_t History, bool CurrentFirst, bool RoundProducts, bool RoundActivation, class Read, class Store>
void recurrent_conv_rows(dim_t channels, dim_t tokens, float *state, const float *weight, dim_t channel_stride,
                         dim_t tap_stride, Read read, Store store) {
    Arch::for_ranges(channels, [&](dim_t first, dim_t end) {
        for (dim_t c = first; c < end; ++c)
            for (dim_t t = 0; t < tokens; ++t) {
                const auto round = [](float v) { return bf16_to_f32(f32_to_bf16(v)); };
                float value = causal_conv1d_step<History, History+1, 1, CurrentFirst, RoundProducts>(
                    read(t, c), state + c / 8 * History * 8 + c % 8, 8, weight + c * channel_stride, tap_stride,
                    [](float v) { return v; }, [](float v) { return v; }, round);
                if constexpr (RoundActivation) value = round(value);
                store(t, c, value * ftt::sigmoid(value));
            }
    });
}

} // namespace ftt::kernels
