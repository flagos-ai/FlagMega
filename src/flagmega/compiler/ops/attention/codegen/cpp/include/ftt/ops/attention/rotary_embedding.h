/* Copyright 2025- FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/ftt.h>

// Rotary position embedding (RoPE), decode form.
//
// Qwen3 uses the half-split convention: the head dimension is halved and the
// pair (x[i], x[i + half]) is rotated together.  That differs from the
// interleaved convention some models use, and getting it wrong is silent --
// the output stays finite and only the attention scores degrade.  So the
// pairing is written explicitly rather than inferred from a stride.

namespace ftt {
namespace kernels {

// Compute one half-split RoPE element after the storage rounding boundary.
template <bool SeparateProducts>
FTT_DEVICE_INLINE float rotate_pair(float value, float partner, dim_t dimension,
                                    dim_t rotary_dim, float cosine, float sine) {
    const float rotated = dimension < rotary_dim / 2 ? -partner : partner;
    if constexpr (SeparateProducts) {
        const volatile float cosine_product = value * cosine;
        const volatile float sine_product = rotated * sine;
        return cosine_product + sine_product;
    } else {
        return value * cosine + rotated * sine;
    }
}

template <bool RoundBeforeScale, class T>
FTT_DEVICE_INLINE float rounded_affine(const T *input, float value, float mean,
                                       float inverse, float scale, float bias) {
    float unit = (value - mean) * inverse;
    if constexpr (RoundBeforeScale) unit = to_float(store_as(input, unit));
    return to_float(store_as(input, unit * scale + bias));
}

// Classify the emitted strides once, before using the dense rotary policy.
template <dim_t Dim, dim_t Rot, dim_t Rows, class Policy, class Source, class Cosine,
          class Sine, class Destination, class CosAt, class Match>
bool try_dense_rotary(const Source *source, const Cosine *cosine, const Sine *sine,
                      Destination *result, CosAt cos_at, Match matches) {
    if constexpr (!std::is_same_v<Source, float> || !std::is_same_v<Cosine, float> ||
                  !std::is_same_v<Sine, float> || !std::is_same_v<Destination, float>) {
        return false;
    } else {
        static int dense;
        static dim_t heads, stride;
        if (dense == 0) {
            bool ok = cos_at(0) == 0;
            heads = Rows;
            for (dim_t row = 1; ok && row < Rows; ++row) {
                const dim_t next = cos_at(row * Dim);
                if (next != 0) {
                    heads = row;
                    stride = next;
                    break;
                }
            }
            ok = ok && Rows % heads == 0;
            for (dim_t i = 0; ok && i < Rows * Dim; ++i) {
                const dim_t row = i / Dim, dim = i % Dim;
                const dim_t partner = dim < Rot ? (dim < Rot / 2 ? dim + Rot / 2 : dim - Rot / 2) : dim;
                ok = matches(i, dim, row * Dim + partner, row / heads * stride + dim);
            }
            dense = ok ? 1 : -1;
        }
        if (dense < 0) return false;
        Policy::template rotate<Dim, Rot>(source, cosine, sine, result, Rows / heads, heads, stride);
        return true;
    }
}

// Rotate one head in place.  `cos`/`sin` are indexed by the position, and
// hold `half` entries each.
template <class T, class TTrig>
FTT_DEVICE_INLINE void rope_rotate_head(T *head, const TTrig *cos,
                                        const TTrig *sin, dim_t head_dim,
                                        dim_t lane, dim_t lanes) {
    const dim_t half = head_dim / 2;
    for (dim_t i = lane; i < half; i += lanes) {
        const float lo = to_float(head[i]);
        const float hi = to_float(head[i + half]);
        const float c = to_float(cos[i]);
        const float s = to_float(sin[i]);
        head[i] = static_cast<T>(lo * c - hi * s);
        head[i + half] = static_cast<T>(hi * c + lo * s);
    }
}

// Apply RoPE across all heads of one token.
template <class T, class TTrig>
FTT_DEVICE_INLINE void rope_decode(T *tensor, const TTrig *cos,
                                   const TTrig *sin, dim_t heads,
                                   dim_t head_dim, dim_t lane, dim_t lanes) {
    for (dim_t h = 0; h < heads; ++h)
        rope_rotate_head(tensor + h * head_dim, cos, sin, head_dim, lane,
                         lanes);
}

} // namespace kernels
} // namespace ftt
