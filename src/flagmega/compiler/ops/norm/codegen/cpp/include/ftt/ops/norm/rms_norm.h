/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <type_traits>

#include <ftt/ftt.h>
#include <ftt/post_ops.h>
#include <ftt/tensor_vector.h>
#include <ftt/vector_ops.h>

namespace ftt::ops {
namespace detail {

#if defined(FTT_ARCH_ILUVATAR) || defined(FTT_ARCH_NVIDIA) || defined(FTT_ARCH_AMD) || \
    defined(FTT_ARCH_ESPRESSIF_ESP32P4) || defined(FTT_ARCH_CPU) || defined(FTT_ARCH_HEXAGON) || \
    defined(FTT_ARCH_SPACEMIT_K3)
template <class T>
FTT_DEVICE_INLINE float ops_to_float(T value) {
    return ftt::to_float(value);
}
template <class T>
FTT_DEVICE_INLINE T ops_store_as(const T *dst, float value) {
    return ftt::store_as(dst, value);
}
FTT_DEVICE_INLINE float ops_rsqrt(float value) {
    return ftt::rsqrt(value);
}
#else
template <class T>
FTT_DEVICE_INLINE float ops_to_float(T value) {
    return static_cast<float>(value);
}
template <class T>
FTT_DEVICE_INLINE T ops_store_as(const T *, float value) {
    return static_cast<T>(value);
}
FTT_DEVICE_INLINE float ops_rsqrt(float value) {
    return 1.0f / __builtin_sqrtf(value);
}
#endif

struct col_coord {
    FTT_DEVICE_INLINE auto operator()(ftt::dim_t offset) const noexcept {
        return ftt::make_dims(offset);
    }
};

}  // namespace detail

// Composable header-only RMS normalization over one logical row.
// Callers supply index-space predicates/accessors (allowing strided, padded,
// or sharded layouts), an optional ftt::post_ops epilogue, and an optional
// coordinate mapper (defaulting to rank-1 column coordinates).
template <class ActiveAt, class ValueAt, class WeightAt, class OutputAt, class Post = ftt::identity_post_op,
          class CoordAt = detail::col_coord>
FTT_DEVICE_INLINE void rms_norm_row(ftt::dim_t reduction_capacity, float normalization_size, float epsilon,
                                    float weight_bias, ActiveAt &&active_at, ValueAt &&value_at,
                                    WeightAt &&weight_at, OutputAt &&output_at, Post post = {},
                                    CoordAt coord_at = {}) {
    float square_sum = 0.0f;
    for (ftt::dim_t offset = 0; offset < reduction_capacity; ++offset) {
        if (!active_at(offset)) {
            continue;
        }
        const float value = value_at(offset);
        square_sum += value * value;
    }
    const float inverse = detail::ops_rsqrt(square_sum / normalization_size + epsilon);
    for (ftt::dim_t offset = 0; offset < reduction_capacity; ++offset) {
        if (!active_at(offset)) {
            continue;
        }
        const float value = value_at(offset);
        const float weight = weight_at(offset);
        auto *output = output_at(offset);
        const auto normalized = detail::ops_store_as(output, value * inverse);
        const auto scale = detail::ops_store_as(output, weight + weight_bias);
        const float product = detail::ops_to_float(normalized) * detail::ops_to_float(scale);
        if constexpr (std::is_same_v<Post, ftt::identity_post_op>) {
            *output = detail::ops_store_as(output, product);
        } else {
            *output = detail::ops_store_as(output, ftt::post_ops::invoke(post, product, coord_at(offset)));
        }
    }
}

// Contiguous row-major convenience wrapper for direct C++ composition.
// Under `math_policy::exact` (default), preserves bit-exact scalar reduction order
// and rounding via `rms_norm_row` (with rank-2 (row, col) epilogue coordinates).
// Under `math_policy::fast`, vectorizes float32 rows via `ftt::for_each_vector_chunk<Arch, float>`
// when `Arch` provides native fixed-width SIMD vectors.
template <class Arch = ftt::generic_arch, ftt::math_policy Policy = ftt::math_policy::exact,
          class Value, class Weight, class Output, class Post = ftt::identity_post_op>
FTT_DEVICE_INLINE void rms_norm_contiguous(ftt::dim_t rows, ftt::dim_t width, const Value *input,
                                           const Weight *weight, Output *output, float epsilon,
                                           float weight_bias = 0.0f, Post post = {}) {
    const float norm_size = static_cast<float>(width);
    if constexpr (Policy == ftt::math_policy::fast &&
                  std::is_same_v<Value, float> && std::is_same_v<Weight, float> &&
                  std::is_same_v<Output, float> && std::is_same_v<Post, ftt::identity_post_op> &&
                  ftt::native_lanes_v<Arch, float> > 1) {
        using Vec = ftt::native_vector_t<Arch, float>;
        for (ftt::dim_t row = 0; row < rows; ++row) {
            const float *in_row = input + row * width;
            float *out_row = output + row * width;
            Vec sq_v = Vec::from_scalar(0.0f);
            float sq_s = 0.0f;
            ftt::for_each_vector_chunk<Arch, float>(
                width,
                [&](ftt::dim_t col) {
                    const Vec x = ftt::vload_unaligned<Vec, Arch>(in_row + col);
                    sq_v = ftt::vfma<Arch>(x, x, sq_v);
                },
                [&](ftt::dim_t col) {
                    const float x = in_row[col];
                    sq_s += x * x;
                });
            const float square_sum = ftt::vreduce_sum<Arch, float>(sq_v, sq_s);
            const float inverse = detail::ops_rsqrt(square_sum / norm_size + epsilon);
            ftt::for_each_vector_chunk<Arch, float>(
                width,
                [&](ftt::dim_t col) {
                    const Vec x = ftt::vload_unaligned<Vec, Arch>(in_row + col);
                    const Vec w = ftt::vload_unaligned<Vec, Arch>(weight + col);
                    const Vec scale = ftt::vadd<Arch>(w, weight_bias);
                    ftt::vstore_unaligned<Arch>(out_row + col, ftt::vmul<Arch>(ftt::vmul<Arch>(x, inverse), scale));
                },
                [&](ftt::dim_t col) {
                    out_row[col] = (in_row[col] * inverse) * (weight[col] + weight_bias);
                });
        }
        return;
    }
    for (ftt::dim_t row = 0; row < rows; ++row) {
        const Value *in_row = input + row * width;
        Output *out_row = output + row * width;
        rms_norm_row(
            width, norm_size, epsilon, weight_bias,
            [](ftt::dim_t) { return true; },
            [in_row](ftt::dim_t col) { return detail::ops_to_float(in_row[col]); },
            [weight](ftt::dim_t col) { return detail::ops_to_float(weight[col]); },
            [out_row](ftt::dim_t col) { return out_row + col; },
            post,
            [row](ftt::dim_t col) { return ftt::make_dims(row, col); });
    }
}

}  // namespace ftt::ops
