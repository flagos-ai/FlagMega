/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <type_traits>

#include <ftt/ftt.h>
#include <ftt/post_ops.h>
#include <ftt/quant/compat_encoding.h>

namespace ftt::ops {
namespace detail {

#if defined(FTT_ARCH_ILUVATAR) || defined(FTT_ARCH_NVIDIA) || defined(FTT_ARCH_AMD) || \
    defined(FTT_ARCH_ESPRESSIF_ESP32P4) || defined(FTT_ARCH_CPU) || defined(FTT_ARCH_HEXAGON) || \
    defined(FTT_ARCH_SPACEMIT_K3)
template <class T>
FTT_DEVICE_INLINE float qmm_to_float(T value) {
    return ftt::to_float(value);
}
template <class T>
FTT_DEVICE_INLINE T qmm_store_as(const T *dst, float value) {
    return ftt::store_as(dst, value);
}
#else
template <class T>
FTT_DEVICE_INLINE float qmm_to_float(T value) {
    return static_cast<float>(value);
}
template <class T>
FTT_DEVICE_INLINE T qmm_store_as(const T *, float value) {
    return static_cast<T>(value);
}
#endif

}  // namespace detail

// Generic scalar dequantize-and-dot over one quantized weight row.
template <ftt::quantized::encoding Format, class Input>
FTT_DEVICE_INLINE float quantized_dot_decode(const Input *input_row, const unsigned char *weight_row, ftt::dim_t k) {
    float sum = 0.0f;
    for (ftt::dim_t idx = 0; idx < k; ++idx) {
        const float weight = ftt::quantized::decode<Format>(weight_row, idx);
        sum += detail::qmm_to_float(input_row[idx]) * weight;
    }
    return sum;
}

// One quantized matmul output element with pluggable block-dot kernel and
// composable ftt::post_ops epilogue.
template <ftt::quantized::encoding Format, bool UseBlockDot, class Input, class Output, class BlockDot,
          class Post = ftt::identity_post_op, class Coord = decltype(ftt::make_dims(ftt::dim_t{0}))>
FTT_DEVICE_INLINE void quantized_matmul_element(const Input *input_row, const unsigned char *weight_row,
                                                Output *output, ftt::dim_t k, BlockDot &&block_dot,
                                                Post post = {}, const Coord &coord = ftt::make_dims(ftt::dim_t{0})) {
    float sum = 0.0f;
    if constexpr (UseBlockDot) {
        sum = block_dot(input_row, weight_row, k);
    } else {
        (void)block_dot;
        sum = quantized_dot_decode<Format>(input_row, weight_row, k);
    }
    if constexpr (std::is_same_v<Post, ftt::identity_post_op>) {
        *output = detail::qmm_store_as(output, sum);
    } else {
        *output = detail::qmm_store_as(output, ftt::post_ops::invoke(post, sum, coord));
    }
}

// Composable token x output-column quantized matmul driver.
template <ftt::quantized::encoding Format, bool UseBlockDot, class InputRowAt, class WeightRowAt,
          class OutputAt, class BlockDot, class ForEachColumn, class Post = ftt::identity_post_op>
FTT_DEVICE_INLINE void quantized_matmul_rows(ftt::dim_t tokens, ftt::dim_t width, ftt::dim_t k,
                                             InputRowAt &&input_row_at, WeightRowAt &&weight_row_at,
                                             OutputAt &&output_at, BlockDot &&block_dot,
                                             ForEachColumn &&for_each_column, Post post = {}) {
    for (ftt::dim_t token = 0; token < tokens; ++token) {
        const auto *input_row = input_row_at(token);
        for_each_column(width, [&](ftt::dim_t column) {
            const auto *weight_row = reinterpret_cast<const unsigned char *>(weight_row_at(token, column));
            auto *output = output_at(token, column);
            quantized_matmul_element<Format, UseBlockDot>(
                input_row, weight_row, output, k, block_dot, post, ftt::make_dims(token, column));
        });
    }
}

}  // namespace ftt::ops
