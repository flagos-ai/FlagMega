/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/parallel/dispatch.h>
#include <ftt/post_ops.h>
#include <ftt/ukernels/u_reduce_norm.h>

namespace ftt::kernels {
// Statistics ABI used by separately scheduled stats and apply kernels.
struct norm_row_statistics {
    float mean;
    float variance;
};

template <bool UseMean>
FTT_HOST_DEVICE norm_row_statistics norm_from_sums(float sum, float square_sum, float count) {
    const float mean = UseMean ? sum / count : 0.0f;
    float variance = square_sum / count;
    if constexpr (UseMean) {
        variance -= mean * mean;
    }
    return {mean, variance > 0.0f ? variance : 0.0f};
}

template <bool RoundBeforeScale, class Round, class Post = identity_post_op>
FTT_HOST_DEVICE float affine_normalization(float value, float scale, float bias, float mean,
                                           float inverse_std, Round round, Post post = {}) {
    float normalized = (value - mean) * inverse_std;
    if constexpr (RoundBeforeScale) {
        normalized = round(normalized);
    }
    return post(normalized * scale + bias);
}

template <class Arch, dim_t Width, class Src, class Scale, class Bias, class Res,
          class StatisticsAt, class InverseStd, class Dispatch>
FTT_HOST_DEVICE void affine_normalization_rows(dim_t rows, const Src *source, const Scale *scale,
                                                const Bias *bias, Res *result,
                                                StatisticsAt statistics, InverseStd inverse_std,
                                                Dispatch dispatch) {
    dispatch(rows, [&](dim_t row) {
        const auto stats = statistics(row);
        ukernels::u_affine_norm_row<Arch>::template apply<Width>(
            source + row * Width, scale, bias, result + row * Width, stats.mean, inverse_std(stats.variance));
    });
}

enum class norm_kind { rms, layer, l2 };

template <norm_kind Kind, class Arch, class In, class Out, class Scale, class Bias, class Post = identity_post_op>
FTT_HOST_DEVICE void normalize(const exec_context<Arch> &ctx, const In &input, Out &&output,
                               const Scale &scale, const Bias &bias, float epsilon, Post post = {}) {
    static_assert(In::rank() > 0, "Normalization requires a feature axis");
    ftt::detail::require(input.shape() == output.shape() && epsilon >= 0);
    const auto rows = input.shape().template slice<0, In::rank() - 1>();
    const auto width = input.extent(-1);
    if (width == 0) {
        return;
    }
    parallel_for_1d(ctx, rows.length(), [&](dim_t linear) {
        const auto index = unravel_index(linear, rows);
        const auto x = input.view(index);
        const auto y = output.view(index);
        const auto stats = ukernels::u_moments(x);
        float variance = stats.square_sum;
        float center = 0;
        if constexpr (Kind == norm_kind::layer) {
            center = stats.mean;
            variance = stats.centered_sum / float(width);
        } else if constexpr (Kind == norm_kind::rms) {
            variance /= float(width);
        }
        const float denominator = __builtin_sqrtf(variance + epsilon);
        const float inv = denominator == 0 ? 0 : 1.0f / denominator;
        for (dim_t col = 0; col < width; ++col) {
            float result = (float(x(col)) - center) * inv;
            if constexpr (is_tensor_v<Scale>) {
                result *= float(scale(col));
            }
            if constexpr (is_tensor_v<Bias>) {
                result += float(bias(col));
            }
            y(col) = static_cast<typename decltype(y)::value_type>(post_ops::invoke(post, result, index.append(col)));
        }
    });
}

template <class Arch, class In, class Out, class Scale, class Post = identity_post_op>
FTT_HOST_DEVICE void rms_norm(const exec_context<Arch> &ctx, const In &input, const Scale &scale,
                              Out &&output, float epsilon, Post post = {}) {
    normalize<norm_kind::rms>(ctx, input, output, scale, nullptr, epsilon, post);
}
template <class Arch, class In, class Out, class Scale, class Bias, class Post = identity_post_op>
FTT_HOST_DEVICE void layer_norm(const exec_context<Arch> &ctx, const In &input, const Scale &scale,
                                const Bias &bias, Out &&output, float epsilon, Post post = {}) {
    normalize<norm_kind::layer>(ctx, input, output, scale, bias, epsilon, post);
}
template <class Arch, class In, class Out, class Post = identity_post_op>
FTT_HOST_DEVICE void l2_norm(const exec_context<Arch> &ctx, const In &input, Out &&output,
                             float epsilon, Post post = {}) {
    normalize<norm_kind::l2>(ctx, input, output, nullptr, nullptr, epsilon, post);
}
} // namespace ftt::kernels
