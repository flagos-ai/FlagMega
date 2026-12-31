/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/ops/matmul/quantized_matmul.h>

namespace ftt::kernels {
// Sorted input rows are grouped by offsets. get_weight(expert) supplies a
// dense [K,N] matrix or a quantized [N,K] matrix with its own panel layout.
template <class Arch, class A, class Offsets, class GetWeight, class C, class Post = identity_post_op>
FTT_HOST_DEVICE void grouped_matmul(const exec_context<Arch> &ctx, const A &input, const Offsets &offsets,
                                    GetWeight &&get_weight, C &&output, Post post = {}) {
    ftt::detail::require(offsets.size() > 0 && offsets(0) == 0 &&
                         offsets(-1) == input.extent(0) && output.extent(0) == input.extent(0));
    for (dim_t expert = 0; expert + 1 < offsets.extent(0); ++expert) {
        const dim_t start = offsets(expert);
        const dim_t count = offsets(expert + 1) - start;
        ftt::detail::require(count >= 0 && start >= 0 && count <= input.extent(0) - start);
        if (count == 0) {
            continue;
        }
        const auto a = input.template slice<0>(start, count);
        const auto c = output.template slice<0>(start, count);
        const auto weight = get_weight(expert);
        const auto group_post = [&](auto value, const auto &index) {
            return post_ops::invoke(post, value, index.template replace_at<0>(start + index.at(0)));
        };
        if constexpr (is_quant_tensor_v<decltype(weight)>) {
            quantized_matmul(ctx, a, weight, c, group_post);
        } else {
            matmul(ctx, a, weight, c, group_post);
        }
    }
}
} // namespace ftt::kernels
