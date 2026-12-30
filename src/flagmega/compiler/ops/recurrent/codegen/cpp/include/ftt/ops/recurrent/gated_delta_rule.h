/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/parallel/dispatch.h>
#include <ftt/post_ops.h>
#include <ftt/tile.h>
#include <ftt/ukernels/u_gdn_step.h>

namespace ftt::kernels {
// [tokens, keys] query/key, [tokens, values] value/output and [keys, values]
// persistent state. Decay provides multiplicative factors, either one per
// token or one per token and key coordinate (KDA).
template <dim_t Chunk = 16, class Arch, class Q, class K, class V, class D, class B, class S, class O,
          class Post = identity_post_op>
FTT_HOST_DEVICE void gated_delta_rule(const exec_context<Arch> &ctx, const Q &query, const K &key,
                                      const V &value, const D &decay, const B &beta,
                                      S &&state, O &&output, Post post = {}) {
    ftt::detail::require(query.shape() == key.shape() && value.shape() == output.shape() &&
                         key.extent(0) == value.extent(0) && state.extent(0) == key.extent(1) &&
                         state.extent(1) == value.extent(1) && beta.extent(0) == value.extent(0) &&
                         decay.extent(0) == value.extent(0));
    if constexpr (D::rank() == 2) {
        ftt::detail::require(decay.extent(1) == key.extent(1));
    }
    const auto state_view = state.view();
    parallel_for_1d(ctx, value.extent(1), [&](dim_t column) {
        const auto step = [&](dim_t token) {
            const auto factor = [&](dim_t k) {
                if constexpr (D::rank() == 2) {
                    return decay(token, k);
                } else {
                    return decay(token);
                }
            };
            const auto result = ukernels::u_gdn_step(query.row(token), key.row(token), value(token, column),
                                                      float(beta(token)), factor, state_view, column);
            output(token, column) = static_cast<typename ftt::detail::remove_cvref_t<O>::value_type>(
                post_ops::invoke(post, result, make_dims(token, column)));
        };
        if constexpr (std::is_same_v<decltype(typename Q::shape_type{}.template at<0>()), fixed_dim<1>>) {
            step(0);
        } else {
            tile<Chunk>(make_shape(query.shape().template at<0>()), [&](const auto &start, const auto &size) {
                for (dim_t i = 0; i < size.at(0); ++i) {
                    step(start.at(0) + i);
                }
            });
        }
    });
}
} // namespace ftt::kernels
