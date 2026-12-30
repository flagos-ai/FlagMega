/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/ops/attention/kv_cache.h>
#include <ftt/ukernels/u_matmul.h>

namespace ftt::kernels {
// Reference paged attention for one head. Each query names its sequence and
// visible prefix length. Query/output have shape [tokens, features] and the
// key/value caches have shape [pages, page_size, features].
// The accumulator is caller-owned FP32 workspace with the output shape.
template <class Arch, class Query, class K, class V, class Pages, class Ids, class Prefix, class Acc, class Out>
FTT_HOST_DEVICE void ragged_paged_attention(const exec_context<Arch> &ctx, const Query &query,
                                            const K &keys, const V &values, const Pages &pages,
                                            const Ids &sequences, const Prefix &prefixes, float scale,
                                            Acc &&accumulator, Out &&output) {
    using Dot = ukernels::u_matmul_policy<Arch, void, typename Query::value_type, float>;
    ftt::detail::require(keys.extent(0) == values.extent(0) && keys.extent(1) == values.extent(1) &&
                         keys.extent(1) > 0 && keys.extent(2) == query.extent(1) &&
                         values.extent(2) == output.extent(1) && output.extent(0) == query.extent(0) &&
                         output.shape() == accumulator.shape() && sequences.extent(0) == query.extent(0) &&
                         prefixes.extent(0) == query.extent(0));
    parallel_for_1d(ctx, query.extent(0), [&](dim_t token) {
        auto row = accumulator.row(token);
        tfill(row, 0);
        float peak = -__builtin_huge_valf();
        float total = 0;
        const dim_t length = prefixes(token);
        ftt::detail::require(length >= 0);
        for (dim_t pos = 0; pos < length; ++pos) {
            const dim_t slot = paged_slot(pages, keys.extent(1), sequences(token), pos);
            const auto page = slot / keys.extent(1);
            ftt::detail::require(page < keys.extent(0));
            const auto index = make_dims(page, slot % keys.extent(1));
            const auto score = float(Dot::dot(0, query.row(token), keys.view(index))) * scale;
            const auto next = score > peak ? score : peak;
            const auto correction = total == 0 ? 0.0f : __builtin_expf(peak - next);
            const auto weight = __builtin_expf(score - next);
            const auto value = values.view(index);
            for (dim_t col = 0; col < row.extent(0); ++col) {
                row(col) = row(col) * correction + weight * float(value(col));
            }
            total = total * correction + weight;
            peak = next;
        }
        for (dim_t col = 0; col < row.extent(0); ++col) {
            output(token, col) = static_cast<typename ftt::detail::remove_cvref_t<Out>::value_type>(
                total > 0 ? row(col) / total : 0.0f);
        }
    });
}
} // namespace ftt::kernels
