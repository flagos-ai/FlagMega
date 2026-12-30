/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/ops/matmul/matmul.h>
#include <ftt/quant/block_view.h>
#include <ftt/ukernels/u_quant_gemm.h>

namespace ftt::kernels {
// Weight rows are output columns. Each job owns one complete output and
// pipelines the corresponding encoded weight blocks through local scratch.
template <class Arch, class A, class W, class C, class Post = identity_post_op>
FTT_HOST_DEVICE void quantized_matmul(const exec_context<Arch> &ctx, const A &input, const W &weights,
                                      C &&output, Post post = {}) {
    using Encoding = typename W::encoding_type;
    using Out = typename ftt::detail::remove_cvref_t<C>::value_type;
    using Policy = ukernels::u_quant_gemm_policy<Arch, Encoding, typename A::value_type, Out>;
    static_assert(A::rank() == 2 && W::rank() == 2 && ftt::detail::remove_cvref_t<C>::rank() == 2,
                  "Quantized matmul requires matrices");
    ftt::detail::require(input.extent(1) == weights.extent(1) && input.extent(0) == output.extent(0) &&
                         weights.extent(0) == output.extent(1));

    const auto compute = [&](dim_t row, dim_t col) {
        const auto activation = input.row(row);
        memory::dma_channel<Arch> dma;
        memory::double_buffer_pipeline<2, quant::quant_block<Encoding>> pipeline;
        typename Policy::accumulator_type acc{};
        pipeline.run(weights.blocks_per_row(), dma,
            [&](auto &channel, auto &stage, size_t block) {
                channel.copy_1d(stage.bytes, weights.block(size_t(col), block), Encoding::block_bytes);
            },
            [&](const auto &stage, size_t block) {
                acc = Policy::dot(acc,
                    activation.template slice<Encoding::block_elements>(dim_t(block * Encoding::block_elements)),
                    stage.bytes);
            });
        output(row, col) = static_cast<Out>(post_ops::invoke(post, acc, make_dims(row, col)));
    };

    if constexpr (detail::single_matrix_row_v<A>) {
        parallel_for_1d(ctx, output.extent(1), [&](dim_t col) { compute(0, col); });
    } else {
        parallel_for_2d(ctx, output.extent(0), output.extent(1), compute);
    }
}
} // namespace ftt::kernels
