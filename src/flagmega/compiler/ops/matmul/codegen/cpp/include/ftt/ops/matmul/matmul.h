/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/memory/pipeline.h>
#include <ftt/parallel/dispatch.h>
#include <ftt/post_ops.h>
#include <ftt/shape_infer/matmul.h>
#include <ftt/tile.h>
#include <ftt/ukernels/u_matmul.h>

namespace ftt::kernels {
namespace detail {
template <class A> inline constexpr bool single_matrix_row_v =
    std::is_same_v<decltype(typename A::shape_type{}.template at<-2>()), fixed_dim<1>>;

template <bool TransposeB, class Arch, class A, class B, class C, class Store>
FTT_HOST_DEVICE void matmul_matrix(const exec_context<Arch> &ctx, const A &lhs, const B &rhs,
                                   const C &out, Store &&store) {
    using In = typename A::value_type;
    using Weight = typename B::value_type;
    using Out = typename C::value_type;
    using Policy = std::conditional_t<single_matrix_row_v<A>,
        ukernels::u_matmul_m1_policy<Arch, void, In, Out>, ukernels::u_matmul_policy<Arch, void, In, Out>>;

    constexpr dim_t width = 32;
    const auto inner = lhs.extent(-1);
    const auto compute = [&](dim_t row, dim_t col) {
        memory::dma_channel<Arch> dma;
        memory::double_buffer_pipeline<2, array<Weight, width>> pipeline;
        typename Policy::accumulator_type acc{};
        pipeline.run(ceil_div(inner, width), dma,
            [&](auto &channel, auto &stage, size_t block) {
                const auto start = dim_t(block) * width;
                const auto count = ftt::min<dim_t, dim_t>(width, inner - start);
                const auto offset = TransposeB ? col * rhs.stride(0) + start * rhs.stride(1)
                                               : start * rhs.stride(0) + col * rhs.stride(1);
                const auto stride = rhs.stride(TransposeB ? 1 : 0);
                channel.copy_2d(stage.data(), sizeof(Weight), rhs.data() + offset,
                                stride * sizeof(Weight), sizeof(Weight), count);
            },
            [&](const auto &stage, size_t block) {
                const auto start = dim_t(block) * width;
                const auto count = ftt::min<dim_t, dim_t>(width, inner - start);
                const auto weights = make_tensor_view_from_address(stage.data(), make_shape(count));
                acc = Policy::dot(acc, lhs.row(row).template slice<0>(start, count), weights);
            });
        store(out, row, col, acc);
    };
    if constexpr (single_matrix_row_v<A>) {
        parallel_for_1d(ctx, out.extent(-1), [&](dim_t col) { compute(0, col); });
    } else {
        parallel_for_2d(ctx, out.extent(-2), out.extent(-1), compute);
    }
}
} // namespace detail

// A and B may have broadcast-compatible batch axes. The post-op sees the
// full output index, including any batch prefix.
template <bool TransposeB = false, class Arch, class A, class B, class C, class Post = identity_post_op>
FTT_HOST_DEVICE void matmul(const exec_context<Arch> &ctx, const A &lhs, const B &rhs, C &&output,
                            Post post = {}) {
    ftt::detail::require(output.shape() == shape_infer::matmul<false, TransposeB>(lhs.shape(), rhs.shape()));
    const auto lhs_batches = lhs.shape().template slice<0, A::rank() - 2>();
    const auto rhs_batches = rhs.shape().template slice<0, B::rank() - 2>();
    const auto batches = output.shape().template slice<0, ftt::detail::remove_cvref_t<C>::rank() - 2>();
    apply(batches, [&](const auto &batch) {
        const auto a = lhs.view(shape_infer::broadcast_index(batch, lhs_batches));
        const auto b = rhs.view(shape_infer::broadcast_index(batch, rhs_batches));
        const auto c = output.view(batch);
        detail::matmul_matrix<TransposeB>(ctx, a, b, c, [&](const auto &out, dim_t row, dim_t col, auto value) {
            using T = typename ftt::detail::remove_cvref_t<C>::value_type;
            out(row, col) = static_cast<T>(post_ops::invoke(post, value, batch.append(row, col)));
        });
    });
}
} // namespace ftt::kernels
