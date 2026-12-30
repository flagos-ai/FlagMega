/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/parallel/dispatch.h>
#include <ftt/post_ops.h>
#include <ftt/ukernels/u_elementwise.h>
#include <ftt/ukernels/u_layout_rope.h>

namespace ftt::kernels {
// Use the execution ABI's physical address and mask callbacks for layouts
// whose ragged bounds or ownership are expressed per output element.
template <class Arch, class Active, class Load, class Store, class Post = identity_post_op>
FTT_HOST_DEVICE constexpr void transform_indexed(const exec_context<Arch> &ctx, dim_t start, dim_t end,
                                                 Active active, Load load, Store store, Post post = {}) {
    parallel_for_1d(ctx, end > start ? end - start : 0, [&](dim_t relative) {
        const auto index = start + relative;
        if (active(index)) {
            store(index, post_ops::invoke(post, load(index), index));
        }
    });
}

template <class F, class Out, class... In>
FTT_HOST_DEVICE constexpr void elementwise(F &&fn, Out &&output, const In &...input) {
    ukernels::u_elementwise(output, static_cast<F &&>(fn), input.broadcast_to(output.shape())...);
}

template <dim_t Axis = 0, class In, class Indices, class Out>
FTT_HOST_DEVICE constexpr void gather(const In &input, const Indices &indices, Out &&output) {
    ftt::detail::require(output.shape() == input.shape().template replace_at<Axis>(indices.extent(0)));
    apply(output.shape(), [&](const auto &index) {
        const auto source = index.template replace_at<Axis>(dim_t(indices(index.template at<Axis>())));
        output(index) = static_cast<typename ftt::detail::remove_cvref_t<Out>::value_type>(input(source));
    });
}

// Duplicate destinations are processed in row-major order. The last write wins.
template <dim_t Axis = 0, class In, class Indices, class Out>
FTT_HOST_DEVICE constexpr void scatter(const In &input, const Indices &indices, Out &&output) {
    ftt::detail::require(input.shape() == output.shape().template replace_at<Axis>(indices.extent(0)));
    apply(input.shape(), [&](const auto &index) {
        const auto dst = index.template replace_at<Axis>(dim_t(indices(index.template at<Axis>())));
        output(dst) = static_cast<typename ftt::detail::remove_cvref_t<Out>::value_type>(input(index));
    });
}

template <dim_t Axis, class In, class Out>
FTT_HOST_DEVICE constexpr void slice(const In &input, dim_t start, Out &&output) {
    tcopy(input.template slice<Axis>(start, output.shape().template at<Axis>()), output);
}
template <dim_t Axis, class Out, class... In>
FTT_HOST_DEVICE constexpr void concat(Out &&output, const In &...input) {
    ftt::detail::require(output.extent(Axis) == (dim_t{0} + ... + input.extent(Axis)));
    dim_t start = 0;
    const auto append = [&](const auto &source) {
        const auto width = source.shape().template at<Axis>();
        tcopy(source, output.template slice<Axis>(start, width));
        start += width;
    };
    (append(input), ...);
}

template <class In, class Before, class Out, class T>
FTT_HOST_DEVICE constexpr void pad(const In &input, const Before &before, Out &&output, const T &value) {
    for (dim_t axis = 0; axis < Before::rank(); ++axis) {
        ftt::detail::require(before.at(axis) >= 0);
    }
    const auto destination = output.view(before, input.shape());
    tfill(output, value);
    tcopy(input, destination);
}
template <class In, class Out, class Perm>
FTT_HOST_DEVICE constexpr void transpose(const In &input, Out &&output, const Perm &perm) {
    ukernels::u_transpose(input, output.view(), perm);
}

// Copy between an arbitrary strided view and a row-major packed view.
template <class In, class Out>
FTT_HOST_DEVICE constexpr void pack(const In &input, Out &&output) {
    ftt::detail::require(output.empty() || contiguous_dims(output.shape(), output.strides()) == output.rank());
    tcopy(input, output);
}
template <class In, class Out>
FTT_HOST_DEVICE constexpr void unpack(const In &input, Out &&output) {
    ftt::detail::require(input.empty() || contiguous_dims(input.shape(), input.strides()) == input.rank());
    tcopy(input, output);
}
} // namespace ftt::kernels
