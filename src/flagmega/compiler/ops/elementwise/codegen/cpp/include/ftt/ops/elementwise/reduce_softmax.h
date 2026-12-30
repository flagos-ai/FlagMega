/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/parallel/dispatch.h>
#include <ftt/post_ops.h>
#include <ftt/shape_infer/reduce.h>
#include <ftt/ukernels/u_reduce_norm.h>
#include <ftt/ukernels/u_argmax.h>

namespace ftt::kernels {
template <dim_t Axis = -1, class Arch, class In, class Out, class T, class Combine, class Post = identity_post_op>
FTT_HOST_DEVICE void reduce(const exec_context<Arch> &ctx, const In &input, Out &&output,
                            T identity, Combine &&combine, Post post = {}) {
    const auto axes = fixed_dims_v<Axis>;
    ftt::detail::require(output.shape() == shape_infer::reduce(input.shape(), axes));
    constexpr dim_t axis = positive_index(fixed_dim_v<Axis>, In::rank);
    parallel_for_1d(ctx, output.size(), [&](dim_t linear) {
        const auto index = unravel_index(linear, output.shape());
        auto full = unsqueeze_dims(index, axes, dim_t{});
        auto acc = identity;
        for (dim_t i = 0; i < input.extent(axis); ++i) {
            full.template at<axis>() = i;
            acc = combine(acc, input(full));
        }
        output(index) = static_cast<typename ftt::detail::remove_cvref_t<Out>::value_type>(
            post_ops::invoke(post, acc, index));
    });
}

template <class Arch, class In, class Out>
FTT_HOST_DEVICE void softmax(const exec_context<Arch> &ctx, const In &input, Out &&output) {
    ftt::detail::require(input.shape() == output.shape());
    const auto rows = input.shape().template slice<0, In::rank() - 1>();
    parallel_for_1d(ctx, rows.length(), [&](dim_t linear) {
        const auto index = unravel_index(linear, rows);
        ukernels::u_softmax(input.view(index), output.view(index));
    });
}

// Stable descending top-k. Equal scores retain their original index order.
template <class In, class Values, class Indices>
FTT_HOST_DEVICE void top_k(const In &input, Values &&values, Indices &&indices) {
    ftt::detail::require(values.size() == indices.size() && values.size() <= input.size());
    for (dim_t rank = 0; rank < values.extent(0); ++rank) {
        dim_t best = -1;
        for (dim_t i = 0; i < input.extent(0); ++i) {
            const auto score = float(input(i));
            if (rank > 0) {
                const dim_t prev = indices(rank - 1);
                const auto previous = float(input(prev));
                if (score > previous || (score == previous && i <= prev)) {
                    continue;
                }
            }
            if (best < 0 || score > float(input(best))) {
                best = i;
            }
        }
        ftt::detail::require(best >= 0);
        values(rank) = static_cast<typename ftt::detail::remove_cvref_t<Values>::value_type>(input(best));
        indices(rank) = best;
    }
}
template <class In>
FTT_HOST_DEVICE dim_t argmax(const In &input) {
    ftt::detail::require(!input.empty());
    dim_t best = 0;
    for (dim_t i = 1; i < input.extent(0); ++i) {
        if (float(input(i)) > float(input(best))) {
            best = i;
        }
    }
    return best;
}

template <class Arch>
FTT_HOST_DEVICE dim_t ordered_argmax(const float *values, dim_t count) {
    return ukernels::u_ordered_argmax<Arch>::scan(values, count);
}

// The partition scheduler is synchronous, so each worker writes its own
// slot and the caller folds the results in the same order on every launch.
template <class Arch, int Parts, class Dispatch>
FTT_HOST_DEVICE ukernels::argmax_candidate argmax_partitions(const float *values, dim_t count, Dispatch dispatch) {
    ukernels::argmax_candidate partials[Parts];
    dispatch([&](int part) {
        const dim_t begin = count * part / Parts, end = count * (part + 1) / Parts;
        partials[part] = ukernels::u_argmax<Arch>::scan(values, begin, end);
    });
    ukernels::argmax_candidate best{-__builtin_huge_valf(), count};
    for (const auto &partial : partials) {
        if (partial.index < count) argmax_combine(best.value, best.index, partial.value, partial.index);
    }
    return best;
}

// Geometry proven at a generated site is cached while its base is stable.
// Supply this only for a fixed layout and fixed access predicates.
struct dense_argmax_layout {
    const float *base = nullptr;
    bool valid = false;
    bool checked = false;
};

template <class Arch, dim_t Count, int Parts, class Active, class At, class Logical, class Index, class Dispatch>
FTT_HOST_DEVICE bool try_argmax_dense(Active active, At at, Logical logical, float &value, Index &index,
                                      Dispatch dispatch, dense_argmax_layout &layout) {
    using element = std::remove_cv_t<std::remove_pointer_t<decltype(at(0))>>;
    if constexpr (Count <= 0 || !std::is_same_v<element, float>) {
        return false;
    } else {
        const float *base = at(0);
        if (!layout.checked || layout.base != base) {
            layout = {base, true, true};
            for (dim_t i = 0; i < Count; ++i) {
                if (!active(i) || at(i) != base + i || static_cast<dim_t>(logical(i)) != i) {
                    layout.valid = false;
                    break;
                }
            }
        }
        if (!layout.valid) return false;
        const auto best = argmax_partitions<Arch, Parts>(base, Count, dispatch);
        argmax_combine(value, index, best.value, best.index);
        return true;
    }
}

// Inverse CDF sampling with a caller-supplied draw in [0, 1).
template <class In>
FTT_HOST_DEVICE dim_t sample(const In &probabilities, float draw) {
    ftt::detail::require(!probabilities.empty() && draw >= 0 && draw < 1);
    const auto sum = ukernels::u_reduce(probabilities, 0.0f, [](float acc, auto p) {
        ftt::detail::require(float(p) >= 0);
        return acc + float(p);
    });
    ftt::detail::require(sum > 0 && sum < __builtin_huge_valf());
    auto target = draw * sum;
    dim_t last = 0;
    for (dim_t i = 0; i < probabilities.extent(0); ++i) {
        const auto p = float(probabilities(i));
        if (p > 0) {
            last = i;
            if (target < p) {
                return i;
            }
        }
        target -= p;
    }
    return last;
}
} // namespace ftt::kernels
