/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "tensor.h"
#include "vector_io.h"

namespace ftt {

// Three-level vectorization loop over a 1D range [0, count):
//   1) native_unroll_v<Arch, T> * native_lanes_v<Arch, T> group chunks
//   2) native_lanes_v<Arch, T> single-vector chunks
//   3) scalar tail elements
template <class Arch, class T, class GroupFn, class VecFn, class ScalarFn>
FTT_HOST_DEVICE constexpr void for_each_vector_chunk(dim_t count, GroupFn &&on_group, VecFn &&on_vec,
                                                     ScalarFn &&on_scalar) {
    constexpr dim_t kLanes = native_lanes_v<Arch, T>;
    constexpr dim_t kUnroll = native_unroll_v<Arch, T>;
    constexpr dim_t kGroup = kLanes * kUnroll;
    dim_t offset = 0;
    if constexpr (kUnroll > 1 && kLanes > 1) {
        for (; offset + kGroup <= count; offset += kGroup) {
            on_group(offset);
        }
    }
    if constexpr (kLanes > 1) {
        for (; offset + kLanes <= count; offset += kLanes) {
            on_vec(offset);
        }
    }
    for (; offset < count; ++offset) {
        on_scalar(offset);
    }
}

// Two-level vectorization loop over [0, count): single-vector chunks + scalar tail.
template <class Arch, class T, class VecFn, class ScalarFn>
FTT_HOST_DEVICE constexpr void for_each_vector_chunk(dim_t count, VecFn &&on_vec, ScalarFn &&on_scalar) {
    constexpr dim_t kLanes = native_lanes_v<Arch, T>;
    dim_t offset = 0;
    if constexpr (kLanes > 1) {
        for (; offset + kLanes <= count; offset += kLanes) {
            on_vec(offset);
        }
    }
    for (; offset < count; ++offset) {
        on_scalar(offset);
    }
}

// Load a 1D vector from a 1D tensor view at `offset`, using `vector_io_traits` when unit-strided.
template <class Vec, class Arch = generic_arch, class Tensor1D>
FTT_HOST_DEVICE constexpr Vec vload_at(const Tensor1D &view, dim_t offset) noexcept {
    static_assert(Tensor1D::rank() == 1, "vload_at requires a rank-1 tensor view");
    using T = typename Vec::element_type;
    if constexpr (detail::is_same<detail::remove_cvref_t<typename Tensor1D::value_type>, T>::value) {
        if (view.stride(0) == 1) {
            return vload_unaligned<Vec, Arch>(view.data() + offset);
        }
    }
    Vec result{};
    for (size_t i = 0; i < Vec::size(); ++i) {
        result.flat_at(static_cast<dim_t>(i)) = static_cast<T>(view(offset + static_cast<dim_t>(i)));
    }
    return result;
}

// Store a 1D vector into a 1D tensor view at `offset`, using `vector_io_traits` when unit-strided.
template <class Arch = generic_arch, class Tensor1D, class Vec>
FTT_HOST_DEVICE constexpr void vstore_at(Tensor1D &&view, dim_t offset, const Vec &value) noexcept {
    using ViewT = detail::remove_cvref_t<Tensor1D>;
    static_assert(ViewT::rank() == 1, "vstore_at requires a rank-1 tensor view");
    using Dst = typename ViewT::value_type;
    if constexpr (detail::is_same<Dst, typename Vec::element_type>::value) {
        if (view.stride(0) == 1) {
            vstore_unaligned<Arch>(view.data() + offset, value);
            return;
        }
    }
    for (size_t i = 0; i < Vec::size(); ++i) {
        view(offset + static_cast<dim_t>(i)) = static_cast<Dst>(value.flat_at(static_cast<dim_t>(i)));
    }
}

}  // namespace ftt
