/* Copyright 2019-2021 Canaan Inc.
 * Modified for FTT: C++17/20 vector inner/outer products and register MMA.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "vector_ops.h"

namespace ftt {

template <class A, class B, class Arch = vector_arch_t<A>>
FTT_HOST_DEVICE constexpr auto inner_product(const A &a, const B &b) noexcept {
    static_assert(A::shape() == B::shape(), "Inner product shapes must match");
    using E = typename A::element_type;
    using Acc = detail::conditional_t<!detail::is_integral<E>::value && sizeof(E) < sizeof(float), float, E>;
    if constexpr (detail::is_same<E, Acc>::value && detail::is_same<E, typename B::element_type>::value &&
                  is_vector_v<A> && is_vector_v<B>) {
        return vreduce_sum<Arch, Acc>(vmul<Arch>(a, b));
    } else {
        Acc result{};
        for (size_t i = 0; i < A::size(); ++i) {
            result += static_cast<Acc>(a.flat_at(static_cast<dim_t>(i)))
                    * static_cast<Acc>(b.flat_at(static_cast<dim_t>(i)));
        }
        return static_cast<E>(result);
    }
}

template <class A, class B>
FTT_HOST_DEVICE constexpr auto outer_product(const A &a, const B &b) noexcept {
    static_assert(A::rank() == 1 && B::rank() == 1, "Outer product requires one-dimensional vectors");
    vector<typename A::element_type, A::size(), B::size()> result{};
    for (size_t i = 0; i < A::size(); ++i) {
        for (size_t j = 0; j < B::size(); ++j) {
            result(static_cast<dim_t>(i), static_cast<dim_t>(j)) = a(static_cast<dim_t>(i)) * b(static_cast<dim_t>(j));
        }
    }
    return result;
}

template <bool AccC, bool TransA = false, class A, class B, class C>
FTT_HOST_DEVICE constexpr C vmma(const A &a, const B &b, const C &c) noexcept {
    static_assert(A::rank() == 2 && B::rank() == 2 && C::rank() == 2, "MMA requires two-dimensional vectors");
    static_assert(A::shape().at(TransA ? 0 : 1) == B::shape().at(0), "MMA inner dimensions must match");
    static_assert(A::shape().at(TransA ? 1 : 0) == C::shape().at(0) && B::shape().at(1) == C::shape().at(1),
                  "MMA output dimensions must match");
    C result = AccC ? c : C{};
    for (dim_t m = 0; m < C::shape().at(0); ++m) {
        for (dim_t k = 0; k < B::shape().at(0); ++k) {
            for (dim_t n = 0; n < C::shape().at(1); ++n) {
                const auto product = static_cast<typename C::element_type>((TransA ? a(k, m) : a(m, k)) * b(k, n));
                result(m, n) = static_cast<typename C::element_type>(result(m, n)) + product;
            }
        }
    }
    return result;
}

namespace vector_ops {
template <class V> struct vload_scalar {
    template <class U> FTT_HOST_DEVICE constexpr V operator()(const U &value) const noexcept {
        return V::from_scalar(value);
    }
};
template <class V, class U, class Arch = vector_arch_t<V>> struct vunaligned_load {
    FTT_HOST_DEVICE constexpr V operator()(const U *source) const noexcept {
        if constexpr (detail::is_same<U, typename V::element_type>::value) {
            return vload_unaligned<V, Arch>(source);
        } else {
            return V::unaligned_load_from(source);
        }
    }
};
template <bool AccC, bool TransA, class A, class B, class C> struct vmma {
    FTT_HOST_DEVICE constexpr C operator()(const A &a, const B &b, const C &c) const noexcept {
        return ftt::vmma<AccC, TransA>(a, b, c);
    }
};
}  // namespace vector_ops

}  // namespace ftt
