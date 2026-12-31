/* Copyright 2019-2021 Canaan Inc.
 * Modified for FTT: C++17/20 arch-aware host and device vector operations.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "loop.h"
#include "vector_io.h"

namespace ftt {
namespace detail {
template <class T, size_t Rank, size_t Axis>
FTT_HOST_DEVICE constexpr dim_t broadcast_extent() noexcept {
    if constexpr (Axis + static_cast<size_t>(vector_rank_v<T>) < Rank) { return 1; }
    else { return T::shape().template at<Axis + static_cast<size_t>(vector_rank_v<T>) - Rank>(); }
}
template <class A, class B, size_t Rank, size_t Axis>
FTT_HOST_DEVICE constexpr dim_t broadcast_lane() noexcept {
    constexpr auto a = broadcast_extent<A, Rank, Axis>();
    constexpr auto b = broadcast_extent<B, Rank, Axis>();
    static_assert(a == b || a == 1 || b == 1, "Vector broadcast lanes must match");
    return a > b ? a : b;
}
template <class A, class B>
struct broadcast_arch {
    static_assert(!is_vector_v<A> || !is_vector_v<B> || is_same<vector_arch_t<A>, vector_arch_t<B>>::value,
                  "Vector operands must share the same architecture tag");
    using type = conditional_t<is_vector_v<A>, vector_arch_t<A>, vector_arch_t<B>>;
};
template <class E, class A, class B, class Seq> struct broadcast_vector;
template <class E, class A, class B, size_t... I>
struct broadcast_vector<E, A, B, index_sequence<I...>> {
    static constexpr size_t rank = sizeof...(I);
    using type = arch_vector<typename broadcast_arch<A, B>::type, E, broadcast_lane<A, B, rank, I>()...>;
};
template <class E, class A, class B>
using broadcast_vector_t = typename broadcast_vector<
    E, A, B, make_index_sequence<(vector_rank_v<A> > vector_rank_v<B> ? vector_rank_v<A> : vector_rank_v<B>)>>::type;
template <class A, class B>
using binary_element_t = conditional_t<is_vector_v<A>, element_or_scalar_t<A>, element_or_scalar_t<B>>;
template <class T, class Index, size_t... I>
FTT_HOST_DEVICE constexpr auto broadcast_index(const Index &index, index_sequence<I...>) noexcept {
    return make_shape((T::shape().template at<I>() == 1 ? dim_t(0)
                       : dim_value(index.template at<Index::rank() - T::rank() + I>()))...);
}
template <class T, class Index>
FTT_HOST_DEVICE constexpr auto broadcast_element(const T &value, const Index &index) noexcept {
    if constexpr (is_vector_v<T>) { return value(broadcast_index<T>(index, make_index_sequence<T::rank()>{})); }
    else { return value; }
}
template <template <class, class, math_policy> class Op, class Arch, math_policy Policy, class V>
FTT_HOST_DEVICE constexpr V map_unary(const V &input) noexcept {
    if constexpr (V::rank() > 1) {
        V result{};
        using Inner = remove_cvref_t<decltype(input.buffer()[0])>;
        for (size_t i = 0; i < static_cast<size_t>(V::shape().front()); ++i) {
            result.buffer()[i] = Op<Inner, Arch, Policy>{}(input.buffer()[i]);
        }
        return result;
    } else {
        V result{};
        for (size_t i = 0; i < V::size(); ++i) {
            result.flat_at(static_cast<dim_t>(i)) =
                Op<typename V::element_type, Arch, Policy>{}(input.flat_at(static_cast<dim_t>(i)));
        }
        return result;
    }
}
template <template <class, class, class> class Op, class Arch, class E, class A, class B>
FTT_HOST_DEVICE constexpr auto map_binary(const A &a, const B &b) noexcept {
    using result_type = broadcast_vector_t<E, A, B>;
    if constexpr (result_type::rank() > 1) {
        if constexpr (is_vector_v<A> && is_vector_v<B>) {
            if constexpr (A::shape() == B::shape()) {
                result_type result{};
                using InnerA = remove_cvref_t<decltype(a.buffer()[0])>;
                using InnerB = remove_cvref_t<decltype(b.buffer()[0])>;
                for (size_t i = 0; i < static_cast<size_t>(result_type::shape().front()); ++i) {
                    result.buffer()[i] = Op<InnerA, InnerB, Arch>{}(a.buffer()[i], b.buffer()[i]);
                }
                return result;
            }
        } else if constexpr (is_vector_v<A> && !is_vector_v<B>) {
            result_type result{};
            using InnerA = remove_cvref_t<decltype(a.buffer()[0])>;
            for (size_t i = 0; i < static_cast<size_t>(result_type::shape().front()); ++i) {
                result.buffer()[i] = Op<InnerA, B, Arch>{}(a.buffer()[i], b);
            }
            return result;
        } else if constexpr (!is_vector_v<A> && is_vector_v<B>) {
            result_type result{};
            using InnerB = remove_cvref_t<decltype(b.buffer()[0])>;
            for (size_t i = 0; i < static_cast<size_t>(result_type::shape().front()); ++i) {
                result.buffer()[i] = Op<A, InnerB, Arch>{}(a, b.buffer()[i]);
            }
            return result;
        }
    }
    result_type result{};
    for (size_t i = 0; i < result_type::size(); ++i) {
        const auto index = unravel_index(dim_t(i), result_type::shape());
        result(index) = Op<element_or_scalar_t<A>, element_or_scalar_t<B>, Arch>{}(
            broadcast_element(a, index), broadcast_element(b, index));
    }
    return result;
}
template <template <class, class, class, class> class Op, class Arch, class E, class A, class B, class C>
FTT_HOST_DEVICE constexpr auto map_ternary(const A &a, const B &b, const C &c) noexcept {
    using intermediate_type = conditional_t<is_vector_v<A> || is_vector_v<B>, broadcast_vector_t<E, A, B>, E>;
    using result_type = broadcast_vector_t<E, intermediate_type, C>;
    if constexpr (result_type::rank() > 1 && is_vector_v<A> && is_vector_v<B> && is_vector_v<C>) {
        if constexpr (A::shape() == B::shape() && B::shape() == C::shape()) {
            result_type result{};
            using InnerA = remove_cvref_t<decltype(a.buffer()[0])>;
            using InnerB = remove_cvref_t<decltype(b.buffer()[0])>;
            using InnerC = remove_cvref_t<decltype(c.buffer()[0])>;
            for (size_t i = 0; i < static_cast<size_t>(result_type::shape().front()); ++i) {
                result.buffer()[i] = Op<InnerA, InnerB, InnerC, Arch>{}(a.buffer()[i], b.buffer()[i], c.buffer()[i]);
            }
            return result;
        }
    }
    result_type result{};
    for (size_t i = 0; i < result_type::size(); ++i) {
        const auto index = unravel_index(dim_t(i), result_type::shape());
        result(index) = Op<element_or_scalar_t<A>, element_or_scalar_t<B>, element_or_scalar_t<C>, Arch>{}(
            broadcast_element(a, index), broadcast_element(b, index), broadcast_element(c, index));
    }
    return result;
}
template <template <class, class> class Op2>
struct binary_reducer_adapter {
    template <class A, class B, class>
    struct apply {
        FTT_HOST_DEVICE constexpr auto operator()(const A &a, const B &b) const noexcept { return Op2<A, B>{}(a, b); }
    };
};
}  // namespace detail

namespace vops {
#define FTT_VECTOR_UNARY(name, expression) \
    template <class T, class Arch = vector_arch_t<T>, math_policy Policy = math_policy::exact> struct name { \
        FTT_HOST_DEVICE constexpr auto operator()(const T &value) const noexcept { \
            if constexpr (is_vector_v<T>) { return detail::map_unary<name, Arch, Policy>(value); } \
            else { return static_cast<T>(expression); } \
        } \
    };
FTT_VECTOR_UNARY(abs, value < T(0) ? -value : value)
FTT_VECTOR_UNARY(copy, value)
FTT_VECTOR_UNARY(neg, -value)
FTT_VECTOR_UNARY(sign, (T(0) < value) - (value < T(0)))
FTT_VECTOR_UNARY(square, value * value)
FTT_VECTOR_UNARY(round, __builtin_nearbyint(double(value)))
#undef FTT_VECTOR_UNARY

#define FTT_VECTOR_MATH(name) \
    template <class T, class Arch = vector_arch_t<T>, math_policy Policy = math_policy::exact> struct name { \
        FTT_HOST_DEVICE constexpr auto operator()(const T &value) const noexcept { \
            if constexpr (is_vector_v<T>) { return detail::map_unary<name, Arch, Policy>(value); } \
            else if constexpr (!detail::is_integral<T>::value && sizeof(T) <= sizeof(float)) { \
                return static_cast<T>(__builtin_##name##f(float(value))); \
            } else { return static_cast<T>(__builtin_##name(double(value))); } \
        } \
    };
FTT_VECTOR_MATH(acos) FTT_VECTOR_MATH(acosh) FTT_VECTOR_MATH(asin) FTT_VECTOR_MATH(asinh)
FTT_VECTOR_MATH(ceil) FTT_VECTOR_MATH(cos) FTT_VECTOR_MATH(cosh) FTT_VECTOR_MATH(erf)
FTT_VECTOR_MATH(exp) FTT_VECTOR_MATH(floor) FTT_VECTOR_MATH(log) FTT_VECTOR_MATH(sin)
FTT_VECTOR_MATH(sinh) FTT_VECTOR_MATH(sqrt) FTT_VECTOR_MATH(tanh)
#undef FTT_VECTOR_MATH

template <class T, class Arch = vector_arch_t<T>, math_policy Policy = math_policy::exact> struct rsqrt {
    FTT_HOST_DEVICE constexpr auto operator()(const T &value) const noexcept {
        if constexpr (is_vector_v<T>) { return detail::map_unary<rsqrt, Arch, Policy>(value); }
        else { return static_cast<T>(T(1) / sqrt<T, Arch, Policy>{}(value)); }
    }
};
template <class T, class Arch = vector_arch_t<T>, math_policy Policy = math_policy::exact> struct sigmoid {
    FTT_HOST_DEVICE constexpr auto operator()(const T &value) const noexcept {
        if constexpr (is_vector_v<T>) { return detail::map_unary<sigmoid, Arch, Policy>(value); }
        else { return static_cast<T>(T(1) / (T(1) + exp<T, Arch, Policy>{}(static_cast<T>(-value)))); }
    }
};
template <class T, class Arch = vector_arch_t<T>, math_policy Policy = math_policy::exact> struct silu {
    FTT_HOST_DEVICE constexpr auto operator()(const T &value) const noexcept {
        if constexpr (is_vector_v<T>) { return detail::map_unary<silu, Arch, Policy>(value); }
        else { return static_cast<T>(value / (T(1) + exp<T, Arch, Policy>{}(static_cast<T>(-value)))); }
    }
};
template <class T, class Arch = vector_arch_t<T>, math_policy Policy = math_policy::exact>
using swish = silu<T, Arch, Policy>;

#define FTT_VECTOR_BINARY(name, expression) \
    template <class A, class B, class Arch = typename detail::broadcast_arch<A, B>::type> struct name { \
        FTT_HOST_DEVICE constexpr auto operator()(const A &a, const B &b) const noexcept { \
            if constexpr (is_vector_v<A> || is_vector_v<B>) { \
                return detail::map_binary<name, Arch, detail::binary_element_t<A, B>>(a, b); \
            } else { return expression; } \
        } \
    };
FTT_VECTOR_BINARY(add, a + b) FTT_VECTOR_BINARY(sub, a - b) FTT_VECTOR_BINARY(mul, a * b)
FTT_VECTOR_BINARY(div, a / b) FTT_VECTOR_BINARY(ceil_div, a / b + (a % b != 0))
FTT_VECTOR_BINARY(min, a < b ? a : b) FTT_VECTOR_BINARY(max, a > b ? a : b)
FTT_VECTOR_BINARY(pow, static_cast<A>(__builtin_pow(double(a), double(b))))
FTT_VECTOR_BINARY(swishb, static_cast<A>(double(a) / (1.0 + __builtin_exp(-double(a) * double(b)))))
FTT_VECTOR_BINARY(logical_and, bool(a) && bool(b))
FTT_VECTOR_BINARY(logical_or, bool(a) || bool(b))
FTT_VECTOR_BINARY(logical_xor, bool(a) != bool(b))
#undef FTT_VECTOR_BINARY

template <class A, class B, class Arch = typename detail::broadcast_arch<A, B>::type> struct mod {
    FTT_HOST_DEVICE constexpr auto operator()(const A &a, const B &b) const noexcept {
        if constexpr (is_vector_v<A> || is_vector_v<B>) {
            return detail::map_binary<mod, Arch, detail::binary_element_t<A, B>>(a, b);
        } else if constexpr (detail::is_integral<A>::value && detail::is_integral<B>::value) { return a % b; }
        else { return static_cast<A>(__builtin_fmod(double(a), double(b))); }
    }
};
template <class A, class B, class Arch = typename detail::broadcast_arch<A, B>::type> struct floor_mod {
    FTT_HOST_DEVICE constexpr auto operator()(const A &a, const B &b) const noexcept {
        if constexpr (is_vector_v<A> || is_vector_v<B>) {
            return detail::map_binary<floor_mod, Arch, detail::binary_element_t<A, B>>(a, b);
        } else if constexpr (detail::is_integral<A>::value && detail::is_integral<B>::value) {
            const auto remainder = a % b;
            return remainder != 0 && ((remainder < 0) != (b < 0)) ? remainder + b : remainder;
        } else { return static_cast<A>(double(a) - __builtin_floor(double(a) / double(b)) * double(b)); }
    }
};
#define FTT_VECTOR_COMPARE(name, expression) \
    template <class A, class B, class Arch = typename detail::broadcast_arch<A, B>::type> struct name { \
        FTT_HOST_DEVICE constexpr auto operator()(const A &a, const B &b) const noexcept { \
            if constexpr (is_vector_v<A> || is_vector_v<B>) { return detail::map_binary<name, Arch, bool>(a, b); } \
            else { return bool(expression); } \
        } \
    };
FTT_VECTOR_COMPARE(equal, a == b) FTT_VECTOR_COMPARE(not_equal, a != b)
FTT_VECTOR_COMPARE(less, a < b) FTT_VECTOR_COMPARE(less_or_equal, a <= b)
FTT_VECTOR_COMPARE(greater, a > b) FTT_VECTOR_COMPARE(greater_or_equal, a >= b)
#undef FTT_VECTOR_COMPARE

template <class A, class B, class C, class Arch = typename detail::broadcast_arch<typename detail::conditional_t<is_vector_v<A>, A, B>, C>::type>
struct mul_add {
    FTT_HOST_DEVICE constexpr auto operator()(const A &a, const B &b, const C &c) const noexcept {
        if constexpr (is_vector_v<A> || is_vector_v<B> || is_vector_v<C>) {
            return detail::map_ternary<mul_add, Arch, element_or_scalar_t<C>>(a, b, c);
        } else { return static_cast<C>(a * b) + c; }
    }
};
template <class A, class B, class C, class Arch = typename detail::broadcast_arch<typename detail::conditional_t<is_vector_v<A>, A, B>, C>::type>
using fma = mul_add<A, B, C, Arch>;

template <class A, class B, class C, class Arch = typename detail::broadcast_arch<typename detail::conditional_t<is_vector_v<A>, A, B>, C>::type>
struct mul_sub {
    FTT_HOST_DEVICE constexpr auto operator()(const A &a, const B &b, const C &c) const noexcept {
        if constexpr (is_vector_v<A> || is_vector_v<B> || is_vector_v<C>) {
            return detail::map_ternary<mul_sub, Arch, element_or_scalar_t<C>>(a, b, c);
        } else { return static_cast<C>(a * b) - c; }
    }
};
template <class C, class A, class B, class Arch = typename detail::broadcast_arch<A, B>::type> struct where {
    FTT_HOST_DEVICE constexpr auto operator()(const C &condition, const A &a, const B &b) const noexcept {
        if constexpr (is_vector_v<C> || is_vector_v<A> || is_vector_v<B>) {
            return detail::map_ternary<where, Arch, detail::binary_element_t<A, B>>(condition, a, b);
        } else { return condition ? a : b; }
    }
};
template <class V, class T, class Arch = vector_arch_t<V>> struct clamp {
    FTT_HOST_DEVICE constexpr auto operator()(const V &value, const T &lower, const T &upper) const noexcept {
        return min<V, T, Arch>{}(max<V, T, Arch>{}(value, lower), upper);
    }
};
template <template <class, class, class> class Op, class R, class V, class Arch = vector_arch_t<V>> struct reduce {
    FTT_HOST_DEVICE constexpr R operator()(const V &value, R seed) const noexcept {
        if constexpr (vector_rank_v<V> > 1) {
            using Inner = detail::remove_cvref_t<decltype(value.buffer()[0])>;
            for (size_t i = 0; i < static_cast<size_t>(V::shape().front()); ++i) {
                seed = reduce<Op, R, Inner, Arch>{}(value.buffer()[i], seed);
            }
            return seed;
        } else if constexpr (is_vector_v<V>) {
            for (size_t i = 0; i < V::size(); ++i) {
                seed = Op<R, typename V::element_type, Arch>{}(seed, value.flat_at(static_cast<dim_t>(i)));
            }
            return seed;
        } else { return Op<R, V, Arch>{}(seed, value); }
    }
    FTT_HOST_DEVICE constexpr R operator()(const V &value) const noexcept {
        if constexpr (vector_rank_v<V> > 1) {
            using Inner = detail::remove_cvref_t<decltype(value.buffer()[0])>;
            R seed = reduce<Op, R, Inner, Arch>{}(value.buffer()[0]);
            for (size_t i = 1; i < static_cast<size_t>(V::shape().front()); ++i) {
                seed = reduce<Op, R, Inner, Arch>{}(value.buffer()[i], seed);
            }
            return seed;
        } else if constexpr (is_vector_v<V>) {
            R seed = static_cast<R>(value.flat_at(0));
            for (size_t i = 1; i < V::size(); ++i) {
                seed = Op<R, typename V::element_type, Arch>{}(seed, value.flat_at(static_cast<dim_t>(i)));
            }
            return seed;
        } else { return static_cast<R>(value); }
    }
};
template <class From, class To, class Arch = vector_arch_t<From>> struct cast_elem {
    FTT_HOST_DEVICE constexpr auto operator()(const From &value) const noexcept {
        if constexpr (!is_vector_v<From>) { return static_cast<To>(value); }
        else {
            using E = typename From::element_type;
            if constexpr (detail::is_same<E, bool>::value || detail::is_same<To, bool>::value || sizeof(E) == sizeof(To)) {
                replace_element_t<From, To> result{};
                for (size_t i = 0; i < From::size(); ++i) {
                    result.flat_at(static_cast<dim_t>(i)) = static_cast<To>(value.flat_at(static_cast<dim_t>(i)));
                }
                return result;
            } else if constexpr ((sizeof(E) < sizeof(To) && From::rank() > 1) || (sizeof(E) > sizeof(To) && From::rank() > 2)) {
                using Inner = detail::remove_cvref_t<decltype(value(0_dim))>;
                using ResultInner = decltype(cast_elem<Inner, To, Arch>{}(value(0_dim)));
                prepend_lanes_t<ResultInner, From::shape().front()> result{};
                for (dim_t i = 0; i < From::shape().front(); ++i) { result(i) = cast_elem<Inner, To, Arch>{}(value(i)); }
                return result;
            } else if constexpr (sizeof(E) > sizeof(To)) {
                static_assert(From::rank() == 2 && From::shape().front() == sizeof(E) / sizeof(To),
                              "Narrow cast requires a leading size-ratio axis");
                arch_vector<Arch, To, From::size()> result{};
                for (size_t i = 0; i < From::size(); ++i) {
                    result.flat_at(static_cast<dim_t>(i)) = static_cast<To>(value.flat_at(static_cast<dim_t>(i)));
                }
                return result;
            } else {
                static_assert(From::size() % (sizeof(To) / sizeof(E)) == 0, "Wide cast lanes must divide the size ratio");
                arch_vector<Arch, To, sizeof(To) / sizeof(E), From::size() / (sizeof(To) / sizeof(E))> result{};
                for (size_t i = 0; i < From::size(); ++i) {
                    result.flat_at(static_cast<dim_t>(i)) = static_cast<To>(value.flat_at(static_cast<dim_t>(i)));
                }
                return result;
            }
        }
    }
};
}  // namespace vops

// Arch-aware vector dispatch helpers.
template <class Arch = generic_arch, math_policy Policy = math_policy::exact, class T>
FTT_HOST_DEVICE constexpr auto vexp(const T &x) noexcept { return vops::exp<T, Arch, Policy>{}(x); }
template <class Arch = generic_arch, math_policy Policy = math_policy::exact, class T>
FTT_HOST_DEVICE constexpr auto vrsqrt(const T &x) noexcept { return vops::rsqrt<T, Arch, Policy>{}(x); }
template <class Arch = generic_arch, math_policy Policy = math_policy::exact, class T>
FTT_HOST_DEVICE constexpr auto vsigmoid(const T &x) noexcept { return vops::sigmoid<T, Arch, Policy>{}(x); }
template <class Arch = generic_arch, math_policy Policy = math_policy::exact, class T>
FTT_HOST_DEVICE constexpr auto vsilu(const T &x) noexcept { return vops::silu<T, Arch, Policy>{}(x); }
template <class Arch = generic_arch, class A, class B>
FTT_HOST_DEVICE constexpr auto vadd(const A &a, const B &b) noexcept { return vops::add<A, B, Arch>{}(a, b); }
template <class Arch = generic_arch, class A, class B>
FTT_HOST_DEVICE constexpr auto vsub(const A &a, const B &b) noexcept { return vops::sub<A, B, Arch>{}(a, b); }
template <class Arch = generic_arch, class A, class B>
FTT_HOST_DEVICE constexpr auto vmul(const A &a, const B &b) noexcept { return vops::mul<A, B, Arch>{}(a, b); }
template <class Arch = generic_arch, class A, class B>
FTT_HOST_DEVICE constexpr auto vmin(const A &a, const B &b) noexcept { return vops::min<A, B, Arch>{}(a, b); }
template <class Arch = generic_arch, class A, class B>
FTT_HOST_DEVICE constexpr auto vmax(const A &a, const B &b) noexcept { return vops::max<A, B, Arch>{}(a, b); }
template <class Arch = generic_arch, class A, class B, class C>
FTT_HOST_DEVICE constexpr auto vfma(const A &a, const B &b, const C &c) noexcept {
    return vops::mul_add<A, B, C, Arch>{}(a, b, c);
}
template <class Arch = generic_arch, class R, class V>
FTT_HOST_DEVICE constexpr R vreduce_sum(const V &v, R seed) noexcept { return vops::reduce<vops::add, R, V, Arch>{}(v, seed); }
template <class Arch = generic_arch, class R, class V>
FTT_HOST_DEVICE constexpr R vreduce_sum(const V &v) noexcept { return vops::reduce<vops::add, R, V, Arch>{}(v); }
template <class Arch = generic_arch, class R, class V>
FTT_HOST_DEVICE constexpr R vreduce_max(const V &v, R seed) noexcept { return vops::reduce<vops::max, R, V, Arch>{}(v, seed); }
template <class Arch = generic_arch, class R, class V>
FTT_HOST_DEVICE constexpr R vreduce_max(const V &v) noexcept { return vops::reduce<vops::max, R, V, Arch>{}(v); }

#define FTT_VECTOR_UNARY_FUNCTION(name) \
    template <class T, detail::enable_if_t<is_vector_v<T>, int> = 0> \
    FTT_HOST_DEVICE constexpr auto name(const T &value) noexcept { return vops::name<T>{}(value); }
FTT_VECTOR_UNARY_FUNCTION(abs) FTT_VECTOR_UNARY_FUNCTION(copy) FTT_VECTOR_UNARY_FUNCTION(neg)
FTT_VECTOR_UNARY_FUNCTION(sign) FTT_VECTOR_UNARY_FUNCTION(square) FTT_VECTOR_UNARY_FUNCTION(acos)
FTT_VECTOR_UNARY_FUNCTION(acosh) FTT_VECTOR_UNARY_FUNCTION(asin) FTT_VECTOR_UNARY_FUNCTION(asinh)
FTT_VECTOR_UNARY_FUNCTION(ceil) FTT_VECTOR_UNARY_FUNCTION(cos) FTT_VECTOR_UNARY_FUNCTION(cosh)
FTT_VECTOR_UNARY_FUNCTION(erf) FTT_VECTOR_UNARY_FUNCTION(exp) FTT_VECTOR_UNARY_FUNCTION(floor)
FTT_VECTOR_UNARY_FUNCTION(log) FTT_VECTOR_UNARY_FUNCTION(round) FTT_VECTOR_UNARY_FUNCTION(rsqrt)
FTT_VECTOR_UNARY_FUNCTION(sigmoid) FTT_VECTOR_UNARY_FUNCTION(silu) FTT_VECTOR_UNARY_FUNCTION(sin)
FTT_VECTOR_UNARY_FUNCTION(sinh) FTT_VECTOR_UNARY_FUNCTION(sqrt) FTT_VECTOR_UNARY_FUNCTION(tanh)
FTT_VECTOR_UNARY_FUNCTION(swish)
#undef FTT_VECTOR_UNARY_FUNCTION

#define FTT_SCALAR_UNARY_FUNCTION(name) \
    template <class T, detail::enable_if_t<!is_vector_v<T> && !is_fixed_dim_v<T> && !is_dimensions_v<T>, int> = 0> \
    FTT_HOST_DEVICE constexpr auto name(const T &value) noexcept { return vops::name<T>{}(value); }
FTT_SCALAR_UNARY_FUNCTION(copy) FTT_SCALAR_UNARY_FUNCTION(neg) FTT_SCALAR_UNARY_FUNCTION(sign)
FTT_SCALAR_UNARY_FUNCTION(square) FTT_SCALAR_UNARY_FUNCTION(acos) FTT_SCALAR_UNARY_FUNCTION(acosh)
FTT_SCALAR_UNARY_FUNCTION(asin) FTT_SCALAR_UNARY_FUNCTION(asinh) FTT_SCALAR_UNARY_FUNCTION(ceil)
FTT_SCALAR_UNARY_FUNCTION(cos) FTT_SCALAR_UNARY_FUNCTION(cosh) FTT_SCALAR_UNARY_FUNCTION(erf)
FTT_SCALAR_UNARY_FUNCTION(floor) FTT_SCALAR_UNARY_FUNCTION(round) FTT_SCALAR_UNARY_FUNCTION(sin)
FTT_SCALAR_UNARY_FUNCTION(sinh) FTT_SCALAR_UNARY_FUNCTION(tanh) FTT_SCALAR_UNARY_FUNCTION(swish)
#if !defined(FTT_ARCH_NVIDIA) && !defined(FTT_ARCH_ILUVATAR)
FTT_SCALAR_UNARY_FUNCTION(abs) FTT_SCALAR_UNARY_FUNCTION(exp) FTT_SCALAR_UNARY_FUNCTION(log)
FTT_SCALAR_UNARY_FUNCTION(rsqrt) FTT_SCALAR_UNARY_FUNCTION(sqrt)
#endif
#undef FTT_SCALAR_UNARY_FUNCTION

#define FTT_VECTOR_BINARY_FUNCTION(name) \
    template <class A, class B, detail::enable_if_t<is_vector_v<A> || is_vector_v<B>, int> = 0> \
    FTT_HOST_DEVICE constexpr auto name(const A &a, const B &b) noexcept { return vops::name<A, B>{}(a, b); }
FTT_VECTOR_BINARY_FUNCTION(add) FTT_VECTOR_BINARY_FUNCTION(sub) FTT_VECTOR_BINARY_FUNCTION(mul)
FTT_VECTOR_BINARY_FUNCTION(div) FTT_VECTOR_BINARY_FUNCTION(mod) FTT_VECTOR_BINARY_FUNCTION(floor_mod)
FTT_VECTOR_BINARY_FUNCTION(ceil_div) FTT_VECTOR_BINARY_FUNCTION(min) FTT_VECTOR_BINARY_FUNCTION(max)
FTT_VECTOR_BINARY_FUNCTION(pow) FTT_VECTOR_BINARY_FUNCTION(swishb) FTT_VECTOR_BINARY_FUNCTION(logical_and)
FTT_VECTOR_BINARY_FUNCTION(logical_or) FTT_VECTOR_BINARY_FUNCTION(logical_xor)
FTT_VECTOR_BINARY_FUNCTION(equal) FTT_VECTOR_BINARY_FUNCTION(not_equal)
FTT_VECTOR_BINARY_FUNCTION(less) FTT_VECTOR_BINARY_FUNCTION(less_or_equal)
FTT_VECTOR_BINARY_FUNCTION(greater) FTT_VECTOR_BINARY_FUNCTION(greater_or_equal)
#undef FTT_VECTOR_BINARY_FUNCTION

#define FTT_SCALAR_BINARY_FUNCTION(name) \
    template <class A, class B, detail::enable_if_t<!is_vector_v<A> && !is_vector_v<B> && !is_dimensions_v<A> && !is_dimensions_v<B>, int> = 0> \
    FTT_HOST_DEVICE constexpr auto name(const A &a, const B &b) noexcept { return vops::name<A, B>{}(a, b); }
FTT_SCALAR_BINARY_FUNCTION(add) FTT_SCALAR_BINARY_FUNCTION(sub) FTT_SCALAR_BINARY_FUNCTION(mul)
FTT_SCALAR_BINARY_FUNCTION(div) FTT_SCALAR_BINARY_FUNCTION(mod) FTT_SCALAR_BINARY_FUNCTION(floor_mod)
FTT_SCALAR_BINARY_FUNCTION(pow) FTT_SCALAR_BINARY_FUNCTION(swishb) FTT_SCALAR_BINARY_FUNCTION(logical_and)
FTT_SCALAR_BINARY_FUNCTION(logical_or) FTT_SCALAR_BINARY_FUNCTION(logical_xor)
FTT_SCALAR_BINARY_FUNCTION(equal) FTT_SCALAR_BINARY_FUNCTION(not_equal)
FTT_SCALAR_BINARY_FUNCTION(less) FTT_SCALAR_BINARY_FUNCTION(less_or_equal)
FTT_SCALAR_BINARY_FUNCTION(greater) FTT_SCALAR_BINARY_FUNCTION(greater_or_equal)
#undef FTT_SCALAR_BINARY_FUNCTION

#if !defined(FTT_ARCH_NVIDIA) && !defined(FTT_ARCH_ILUVATAR)
template <class A, class B, detail::enable_if_t<!is_vector_v<A> && !is_vector_v<B> && !(is_dimension_v<A> && is_dimension_v<B>), int> = 0>
FTT_HOST_DEVICE constexpr auto min(const A &a, const B &b) noexcept { return vops::min<A, B>{}(a, b); }
template <class A, class B, detail::enable_if_t<!is_vector_v<A> && !is_vector_v<B> && !(is_dimension_v<A> && is_dimension_v<B>), int> = 0>
FTT_HOST_DEVICE constexpr auto max(const A &a, const B &b) noexcept { return vops::max<A, B>{}(a, b); }
#endif
template <class C, class A, class B, detail::enable_if_t<!detail::is_static_bool<C>::value && !(detail::is_boolean_condition<C>::value && is_dimension_v<A> && is_dimension_v<B>), int> = 0>
FTT_HOST_DEVICE constexpr auto where(const C &condition, const A &a, const B &b) noexcept { return vops::where<C, A, B>{}(condition, a, b); }
template <class V, class T, detail::enable_if_t<!(is_dimension_v<V> && is_dimension_v<T>), int> = 0>
FTT_HOST_DEVICE constexpr auto clamp(const V &value, const T &lower, const T &upper) noexcept { return vops::clamp<V, T>{}(value, lower, upper); }
template <class A, class B, class C> FTT_HOST_DEVICE constexpr auto mul_add(const A &a, const B &b, const C &c) noexcept { return vops::mul_add<A, B, C>{}(a, b, c); }
template <class A, class B, class C> FTT_HOST_DEVICE constexpr auto mul_sub(const A &a, const B &b, const C &c) noexcept { return vops::mul_sub<A, B, C>{}(a, b, c); }
template <class To, class From> FTT_HOST_DEVICE constexpr auto cast_elem(const From &value) noexcept { return vops::cast_elem<From, To>{}(value); }
template <class To, class From> FTT_HOST_DEVICE constexpr auto cast(const From &value) noexcept { return cast_elem<element_or_scalar_t<To>>(value); }
template <template <class, class, class> class Op, class R, class V, class Arch = vector_arch_t<V>>
FTT_HOST_DEVICE constexpr R reduce(const V &value, R seed) noexcept { return vops::reduce<Op, R, V, Arch>{}(value, seed); }
template <template <class, class, class> class Op, class R, class V, class Arch = vector_arch_t<V>>
FTT_HOST_DEVICE constexpr R reduce(const V &value) noexcept { return vops::reduce<Op, R, V, Arch>{}(value); }
template <template <class, class> class Op2, class R, class V>
FTT_HOST_DEVICE constexpr R reduce(const V &value, R seed) noexcept {
    return vops::reduce<detail::binary_reducer_adapter<Op2>::template apply, R, V, vector_arch_t<V>>{}(value, seed);
}
template <template <class, class> class Op2, class R, class V>
FTT_HOST_DEVICE constexpr R reduce(const V &value) noexcept {
    return vops::reduce<detail::binary_reducer_adapter<Op2>::template apply, R, V, vector_arch_t<V>>{}(value);
}
#define FTT_VECTOR_REDUCE_FUNCTION(name, op) \
    template <class R, class V, class Arch = vector_arch_t<V>> \
    FTT_HOST_DEVICE constexpr R name(const V &value, R seed) noexcept { return reduce<vops::op, R, V, Arch>(value, seed); } \
    template <class R, class V, class Arch = vector_arch_t<V>> \
    FTT_HOST_DEVICE constexpr R name(const V &value) noexcept { return reduce<vops::op, R, V, Arch>(value); }
FTT_VECTOR_REDUCE_FUNCTION(reduce_sum, add)
FTT_VECTOR_REDUCE_FUNCTION(reduce_min, min)
FTT_VECTOR_REDUCE_FUNCTION(reduce_max, max)
#undef FTT_VECTOR_REDUCE_FUNCTION

template <class V, detail::enable_if_t<is_vector_v<V>, int> = 0>
FTT_HOST_DEVICE constexpr auto operator-(const V &value) noexcept { return neg(value); }
#define FTT_VECTOR_OPERATOR(op, name) \
    template <class A, class B, detail::enable_if_t<is_vector_v<A> || is_vector_v<B>, int> = 0> \
    FTT_HOST_DEVICE constexpr auto operator op(const A &a, const B &b) noexcept { return name(a, b); } \
    template <class A, class B, detail::enable_if_t<is_vector_v<A>, int> = 0> \
    FTT_HOST_DEVICE constexpr A &operator op##=(A &a, const B &b) noexcept { a = name(a, b); return a; }
FTT_VECTOR_OPERATOR(+, add) FTT_VECTOR_OPERATOR(-, sub) FTT_VECTOR_OPERATOR(*, mul)
FTT_VECTOR_OPERATOR(/, div) FTT_VECTOR_OPERATOR(%, mod)
#undef FTT_VECTOR_OPERATOR
}  // namespace ftt

#include "vector_mma.h"
