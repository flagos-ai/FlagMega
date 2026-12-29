/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "detail/shape_storage.h"
#include "detail/tensor_storage.h"
#include <type_traits>

namespace ftt {
template <class T, class TShape, class TStrides, bool View> class basic_tensor;
template <class T, class S, class St = decltype(default_strides(S{}))>
using tensor = basic_tensor<T, S, St, false>;
template <class T, class S, class St = decltype(default_strides(S{}))>
using tensor_view = basic_tensor<T, S, St, true>;

template <class T, class S, class St>
FTT_HOST_DEVICE constexpr auto make_span(T *data, const S &shape, const St &strides) noexcept {
    return span<T, max_size_v<S, St>>(data, size_t(linear_size(shape, strides)));
}

template <class T, class S, class St>
FTT_HOST_DEVICE constexpr auto make_tensor_view_from_address(T *data, const S &shape, const St &strides) noexcept {
    return tensor_view<T, S, St>(make_span(data, shape, strides), shape, strides);
}
template <class T, class S>
FTT_HOST_DEVICE constexpr auto make_tensor_view_from_address(T *data, const S &shape) noexcept {
    return make_tensor_view_from_address(data, shape, default_strides(shape));
}

namespace detail {
template <class B>
FTT_HOST_DEVICE constexpr auto buffer_data(B &buffer) noexcept -> decltype(buffer.data()) { return buffer.data(); }
template <class T>
FTT_HOST_DEVICE constexpr T *buffer_data(T *data) noexcept { return data; }
template <class B>
FTT_HOST_DEVICE constexpr auto check_buffer(const B &buffer, size_t size) noexcept -> decltype(buffer.size(), void()) {
    require(size <= buffer.size());
}
template <class T, size_t N>
FTT_HOST_DEVICE constexpr void check_buffer(const T (&)[N], size_t size) noexcept { require(size <= N); }
template <class T>
FTT_HOST_DEVICE constexpr void check_buffer(T *const &, size_t) noexcept {}

template <class S, class St, class U, dim_t Axis>
FTT_HOST_DEVICE constexpr auto broadcast_stride(const S &shape, const St &strides, const U &target) noexcept {
    constexpr dim_t source = Axis - (U::rank() - S::rank());
    if constexpr (source < 0) {
        return dim_zero;
    } else {
        const auto old_extent = shape.template at<source>();
        require(old_extent == dim_one || old_extent == target.template at<Axis>());
        return where(old_extent == dim_one, dim_zero, strides.template at<source>());
    }
}
} // namespace detail

template <class T = void, class B, class S, class St>
FTT_HOST_DEVICE constexpr auto make_tensor_view(B &&buffer, const S &shape, const St &strides) noexcept {
    auto *ptr = detail::buffer_data(buffer);
    using element = std::conditional_t<std::is_void_v<T>, std::remove_pointer_t<decltype(ptr)>, T>;
    detail::check_buffer(buffer, size_t(linear_size(shape, strides)));
    return make_tensor_view_from_address<element>(ptr, shape, strides);
}
template <class T = void, class B, class S>
FTT_HOST_DEVICE constexpr auto make_tensor_view(B &&buffer, const S &shape) noexcept {
    return make_tensor_view<T>(static_cast<B &&>(buffer), shape, default_strides(shape));
}
template <class T, class S>
FTT_HOST_DEVICE constexpr auto make_tensor_view(T *data) noexcept { return tensor_view<T, S>(data); }

template <class T, class TShape, class TStrides, bool View>
class basic_tensor : public detail::tensor_size_impl<TShape, TStrides>,
                     private detail::tensor_storage<T, max_size_v<TShape, TStrides>, View> {
    using dimensions = detail::tensor_size_impl<TShape, TStrides>;
    using storage = detail::tensor_storage<T, max_size_v<TShape, TStrides>, View>;

  public:
    static_assert(TShape::rank() == TStrides::rank(), "Shape and strides ranks must match");
    static constexpr bool IsTensor = true;
    static constexpr bool IsView = View;
    using element_type = T;
    using value_type = std::remove_cv_t<T>;
    using shape_type = TShape;
    using strides_type = TStrides;
    using buffer_type = typename storage::buffer_type;
    using dimensions::extent;
    using dimensions::rank;
    using dimensions::shape;
    using dimensions::size;
    using dimensions::stride;
    using dimensions::strides;
    using storage::buffer;
    using storage::elements;

    template <bool V = View, detail::enable_if_t<!V, int> = 0>
    FTT_HOST_DEVICE constexpr explicit basic_tensor(TShape shape = {}, TStrides strides = {}) noexcept
        : dimensions(shape, strides), storage() {}

    FTT_HOST_DEVICE constexpr basic_tensor(buffer_type buffer, TShape shape, TStrides strides) noexcept
        : dimensions(shape, strides), storage(in_place, buffer) {
        detail::require(buffer.size() >= size_t(linear_size(shape, strides)));
    }

    template <bool V = View, detail::enable_if_t<V && TShape::is_fixed() && TStrides::is_fixed(), int> = 0>
    FTT_HOST_DEVICE constexpr explicit basic_tensor(T *data) noexcept : basic_tensor(buffer_type(data), {}, {}) {}

    template <class U, detail::enable_if_t<View && std::is_same_v<T, const U> && !std::is_const_v<U>, int> = 0>
    FTT_HOST_DEVICE constexpr basic_tensor(const tensor_view<U, TShape, TStrides> &other) noexcept
        : basic_tensor(make_span<T>(other.data(), other.shape(), other.strides()), other.shape(), other.strides()) {}

    FTT_HOST_DEVICE constexpr T *data() noexcept { return elements().data(); }
    FTT_HOST_DEVICE constexpr auto data() const noexcept { return elements().data(); }
    FTT_HOST_DEVICE constexpr bool empty() const noexcept { return size() == 0; }

    template <class I, detail::enable_if_t<is_dimensions_v<I>, int> = 0>
    FTT_HOST_DEVICE constexpr decltype(auto) operator()(const I &index) const noexcept {
        const auto normalized = positive_index(index, shape());
        detail::require(in_bound(normalized, shape()));
        return data()[dim_value(linear_offset(normalized, strides()))];
    }
    template <class... I, detail::enable_if_t<(is_dimension_v<I> && ...), int> = 0>
    FTT_HOST_DEVICE constexpr decltype(auto) operator()(const I &...index) const noexcept {
        return (*this)(make_dims(index...));
    }
    template <class... I, bool V = View, detail::enable_if_t<!V, int> = 0>
    FTT_HOST_DEVICE constexpr T &operator()(const I &...index) noexcept {
        return const_cast<T &>(static_cast<const basic_tensor &>(*this)(index...));
    }

    FTT_HOST_DEVICE constexpr auto view() noexcept { return make_tensor_view_from_address(data(), shape(), strides()); }
    FTT_HOST_DEVICE constexpr auto view() const noexcept { return make_tensor_view_from_address(data(), shape(), strides()); }
    FTT_HOST_DEVICE constexpr auto as_const() const noexcept {
        return make_tensor_view_from_address<const T>(data(), shape(), strides());
    }

    template <class I, class S>
    FTT_HOST_DEVICE constexpr auto view(const I &index, const S &sub_shape) const noexcept {
        static_assert(I::rank() == rank() && S::rank() == rank(), "Subview ranks must match");
        const auto origin = positive_index(index, shape());
        for (dim_t axis = 0; axis < rank(); ++axis) {
            detail::require(origin.at(axis) >= 0 && sub_shape.at(axis) >= 0 &&
                            origin.at(axis) <= extent(axis) && sub_shape.at(axis) <= extent(axis) - origin.at(axis));
        }
        return make_tensor_view_from_address(address(origin, sub_shape.length()), sub_shape, strides());
    }
    template <class I>
    FTT_HOST_DEVICE constexpr auto view(const I &index) const noexcept {
        static_assert(I::rank() <= rank(), "Prefix rank exceeds tensor rank");
        const auto prefix_shape = shape().template slice<0, I::rank()>();
        const auto origin = positive_index(index, prefix_shape);
        detail::require(in_bound(origin, prefix_shape));
        const auto sub_shape = shape().template slice<I::rank()>();
        const auto sub_strides = strides().template slice<I::rank()>();
        const auto offset = dim_value(linear_offset(origin, strides().template slice<0, I::rank()>()));
        return make_tensor_view_from_address(sub_shape.length() && offset ? data() + offset : data(),
                                             sub_shape, sub_strides);
    }
    template <dim_t Axis, class E>
    FTT_HOST_DEVICE constexpr auto slice(dim_t offset, const E &count) const noexcept {
        constexpr dim_t axis = Axis < 0 ? Axis + rank() : Axis;
        return view(make_zeros_dims<rank()>().template replace_at<axis>(offset),
                    shape().template replace_at<axis>(count));
    }
    template <dim_t Extent>
    FTT_HOST_DEVICE constexpr auto slice(dim_t offset) const noexcept { return slice<0>(offset, fixed_dim_v<Extent>); }
    FTT_HOST_DEVICE constexpr auto row(dim_t index) const noexcept { return view(make_dims(index)); }
    template <dim_t BM, dim_t BN>
    FTT_HOST_DEVICE constexpr auto subtile(dim_t m0, dim_t n0) const noexcept {
        static_assert(rank() == 2, "subtile requires a matrix");
        return view(make_dims(m0, n0), fixed_shape_v<BM, BN>);
    }
    template <class S>
    FTT_HOST_DEVICE constexpr auto reshape(const S &new_shape) const noexcept {
        detail::require(size() == size_t(new_shape.length()) &&
                        (empty() || contiguous_dims(shape(), strides()) == rank()));
        return make_tensor_view_from_address(data(), new_shape);
    }
    template <class S, class St = decltype(default_strides(S{}))>
    FTT_HOST_DEVICE constexpr auto reshape() const noexcept {
        static_assert(S::is_fixed() && St::is_fixed(), "Use reshape(shape) for dynamic shapes");
        if constexpr (TShape::is_fixed()) {
            static_assert(S{}.length() == TShape{}.length(), "reshape must preserve element count");
        }
        detail::require(size() == size_t(S{}.length()) && size_t(linear_size(S{}, St{})) <= elements().size());
        return make_tensor_view_from_address(data(), S{}, St{});
    }
    template <class A>
    FTT_HOST_DEVICE constexpr auto squeeze(const A &axes) const noexcept {
        const auto result_shape = squeeze_dims(shape(), axes);
        const auto normalized = positive_axes(axes, rank);
        for (dim_t i = 0; i < A::rank(); ++i) {
            detail::require(extent(normalized.at(i)) == 1);
        }
        return make_tensor_view_from_address(data(), result_shape, squeeze_dims(strides(), axes));
    }
    template <class A>
    FTT_HOST_DEVICE constexpr auto unsqueeze(const A &axes) const noexcept {
        return make_tensor_view_from_address(data(), unsqueeze_dims(shape(), axes, dim_one),
                                             unsqueeze_dims(strides(), axes, dim_zero));
    }
    template <class P>
    FTT_HOST_DEVICE constexpr auto transpose(const P &perm) const noexcept {
        static_assert(P::rank() == rank(), "Permutation rank must match tensor");
        if constexpr (P::is_fixed()) {
            const auto axes = positive_axes(perm, rank);
            static_assert(detail::valid_axes<decltype(axes), rank()>(), "Invalid permutation");
            return make_tensor_view_from_address(data(), shape().select(axes), strides().select(axes));
        } else {
            const auto axes = generate_dims<rank()>([&](auto i) { return positive_index(perm.at(i), rank); });
            detail::require(detail::valid_axes<rank()>(axes));
            return make_tensor_view_from_address(data(),
                generate_shape<rank()>([&](auto i) { return extent(axes.at(i)); }),
                generate_strides<rank()>([&](auto i) { return stride(axes.at(i)); }));
        }
    }
    template <class S>
    FTT_HOST_DEVICE constexpr auto broadcast_to(const S &new_shape) const noexcept {
        static_assert(S::rank() >= rank(), "Broadcast cannot remove axes");
        const auto new_strides = generate_strides<S::rank()>([&](auto axis) {
            return detail::broadcast_stride<TShape, TStrides, S, decltype(axis)::value>(shape(), strides(), new_shape);
        });
        return make_tensor_view_from_address(data(), new_shape, new_strides);
    }

    // Mutating views of stack-owned tensors use the same implementation as
    // borrowed views. Const owners keep const elements.
#define FTT_MUTABLE_TENSOR_VIEW(method) \
    template <class Arg, bool V = View, detail::enable_if_t<!V, int> = 0> \
    FTT_HOST_DEVICE constexpr auto method(const Arg &arg) noexcept { return view().method(arg); }
    template <class... Args, bool V = View, detail::enable_if_t<!V && (sizeof...(Args) != 0), int> = 0>
    FTT_HOST_DEVICE constexpr auto view(const Args &...args) noexcept { return view().view(args...); }
    template <bool V = View, detail::enable_if_t<!V, int> = 0>
    FTT_HOST_DEVICE constexpr auto row(dim_t i) noexcept { return view().row(i); }
    template <dim_t Axis, class... Args, bool V = View, detail::enable_if_t<!V, int> = 0>
    FTT_HOST_DEVICE constexpr auto slice(const Args &...args) noexcept { return view().template slice<Axis>(args...); }
    template <dim_t M, dim_t N, bool V = View, detail::enable_if_t<!V, int> = 0>
    FTT_HOST_DEVICE constexpr auto subtile(dim_t m, dim_t n) noexcept { return view().template subtile<M, N>(m, n); }
    template <class S, class St = decltype(default_strides(S{})), bool V = View, detail::enable_if_t<!V, int> = 0>
    FTT_HOST_DEVICE constexpr auto reshape() noexcept { return view().template reshape<S, St>(); }
    FTT_MUTABLE_TENSOR_VIEW(reshape)
    FTT_MUTABLE_TENSOR_VIEW(squeeze)
    FTT_MUTABLE_TENSOR_VIEW(unsqueeze)
    FTT_MUTABLE_TENSOR_VIEW(transpose)
    FTT_MUTABLE_TENSOR_VIEW(broadcast_to)
#undef FTT_MUTABLE_TENSOR_VIEW

  private:
    template <class I, class N>
    FTT_HOST_DEVICE constexpr auto address(const I &origin, N length) const noexcept {
        const auto offset = dim_value(linear_offset(origin, strides()));
        return length && offset ? data() + offset : data();
    }
};

template <class T, class S, class St>
FTT_HOST_DEVICE constexpr auto make_tensor(const S &shape, const St &strides) noexcept {
    return tensor<T, S, St>(shape, strides);
}
template <class T, class S>
FTT_HOST_DEVICE constexpr auto make_tensor(const S &shape) noexcept { return make_tensor<T>(shape, default_strides(shape)); }
template <class T, dim_t... Dims>
FTT_HOST_DEVICE constexpr auto make_fixed_tensor() noexcept { return make_tensor<T>(fixed_shape_v<Dims...>); }

static_assert(sizeof(tensor_view<float, fixed_shape_t<4, 128>>) == sizeof(float *));
} // namespace ftt
