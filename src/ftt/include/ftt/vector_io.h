/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "vector_traits.h"

namespace ftt {

// Customizable memory transfer traits for `basic_vector<T, Lanes, Arch>`.
// Specialize for 1D `(T, fixed_shape_t<L>, Arch)` under `arch/<vendor>/`;
// multi-dimensional `arch_vector<Arch, T, Unroll, L>` automatically forwards to 1D slices.
template <class T, class Lanes, class Arch = generic_arch>
struct vector_io_traits;

template <class T, class Lane, class Arch>
struct vector_io_traits<T, shape_t<Lane>, Arch> {
    using vec_t = basic_vector<T, shape_t<Lane>, Arch>;
    static constexpr size_t width = Lane::value;

    FTT_HOST_DEVICE static constexpr vec_t load(const T *src) noexcept {
        vec_t result{};
        for (size_t i = 0; i < width; ++i) {
            result.flat_at(static_cast<dim_t>(i)) = src[i];
        }
        return result;
    }

    FTT_HOST_DEVICE static constexpr vec_t load_unaligned(const T *src) noexcept {
        return load(src);
    }

    FTT_HOST_DEVICE static constexpr void store(T *dst, const vec_t &value) noexcept {
        for (size_t i = 0; i < width; ++i) {
            dst[i] = value.flat_at(static_cast<dim_t>(i));
        }
    }

    FTT_HOST_DEVICE static constexpr void store_unaligned(T *dst, const vec_t &value) noexcept {
        store(dst, value);
    }

    FTT_HOST_DEVICE static constexpr void store_nt(T *dst, const vec_t &value) noexcept {
        store_unaligned(dst, value);
    }

    FTT_HOST_DEVICE static constexpr vec_t load_masked(const T *src, dim_t valid, T fill = T{}) noexcept {
        if (valid <= 0) {
            return vec_t::from_scalar(fill);
        }
        vec_t result{};
        for (size_t i = 0; i < width; ++i) {
            result.flat_at(static_cast<dim_t>(i)) = static_cast<dim_t>(i) < valid ? src[i] : fill;
        }
        return result;
    }

    FTT_HOST_DEVICE static constexpr void store_masked(T *dst, const vec_t &value, dim_t valid) noexcept {
        if (valid <= 0) {
            return;
        }
        for (size_t i = 0; i < width && static_cast<dim_t>(i) < valid; ++i) {
            dst[i] = value.flat_at(static_cast<dim_t>(i));
        }
    }
};

template <class T, class Outer, class Head, class... Tail, class Arch>
struct vector_io_traits<T, shape_t<Outer, Head, Tail...>, Arch> {
    using inner_shape = shape_t<Head, Tail...>;
    using inner_vec = basic_vector<T, inner_shape, Arch>;
    using inner_io = vector_io_traits<T, inner_shape, Arch>;
    using vec_t = basic_vector<T, shape_t<Outer, Head, Tail...>, Arch>;
    static constexpr size_t inner_size = inner_shape{}.length();

    FTT_HOST_DEVICE static constexpr vec_t load(const T *src) noexcept {
        vec_t result{};
        for (size_t i = 0; i < Outer::value; ++i) {
            result.buffer()[i] = inner_io::load(src + i * inner_size);
        }
        return result;
    }

    FTT_HOST_DEVICE static constexpr vec_t load_unaligned(const T *src) noexcept {
        vec_t result{};
        for (size_t i = 0; i < Outer::value; ++i) {
            result.buffer()[i] = inner_io::load_unaligned(src + i * inner_size);
        }
        return result;
    }

    FTT_HOST_DEVICE static constexpr void store(T *dst, const vec_t &value) noexcept {
        for (size_t i = 0; i < Outer::value; ++i) {
            inner_io::store(dst + i * inner_size, value.buffer()[i]);
        }
    }

    FTT_HOST_DEVICE static constexpr void store_unaligned(T *dst, const vec_t &value) noexcept {
        for (size_t i = 0; i < Outer::value; ++i) {
            inner_io::store_unaligned(dst + i * inner_size, value.buffer()[i]);
        }
    }

    FTT_HOST_DEVICE static constexpr void store_nt(T *dst, const vec_t &value) noexcept {
        for (size_t i = 0; i < Outer::value; ++i) {
            inner_io::store_nt(dst + i * inner_size, value.buffer()[i]);
        }
    }

    FTT_HOST_DEVICE static constexpr vec_t load_masked(const T *src, dim_t valid, T fill = T{}) noexcept {
        vec_t result{};
        for (size_t i = 0; i < Outer::value; ++i) {
            const dim_t offset = static_cast<dim_t>(i * inner_size);
            if (valid <= offset) {
                result.buffer()[i] = inner_vec::from_scalar(fill);
                continue;
            }
            const dim_t rem = valid - offset;
            result.buffer()[i] = rem >= static_cast<dim_t>(inner_size)
                ? inner_io::load_unaligned(src + offset)
                : inner_io::load_masked(src + offset, rem, fill);
        }
        return result;
    }

    FTT_HOST_DEVICE static constexpr void store_masked(T *dst, const vec_t &value, dim_t valid) noexcept {
        for (size_t i = 0; i < Outer::value; ++i) {
            const dim_t offset = static_cast<dim_t>(i * inner_size);
            if (valid <= offset) {
                break;
            }
            const dim_t rem = valid - offset;
            if (rem >= static_cast<dim_t>(inner_size)) {
                inner_io::store_unaligned(dst + offset, value.buffer()[i]);
            } else {
                inner_io::store_masked(dst + offset, value.buffer()[i], rem);
            }
        }
    }
};

template <class Vec, class Arch = vector_arch_t<Vec>>
FTT_HOST_DEVICE constexpr Vec vload(const typename Vec::element_type *src) noexcept {
    static_assert(detail::is_same<vector_arch_t<Vec>, Arch>::value, "vload vector arch mismatch");
    return vector_io_traits<typename Vec::element_type, typename Vec::shape_type, Arch>::load(src);
}

template <class Vec, class Arch = vector_arch_t<Vec>>
FTT_HOST_DEVICE constexpr Vec vload_unaligned(const typename Vec::element_type *src) noexcept {
    static_assert(detail::is_same<vector_arch_t<Vec>, Arch>::value, "vload_unaligned vector arch mismatch");
    return vector_io_traits<typename Vec::element_type, typename Vec::shape_type, Arch>::load_unaligned(src);
}

template <class Arch = generic_arch, class Vec>
FTT_HOST_DEVICE constexpr void vstore(typename Vec::element_type *dst, const Vec &value) noexcept {
    using StorageArch = detail::conditional_t<
        detail::is_same<Arch, generic_arch>::value, vector_arch_t<Vec>, Arch>;
    static_assert(detail::is_same<vector_arch_t<Vec>, StorageArch>::value, "vstore vector arch mismatch");
    vector_io_traits<typename Vec::element_type, typename Vec::shape_type, StorageArch>::store(dst, value);
}

template <class Arch = generic_arch, class Vec>
FTT_HOST_DEVICE constexpr void vstore_unaligned(typename Vec::element_type *dst, const Vec &value) noexcept {
    using StorageArch = detail::conditional_t<
        detail::is_same<Arch, generic_arch>::value, vector_arch_t<Vec>, Arch>;
    static_assert(detail::is_same<vector_arch_t<Vec>, StorageArch>::value, "vstore_unaligned vector arch mismatch");
    vector_io_traits<typename Vec::element_type, typename Vec::shape_type, StorageArch>::store_unaligned(dst, value);
}

template <class Arch = generic_arch, class Vec>
FTT_HOST_DEVICE constexpr void vstore_nt(typename Vec::element_type *dst, const Vec &value) noexcept {
    using StorageArch = detail::conditional_t<
        detail::is_same<Arch, generic_arch>::value, vector_arch_t<Vec>, Arch>;
    static_assert(detail::is_same<vector_arch_t<Vec>, StorageArch>::value, "vstore_nt vector arch mismatch");
    vector_io_traits<typename Vec::element_type, typename Vec::shape_type, StorageArch>::store_nt(dst, value);
}

template <class Vec, class Arch = vector_arch_t<Vec>>
FTT_HOST_DEVICE constexpr Vec vload_masked(const typename Vec::element_type *src, dim_t valid,
                                           typename Vec::element_type fill = typename Vec::element_type{}) noexcept {
    static_assert(detail::is_same<vector_arch_t<Vec>, Arch>::value, "vload_masked vector arch mismatch");
    return vector_io_traits<typename Vec::element_type, typename Vec::shape_type, Arch>::load_masked(src, valid, fill);
}

template <class Arch = generic_arch, class Vec>
FTT_HOST_DEVICE constexpr void vstore_masked(typename Vec::element_type *dst, const Vec &value, dim_t valid) noexcept {
    using StorageArch = detail::conditional_t<
        detail::is_same<Arch, generic_arch>::value, vector_arch_t<Vec>, Arch>;
    static_assert(detail::is_same<vector_arch_t<Vec>, StorageArch>::value, "vstore_masked vector arch mismatch");
    vector_io_traits<typename Vec::element_type, typename Vec::shape_type, StorageArch>::store_masked(dst, value, valid);
}

}  // namespace ftt
