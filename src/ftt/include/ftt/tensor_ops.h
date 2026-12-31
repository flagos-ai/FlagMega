/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "apply.h"
#include "tensor.h"
#include "parallel/context.h"

namespace ftt {
// Architectures can specialize the transfer while preserving strided semantics.
template <class Arch> struct tensor_transfer {
    template <class Src, class Dst>
    FTT_HOST_DEVICE static constexpr void copy(const Src &source, Dst &&target) noexcept {
        detail::require(source.shape() == target.shape());
        apply(target.shape(), [&](const auto &i) {
            target(i) = static_cast<typename detail::remove_cvref_t<Dst>::value_type>(source(i));
        });
    }

    template <class Dst, class T>
    FTT_HOST_DEVICE static constexpr void fill(Dst &&target, const T &value) noexcept {
        apply(target.shape(), [&](const auto &i) {
            target(i) = static_cast<typename detail::remove_cvref_t<Dst>::value_type>(value);
        });
    }
};

template <class Arch = generic_arch, class Src, class Dst>
FTT_HOST_DEVICE constexpr void tcopy(const Src &source, Dst &&target) noexcept {
    tensor_transfer<Arch>::copy(source, static_cast<Dst &&>(target));
}
template <class Arch = generic_arch, class Dst, class T>
FTT_HOST_DEVICE constexpr void tfill(Dst &&target, const T &value) noexcept {
    tensor_transfer<Arch>::fill(static_cast<Dst &&>(target), value);
}
template <class TensorType, class Arch = generic_arch>
FTT_HOST_DEVICE constexpr TensorType tload(const typename TensorType::value_type *src) noexcept {
    TensorType result{};
    tcopy<Arch>(make_tensor_view_from_address(src, result.shape()), result);
    return result;
}
template <class TensorType, class Arch = generic_arch, class T>
FTT_HOST_DEVICE constexpr TensorType tload_scalar(const T &value) noexcept {
    TensorType result{};
    tfill<Arch>(result, value);
    return result;
}
template <class Arch = generic_arch, class Src, class T>
FTT_HOST_DEVICE constexpr void tstore(const Src &source, T *target) noexcept {
    tcopy<Arch>(source, make_tensor_view_from_address(target, source.shape()));
}
} // namespace ftt
