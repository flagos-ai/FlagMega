/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../tensor.h"
#include "../parallel/context.h"

namespace ftt::ukernels {
template <class Arch, class Encoding, class TIn, class TOut>
struct u_matmul_policy {
    using accumulator_type = std::conditional_t<std::is_same_v<TIn, double> || std::is_same_v<TOut, double>,
                                                double, float>;

    template <class A, class B>
    FTT_HOST_DEVICE static constexpr accumulator_type dot(accumulator_type acc, const A &lhs,
                                                           const B &rhs) noexcept {
        for (dim_t k = 0; k < lhs.extent(0); ++k) {
            acc += accumulator_type(lhs(k)) * accumulator_type(rhs(k));
        }
        return acc;
    }
};
template <class Arch, class Encoding, class TIn, class TOut>
struct u_matmul_m1_policy : u_matmul_policy<Arch, Encoding, TIn, TOut> {};
} // namespace ftt::ukernels
