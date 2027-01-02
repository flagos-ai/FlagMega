/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../tensor_ops.h"
#include "../tensor_vector.h"
#include "../vector_ops.h"

namespace ftt::ukernels {
template <class Out, class F, class... In>
FTT_HOST_DEVICE constexpr void u_elementwise(Out &&output, F &&fn, const In &...input) {
    detail::require(((input.shape() == output.shape()) && ...));
    apply(output.shape(), [&](const auto &i) {
        output(i) = static_cast<typename detail::remove_cvref_t<Out>::value_type>(fn(input(i)...));
    });
}

template <class Arch, class Enable = void> struct u_sigmoid_span {
    template <bool Silu, math_policy Policy = math_policy::exact>
    FTT_HOST_DEVICE static void apply(const float *source, float *target, dim_t count, const float *gate) {
        if constexpr (native_lanes_v<Arch, float> > 1) {
            using Group = native_vector_group_t<Arch, float>;
            using Vec = native_vector_t<Arch, float>;
            for_each_vector_chunk<Arch, float>(
                count,
                [&](dim_t offset) {
                    const Group x = vload_unaligned<Group, Arch>(source + offset);
                    Group y = Silu ? vsilu<Arch, Policy>(x) : vsigmoid<Arch, Policy>(x);
                    if (gate) {
                        y = vmul<Arch>(y, vload_unaligned<Group, Arch>(gate + offset));
                    }
                    vstore_unaligned<Arch>(target + offset, y);
                },
                [&](dim_t offset) {
                    const Vec x = vload_unaligned<Vec, Arch>(source + offset);
                    Vec y = Silu ? vsilu<Arch, Policy>(x) : vsigmoid<Arch, Policy>(x);
                    if (gate) {
                        y = vmul<Arch>(y, vload_unaligned<Vec, Arch>(gate + offset));
                    }
                    vstore_unaligned<Arch>(target + offset, y);
                },
                [&](dim_t i) {
                    const float x = source[i];
                    const float denominator = 1.0f + __builtin_expf(-x);
                    const float y = (Silu ? x : 1.0f) / denominator;
                    target[i] = gate ? y * gate[i] : y;
                });
        } else {
            for (dim_t i = 0; i < count; ++i) {
                const float x = source[i];
                const float denominator = 1.0f + __builtin_expf(-x);
                const float y = (Silu ? x : 1.0f) / denominator;
                target[i] = gate ? y * gate[i] : y;
            }
        }
    }
};

}  // namespace ftt::ukernels
