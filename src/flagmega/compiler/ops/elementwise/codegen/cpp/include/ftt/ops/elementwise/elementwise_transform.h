/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/math_ops.h>
#include <ftt/tensor_vector.h>
#include <ftt/ukernels/u_elementwise.h>
#include <ftt/vector_ops.h>

namespace ftt::kernels {
enum class elementwise_op {
    add, mul, div, sigmoid, signed_root_sigmoid, scale, silu, silu_worker, silu_accurate, elu, cast
};

template <elementwise_op Op>
FTT_DEVICE_INLINE float elementwise_value(float lhs, float rhs = 0.0f) {
    if constexpr (Op == elementwise_op::add) return lhs + rhs;
    if constexpr (Op == elementwise_op::mul || Op == elementwise_op::scale) return lhs * rhs;
    if constexpr (Op == elementwise_op::div) return lhs / rhs;
    if constexpr (Op == elementwise_op::sigmoid) return ftt::sigmoid(lhs);
    if constexpr (Op == elementwise_op::signed_root_sigmoid) {
        const float root = __builtin_sqrtf(__builtin_fmaxf(__builtin_fabsf(lhs), rhs));
        return ftt::sigmoid(lhs > 0.0f ? root : (lhs < 0.0f ? -root : 0.0f));
    }
    if constexpr (Op == elementwise_op::silu) return lhs * ftt::sigmoid(lhs);
    if constexpr (Op == elementwise_op::silu_worker) return lhs / (1.0f + ftt::exp(-lhs));
    if constexpr (Op == elementwise_op::silu_accurate) return lhs / (1.0f + __builtin_expf(-lhs));
    if constexpr (Op == elementwise_op::elu) return lhs < 0.0f ? __builtin_expf(lhs) - 1.0f : lhs;
    return lhs;
}

template <bool Silu, class Arch, math_policy Policy = math_policy::exact>
FTT_HOST_DEVICE void sigmoid_span(const float *source, float *target, dim_t count, const float *gate = nullptr) {
    ukernels::u_sigmoid_span<Arch>::template apply<Silu, Policy>(source, target, count, gate);
}
}  // namespace ftt::kernels

namespace ftt::ops {

template <class Arch = generic_arch>
FTT_HOST_DEVICE void vector_add(const float *lhs, const float *rhs, float *out, dim_t count) noexcept {
    using Group = native_vector_group_t<Arch, float>;
    using Vec = native_vector_t<Arch, float>;
    for_each_vector_chunk<Arch, float>(
        count,
        [&](dim_t i) {
            vstore_unaligned<Arch>(
                out + i, vadd<Arch>(vload_unaligned<Group, Arch>(lhs + i), vload_unaligned<Group, Arch>(rhs + i)));
        },
        [&](dim_t i) {
            vstore_unaligned<Arch>(
                out + i, vadd<Arch>(vload_unaligned<Vec, Arch>(lhs + i), vload_unaligned<Vec, Arch>(rhs + i)));
        },
        [&](dim_t i) { out[i] = lhs[i] + rhs[i]; });
}

template <class Arch = generic_arch>
FTT_HOST_DEVICE void vector_mul(const float *lhs, const float *rhs, float *out, dim_t count) noexcept {
    using Group = native_vector_group_t<Arch, float>;
    using Vec = native_vector_t<Arch, float>;
    for_each_vector_chunk<Arch, float>(
        count,
        [&](dim_t i) {
            vstore_unaligned<Arch>(
                out + i, vmul<Arch>(vload_unaligned<Group, Arch>(lhs + i), vload_unaligned<Group, Arch>(rhs + i)));
        },
        [&](dim_t i) {
            vstore_unaligned<Arch>(
                out + i, vmul<Arch>(vload_unaligned<Vec, Arch>(lhs + i), vload_unaligned<Vec, Arch>(rhs + i)));
        },
        [&](dim_t i) { out[i] = lhs[i] * rhs[i]; });
}

template <class Arch = generic_arch, math_policy Policy = math_policy::exact>
FTT_HOST_DEVICE void vector_silu_mul(const float *gate, const float *up, float *out, dim_t count) noexcept {
    ukernels::u_sigmoid_span<Arch>::template apply<true, Policy>(gate, out, count, up);
}

}  // namespace ftt::ops
