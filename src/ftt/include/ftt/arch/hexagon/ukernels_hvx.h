/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
// Greedy argmax over one dense FP32 logit row on HVX, with ftt::argmax_combine's
// result: NaN ranks above every number, ties take the lowest index. Each pool
// part scans its range with strict greater-than lanes (a lane keeps its
// earliest maximum), seeded from its first vector; lanes and parts are then
// folded in index order with argmax_combine. A part that meets a NaN rescans
// its range with argmax_combine.
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <ftt/ops/elementwise/reduce_softmax.h>
#include "arch_types.h"
#include "runtime.h"

namespace ftt::ukernels {

template <> struct u_argmax<arch::hexagon_v73> {
    static argmax_candidate scan(const float *values, dim_t begin, dim_t end) {
        float best = -__builtin_inff();
        int64_t index = end;
        int64_t i = begin;
        if (end - begin >= 32) {
            HVX_Vector best_v = *reinterpret_cast<const HVX_UVector *>(values + begin);
            int32_t lanes_init[32] __attribute__((aligned(128)));
            for (int lane = 0; lane < 32; ++lane) lanes_init[lane] = static_cast<int32_t>(begin) + lane;
            HVX_Vector current = *reinterpret_cast<const HVX_Vector *>(lanes_init);
            HVX_Vector index_v = current;
            const HVX_Vector step = Q6_V_vsplat_R(32), magnitude = Q6_V_vsplat_R(0x7fffffff),
                             infinity = Q6_V_vsplat_R(0x7f800000);
            HVX_VectorPred nan = Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(best_v, magnitude), infinity);
            for (i = begin + 32; i + 32 <= end; i += 32) {
                const HVX_Vector v = *reinterpret_cast<const HVX_UVector *>(values + i);
                current = Q6_Vw_vadd_VwVw(current, step);
                const HVX_VectorPred greater = Q6_Q_vcmp_gt_VsfVsf(v, best_v);
                best_v = Q6_V_vmux_QVV(greater, v, best_v);
                index_v = Q6_V_vmux_QVV(greater, current, index_v);
                nan = Q6_Q_or_QQ(nan, Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(v, magnitude), infinity));
            }
            int32_t nan_lanes[32] __attribute__((aligned(128)));
            *reinterpret_cast<HVX_Vector *>(nan_lanes) = Q6_V_vmux_QVV(nan, Q6_V_vsplat_R(1), Q6_V_vzero());
            bool any_nan = false;
            for (int lane = 0; lane < 32; ++lane) any_nan |= nan_lanes[lane] != 0;
            if (any_nan) {
                i = begin;  // rescan with the exact combine
            } else {
                float lane_values[32] __attribute__((aligned(128)));
                int32_t indices[32] __attribute__((aligned(128)));
                *reinterpret_cast<HVX_Vector *>(lane_values) = best_v;
                *reinterpret_cast<HVX_Vector *>(indices) = index_v;
                for (int lane = 0; lane < 32; ++lane) ::ftt::argmax_combine(best, index, lane_values[lane], indices[lane]);
            }
        }
        for (; i < end; ++i) ::ftt::argmax_combine(best, index, values[i], i);
        return {best, index};
    }
};
} // namespace ftt::ukernels

namespace ftt::arch {
template <dim_t Count, class Active, class At, class Logical, class Index>
inline bool try_argmax_dense(Active active, At at, Logical logical, float &value, Index &index,
                             kernels::dense_argmax_layout &layout) {
    return kernels::try_argmax_dense<current, Count, ::ftt::hexagon::pool_parts>(
        active, at, logical, value, index, [](auto dispatch) {
            ::ftt::hexagon::parallel_parts([](void *job, unsigned part, unsigned) {
                (*static_cast<decltype(dispatch) *>(job))(static_cast<int>(part));
            }, &dispatch);
        }, layout);
}
} // namespace ftt::arch
