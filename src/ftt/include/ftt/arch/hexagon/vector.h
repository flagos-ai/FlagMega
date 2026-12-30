/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#if defined(FTT_ARCH_HEXAGON) && defined(__hexagon__) && defined(__HVX_LENGTH__) && (__HVX_LENGTH__ == 128)
#include "../../vector_ops.h"
#include "arch_types.h"
#include "vector_ops.h"

namespace ftt {

template <>
struct vector_storage_traits<float, fixed_shape_t<32>, arch::hexagon_v73> {
    using buffer_type = HVX_Vector;
    using element_type = float;
    static_assert(sizeof(HVX_Vector) == 128, "HVX 32-lane float vector requires 128-byte HVX mode");

    template <class I>
    FTT_HOST_DEVICE static float get_element(const buffer_type &buffer, const I &index) noexcept {
        static_assert(I::rank() == 1, "HVX float32x32 index must be rank-1");
        alignas(128) float lanes[32];
        __builtin_memcpy(lanes, &buffer, sizeof(lanes));
        return lanes[index.at(0)];
    }

    template <class I>
    FTT_HOST_DEVICE static void set_element(buffer_type &buffer, const I &index, float value) noexcept {
        static_assert(I::rank() == 1, "HVX float32x32 index must be rank-1");
        alignas(128) float lanes[32];
        __builtin_memcpy(lanes, &buffer, sizeof(lanes));
        lanes[index.at(0)] = value;
        __builtin_memcpy(&buffer, lanes, sizeof(lanes));
    }
};

template <>
struct native_vector_traits<arch::hexagon_v73, float> {
    static constexpr dim_t lanes = 32;
    static constexpr dim_t unroll = 4;
    static constexpr size_t align_bytes = 128;
    static constexpr bool has_native_vector = true;
};

template <>
struct vector_io_traits<float, fixed_shape_t<32>, arch::hexagon_v73> {
    using vec_t = arch_vector<arch::hexagon_v73, float, 32>;

    FTT_HOST_DEVICE static vec_t load(const float *src) noexcept {
        HVX_Vector v;
        __builtin_memcpy(&v, src, sizeof(v));
        return vec_t(v);
    }
    FTT_HOST_DEVICE static vec_t load_unaligned(const float *src) noexcept { return load(src); }
    FTT_HOST_DEVICE static void store(float *dst, const vec_t &v) noexcept {
        const HVX_Vector raw = v.buffer();
        __builtin_memcpy(dst, &raw, sizeof(raw));
    }
    FTT_HOST_DEVICE static void store_unaligned(float *dst, const vec_t &v) noexcept { store(dst, v); }
    FTT_HOST_DEVICE static void store_nt(float *dst, const vec_t &v) noexcept {
        if (!(reinterpret_cast<uintptr_t>(dst) & 127)) {
            Q6_vmem_QRIV_nt(hexagon::hvx_pred_all_true(), dst, v.buffer());
        } else {
            store_unaligned(dst, v);
        }
    }
    FTT_HOST_DEVICE static vec_t load_masked(const float *src, dim_t valid, float fill = 0.0f) noexcept {
        if (valid <= 0) {
            return vec_t(hexagon::hvx_f32(fill));
        }
        alignas(128) float tmp[32];
        for (dim_t i = 0; i < 32; ++i) {
            tmp[i] = i < valid ? src[i] : fill;
        }
        return load(tmp);
    }
    FTT_HOST_DEVICE static void store_masked(float *dst, const vec_t &v, dim_t valid) noexcept {
        if (valid <= 0) {
            return;
        }
        alignas(128) float tmp[32];
        store(tmp, v);
        for (dim_t i = 0; i < 32 && i < valid; ++i) {
            dst[i] = tmp[i];
        }
    }
};

namespace vops {
using hvx_f32x32 = arch_vector<arch::hexagon_v73, float, 32>;
using hvx_f32x4x32 = arch_vector<arch::hexagon_v73, float, 4, 32>;

template <>
struct add<hvx_f32x32, hvx_f32x32, arch::hexagon_v73> {
    FTT_HOST_DEVICE hvx_f32x32 operator()(const hvx_f32x32 &a, const hvx_f32x32 &b) const noexcept {
        return hvx_f32x32(Q6_Vsf_vadd_VsfVsf(a.buffer(), b.buffer()));
    }
};
template <>
struct add<hvx_f32x32, float, arch::hexagon_v73> {
    FTT_HOST_DEVICE hvx_f32x32 operator()(const hvx_f32x32 &a, float b) const noexcept {
        return hvx_f32x32(Q6_Vsf_vadd_VsfVsf(a.buffer(), hexagon::hvx_f32(b)));
    }
};

template <>
struct sub<hvx_f32x32, hvx_f32x32, arch::hexagon_v73> {
    FTT_HOST_DEVICE hvx_f32x32 operator()(const hvx_f32x32 &a, const hvx_f32x32 &b) const noexcept {
        return hvx_f32x32(Q6_Vsf_vsub_VsfVsf(a.buffer(), b.buffer()));
    }
};
template <>
struct sub<hvx_f32x32, float, arch::hexagon_v73> {
    FTT_HOST_DEVICE hvx_f32x32 operator()(const hvx_f32x32 &a, float b) const noexcept {
        return hvx_f32x32(Q6_Vsf_vsub_VsfVsf(a.buffer(), hexagon::hvx_f32(b)));
    }
};

template <>
struct mul<hvx_f32x32, hvx_f32x32, arch::hexagon_v73> {
    FTT_HOST_DEVICE hvx_f32x32 operator()(const hvx_f32x32 &a, const hvx_f32x32 &b) const noexcept {
        return hvx_f32x32(Q6_Vsf_vmpy_VsfVsf(a.buffer(), b.buffer()));
    }
};
template <>
struct mul<hvx_f32x32, float, arch::hexagon_v73> {
    FTT_HOST_DEVICE hvx_f32x32 operator()(const hvx_f32x32 &a, float b) const noexcept {
        return hvx_f32x32(Q6_Vsf_vmpy_VsfVsf(a.buffer(), hexagon::hvx_f32(b)));
    }
};
template <>
struct mul<float, hvx_f32x32, arch::hexagon_v73> {
    FTT_HOST_DEVICE hvx_f32x32 operator()(float a, const hvx_f32x32 &b) const noexcept {
        return hvx_f32x32(Q6_Vsf_vmpy_VsfVsf(hexagon::hvx_f32(a), b.buffer()));
    }
};

template <>
struct mul_add<hvx_f32x32, hvx_f32x32, hvx_f32x32, arch::hexagon_v73> {
    FTT_HOST_DEVICE hvx_f32x32 operator()(const hvx_f32x32 &a, const hvx_f32x32 &b,
                                          const hvx_f32x32 &c) const noexcept {
        return hvx_f32x32(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(a.buffer(), b.buffer()), c.buffer())));
    }
};

template <>
struct min<hvx_f32x32, hvx_f32x32, arch::hexagon_v73> {
    FTT_HOST_DEVICE hvx_f32x32 operator()(const hvx_f32x32 &a, const hvx_f32x32 &b) const noexcept {
        return hvx_f32x32(Q6_Vsf_vmin_VsfVsf(a.buffer(), b.buffer()));
    }
};
template <>
struct max<hvx_f32x32, hvx_f32x32, arch::hexagon_v73> {
    FTT_HOST_DEVICE hvx_f32x32 operator()(const hvx_f32x32 &a, const hvx_f32x32 &b) const noexcept {
        return hvx_f32x32(Q6_Vsf_vmax_VsfVsf(a.buffer(), b.buffer()));
    }
};

template <>
struct exp<hvx_f32x32, arch::hexagon_v73, math_policy::fast> {
    FTT_HOST_DEVICE hvx_f32x32 operator()(const hvx_f32x32 &v) const noexcept {
        return hvx_f32x32(hexagon::hvx_exp(v.buffer()));
    }
};
template <>
struct sigmoid<hvx_f32x32, arch::hexagon_v73, math_policy::fast> {
    FTT_HOST_DEVICE hvx_f32x32 operator()(const hvx_f32x32 &v) const noexcept {
        HVX_Vector arr[1] = {v.buffer()};
        hexagon::hvx_sigmoid_n(arr);
        return hvx_f32x32(arr[0]);
    }
};
template <>
struct silu<hvx_f32x32, arch::hexagon_v73, math_policy::fast> {
    FTT_HOST_DEVICE hvx_f32x32 operator()(const hvx_f32x32 &v) const noexcept {
        return hvx_f32x32(hexagon::hvx_silu(v.buffer()));
    }
};
template <>
struct rsqrt<hvx_f32x32, arch::hexagon_v73, math_policy::fast> {
    FTT_HOST_DEVICE hvx_f32x32 operator()(const hvx_f32x32 &v) const noexcept {
        HVX_Vector arr[1] = {v.buffer()};
        hexagon::hvx_rsqrt_n(arr);
        return hvx_f32x32(arr[0]);
    }
};

// 2D arch_vector<hexagon_v73, float, 4, 32> hides 6-cycle HVX qf32 pipeline latency.
template <>
struct exp<hvx_f32x4x32, arch::hexagon_v73, math_policy::fast> {
    FTT_HOST_DEVICE hvx_f32x4x32 operator()(const hvx_f32x4x32 &v) const noexcept {
        HVX_Vector arr[4] = {v.buffer()[0].buffer(), v.buffer()[1].buffer(), v.buffer()[2].buffer(), v.buffer()[3].buffer()};
        hexagon::hvx_exp_n(arr);
        hvx_f32x4x32 out{};
        for (int i = 0; i < 4; ++i) out.buffer()[i] = hvx_f32x32(arr[i]);
        return out;
    }
};
template <>
struct sigmoid<hvx_f32x4x32, arch::hexagon_v73, math_policy::fast> {
    FTT_HOST_DEVICE hvx_f32x4x32 operator()(const hvx_f32x4x32 &v) const noexcept {
        HVX_Vector arr[4] = {v.buffer()[0].buffer(), v.buffer()[1].buffer(), v.buffer()[2].buffer(), v.buffer()[3].buffer()};
        hexagon::hvx_sigmoid_n(arr);
        hvx_f32x4x32 out{};
        for (int i = 0; i < 4; ++i) out.buffer()[i] = hvx_f32x32(arr[i]);
        return out;
    }
};
template <>
struct silu<hvx_f32x4x32, arch::hexagon_v73, math_policy::fast> {
    FTT_HOST_DEVICE hvx_f32x4x32 operator()(const hvx_f32x4x32 &v) const noexcept {
        HVX_Vector arr[4] = {v.buffer()[0].buffer(), v.buffer()[1].buffer(), v.buffer()[2].buffer(), v.buffer()[3].buffer()};
        hexagon::hvx_silu_n(arr);
        hvx_f32x4x32 out{};
        for (int i = 0; i < 4; ++i) out.buffer()[i] = hvx_f32x32(arr[i]);
        return out;
    }
};
template <>
struct rsqrt<hvx_f32x4x32, arch::hexagon_v73, math_policy::fast> {
    FTT_HOST_DEVICE hvx_f32x4x32 operator()(const hvx_f32x4x32 &v) const noexcept {
        HVX_Vector arr[4] = {v.buffer()[0].buffer(), v.buffer()[1].buffer(), v.buffer()[2].buffer(), v.buffer()[3].buffer()};
        hexagon::hvx_rsqrt_n(arr);
        hvx_f32x4x32 out{};
        for (int i = 0; i < 4; ++i) out.buffer()[i] = hvx_f32x32(arr[i]);
        return out;
    }
};

template <>
struct reduce<add, float, hvx_f32x32, arch::hexagon_v73> {
    FTT_HOST_DEVICE float operator()(const hvx_f32x32 &v, float seed) const noexcept {
        return seed + hexagon::hvx_sum_sf(v.buffer());
    }
    FTT_HOST_DEVICE float operator()(const hvx_f32x32 &v) const noexcept { return hexagon::hvx_sum_sf(v.buffer()); }
};
template <>
struct reduce<max, float, hvx_f32x32, arch::hexagon_v73> {
    FTT_HOST_DEVICE float operator()(const hvx_f32x32 &v) const noexcept {
        HVX_Vector cur = v.buffer();
        for (int bytes = 64; bytes >= 4; bytes >>= 1) {
            cur = Q6_Vsf_vmax_VsfVsf(cur, Q6_V_vror_VR(cur, bytes));
        }
        const int32_t bits = Q6_R_vextract_VR(cur, 0);
        float peak;
        __builtin_memcpy(&peak, &bits, sizeof(peak));
        return peak;
    }
    FTT_HOST_DEVICE float operator()(const hvx_f32x32 &v, float seed) const noexcept {
        const float peak = (*this)(v);
        return seed > peak ? seed : peak;
    }
};

}  // namespace vops
}  // namespace ftt
#endif
