/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#if defined(FTT_ARCH_CPU) && defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64)) && \
    !defined(FTT_DEVICE_PASS)
#include <arm_neon.h>

#include "../../vector_ops.h"
#include "arch_types.h"

namespace ftt {

template <>
struct vector_storage_traits<float, fixed_shape_t<4>, arch::cpu_aarch64> {
    using buffer_type = float32x4_t;
    using element_type = float;

    template <class I>
    FTT_HOST_DEVICE static float get_element(const buffer_type &buffer, const I &index) noexcept {
        static_assert(I::rank() == 1, "NEON float32x4 index must be rank-1");
        alignas(16) float lanes[4];
        vst1q_f32(lanes, buffer);
        return lanes[index.at(0)];
    }

    template <class I>
    FTT_HOST_DEVICE static void set_element(buffer_type &buffer, const I &index, float value) noexcept {
        static_assert(I::rank() == 1, "NEON float32x4 index must be rank-1");
        alignas(16) float lanes[4];
        vst1q_f32(lanes, buffer);
        lanes[index.at(0)] = value;
        buffer = vld1q_f32(lanes);
    }
};

template <>
struct native_vector_traits<arch::cpu_aarch64, float> {
    static constexpr dim_t lanes = 4;
    static constexpr dim_t unroll = 4;
    static constexpr size_t align_bytes = 16;
    static constexpr bool has_native_vector = true;
};

template <>
struct vector_io_traits<float, fixed_shape_t<4>, arch::cpu_aarch64> {
    using vec_t = arch_vector<arch::cpu_aarch64, float, 4>;

    FTT_HOST_DEVICE static vec_t load(const float *src) noexcept { return vec_t(vld1q_f32(src)); }
    FTT_HOST_DEVICE static vec_t load_unaligned(const float *src) noexcept { return vec_t(vld1q_f32(src)); }
    FTT_HOST_DEVICE static void store(float *dst, const vec_t &v) noexcept { vst1q_f32(dst, v.buffer()); }
    FTT_HOST_DEVICE static void store_unaligned(float *dst, const vec_t &v) noexcept { vst1q_f32(dst, v.buffer()); }
    FTT_HOST_DEVICE static void store_nt(float *dst, const vec_t &v) noexcept { vst1q_f32(dst, v.buffer()); }

    FTT_HOST_DEVICE static vec_t load_masked(const float *src, dim_t valid, float fill = 0.0f) noexcept {
        if (valid <= 0) {
            return vec_t(vdupq_n_f32(fill));
        }
        alignas(16) float tmp[4] = {fill, fill, fill, fill};
        for (dim_t i = 0; i < 4 && i < valid; ++i) {
            tmp[i] = src[i];
        }
        return vec_t(vld1q_f32(tmp));
    }

    FTT_HOST_DEVICE static void store_masked(float *dst, const vec_t &v, dim_t valid) noexcept {
        if (valid <= 0) {
            return;
        }
        alignas(16) float tmp[4];
        vst1q_f32(tmp, v.buffer());
        for (dim_t i = 0; i < 4 && i < valid; ++i) {
            dst[i] = tmp[i];
        }
    }
};

namespace vops {
using neon_f32x4 = arch_vector<arch::cpu_aarch64, float, 4>;

template <>
struct add<neon_f32x4, neon_f32x4, arch::cpu_aarch64> {
    FTT_HOST_DEVICE neon_f32x4 operator()(const neon_f32x4 &a, const neon_f32x4 &b) const noexcept {
        return neon_f32x4(vaddq_f32(a.buffer(), b.buffer()));
    }
};
template <>
struct add<neon_f32x4, float, arch::cpu_aarch64> {
    FTT_HOST_DEVICE neon_f32x4 operator()(const neon_f32x4 &a, float b) const noexcept {
        return neon_f32x4(vaddq_f32(a.buffer(), vdupq_n_f32(b)));
    }
};
template <>
struct add<float, neon_f32x4, arch::cpu_aarch64> {
    FTT_HOST_DEVICE neon_f32x4 operator()(float a, const neon_f32x4 &b) const noexcept {
        return neon_f32x4(vaddq_f32(vdupq_n_f32(a), b.buffer()));
    }
};

template <>
struct sub<neon_f32x4, neon_f32x4, arch::cpu_aarch64> {
    FTT_HOST_DEVICE neon_f32x4 operator()(const neon_f32x4 &a, const neon_f32x4 &b) const noexcept {
        return neon_f32x4(vsubq_f32(a.buffer(), b.buffer()));
    }
};
template <>
struct sub<neon_f32x4, float, arch::cpu_aarch64> {
    FTT_HOST_DEVICE neon_f32x4 operator()(const neon_f32x4 &a, float b) const noexcept {
        return neon_f32x4(vsubq_f32(a.buffer(), vdupq_n_f32(b)));
    }
};

template <>
struct mul<neon_f32x4, neon_f32x4, arch::cpu_aarch64> {
    FTT_HOST_DEVICE neon_f32x4 operator()(const neon_f32x4 &a, const neon_f32x4 &b) const noexcept {
        return neon_f32x4(vmulq_f32(a.buffer(), b.buffer()));
    }
};
template <>
struct mul<neon_f32x4, float, arch::cpu_aarch64> {
    FTT_HOST_DEVICE neon_f32x4 operator()(const neon_f32x4 &a, float b) const noexcept {
        return neon_f32x4(vmulq_n_f32(a.buffer(), b));
    }
};
template <>
struct mul<float, neon_f32x4, arch::cpu_aarch64> {
    FTT_HOST_DEVICE neon_f32x4 operator()(float a, const neon_f32x4 &b) const noexcept {
        return neon_f32x4(vmulq_n_f32(b.buffer(), a));
    }
};

template <>
struct mul_add<neon_f32x4, neon_f32x4, neon_f32x4, arch::cpu_aarch64> {
    FTT_HOST_DEVICE neon_f32x4 operator()(const neon_f32x4 &a, const neon_f32x4 &b,
                                          const neon_f32x4 &c) const noexcept {
        return neon_f32x4(vfmaq_f32(c.buffer(), a.buffer(), b.buffer()));
    }
};
template <>
struct mul_add<neon_f32x4, float, neon_f32x4, arch::cpu_aarch64> {
    FTT_HOST_DEVICE neon_f32x4 operator()(const neon_f32x4 &a, float b, const neon_f32x4 &c) const noexcept {
        return neon_f32x4(vfmaq_n_f32(c.buffer(), a.buffer(), b));
    }
};

template <>
struct min<neon_f32x4, neon_f32x4, arch::cpu_aarch64> {
    FTT_HOST_DEVICE neon_f32x4 operator()(const neon_f32x4 &a, const neon_f32x4 &b) const noexcept {
        return neon_f32x4(vminq_f32(a.buffer(), b.buffer()));
    }
};
template <>
struct max<neon_f32x4, neon_f32x4, arch::cpu_aarch64> {
    FTT_HOST_DEVICE neon_f32x4 operator()(const neon_f32x4 &a, const neon_f32x4 &b) const noexcept {
        return neon_f32x4(vmaxq_f32(a.buffer(), b.buffer()));
    }
};

template <math_policy Policy>
struct neg<neon_f32x4, arch::cpu_aarch64, Policy> {
    FTT_HOST_DEVICE neon_f32x4 operator()(const neon_f32x4 &v) const noexcept {
        return neon_f32x4(vnegq_f32(v.buffer()));
    }
};
template <math_policy Policy>
struct abs<neon_f32x4, arch::cpu_aarch64, Policy> {
    FTT_HOST_DEVICE neon_f32x4 operator()(const neon_f32x4 &v) const noexcept {
        return neon_f32x4(vabsq_f32(v.buffer()));
    }
};
template <math_policy Policy>
struct sqrt<neon_f32x4, arch::cpu_aarch64, Policy> {
    FTT_HOST_DEVICE neon_f32x4 operator()(const neon_f32x4 &v) const noexcept {
        return neon_f32x4(vsqrtq_f32(v.buffer()));
    }
};

template <>
struct reduce<add, float, neon_f32x4, arch::cpu_aarch64> {
    FTT_HOST_DEVICE float operator()(const neon_f32x4 &v, float seed) const noexcept {
        return seed + vaddvq_f32(v.buffer());
    }
    FTT_HOST_DEVICE float operator()(const neon_f32x4 &v) const noexcept { return vaddvq_f32(v.buffer()); }
};
template <>
struct reduce<max, float, neon_f32x4, arch::cpu_aarch64> {
    FTT_HOST_DEVICE float operator()(const neon_f32x4 &v, float seed) const noexcept {
        const float peak = vmaxvq_f32(v.buffer());
        return seed > peak ? seed : peak;
    }
    FTT_HOST_DEVICE float operator()(const neon_f32x4 &v) const noexcept { return vmaxvq_f32(v.buffer()); }
};

}  // namespace vops
}  // namespace ftt
#endif
