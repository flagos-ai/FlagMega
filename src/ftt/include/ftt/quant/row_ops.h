/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../dtype.h"
#include "ggml_encoding.h"
#include "k_blocks.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#if defined(__riscv_vector) && defined(__riscv_zvfh)
#include <riscv_vector.h>
#endif

namespace ftt::quant {

enum class activation_format : uint8_t {
    q8_0 = 0,
    q8_k = 1,
};

inline constexpr int encoding_block_size(ftt::quantized::GGML encoding) noexcept {
    switch (encoding) {
    case ftt::quantized::GGML::Q4_K:   return ftt::quantized::block_elements<ftt::quantized::GGML::Q4_K>;
    case ftt::quantized::GGML::Q5_K:   return ftt::quantized::block_elements<ftt::quantized::GGML::Q5_K>;
    case ftt::quantized::GGML::Q6_K:   return ftt::quantized::block_elements<ftt::quantized::GGML::Q6_K>;
    case ftt::quantized::GGML::IQ4_XS: return ftt::quantized::block_elements<ftt::quantized::GGML::IQ4_XS>;
    case ftt::quantized::GGML::IQ4_NL: return ftt::quantized::block_elements<ftt::quantized::GGML::IQ4_NL>;
    case ftt::quantized::GGML::Q4_0:   return ftt::quantized::block_elements<ftt::quantized::GGML::Q4_0>;
    case ftt::quantized::GGML::Q8_0:   return ftt::quantized::block_elements<ftt::quantized::GGML::Q8_0>;
    }
    return 0;
}

inline constexpr size_t encoding_block_bytes(ftt::quantized::GGML encoding) noexcept {
    switch (encoding) {
    case ftt::quantized::GGML::Q4_K:   return ftt::quantized::block_bytes<ftt::quantized::GGML::Q4_K>;
    case ftt::quantized::GGML::Q5_K:   return ftt::quantized::block_bytes<ftt::quantized::GGML::Q5_K>;
    case ftt::quantized::GGML::Q6_K:   return ftt::quantized::block_bytes<ftt::quantized::GGML::Q6_K>;
    case ftt::quantized::GGML::IQ4_XS: return ftt::quantized::block_bytes<ftt::quantized::GGML::IQ4_XS>;
    case ftt::quantized::GGML::IQ4_NL: return ftt::quantized::block_bytes<ftt::quantized::GGML::IQ4_NL>;
    case ftt::quantized::GGML::Q4_0:   return ftt::quantized::block_bytes<ftt::quantized::GGML::Q4_0>;
    case ftt::quantized::GGML::Q8_0:   return ftt::quantized::block_bytes<ftt::quantized::GGML::Q8_0>;
    }
    return 0;
}

inline constexpr activation_format dot_activation_format(ftt::quantized::GGML encoding) noexcept {
    switch (encoding) {
    case ftt::quantized::GGML::Q4_K:
    case ftt::quantized::GGML::Q5_K:
    case ftt::quantized::GGML::Q6_K:
    case ftt::quantized::GGML::IQ4_XS:
        return activation_format::q8_k;
    case ftt::quantized::GGML::IQ4_NL:
    case ftt::quantized::GGML::Q4_0:
    case ftt::quantized::GGML::Q8_0:
        return activation_format::q8_0;
    }
    return activation_format::q8_k;
}

inline constexpr int activation_block_size(activation_format format) noexcept {
    return format == activation_format::q8_k ? k_block_elements : q8_0_block_elements;
}

inline constexpr size_t activation_block_bytes(activation_format format) noexcept {
    return format == activation_format::q8_k ? sizeof(block_q8_K) : sizeof(block_q8_0);
}

inline size_t encoding_row_bytes(ftt::quantized::GGML encoding, int64_t cols) {
    const int block = encoding_block_size(encoding);
    if (block <= 0 || cols < 0 || cols % block != 0) {
        throw std::invalid_argument("Invalid quantized row geometry");
    }
    return size_t(cols / block) * encoding_block_bytes(encoding);
}

inline size_t activation_row_bytes(activation_format format, int64_t cols) {
    const int block = activation_block_size(format);
    if (cols < 0 || cols % block != 0) {
        throw std::invalid_argument("Invalid quantized activation row geometry");
    }
    return size_t(cols / block) * activation_block_bytes(format);
}

inline void f16_to_f32_row(const uint16_t * src, float * dst, int64_t count) noexcept {
    int64_t i = 0;
#if defined(__riscv_vector) && defined(__riscv_zvfh)
    const auto * half = reinterpret_cast<const _Float16 *>(src);
    while (i < count) {
        const size_t vl = __riscv_vsetvl_e16m2(size_t(count - i));
        __riscv_vse32_v_f32m4(dst + i, __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(half + i, vl), vl), vl);
        i += int64_t(vl);
    }
#else
    for (; i < count; ++i) {
        dst[i] = ftt::f16_to_f32(src[i]);
    }
#endif
}

inline void f32_to_f16_row(const float * src, uint16_t * dst, int64_t count) noexcept {
    int64_t i = 0;
#if defined(__riscv_vector) && defined(__riscv_zvfh)
    auto * half = reinterpret_cast<_Float16 *>(dst);
    while (i < count) {
        const size_t vl = __riscv_vsetvl_e16m2(size_t(count - i));
        __riscv_vse16_v_f16m2(half + i, __riscv_vfncvt_f_f_w_f16m2(__riscv_vle32_v_f32m4(src + i, vl), vl), vl);
        i += int64_t(vl);
    }
#else
    for (; i < count; ++i) {
        dst[i] = ftt::f32_to_f16(src[i]);
    }
#endif
}

inline void quantize_row_q8_0(const float * x, block_q8_0 * y, int64_t k) {
    if (k < 0 || k % q8_0_block_elements != 0) {
        throw std::invalid_argument("quantize_row_q8_0 requires columns divisible by 32");
    }
    const int64_t nb = k / q8_0_block_elements;
    for (int64_t i = 0; i < nb; ++i) {
        const float * block = x + i * q8_0_block_elements;
        float amax = 0.0f;
        for (int j = 0; j < q8_0_block_elements; ++j) {
            amax = std::max(amax, std::fabs(block[j]));
        }
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        y[i].d = ftt::f32_to_f16(d);
        for (int j = 0; j < q8_0_block_elements; ++j) {
            const float scaled = block[j] * id;
            const int q = int(std::nearbyint(scaled));
            y[i].qs[j] = int8_t(std::clamp(q, -128, 127));
        }
    }
}

inline void quantize_row_q8_K(const float * x, block_q8_K * y, int64_t k) {
    if (k < 0 || k % k_block_elements != 0) {
        throw std::invalid_argument("quantize_row_q8_K requires columns divisible by 256");
    }
    const int64_t nb = k / k_block_elements;
    for (int64_t i = 0; i < nb; ++i) {
        const float * block = x + i * k_block_elements;
        float max_val = 0.0f;
        float amax = 0.0f;
        for (int j = 0; j < k_block_elements; ++j) {
            const float ax = std::fabs(block[j]);
            if (ax > amax) {
                amax = ax;
                max_val = block[j];
            }
        }
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            std::memset(y[i].qs, 0, sizeof(y[i].qs));
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        const float iscale = -127.0f / max_val;
        for (int j = 0; j < k_block_elements; ++j) {
            const int v = int(std::nearbyint(iscale * block[j]));
            y[i].qs[j] = int8_t(std::min(127, std::max(-128, v)));
        }
        for (int j = 0; j < k_block_elements / 16; ++j) {
            int sum = 0;
            for (int l = 0; l < 16; ++l) {
                sum += y[i].qs[j * 16 + l];
            }
            y[i].bsums[j] = int16_t(sum);
        }
        y[i].d = 1.0f / iscale;
    }
}

inline void quantize_activation_row(activation_format format, const float * x, void * y, int64_t k) {
    if (format == activation_format::q8_k) {
        quantize_row_q8_K(x, static_cast<block_q8_K *>(y), k);
    } else {
        quantize_row_q8_0(x, static_cast<block_q8_0 *>(y), k);
    }
}

inline int validate_row_width(ftt::quantized::GGML encoding, int64_t k) {
    int block_elems = 0;
    switch (encoding) {
    case ftt::quantized::GGML::Q4_0:
    case ftt::quantized::GGML::IQ4_NL:
    case ftt::quantized::GGML::Q8_0:
        block_elems = q8_0_block_elements;
        break;
    case ftt::quantized::GGML::Q4_K:
    case ftt::quantized::GGML::Q5_K:
    case ftt::quantized::GGML::Q6_K:
    case ftt::quantized::GGML::IQ4_XS:
        block_elems = k_block_elements;
        break;
    default:
        throw std::invalid_argument("Unsupported quantized encoding");
    }
    if (k < 0 || k > int64_t(INT_MAX) || (k % block_elems) != 0) {
        throw std::invalid_argument("Quantized row width must be nonnegative, <= INT_MAX, and block-aligned");
    }
    return int(k);
}

inline void dequantize_row(ftt::quantized::GGML encoding, const void * src, float * dst, int64_t k) {
    const int n = validate_row_width(encoding, k);
    if (n == 0) { return; }
    const auto * bytes = static_cast<const uint8_t *>(src);
    switch (encoding) {
    case ftt::quantized::GGML::Q4_K:   ftt::quantized::decode_row<ftt::quantized::GGML::Q4_K>(bytes, dst, n); return;
    case ftt::quantized::GGML::Q5_K:   ftt::quantized::decode_row<ftt::quantized::GGML::Q5_K>(bytes, dst, n); return;
    case ftt::quantized::GGML::Q6_K:   ftt::quantized::decode_row<ftt::quantized::GGML::Q6_K>(bytes, dst, n); return;
    case ftt::quantized::GGML::IQ4_XS: ftt::quantized::decode_row<ftt::quantized::GGML::IQ4_XS>(bytes, dst, n); return;
    case ftt::quantized::GGML::IQ4_NL: ftt::quantized::decode_row<ftt::quantized::GGML::IQ4_NL>(bytes, dst, n); return;
    case ftt::quantized::GGML::Q4_0:   ftt::quantized::decode_row<ftt::quantized::GGML::Q4_0>(bytes, dst, n); return;
    case ftt::quantized::GGML::Q8_0:   ftt::quantized::decode_row<ftt::quantized::GGML::Q8_0>(bytes, dst, n); return;
    }
    throw std::invalid_argument("Unsupported quantized encoding");
}

inline float vec_dot_q8_0_q8_0(int n, const block_q8_0 * x, const block_q8_0 * y) noexcept {
    const int nb = n / q8_0_block_elements;
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        int sumi = 0;
        for (int j = 0; j < q8_0_block_elements; ++j) {
            sumi += int(x[i].qs[j]) * int(y[i].qs[j]);
        }
        sumf += float(sumi) * (ftt::f16_to_f32(x[i].d) * ftt::f16_to_f32(y[i].d));
    }
    return sumf;
}

inline float vec_dot_q4_0_q8_0(int n, const block_q4_0 * x, const block_q8_0 * y) noexcept {
    const int nb = n / q4_0_block_elements;
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        int sumi = 0;
        for (int j = 0; j < q4_0_block_elements / 2; ++j) {
            const int v0 = (x[i].qs[j] & 0x0F) - 8;
            const int v1 = (x[i].qs[j] >> 4) - 8;
            sumi += v0 * int(y[i].qs[j]) + v1 * int(y[i].qs[j + q4_0_block_elements / 2]);
        }
        sumf += float(sumi) * (ftt::f16_to_f32(x[i].d) * ftt::f16_to_f32(y[i].d));
    }
    return sumf;
}

inline float vec_dot_iq4_nl_q8_0(int n, const block_iq4_nl * x, const block_q8_0 * y) noexcept {
    const int nb = n / q4_0_block_elements;
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        int sumi = 0;
        for (int j = 0; j < q4_0_block_elements / 2; ++j) {
            const int v0 = detail::iq4_level(x[i].qs[j] & 0x0F);
            const int v1 = detail::iq4_level(x[i].qs[j] >> 4);
            sumi += v0 * int(y[i].qs[j]) + v1 * int(y[i].qs[j + q4_0_block_elements / 2]);
        }
        sumf += float(sumi) * (ftt::f16_to_f32(x[i].d) * ftt::f16_to_f32(y[i].d));
    }
    return sumf;
}

inline float vec_dot_iq4_xs_q8_K(int n, const block_iq4_xs * x, const block_q8_K * y) noexcept {
    const int nb = n / k_block_elements;
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d = ftt::f16_to_f32(x[i].d) * y[i].d;
        int sumi = 0;
        for (int ib = 0; ib < k_block_elements / 32; ++ib) {
            const int ls = ((x[i].scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                           (((x[i].scales_h >> (2 * ib)) & 3) << 4);
            const int dl = ls - 32;
            const uint8_t * qs = x[i].qs + ib * 16;
            const int8_t * q8 = y[i].qs + ib * 32;
            int sub = 0;
            for (int j = 0; j < 16; ++j) {
                sub += detail::iq4_level(qs[j] & 0x0F) * int(q8[j]) +
                       detail::iq4_level(qs[j] >> 4) * int(q8[j + 16]);
            }
            sumi += dl * sub;
        }
        sumf += d * float(sumi);
    }
    return sumf;
}

inline float vec_dot_q4_K_q8_K(int n, const block_q4_K * x, const block_q8_K * y) noexcept {
    const int nb = n / k_block_elements;
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d = ftt::f16_to_f32(x[i].d) * y[i].d;
        const float dmin = ftt::f16_to_f32(x[i].dmin) * y[i].d;
        int sumi_sc = 0;
        int sumi_min = 0;
        for (int j = 0; j < 8; ++j) {
            const auto [sc, m] = detail::decode_group_scale_min(x[i].scales, size_t(j));
            sumi_min += m * (int(y[i].bsums[2 * j]) + int(y[i].bsums[2 * j + 1]));
            const uint8_t * q = x[i].qs + (j / 2) * 32;
            const int8_t * q8 = y[i].qs + j * 32;
            int sub = 0;
            if ((j & 1) == 0) {
                for (int l = 0; l < 32; ++l) { sub += int(q[l] & 0x0F) * int(q8[l]); }
            } else {
                for (int l = 0; l < 32; ++l) { sub += int(q[l] >> 4) * int(q8[l]); }
            }
            sumi_sc += sc * sub;
        }
        sumf += d * float(sumi_sc) - dmin * float(sumi_min);
    }
    return sumf;
}

inline float vec_dot_q5_K_q8_K(int n, const block_q5_K * x, const block_q8_K * y) noexcept {
    const int nb = n / k_block_elements;
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d = ftt::f16_to_f32(x[i].d) * y[i].d;
        const float dmin = ftt::f16_to_f32(x[i].dmin) * y[i].d;
        int sumi_sc = 0;
        int sumi_min = 0;
        for (int j = 0; j < 8; ++j) {
            const auto [sc, m] = detail::decode_group_scale_min(x[i].scales, size_t(j));
            sumi_min += m * (int(y[i].bsums[2 * j]) + int(y[i].bsums[2 * j + 1]));
            const uint8_t * q = x[i].qs + (j / 2) * 32;
            const int8_t * q8 = y[i].qs + j * 32;
            const uint8_t hm = uint8_t(1u << j);
            int sub = 0;
            if ((j & 1) == 0) {
                for (int l = 0; l < 32; ++l) {
                    const int v = int(q[l] & 0x0F) + ((x[i].qh[l] & hm) ? 16 : 0);
                    sub += v * int(q8[l]);
                }
            } else {
                for (int l = 0; l < 32; ++l) {
                    const int v = int(q[l] >> 4) + ((x[i].qh[l] & hm) ? 16 : 0);
                    sub += v * int(q8[l]);
                }
            }
            sumi_sc += sc * sub;
        }
        sumf += d * float(sumi_sc) - dmin * float(sumi_min);
    }
    return sumf;
}

inline float vec_dot_q6_K_q8_K(int n, const block_q6_K * x, const block_q8_K * y) noexcept {
    const int nb = n / k_block_elements;
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d = ftt::f16_to_f32(x[i].d) * y[i].d;
        int sumi = 0;
        for (int half = 0; half < 2; ++half) {
            const uint8_t * ql = x[i].ql + half * 64;
            const uint8_t * qh = x[i].qh + half * 32;
            const int8_t * sc = x[i].scales + half * 8;
            const int8_t * q8 = y[i].qs + half * 128;
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = int((ql[l +  0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = int((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = int((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = int((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3) << 4)) - 32;
                sumi += sc[is + 0] * q1 * int(q8[l +  0])
                      + sc[is + 2] * q2 * int(q8[l + 32])
                      + sc[is + 4] * q3 * int(q8[l + 64])
                      + sc[is + 6] * q4 * int(q8[l + 96]);
            }
        }
        sumf += d * float(sumi);
    }
    return sumf;
}

inline float vec_dot(ftt::quantized::GGML encoding, int64_t n, const void * weights, const void * activations) {
    const int width = validate_row_width(encoding, n);
    if (width == 0) { return 0.0f; }
    switch (encoding) {
    case ftt::quantized::GGML::Q8_0:   return vec_dot_q8_0_q8_0(width, static_cast<const block_q8_0 *>(weights), static_cast<const block_q8_0 *>(activations));
    case ftt::quantized::GGML::Q4_0:   return vec_dot_q4_0_q8_0(width, static_cast<const block_q4_0 *>(weights), static_cast<const block_q8_0 *>(activations));
    case ftt::quantized::GGML::IQ4_NL: return vec_dot_iq4_nl_q8_0(width, static_cast<const block_iq4_nl *>(weights), static_cast<const block_q8_0 *>(activations));
    case ftt::quantized::GGML::IQ4_XS: return vec_dot_iq4_xs_q8_K(width, static_cast<const block_iq4_xs *>(weights), static_cast<const block_q8_K *>(activations));
    case ftt::quantized::GGML::Q4_K:   return vec_dot_q4_K_q8_K(width, static_cast<const block_q4_K *>(weights), static_cast<const block_q8_K *>(activations));
    case ftt::quantized::GGML::Q5_K:   return vec_dot_q5_K_q8_K(width, static_cast<const block_q5_K *>(weights), static_cast<const block_q8_K *>(activations));
    case ftt::quantized::GGML::Q6_K:   return vec_dot_q6_K_q8_K(width, static_cast<const block_q6_K *>(weights), static_cast<const block_q8_K *>(activations));
    }
    throw std::invalid_argument("Unsupported quantized vec_dot encoding");
}

} // namespace ftt::quant
