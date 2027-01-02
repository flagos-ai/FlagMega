// Copyright 2026 FlagOS Contributors
// Portions Copyright (c) 2023-2026 The ggml authors
// SPDX-License-Identifier: MIT
// Numerical source: ggml CPU ops.cpp and vec.h (MIT, ggml authors).
#include <ftt/ops/matmul/platforms/canaan/k230/matmul_glu/kernel.h>
#include <flagmega/platforms/canaan/k230/validation.h>
#include <cmath>
#if defined(__riscv_vector) && defined(__riscv_zvfh)
#include <ftt/arch/canaan/arch_types.h>
#include <ftt/ops/matmul/platforms/riscv64/rvv/silu_product.h>
#elif defined(__SSE2__)
#include <ftt/dtype.h>
#endif

namespace flagmega_k230_cpu {

#if defined(__SSE2__)
namespace {

#if defined(__AVX512F__) && defined(__AVX512DQ__)
constexpr int silu_lanes = 16;
#elif defined(__AVX2__) && defined(__FMA__)
constexpr int silu_lanes = 8;
#else
constexpr int silu_lanes = 4;
#endif

float mul_add(float x, float y, float z) {
#if defined(__FMA__) || (defined(__AVX512F__) && defined(__AVX512DQ__))
    return std::fma(x, y, z);
#else
    return x * y + z;
#endif
}

// One lane of the GGML x86 SiLU exponential. The SIMD body and scalar tail
// use different approximations, so preserve both the polynomial and the tail.
float silu_vector_exp(float x) {
    constexpr float rounding = 0x1.8p23f;
    const float z = mul_add(x, 0x1.715476p+0f, rounding);
    const float n = z - rounding;
    if (std::fabs(n) > 192.0f) {
        return n <= 0.0f ? 0.0f : INFINITY;
    }
    const float b = mul_add(-n, 0x1.7f7d1cp-20f, mul_add(-n, 0x1.62e4p-1f, x));
    const float u = b * b;
    const float p = mul_add(mul_add(0x1.0e4020p-7f, b, 0x1.573e2ep-5f), u,
                            mul_add(0x1.555e66p-3f, b, 0x1.fffdb6p-2f));
    if constexpr (silu_lanes == 16) {
        if (std::isnan(n)) { return n; }
        return std::scalbn(mul_add(p, u, mul_add(0x1.ffffecp-1f, b, 1.0f)), int(n));
    }
    const float j = mul_add(p, u, 0x1.ffffecp-1f * b);
    const uint32_t exponent = ftt::detail::copy_bits<uint32_t>(z) << 23;
    if (std::fabs(n) <= 126.0f) {
        const float scale = ftt::detail::copy_bits<float>(exponent + 0x3f800000u);
        return mul_add(j, scale, scale);
    }
    const uint32_t adjust = n <= 0.0f ? 0x82000000u : 0;
    const float scale = ftt::detail::copy_bits<float>(exponent - adjust);
    return mul_add(j, scale, scale) * ftt::detail::copy_bits<float>(adjust + 0x7f000000u);
}

} // namespace
#endif

void silu_product_f32(const float * gate, const float * up, int64_t elements, float * output) {
    matrix_shape(1, elements);
    require(gate && up && output, "K230 CPU missing GLU input/output");
    const size_t bytes = product(size_t(elements), sizeof(float));
    const uintptr_t begin = reinterpret_cast<uintptr_t>(output), other = reinterpret_cast<uintptr_t>(up);
    require(begin >= other ? begin - other >= bytes : other - begin >= bytes, "K230 CPU GLU output overlaps up");
#if defined(__riscv_vector) && defined(__riscv_zvfh)
    ftt::ops::riscv64_rvv::silu_product_f32<ftt::canaan::k230_math_policy>(
        gate, up, static_cast<size_t>(elements), output);
#else
    int64_t i = 0;
#if defined(__SSE2__)
    const int64_t vector_end = elements - elements % silu_lanes;
    for (; i < vector_end; i += silu_lanes) {
        float activated[silu_lanes];
        for (int lane = 0; lane < silu_lanes; ++lane) {
            const float value = gate[i + lane];
            activated[lane] = value / (1.0f + silu_vector_exp(0.0f - value));
        }
        for (int lane = 0; lane < silu_lanes; ++lane) {
            output[i + lane] = activated[lane];
        }
    }
#endif
    for (; i < elements; ++i) {
        output[i] = gate[i] / (1.0f + expf(-gate[i]));
    }
    for (int64_t j = 0; j < elements; ++j) {
        output[j] *= up[j];
    }
#endif
}

} // namespace flagmega_k230_cpu
