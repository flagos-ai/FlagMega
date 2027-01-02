// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

enum class Binary { add, sub, mul, div };
enum class Unary { gelu, relu, tanh, softplus, sin, cos, exp, clamp };

template<Binary op>
void binary(const float *lhs, const float *rhs, float *y, int rows, int columns,
            int lhs_row, int lhs_column, int rhs_row, int rhs_column) {
    for (int t = 0; t < rows; ++t) {
        const float *a = lhs + t * lhs_row;
        const float *b = rhs + t * rhs_row;
#if defined(__riscv_vector)
        for (int c = 0; c < columns;) {
            const size_t vl = __riscv_vsetvl_e32m4(columns - c);
            const auto av = lhs_column ? __riscv_vle32_v_f32m4(a + c, vl) : __riscv_vfmv_v_f_f32m4(*a, vl);
            const auto bv = rhs_column ? __riscv_vle32_v_f32m4(b + c, vl) : __riscv_vfmv_v_f_f32m4(*b, vl);
            vfloat32m4_t result;
            if constexpr (op == Binary::add) { result = __riscv_vfadd_vv_f32m4(av, bv, vl); }
            if constexpr (op == Binary::sub) { result = __riscv_vfsub_vv_f32m4(av, bv, vl); }
            if constexpr (op == Binary::mul) { result = __riscv_vfmul_vv_f32m4(av, bv, vl); }
            if constexpr (op == Binary::div) { result = __riscv_vfdiv_vv_f32m4(av, bv, vl); }
            __riscv_vse32_v_f32m4(y + t * columns + c, result, vl);
            c += vl;
        }
#else
        for (int c = 0; c < columns; ++c) {
            const float x = a[c * lhs_column], z = b[c * rhs_column];
            float &out = y[t * columns + c];
            if constexpr (op == Binary::add) { out = x + z; }
            if constexpr (op == Binary::sub) { out = x - z; }
            if constexpr (op == Binary::mul) { out = x * z; }
            if constexpr (op == Binary::div) { out = x / z; }
        }
#endif
    }
}

#if defined(__riscv_vector)
inline vfloat32m2_t exp_m2(vfloat32m2_t x, size_t vl) {
    const auto input = x;
    x = __riscv_vfmax_vf_f32m2(__riscv_vfmin_vf_f32m2(x, 89.0f, vl), -104.0f, vl);
    const auto n = __riscv_vfcvt_x_f_v_i32m2(__riscv_vfmul_vf_f32m2(x, 1.4426950408889634f, vl), vl);
    const auto nf = __riscv_vfcvt_f_x_v_f32m2(n, vl);
    const auto rhi = __riscv_vfnmsac_vf_f32m2(x, 0.693145751953125f, nf, vl);
    const auto r = __riscv_vfnmsac_vf_f32m2(rhi, 1.428606765330187e-6f, nf, vl);
    auto p = __riscv_vfmv_v_f_f32m2(1.0f / 720.0f, vl);
    p = __riscv_vfmadd_vv_f32m2(p, r, __riscv_vfmv_v_f_f32m2(1.0f / 120.0f, vl), vl);
    p = __riscv_vfmadd_vv_f32m2(p, r, __riscv_vfmv_v_f_f32m2(1.0f / 24.0f, vl), vl);
    p = __riscv_vfmadd_vv_f32m2(p, r, __riscv_vfmv_v_f_f32m2(1.0f / 6.0f, vl), vl);
    p = __riscv_vfmadd_vv_f32m2(p, r, __riscv_vfmv_v_f_f32m2(0.5f, vl), vl);
    const auto one = __riscv_vfmv_v_f_f32m2(1.0f, vl);
    p = __riscv_vfmadd_vv_f32m2(p, r, one, vl);
    p = __riscv_vfmadd_vv_f32m2(p, r, one, vl);
    const auto e = __riscv_vmax_vx_i32m2(__riscv_vmin_vx_i32m2(n, 127, vl), -126, vl);
    const auto power_of_two = [vl](vint32m2_t exponent) {
        return __riscv_vreinterpret_v_i32m2_f32m2(
            __riscv_vsll_vx_i32m2(__riscv_vadd_vx_i32m2(exponent, 127, vl), 23, vl));
    };
    p = __riscv_vfmul_vv_f32m2(p, power_of_two(__riscv_vsub_vv_i32m2(n, e, vl)), vl);
    p = __riscv_vfmul_vv_f32m2(p, power_of_two(e), vl);
    const auto nan = __riscv_vmfne_vv_f32m2_b16(input, input, vl);
    return __riscv_vmerge_vvm_f32m2(p, input, nan, vl);
}

template<bool cosine>
inline vfloat32m2_t trig_quadrant(vfloat32m2_t s, vfloat32m2_t c, vint32m2_t q, size_t vl) {
    if constexpr (cosine) { q = __riscv_vadd_vx_i32m2(q, 1, vl); }
    const auto odd = __riscv_vmsne_vx_i32m2_b16(__riscv_vand_vx_i32m2(q, 1, vl), 0, vl);
    const auto flip = __riscv_vmsne_vx_i32m2_b16(__riscv_vand_vx_i32m2(q, 2, vl), 0, vl);
    const auto result = __riscv_vmerge_vvm_f32m2(s, c, odd, vl);
    return __riscv_vmerge_vvm_f32m2(result, __riscv_vfneg_v_f32m2(result, vl), flip, vl);
}

// Reduce float inputs outside the RVV Cody-Waite range using 192 fractional
// bits of 2/pi. Multiplying the 24-bit significand leaves enough bits to
// recover the quadrant and a 64-bit fractional remainder for every float.
inline void reduce_large_phase(uint32_t magnitude, int &quadrant, float &reduced) {
    constexpr uint64_t two_over_pi[] = {
        0xdb6295993c439041ULL, 0xfc2757d1f534ddc0ULL, 0xa2f9836e4e441529ULL,
    };
    const auto significand = (magnitude & 0x7fffff) | 0x800000;
    uint64_t product[5] = {};
    __uint128_t carry = 0;
    for (unsigned i = 0; i < 3; ++i) {
        carry += __uint128_t(two_over_pi[i]) * significand;
        product[i] = uint64_t(carry);
        carry >>= 64;
    }
    product[3] = uint64_t(carry);
    const auto shift = [&](unsigned bits) {
        const unsigned offset = bits % 64, limb = bits / 64;
        return offset ? (product[limb] >> offset) | (product[limb + 1] << (64 - offset)) : product[limb];
    };
    const unsigned fraction_at = 342 - (magnitude >> 23);
    const uint64_t fraction = shift(fraction_at - 64);
    const unsigned round_up = fraction >> 63;
    quadrant = int((shift(fraction_at) + round_up) & 3);
    const double remainder = round_up ? -double(~fraction + 1) : double(fraction);
    reduced = float(remainder * (0x1p-64 * 1.57079632679489661923));
}

inline void slow_sincos_f32(float x, float *sin_out, float *cos_out) {
    if (x == 0.0f) {
        if (sin_out) { *sin_out = x; }
        if (cos_out) { *cos_out = 1.0f; }
        return;
    }
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint32_t magnitude = bits & 0x7fffffff;
    if (magnitude >= 0x7f800000) {
        const float nan = x - x;
        if (sin_out) { *sin_out = nan; }
        if (cos_out) { *cos_out = nan; }
        return;
    }
    int q;
    float r;
    if (magnitude > 0x49800000) {
        reduce_large_phase(magnitude, q, r);
        if (bits >> 31) { q = -q; r = -r; }
    } else {
        const double scaled = double(x) * 0.63661977236758134308;
        q = int(scaled + (scaled < 0 ? -0.5 : 0.5));
        r = float(double(x) - q * 1.57079632679489661923);
    }
    const float r2 = r * r;
    const float s = r + r * r2 * ((-1.0f / 5040 * r2 + 1.0f / 120) * r2 - 1.0f / 6);
    const float c = 1.0f + r2 * (((1.0f / 40320 * r2 - 1.0f / 720) * r2 + 1.0f / 24) * r2 - 0.5f);
    const float a = q & 1 ? c : s;
    const float b = q & 1 ? s : c;
    if (sin_out) { *sin_out = q & 2 ? -a : a; }
    if (cos_out) { *cos_out = (q + 1) & 2 ? -b : b; }
}
inline void sincos_reduced(vfloat32m2_t v, size_t vl, vfloat32m2_t &s,
                           vfloat32m2_t &c, vint32m2_t &q) {
    q = __riscv_vfcvt_x_f_v_i32m2(__riscv_vfmul_vf_f32m2(v, 0.6366197723675814f, vl), vl);
    const auto qf = __riscv_vfcvt_f_x_v_f32m2(q, vl);
    const auto hi = __riscv_vfnmsac_vf_f32m2(v, 1.570796251296997f, qf, vl);
    auto r = __riscv_vfnmsac_vf_f32m2(hi, 7.549789415861596e-8f, qf, vl);
    const auto zero = __riscv_vmfeq_vf_f32m2_b16(v, 0.0f, vl);
    r = __riscv_vmerge_vvm_f32m2(r, v, zero, vl);
    const auto r2 = __riscv_vfmul_vv_f32m2(r, r, vl);
    s = __riscv_vfmv_v_f_f32m2(-1.0f / 5040.0f, vl);
    s = __riscv_vfmadd_vv_f32m2(s, r2, __riscv_vfmv_v_f_f32m2(1.0f / 120.0f, vl), vl);
    s = __riscv_vfmadd_vv_f32m2(s, r2, __riscv_vfmv_v_f_f32m2(-1.0f / 6.0f, vl), vl);
    s = __riscv_vfmacc_vv_f32m2(r, __riscv_vfmul_vv_f32m2(r, r2, vl), s, vl);
    s = __riscv_vmerge_vvm_f32m2(s, v, zero, vl);
    c = __riscv_vfmv_v_f_f32m2(1.0f / 40320.0f, vl);
    c = __riscv_vfmadd_vv_f32m2(c, r2, __riscv_vfmv_v_f_f32m2(-1.0f / 720.0f, vl), vl);
    c = __riscv_vfmadd_vv_f32m2(c, r2, __riscv_vfmv_v_f_f32m2(1.0f / 24.0f, vl), vl);
    c = __riscv_vfmadd_vv_f32m2(c, r2, __riscv_vfmv_v_f_f32m2(-0.5f, vl), vl);
    c = __riscv_vfmadd_vv_f32m2(c, r2, __riscv_vfmv_v_f_f32m2(1.0f, vl), vl);
}
#endif

inline void sincos_f32(const float *x, float *sin_out, float *cos_out, size_t n) {
    for (size_t i = 0; i < n;) {
#if defined(__riscv_vector)
        const size_t vl = __riscv_vsetvl_e32m2(n - i);
        const auto v = __riscv_vle32_v_f32m2(x + i, vl);
        const auto small = __riscv_vmfle_vf_f32m2_b16(__riscv_vfabs_v_f32m2(v, vl), 1048576.0f, vl);
        if (__riscv_vcpop_m_b16(small, vl) == vl) {
            vfloat32m2_t s, c;
            vint32m2_t q;
            sincos_reduced(v, vl, s, c, q);
            if (sin_out) { __riscv_vse32_v_f32m2(sin_out + i, trig_quadrant<false>(s, c, q, vl), vl); }
            if (cos_out) { __riscv_vse32_v_f32m2(cos_out + i, trig_quadrant<true>(s, c, q, vl), vl); }
            i += vl;
            continue;
        }
#endif
#if defined(__riscv_vector)
        slow_sincos_f32(x[i], sin_out ? sin_out + i : nullptr, cos_out ? cos_out + i : nullptr);
#else
        const float value = x[i];
        if (sin_out) { sin_out[i] = std::sin(value); }
        if (cos_out) { cos_out[i] = std::cos(value); }
#endif
        ++i;
    }
}

inline void exp_clamp_f32(const float *x, float *y, size_t n, float high) {
    for (size_t i = 0; i < n;) {
#if defined(__riscv_vector)
        const size_t vl = __riscv_vsetvl_e32m2(n - i);
        const auto exp = exp_m2(__riscv_vle32_v_f32m2(x + i, vl), vl);
        const auto clamp = __riscv_vmfgt_vf_f32m2_b16(exp, high, vl);
        __riscv_vse32_v_f32m2(y + i, __riscv_vfmin_vf_f32m2_mu(clamp, exp, exp, high, vl), vl);
        i += vl;
#else
        y[i] = std::min(std::exp(x[i]), high);
        ++i;
#endif
    }
}

#if defined(__riscv_vector)
[[gnu::always_inline]] inline vfloat32m2_t exp_negative_m2(vfloat32m2_t x, size_t vl);
[[gnu::always_inline]] inline vfloat32m2_t reciprocal_m2(vfloat32m2_t x, size_t vl);
[[gnu::always_inline]] inline vfloat32m2_t tanh_m2(vfloat32m2_t x, size_t vl);

inline vfloat32m2_t softplus_m2(vfloat32m2_t x, size_t vl) {
    const auto e = exp_m2(__riscv_vfneg_v_f32m2(__riscv_vfabs_v_f32m2(x, vl), vl), vl);
    // log(1 + e) = 2 atanh(e / (2 + e)), with 0 <= e / (2 + e) <= 1/3.
    const auto z = __riscv_vfmul_vv_f32m2(e, reciprocal_m2(__riscv_vfadd_vf_f32m2(e, 2.0f, vl), vl), vl);
    const auto square = __riscv_vfmul_vv_f32m2(z, z, vl);
    auto series = __riscv_vfmv_v_f_f32m2(1.0f / 13.0f, vl);
    for (int i = 11; i >= 1; i -= 2) {
        series = __riscv_vfmadd_vv_f32m2(series, square, __riscv_vfmv_v_f_f32m2(1.0f / i, vl), vl);
    }
    return __riscv_vfmacc_vv_f32m2(__riscv_vfmax_vf_f32m2(x, 0.0f, vl), __riscv_vfadd_vv_f32m2(z, z, vl), series, vl);
}
#endif

template<Unary op>
void unary(const float *x, float *y, size_t n, float low = 0.0f, float high = 0.0f) {
#if defined(__riscv_vector)
    if constexpr (op == Unary::sin || op == Unary::cos) {
        sincos_f32(x, op == Unary::sin ? y : nullptr, op == Unary::cos ? y : nullptr, n);
        return;
    }
    if constexpr (op == Unary::tanh || op == Unary::softplus) {
        for (size_t i = 0; i < n;) {
            const size_t vl = __riscv_vsetvl_e32m2(n - i);
            const auto v = __riscv_vle32_v_f32m2(x + i, vl);
            const auto out = op == Unary::tanh ? tanh_m2(v, vl) : softplus_m2(v, vl);
            __riscv_vse32_v_f32m2(y + i, out, vl);
            i += vl;
        }
        return;
    }
    if constexpr (op == Unary::exp) {
        exp_clamp_f32(x, y, n, std::numeric_limits<float>::infinity());
        return;
    }
    if constexpr (op == Unary::sin || op == Unary::cos) {
        sincos_f32(x, op == Unary::sin ? y : nullptr, op == Unary::cos ? y : nullptr, n);
        return;
    }
    if constexpr (op == Unary::clamp) {
        for (size_t i = 0; i < n;) {
            const size_t vl = __riscv_vsetvl_e32m4(n - i);
            auto v = __riscv_vle32_v_f32m4(x + i, vl);
            const auto below = __riscv_vmflt_vf_f32m4_b8(v, low, vl);
            v = __riscv_vfmax_vf_f32m4_mu(below, v, v, low, vl);
            const auto above = __riscv_vmfgt_vf_f32m4_b8(v, high, vl);
            v = __riscv_vfmin_vf_f32m4_mu(above, v, v, high, vl);
            __riscv_vse32_v_f32m4(y + i, v, vl);
            i += vl;
        }
        return;
    }
    if constexpr (op == Unary::gelu) {
        // Approximate the Gaussian tail with r / q(r)^8, where r = min(abs(x), 10).
        const size_t vl = __riscv_vsetvlmax_e32m2();
        const size_t step = 2 * vl;
        const vfloat32m2_t d3_v = __riscv_vfmv_v_f_f32m2(1.322878555e-02f, vl);
        const vfloat32m2_t d2_v = __riscv_vfmv_v_f_f32m2(4.583756679e-02f, vl);
        const vfloat32m2_t d1_v = __riscv_vfmv_v_f_f32m2(1.097874610e-01f, vl);
        const vfloat32m2_t d0_v = __riscv_vfmv_v_f_f32m2(1.090394043e+00f, vl);
        const vfloat32m2_t two_v = __riscv_vfmv_v_f_f32m2(2.0f, vl);
        constexpr float d5 = 8.282661924e-04f;
        constexpr float d4 = -1.315605635e-03f;
        size_t i = 0;
        for (; i + step <= n; i += step) {
            const vfloat32m2_t x0 = __riscv_vle32_v_f32m2(x + i, vl);
            const vfloat32m2_t x1 = __riscv_vle32_v_f32m2(x + i + vl, vl);
            const vfloat32m2_t r0 = __riscv_vfmin_vf_f32m2(__riscv_vfabs_v_f32m2(x0, vl), 10.0f, vl);
            const vfloat32m2_t r1 = __riscv_vfmin_vf_f32m2(__riscv_vfabs_v_f32m2(x1, vl), 10.0f, vl);
            vfloat32m2_t p0 = __riscv_vfmax_vf_f32m2(x0, 0.0f, vl);
            vfloat32m2_t p1 = __riscv_vfmax_vf_f32m2(x1, 0.0f, vl);
            vfloat32m2_t q0 = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(r0, d5, vl), d4, vl);
            vfloat32m2_t q1 = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(r1, d5, vl), d4, vl);
            q0 = __riscv_vfmadd_vv_f32m2(q0, r0, d3_v, vl);
            q1 = __riscv_vfmadd_vv_f32m2(q1, r1, d3_v, vl);
            q0 = __riscv_vfmadd_vv_f32m2(q0, r0, d2_v, vl);
            q1 = __riscv_vfmadd_vv_f32m2(q1, r1, d2_v, vl);
            q0 = __riscv_vfmadd_vv_f32m2(q0, r0, d1_v, vl);
            q1 = __riscv_vfmadd_vv_f32m2(q1, r1, d1_v, vl);
            q0 = __riscv_vfmadd_vv_f32m2(q0, r0, d0_v, vl);
            q1 = __riscv_vfmadd_vv_f32m2(q1, r1, d0_v, vl);
            vfloat32m2_t u0 = __riscv_vfrec7_v_f32m2(q0, vl);
            vfloat32m2_t u1 = __riscv_vfrec7_v_f32m2(q1, vl);
            q0 = __riscv_vfnmsub_vv_f32m2(q0, u0, two_v, vl);
            q1 = __riscv_vfnmsub_vv_f32m2(q1, u1, two_v, vl);
            u0 = __riscv_vfmul_vv_f32m2(u0, q0, vl);
            u1 = __riscv_vfmul_vv_f32m2(u1, q1, vl);
            u0 = __riscv_vfmul_vv_f32m2(u0, u0, vl);
            u1 = __riscv_vfmul_vv_f32m2(u1, u1, vl);
            u0 = __riscv_vfmul_vv_f32m2(u0, u0, vl);
            u1 = __riscv_vfmul_vv_f32m2(u1, u1, vl);
            u0 = __riscv_vfmul_vv_f32m2(u0, u0, vl);
            u1 = __riscv_vfmul_vv_f32m2(u1, u1, vl);
            p0 = __riscv_vfnmsac_vv_f32m2(p0, r0, u0, vl);
            p1 = __riscv_vfnmsac_vv_f32m2(p1, r1, u1, vl);
            __riscv_vse32_v_f32m2(y + i, p0, vl);
            __riscv_vse32_v_f32m2(y + i + vl, p1, vl);
        }
        for (; i < n;) {
            const size_t tvl = __riscv_vsetvl_e32m2(n - i);
            const vfloat32m2_t xv = __riscv_vle32_v_f32m2(x + i, tvl);
            const vfloat32m2_t r = __riscv_vfmin_vf_f32m2(__riscv_vfabs_v_f32m2(xv, tvl), 10.0f, tvl);
            vfloat32m2_t q = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(r, d5, tvl), d4, tvl);
            q = __riscv_vfmadd_vv_f32m2(q, r, d3_v, tvl);
            q = __riscv_vfmadd_vv_f32m2(q, r, d2_v, tvl);
            q = __riscv_vfmadd_vv_f32m2(q, r, d1_v, tvl);
            q = __riscv_vfmadd_vv_f32m2(q, r, d0_v, tvl);
            vfloat32m2_t u = __riscv_vfrec7_v_f32m2(q, tvl);
            q = __riscv_vfnmsub_vv_f32m2(q, u, two_v, tvl);
            u = __riscv_vfmul_vv_f32m2(u, q, tvl);
            u = __riscv_vfmul_vv_f32m2(u, u, tvl);
            u = __riscv_vfmul_vv_f32m2(u, u, tvl);
            u = __riscv_vfmul_vv_f32m2(u, u, tvl);
            vfloat32m2_t p = __riscv_vfmax_vf_f32m2(xv, 0.0f, tvl);
            p = __riscv_vfnmsac_vv_f32m2(p, r, u, tvl);
            __riscv_vse32_v_f32m2(y + i, p, tvl);
            i += tvl;
        }
        return;
    }
    if constexpr (op == Unary::relu) {
        for (size_t i = 0; i < n;) {
            const size_t vl = __riscv_vsetvl_e32m4(n - i);
            const auto v = __riscv_vle32_v_f32m4(x + i, vl);
            const auto negative = __riscv_vmflt_vf_f32m4_b8(v, 0.0f, vl);
            // Match std::max for NaN and signed zero as well as finite values.
            const auto r = __riscv_vfmax_vf_f32m4_mu(negative, v, v, 0.0f, vl);
            __riscv_vse32_v_f32m4(y + i, r, vl);
            i += vl;
        }
        return;
    }
#endif
    for (size_t i = 0; i < n; ++i) {
        const float a = x[i];
        if constexpr (op == Unary::gelu) { y[i] = 0.5f * a * (1.0f + std::erf(a * 0.7071067811865475f)); }
        if constexpr (op == Unary::relu) { y[i] = std::max(a, 0.0f); }
        if constexpr (op == Unary::tanh) { y[i] = std::tanh(a); }
        if constexpr (op == Unary::softplus) { y[i] = std::max(a, 0.0f) + std::log1p(std::exp(-std::abs(a))); }
        if constexpr (op == Unary::sin) { y[i] = std::sin(a); }
        if constexpr (op == Unary::cos) { y[i] = std::cos(a); }
        if constexpr (op == Unary::exp) { y[i] = std::exp(a); }
        if constexpr (op == Unary::clamp) { y[i] = std::clamp(a, low, high); }
    }
}
