// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

// sin(2*pi*k/256), k=0..64. The other quadrants use sign and index symmetry.
inline constexpr float fft_sin_quarter[65] = {
    0.000000000e+00f, 2.454122852e-02f, 4.906767433e-02f, 7.356456360e-02f, 9.801714033e-02f,
    1.224106752e-01f, 1.467304745e-01f, 1.709618888e-01f, 1.950903220e-01f, 2.191012402e-01f,
    2.429801799e-01f, 2.667127575e-01f, 2.902846773e-01f, 3.136817404e-01f, 3.368898534e-01f,
    3.598950365e-01f, 3.826834324e-01f, 4.052413140e-01f, 4.275550934e-01f, 4.496113297e-01f,
    4.713967368e-01f, 4.928981922e-01f, 5.141027442e-01f, 5.349976199e-01f, 5.555702330e-01f,
    5.758081914e-01f, 5.956993045e-01f, 6.152315906e-01f, 6.343932842e-01f, 6.531728430e-01f,
    6.715589548e-01f, 6.895405447e-01f, 7.071067812e-01f, 7.242470830e-01f, 7.409511254e-01f,
    7.572088465e-01f, 7.730104534e-01f, 7.883464276e-01f, 8.032075315e-01f, 8.175848132e-01f,
    8.314696123e-01f, 8.448535652e-01f, 8.577286100e-01f, 8.700869911e-01f, 8.819212643e-01f,
    8.932243012e-01f, 9.039892931e-01f, 9.142097557e-01f, 9.238795325e-01f, 9.329927988e-01f,
    9.415440652e-01f, 9.495281806e-01f, 9.569403357e-01f, 9.637760658e-01f, 9.700312532e-01f,
    9.757021300e-01f, 9.807852804e-01f, 9.852776424e-01f, 9.891765100e-01f, 9.924795346e-01f,
    9.951847267e-01f, 9.972904567e-01f, 9.987954562e-01f, 9.996988187e-01f, 1.000000000e+00f,
};

inline float fft_sin(unsigned index) {
    const unsigned quadrant = (index >> 6) & 3;
    const unsigned offset = index & 63;
    const float magnitude = fft_sin_quarter[(quadrant & 1) ? 64 - offset : offset];
    return (quadrant & 2) ? -magnitude : magnitude;
}

struct ScalarFft {
    using Lane = float;
    static constexpr int frames = 1;
    static Lane load(const float *p) { return *p; }
    static Lane load_frames(const float *p, int) { return *p; }
    static void store(float *p, Lane v) { *p = v; }
    static void store_frames(float *p, Lane v) { *p = v; }
    static Lane add(Lane a, Lane b) { return a + b; }
    static Lane sub(Lane a, Lane b) { return a - b; }
    static Lane mul(Lane a, float b) { return a * b; }
    static Lane magnitude(Lane a, Lane b) { return std::sqrt(a * a + b * b); }
};

#if defined(__riscv_vector)
struct RvvFft {
    using Lane = vfloat32m1_t;
    static constexpr int frames = 4;
    static Lane load(const float *p) { return __riscv_vle32_v_f32m1(p, frames); }
    static Lane load_frames(const float *p, int stride) {
        return __riscv_vlse32_v_f32m1(p, ptrdiff_t(stride) * sizeof(float), frames);
    }
    static void store(float *p, Lane v) { __riscv_vse32_v_f32m1(p, v, frames); }
    static void store_frames(float *p, Lane v) {
        __riscv_vsse32_v_f32m1(p, 129 * sizeof(float), v, frames);
    }
    static Lane add(Lane a, Lane b) { return __riscv_vfadd_vv_f32m1(a, b, frames); }
    static Lane sub(Lane a, Lane b) { return __riscv_vfsub_vv_f32m1(a, b, frames); }
    static Lane mul(Lane a, float b) { return __riscv_vfmul_vf_f32m1(a, b, frames); }
    static Lane magnitude(Lane a, Lane b) {
        return __riscv_vfsqrt_v_f32m1(__riscv_vfmacc_vv_f32m1(__riscv_vfmul_vv_f32m1(a, a, frames),
                                                               b, b, frames), frames);
    }
};
#endif

template<class Fft>
inline void fft_rotate(typename Fft::Lane &re, typename Fft::Lane &im, unsigned angle) {
    const float cosine = fft_sin(angle + 64);
    const float sine = fft_sin(angle);
    const auto rotated_re = Fft::add(Fft::mul(re, cosine), Fft::mul(im, sine));
    im = Fft::sub(Fft::mul(im, cosine), Fft::mul(re, sine));
    re = rotated_re;
}

template<class Fft, int Span>
inline void fft_radix4(float (&data)[128][2][Fft::frames]) {
    for (int block = 0; block < 128; block += 4 * Span) {
        for (int j = 0; j < Span; ++j) {
            auto &a = data[block + j];
            auto &b = data[block + j + Span];
            auto &c = data[block + j + 2 * Span];
            auto &d = data[block + j + 3 * Span];
            const auto ar = Fft::load(a[0]), ai = Fft::load(a[1]);
            auto br = Fft::load(b[0]), bi = Fft::load(b[1]);
            auto cr = Fft::load(c[0]), ci = Fft::load(c[1]);
            auto dr = Fft::load(d[0]), di = Fft::load(d[1]);
            // Binary reversal swaps the two middle radix-4 inputs.
            if (j) {
                const unsigned angle = j * (64 / Span);
                fft_rotate<Fft>(br, bi, 2 * angle);
                fft_rotate<Fft>(cr, ci, angle);
                fft_rotate<Fft>(dr, di, 3 * angle);
            }
            const auto er = Fft::add(ar, br), ei = Fft::add(ai, bi);
            const auto fr = Fft::sub(ar, br), fi = Fft::sub(ai, bi);
            const auto gr = Fft::add(cr, dr), gi = Fft::add(ci, di);
            const auto hr = Fft::sub(cr, dr), hi = Fft::sub(ci, di);
            Fft::store(a[0], Fft::add(er, gr));
            Fft::store(a[1], Fft::add(ei, gi));
            Fft::store(b[0], Fft::add(fr, hi));
            Fft::store(b[1], Fft::sub(fi, hr));
            Fft::store(c[0], Fft::sub(er, gr));
            Fft::store(c[1], Fft::sub(ei, gi));
            Fft::store(d[0], Fft::sub(fr, hi));
            Fft::store(d[1], Fft::add(fi, hr));
        }
    }
}

template<class Fft>
[[gnu::noinline]] void stft_fft_tile(const float *x, const float *window, float *y, int stride) {
    alignas(64) float data[128][2][Fft::frames];
    // Pack even and odd samples into the real and imaginary components. Fuse
    // the first radix-2 butterfly with the window and binary reversal.
    unsigned source = 0;
    for (unsigned j = 0; j < 128; j += 2) {
        const float *a = x + 2 * source;
        const float *b = a + 128;
        const float *w = window + 2 * source;
        for (int component = 0; component < 2; ++component) {
            const auto lhs = Fft::mul(Fft::load_frames(a + component, stride), w[component]);
            const auto rhs = Fft::mul(Fft::load_frames(b + component, stride), w[component + 128]);
            Fft::store(data[j][component], Fft::add(lhs, rhs));
            Fft::store(data[j + 1][component], Fft::sub(lhs, rhs));
        }
        // Increment the six-bit reversed index without another table.
        unsigned bit = 32;
        while (source & bit) {
            source ^= bit;
            bit >>= 1;
        }
        source ^= bit;
    }
    fft_radix4<Fft, 2>(data);
    fft_radix4<Fft, 8>(data);
    fft_radix4<Fft, 32>(data);

    const auto re = Fft::load(data[0][0]), im = Fft::load(data[0][1]);
    const auto zero = Fft::sub(re, re);
    Fft::store_frames(y, Fft::magnitude(Fft::add(re, im), zero));
    Fft::store_frames(y + 128, Fft::magnitude(Fft::sub(re, im), zero));
    for (int k = 1; k < 128; ++k) {
        const auto ar = Fft::load(data[k][0]), ai = Fft::load(data[k][1]);
        const auto br = Fft::load(data[128 - k][0]), bi = Fft::load(data[128 - k][1]);
        auto odd_re = Fft::add(ai, bi), odd_im = Fft::sub(br, ar);
        fft_rotate<Fft>(odd_re, odd_im, k);
        const auto real = Fft::add(Fft::add(ar, br), odd_re);
        const auto imag = Fft::add(Fft::sub(ai, bi), odd_im);
        Fft::store_frames(y + k, Fft::mul(Fft::magnitude(real, imag), 0.5f));
    }
}

inline void stft_magnitude_fft(const float *x, const float *window, float *y,
                               int time, int frames, int stride, int left, int right, bool reflect) {
    alignas(64) float stack[1024];
    std::vector<float> overflow;
    const size_t count = size_t(time) + left + right;
    float *padded = stack;
    if (count > std::size(stack)) {
        overflow.resize(count);
        padded = overflow.data();
    }
    stft_pad(x, padded, time, left, right, reflect);
    int t = 0;
#if defined(__riscv_vector)
    if (__riscv_vsetvl_e32m1(4) == 4) {
        for (; t + 4 <= frames; t += 4) {
            stft_fft_tile<RvvFft>(padded + size_t(t) * stride, window, y + size_t(t) * 129, stride);
        }
    }
#endif
    for (; t < frames; ++t) {
        stft_fft_tile<ScalarFft>(padded + size_t(t) * stride, window, y + size_t(t) * 129, stride);
    }
}
