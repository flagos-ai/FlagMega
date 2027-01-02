// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#if defined(__riscv_vector) && defined(__riscv_zvfh)
struct FourTapConvWeights {
    struct alignas(64) ChannelBlock { float values[16]; };
    int channels = 0;
    std::array<uint64_t, 3> fingerprint{};
    std::vector<ChannelBlock> tap[4];

    const float * at(int t, int c) const { return tap[t][c / 16].values + c % 16; }
};

[[gnu::noinline]] inline const FourTapConvWeights & cached_four_tap_weights(const float * weight, int channels) {
    static thread_local std::unordered_map<const float *, FourTapConvWeights> cache;
    std::array<uint64_t, 3> fingerprint;
    const int elements = channels * 4;
    std::memcpy(&fingerprint[0], weight, sizeof(uint64_t));
    std::memcpy(&fingerprint[1], weight + elements / 2, sizeof(uint64_t));
    std::memcpy(&fingerprint[2], weight + elements - 2, sizeof(uint64_t));
    auto & entry = cache[weight];
    if (entry.channels != channels || entry.fingerprint != fingerprint) {
        for (int t = 0; t < 4; ++t) {
            entry.tap[t].resize((channels + 15) / 16);
            for (int c = 0; c < channels; ++c) {
                entry.tap[t][c / 16].values[c % 16] = weight[c * 4 + t];
            }
        }
        entry.channels = channels;
        entry.fingerprint = fingerprint;
    }
    return entry;
}

// Two e32m2 loads assemble each physical history pair in one e32m4 group.
[[gnu::noinline]] inline void convolve_four_tap_channel(
    const float * input, const float * history, float * sums, const FourTapConvWeights & taps,
    int tokens, int channels, int c) {
    const auto * row = input + c;
    int remaining = tokens;
    uintptr_t address;
    const auto * past = history + 3 * c;
#define FTT_RVV_CONV_STEP(p0, p1, p2, current) \
        "vfmul.vv " p0 "," p0 ",v0\n\t" \
        "vfmacc.vv " p0 "," p1 ",v4\n\t" \
        "vfmacc.vv " p0 "," p2 ",v8\n\t" \
        "vle32.v " current ",(%[row])\n\t" \
        "vfmacc.vv " p0 "," current ",v12\n\t" \
        "vse32.v " p0 ",(%[sum])\n\t" \
        "addi %[left],%[left],-1\n\t" \
        "beqz %[left],2f\n\t" \
        "add %[row],%[row],%[stride]\n\t" \
        "addi %[sum],%[sum],64\n\t"
    asm volatile (
        "vsetivli zero,8,e32,m2,ta,ma\n\t"
        "vle32.v v16,(%[past])\n\t"
        "addi %[addr],%[past],32\n\t"
        "vle32.v v20,(%[addr])\n\t"
        "addi %[addr],%[past],64\n\t"
        "vle32.v v24,(%[addr])\n\t"
        "addi %[addr],%[past],96\n\t"
        "vle32.v v18,(%[addr])\n\t"
        "addi %[addr],%[past],128\n\t"
        "vle32.v v22,(%[addr])\n\t"
        "addi %[addr],%[past],160\n\t"
        "vle32.v v26,(%[addr])\n\t"
        "vsetivli zero,16,e32,m4,ta,ma\n\t"
        "vle32.v v0,(%[w0])\n\t"
        "vle32.v v4,(%[w1])\n\t"
        "vle32.v v8,(%[w2])\n\t"
        "vle32.v v12,(%[w3])\n\t"
        "1:\n\t"
        FTT_RVV_CONV_STEP("v16", "v20", "v24", "v28")
        FTT_RVV_CONV_STEP("v20", "v24", "v28", "v16")
        FTT_RVV_CONV_STEP("v24", "v28", "v16", "v20")
        FTT_RVV_CONV_STEP("v28", "v16", "v20", "v24")
        "j 1b\n\t"
        "2:"
        : [row] "+&r"(row), [sum] "+&r"(sums), [left] "+&r"(remaining), [addr] "=&r"(address)
        : [past] "r"(past), [stride] "r"(channels * sizeof(float)),
          [w0] "r"(taps.at(0, c)), [w1] "r"(taps.at(1, c)),
          [w2] "r"(taps.at(2, c)), [w3] "r"(taps.at(3, c))
        : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
          "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "memory");
#undef FTT_RVV_CONV_STEP
}

#if defined(FLAGMEGA_FAST_MATH) && FLAGMEGA_FAST_MATH

[[gnu::noinline]] inline void depthwise_conv_silu_four_taps_fast_m2(
    const float * input, const float * weight, const float * history,
    float * next_history, float * output, int tokens, int channels, int first_channel) {
    constexpr size_t vl = 8;
    for (int c = first_channel; c < channels; c += vl) {
        const float * past = history + 3 * c;
        auto p0 = __riscv_vle32_v_f32m2(past, vl);
        auto p1 = __riscv_vle32_v_f32m2(past + vl, vl);
        auto p2 = __riscv_vle32_v_f32m2(past + 2 * vl, vl);
        const auto taps = __riscv_vlseg4e32_v_f32m2x4(weight + 4 * c, vl);
        const auto w0 = __riscv_vget_v_f32m2x4_f32m2(taps, 0);
        const auto w1 = __riscv_vget_v_f32m2x4_f32m2(taps, 1);
        const auto w2 = __riscv_vget_v_f32m2x4_f32m2(taps, 2);
        const auto w3 = __riscv_vget_v_f32m2x4_f32m2(taps, 3);
        for (int t = 0; t < tokens; ++t) {
            const auto current = __riscv_vle32_v_f32m2(input + t * channels + c, vl);
            auto sum = __riscv_vfmul_vv_f32m2(p0, w0, vl);
            sum = __riscv_vfmacc_vv_f32m2(sum, p1, w1, vl);
            sum = __riscv_vfmacc_vv_f32m2(sum, p2, w2, vl);
            sum = __riscv_vfmacc_vv_f32m2(sum, current, w3, vl);
            __riscv_vse32_v_f32m2(output + t * channels + c, ftt::riscv64::fast_sigmoid_or_silu(sum, vl, true), vl);
            p0 = p1;
            p1 = p2;
            p2 = current;
        }
        if (next_history) {
            float * next = next_history + 3 * c;
            __riscv_vse32_v_f32m2(next, p0, vl);
            __riscv_vse32_v_f32m2(next + vl, p1, vl);
            __riscv_vse32_v_f32m2(next + 2 * vl, p2, vl);
        }
    }
}

[[gnu::noinline]] inline void depthwise_conv_silu_four_taps(
    const float * input, const float * weight, const float * history,
    float * next_history, float * output, int tokens, int channels) {
    constexpr size_t vl = 16;
    int c = 0;
    if (c + int(vl) <= channels) {
        const auto & taps = cached_four_tap_weights(weight, channels);
        constexpr int strip_channels = 64;
        for (; c + int(vl) <= channels;) {
            const int width = std::min(strip_channels, (channels - c) / int(vl) * int(vl));
            alignas(64) float rolling[3][strip_channels];
            for (int lane = 0; lane < width; lane += 8) {
                const auto * past = history + 3 * (c + lane);
                for (int tap = 0; tap < 3; ++tap) {
                    __riscv_vse32_v_f32m2(rolling[tap] + lane, __riscv_vle32_v_f32m2(past + tap * 8, 8), 8);
                }
            }
            int oldest = 0, middle = 1, newest = 2;
            for (int t = 0; t < tokens; ++t) {
                const auto * source = input + t * channels + c;
                auto * dest = output + t * channels + c;
                for (int lane = 0; lane < width; lane += vl) {
                    const auto p0 = __riscv_vle32_v_f32m4(rolling[oldest] + lane, vl);
                    const auto p1 = __riscv_vle32_v_f32m4(rolling[middle] + lane, vl);
                    const auto p2 = __riscv_vle32_v_f32m4(rolling[newest] + lane, vl);
                    const auto current = __riscv_vle32_v_f32m4(source + lane, vl);
                    auto sum = __riscv_vfmul_vv_f32m4(p0, __riscv_vle32_v_f32m4(taps.at(0, c + lane), vl), vl);
                    sum = __riscv_vfmacc_vv_f32m4(sum, p1, __riscv_vle32_v_f32m4(taps.at(1, c + lane), vl), vl);
                    sum = __riscv_vfmacc_vv_f32m4(sum, p2, __riscv_vle32_v_f32m4(taps.at(2, c + lane), vl), vl);
                    sum = __riscv_vfmacc_vv_f32m4(sum, current, __riscv_vle32_v_f32m4(taps.at(3, c + lane), vl), vl);
                    __riscv_vse32_v_f32m4(rolling[oldest] + lane, current, vl);
                    __riscv_vse32_v_f32m4(dest + lane, ftt::riscv64::fast_sigmoid_or_silu(sum, vl, true), vl);
                }
                const int freed = oldest;
                oldest = middle;
                middle = newest;
                newest = freed;
            }
            if (next_history) {
                for (int lane = 0; lane < width; lane += 8) {
                    auto * next = next_history + 3 * (c + lane);
                    __riscv_vse32_v_f32m2(next, __riscv_vle32_v_f32m2(rolling[oldest] + lane, 8), 8);
                    __riscv_vse32_v_f32m2(next + 8, __riscv_vle32_v_f32m2(rolling[middle] + lane, 8), 8);
                    __riscv_vse32_v_f32m2(next + 16, __riscv_vle32_v_f32m2(rolling[newest] + lane, 8), 8);
                }
            }
            c += width;
        }
    }
    if (c < channels) {
        depthwise_conv_silu_four_taps_fast_m2(input, weight, history, next_history, output, tokens, channels, c);
    }
}

#else

[[gnu::cold, gnu::noinline]] inline void fix_four_tap_silu(float * output, int tokens, int channels, size_t vl) {
    for (int t = 0; t < tokens; ++t) {
        auto * row = output + t * channels;
        ftt::riscv64::fix_activation_range(row, row, vl, true);
    }
}

// Pack two channel groups, or load sums for up to two tokens, before reusing
// v0 for range reduction.
template <bool pair, bool from_buffer = false, bool two_tokens = false>
[[gnu::always_inline]] inline bool store_four_tap_silu(
    float * out, vfloat32m2_t lo, vfloat32m2_t hi, const float * sums = nullptr, float * next_out = nullptr) {
    static_assert(!two_tokens || (pair && from_buffer));
    constexpr size_t vl = two_tokens ? 32 : pair ? 16 : 8;
    constexpr long normal_type = two_tokens ? 0x53 : 0xd2;
    constexpr long undisturbed_type = normal_type & ~0x80;
    auto x = [] {
        if constexpr (two_tokens) { return __riscv_vundefined_f32m8(); }
        else { return __riscv_vundefined_f32m4(); }
    }();
    auto b = x, c = x;
    long abnormal;
    asm volatile (
        "vsetvl zero,%[vl],%[normal_type]\n\t"
        ".if %[buffer]\n\t"
        "vle32.v %[x],(%[sums])\n\t"
        ".else\n\t"
        ".if %[pair]\n\t"
        "vmv2r.v v0,%[upper]\n\t"
        ".endif\n\t"
        "vmv2r.v %[x],%[lower]\n\t"
        ".if %[pair]\n\t"
        "vslideup.vi %[x],v0,8\n\t"
        ".endif\n\t"
        ".endif\n\t"
        "vfabs.v v0,%[x]\n\t"
        "vmfle.vf v0,v0,%[limit]\n\t"
        "vmnot.m v0,v0\n\t"
        "vfirst.m %[abnormal],v0\n\t"
        "vfneg.v v0,%[x]\n\t"
        "bltz %[abnormal],1f\n\t"
        "vfabs.v %[b],%[x]\n\t"
        "vmfle.vf v0,%[b],%[limit]\n\t"
        "vmnot.m v0,v0\n\t"
        "vfmerge.vfm %[b],%[x],%[zero],v0\n\t"
        "vfneg.v v0,%[b]\n\t"
        "1:\n\t"
        "vfmul.vf %[b],v0,%[inv]\n\t"
        "vfcvt.x.f.v %[b],%[b]\n\t"
        "vfcvt.f.x.v %[c],%[b]\n\t"
        "vfmacc.vf v0,%[hi],%[c]\n\t"
        "vfmacc.vf v0,%[lo],%[c]\n\t"
        "vfmul.vf %[c],v0,%[p5]\n\t"
        "vfadd.vf %[c],%[c],%[p4]\n\t"
        "vfmul.vv %[c],%[c],v0\n\t"
        "vfadd.vf %[c],%[c],%[p3]\n\t"
        "vfmul.vv %[c],%[c],v0\n\t"
        "vfadd.vf %[c],%[c],%[p2]\n\t"
        "vfmul.vv %[c],%[c],v0\n\t"
        "vfadd.vf %[c],%[c],%[one]\n\t"
        "vfmul.vv %[c],%[c],v0\n\t"
        "vand.vi v0,%[b],1\n\t"
        "vmsne.vi v0,v0,0\n\t"
        ".if !%[two_tokens]\n\t"
        "vsetvl zero,%[vl],%[undisturbed_type]\n\t"
        ".endif\n\t"
        "vfadd.vf %[c],%[c],%[odd],v0.t\n\t"
        "vfadd.vf %[c],%[c],%[one]\n\t"
        "vfmul.vf %[c],%[c],%[root],v0.t\n\t"
        "vsra.vi %[b],%[b],1\n\t"
        "vadd.vx %[b],%[b],%[bias]\n\t"
        "vsll.vi %[b],%[b],23\n\t"
        "vfmul.vv %[c],%[c],%[b]\n\t"
        "vfadd.vf %[c],%[c],%[one]\n\t"
        "vfrec7.v %[b],%[c]\n\t"
        "vfmul.vv v0,%[c],%[b]\n\t"
        "vfrsub.vf v0,v0,%[two]\n\t"
        "vfmul.vv %[b],%[b],v0\n\t"
        "vfmul.vv v0,%[c],%[b]\n\t"
        "vfrsub.vf v0,v0,%[two]\n\t"
        "vfmul.vv %[b],%[b],v0\n\t"
        "vfmul.vv %[b],%[x],%[b]\n\t"
        "bltz %[abnormal],2f\n\t"
        "vfabs.v v0,%[x]\n\t"
        "vmfle.vf v0,v0,%[limit]\n\t"
        "vmerge.vvm %[b],%[x],%[b],v0\n\t"
        "2:\n\t"
        ".if %[two_tokens]\n\t"
        "vslidedown.vi v0,%[b],16\n\t"
        "vsetivli zero,16,e32,m4,ta,ma\n\t"
        "vse32.v v0,(%[next_out])\n\t"
        ".endif\n\t"
        "vse32.v %[b],(%[out])"
        : [x] "=vr"(x), [b] "=vr"(b), [c] "=vr"(c), [abnormal] "=&r"(abnormal)
        : [lower] "vr"(lo), [upper] "vr"(hi), [pair] "i"(pair),
          [buffer] "i"(from_buffer), [two_tokens] "i"(two_tokens), [sums] "r"(sums),
          [vl] "r"(vl), [normal_type] "r"(normal_type), [next_out] "r"(next_out),
          [undisturbed_type] "r"(undisturbed_type), [out] "r"(out), [limit] "f"(87.f), [zero] "f"(0.f),
          [inv] "f"(0x1.715476p+1f), [hi] "f"(-0x1.62e400p-2f), [lo] "f"(-0x1.7f7d1cp-21f),
          [p5] "f"(1.0f / 120), [p4] "f"(0.04172922565f), [p3] "f"(1.0f / 6), [p2] "f"(0.49999929555f),
          [one] "f"(1.f), [two] "f"(2.f), [odd] "f"(1.7114271e-8f), [root] "f"(0x1.6a09e6p+0f), [bias] "r"(127)
        : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "memory");
    return abnormal >= 0;
}

[[gnu::always_inline]] inline vfloat32m2_t convolve_four_tap_group(
    const float * input, const float * filter, const float * past, float * next) {
    constexpr size_t vl = 8;
    const auto taps = __riscv_vlseg4e32_v_f32m2x4(filter, vl);
    auto sum = __riscv_vfmv_v_f_f32m2(0.0f, vl);
    sum = __riscv_vfmacc_vv_f32m2(sum, __riscv_vle32_v_f32m2(past, vl),
                                  __riscv_vget_v_f32m2x4_f32m2(taps, 0), vl);
    const auto p1 = __riscv_vle32_v_f32m2(past + 8, vl);
    sum = __riscv_vfmacc_vv_f32m2(sum, p1, __riscv_vget_v_f32m2x4_f32m2(taps, 1), vl);
    const auto p2 = __riscv_vle32_v_f32m2(past + 16, vl);
    sum = __riscv_vfmacc_vv_f32m2(sum, p2, __riscv_vget_v_f32m2x4_f32m2(taps, 2), vl);
    const auto current = __riscv_vle32_v_f32m2(input, vl);
    sum = __riscv_vfmacc_vv_f32m2(sum, current, __riscv_vget_v_f32m2x4_f32m2(taps, 3), vl);
    __riscv_vse32_v_f32m2(next, p1, vl);
    __riscv_vse32_v_f32m2(next + 8, p2, vl);
    __riscv_vse32_v_f32m2(next + 16, current, vl);
    return sum;
}

[[gnu::noinline]] inline void depthwise_conv_silu_four_taps_one(
    const float * input, const float * weight, const float * history,
    float * next_history, float * output, int channels) {
    int c = 0;
    for (; c + 16 <= channels; c += 16) {
        const auto lo = convolve_four_tap_group(input + c, weight + 4 * c, history + 3 * c, next_history + 3 * c);
        const auto hi = convolve_four_tap_group(input + c + 8, weight + 4 * c + 32, history + 3 * c + 24, next_history + 3 * c + 24);
        if (__builtin_expect(store_four_tap_silu<true>(output + c, lo, hi), false)) {
            fix_four_tap_silu(output + c, 1, channels, 16);
        }
    }
    if (c < channels) {
        const auto tail = convolve_four_tap_group(input + c, weight + 4 * c, history + 3 * c, next_history + 3 * c);
        if (__builtin_expect(store_four_tap_silu<false>(output + c, tail, tail), false)) {
            fix_four_tap_silu(output + c, 1, channels, 8);
        }
    }
}

template <bool pair>
[[gnu::always_inline]] inline void convolve_four_tap_strip(
    const float * input, const FourTapConvWeights & taps, const float * history,
    float * next_history, float * output, int t0, int end, int tokens, int channels, int c) {
    constexpr size_t lanes = 8;
    const auto load_past = [&](int tap, int offset) {
        const auto * past = t0 ? input + (t0 - 3 + tap) * channels + c + offset
                              : history + 3 * (c + offset) + tap * lanes;
        return __riscv_vle32_v_f32m2(past, lanes);
    };
    auto p0 = load_past(0, 0), p1 = load_past(1, 0), p2 = load_past(2, 0);
    vfloat32m2_t h0, h1, h2;
    if constexpr (pair) {
        h0 = load_past(0, 8);
        h1 = load_past(1, 8);
        h2 = load_past(2, 8);
    }
    const auto convolve = [&](int offset, vfloat32m2_t & a, vfloat32m2_t & b, vfloat32m2_t & d,
                              const float * row) {
        const auto current = __riscv_vle32_v_f32m2(row + offset, lanes);
        auto sum = __riscv_vfmv_v_f_f32m2(0.0f, lanes);
        sum = __riscv_vfmacc_vv_f32m2(sum, a, __riscv_vle32_v_f32m2(taps.at(0, c + offset), lanes), lanes);
        sum = __riscv_vfmacc_vv_f32m2(sum, b, __riscv_vle32_v_f32m2(taps.at(1, c + offset), lanes), lanes);
        sum = __riscv_vfmacc_vv_f32m2(sum, d, __riscv_vle32_v_f32m2(taps.at(2, c + offset), lanes), lanes);
        sum = __riscv_vfmacc_vv_f32m2(sum, current, __riscv_vle32_v_f32m2(taps.at(3, c + offset), lanes), lanes);
        a = b;
        b = d;
        d = current;
        return sum;
    };
    constexpr size_t vl = pair ? 16 : 8;
    bool abnormal = false;
    for (int t = t0; t < end; ++t) {
        const auto * row = input + t * channels + c;
        const auto lo = convolve(0, p0, p1, p2, row);
        auto * dest = output + t * channels + c;
        if constexpr (pair) {
            const auto hi = convolve(8, h0, h1, h2, row);
            abnormal |= store_four_tap_silu<true>(dest, lo, hi);
        } else {
            abnormal |= store_four_tap_silu<false>(dest, lo, lo);
        }
    }
    if (end == tokens) {
        auto * next = next_history + 3 * c;
        __riscv_vse32_v_f32m2(next, p0, lanes);
        __riscv_vse32_v_f32m2(next + 8, p1, lanes);
        __riscv_vse32_v_f32m2(next + 16, p2, lanes);
        if constexpr (pair) {
            __riscv_vse32_v_f32m2(next + 24, h0, lanes);
            __riscv_vse32_v_f32m2(next + 32, h1, lanes);
            __riscv_vse32_v_f32m2(next + 40, h2, lanes);
        }
    }
    if (__builtin_expect(abnormal, false)) {
        fix_four_tap_silu(output + t0 * channels + c, end - t0, channels, vl);
    }
}

[[gnu::noinline]] inline void depthwise_conv_silu_four_taps(
    const float * input, const float * weight, const float * history,
    float * next_history, float * output, int tokens, int channels) {
    if (tokens == 1) {
        depthwise_conv_silu_four_taps_one(input, weight, history, next_history, output, channels);
        return;
    }
    const auto & taps = cached_four_tap_weights(weight, channels);
    if (tokens > 1 && tokens <= 64) {
        // Keep the four tap vectors live across the full token strip.
        alignas(64) float sums[64][16];
        int c = 0;
        for (; c + 16 <= channels; c += 16) {
            convolve_four_tap_channel(input, history, sums[0], taps, tokens, channels, c);
            const auto unused = __riscv_vundefined_f32m2();
            bool abnormal = false;
            int t = 0;
            if (tokens >= 16) {
                for (; t + 1 < tokens; t += 2) {
                    auto * dest = output + t * channels + c;
                    abnormal |= store_four_tap_silu<true, true, true>(dest, unused, unused, sums[t], dest + channels);
                }
            }
            for (; t < tokens; ++t) {
                abnormal |= store_four_tap_silu<true, true>(output + t * channels + c, unused, unused, sums[t]);
            }
            if (__builtin_expect(abnormal, false)) {
                fix_four_tap_silu(output + c, tokens, channels, 16);
            }
            for (int offset : {0, 8}) {
                const auto * past = history + 3 * (c + offset);
                auto * next = next_history + 3 * (c + offset);
                for (int tap = 0; tap < 3; ++tap) {
                    const int token = tokens - 3 + tap;
                    const auto * source = token < 0 ? past + (token + 3) * 8
                                                    : input + token * channels + c + offset;
                    __riscv_vse32_v_f32m2(next + tap * 8, __riscv_vle32_v_f32m2(source, 8), 8);
                }
            }
        }
        if (c < channels) {
            for (int t = 0; t < tokens; t += 8) {
                convolve_four_tap_strip<false>(input, taps, history, next_history, output,
                                               t, std::min(t + 8, tokens), tokens, channels, c);
            }
        }
        return;
    }
    for (int t0 = 0; t0 < tokens; t0 += 8) {
        const int end = std::min(t0 + 8, tokens);
        for (int c0 = 0; c0 < channels; c0 += 64) {
            const int limit = std::min(c0 + 64, channels);
            int c = c0;
            for (; c + 16 <= limit; c += 16) {
                convolve_four_tap_strip<true>(input, taps, history, next_history, output, t0, end, tokens, channels, c);
            }
            if (c < limit) {
                convolve_four_tap_strip<false>(input, taps, history, next_history, output, t0, end, tokens, channels, c);
            }
        }
    }
}

#endif

#endif
