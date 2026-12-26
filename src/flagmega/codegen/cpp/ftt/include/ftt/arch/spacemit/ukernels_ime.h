/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "quant_codec_panels.h"

namespace ftt::k3 {

using quant::projection::ActivationBlock;

#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
struct alignas(64) Q8ActivationTile {
    float scale[8];
    std::int8_t qs[8][32];
};

static_assert(sizeof(Q8ActivationTile) == 320);
static_assert(offsetof(Q8ActivationTile, qs) == 32);

// IME2's eight-output register pairs hold one 16-byte K half per
// register. vpack rearranges the four pairs into rows of 32 outputs.
#define FTT_Q8_IME2_LOAD                                                  \
    "addi t0, %[b], 64\n\t" "addi t1, %[b], 576\n\t"                     \
    "vl4r.v v4, (t0)\n\t" "vl4r.v v8, (t1)\n\t"

#define FTT_Q8_IME2_PRODUCTS                                              \
    "vmadot v16, v2, v4, i8\n\t" "vmadot v18, v2, v6, i8\n\t"             \
    "vmadot v20, v2, v8, i8\n\t" "vmadot v22, v2, v10, i8\n\t"            \
    "vmadot v16, v3, v5, i8\n\t" "vmadot v18, v3, v7, i8\n\t"             \
    "vmadot v20, v3, v9, i8\n\t" "vmadot v22, v3, v11, i8\n\t"            \
    "vpack.vv v0, v16, v18, 2\n\t" "vpack.vv v2, v20, v22, 2\n\t"

#define FTT_Q8_IME2_DOTS                                                  \
    "vmv2r.v v16, v12\n\t" "vmv2r.v v18, v12\n\t"                         \
    "vmv2r.v v20, v12\n\t" "vmv2r.v v22, v12\n\t"                         \
    FTT_Q8_IME2_PRODUCTS

#define FTT_Q8_IME2_DECODE_DOTS                                           \
    "vxor.vv v16, v16, v16\n\t" "vxor.vv v18, v18, v18\n\t"                  \
    "vxor.vv v20, v20, v20\n\t" "vxor.vv v22, v22, v22\n\t"                  \
    FTT_Q8_IME2_PRODUCTS                                                 \
    "vpack.vv v16, v0, v2, 3\n\t"

#define FTT_Q8_IME2_DECODE_SCALE                                          \
    "vsetvli zero, zero, e16, mf2, ta, ma\n\t"                             \
    "vfwcvt.f.f.v v14, v15\n\t"                                            \
    "vsetvli zero, zero, e32, m1, ta, ma\n\t"                              \
    "vfcvt.f.x.v v16, v16\n\t"                                            \
    "vfmul.vf v0, v14, ft0\n\t"

#define FTT_Q8_IME2_DECODE_ACCUMULATE                                      \
    FTT_Q8_IME2_DECODE_SCALE                                             \
    "vfmacc.vv v24, v0, v16\n\t"

#define FTT_Q8_VECTOR_CLOBBERS                                            \
    "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",                        \
    "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",                  \
    "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",                \
    "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31"

#if defined(__riscv_zicbop)
#define FTT_Q8_IME2_PREFETCH                                            \
    "ble %[blocks], %[lookahead], 2f\n\t"                                \
    "add t0, %[b], %[ahead_bytes]\n\t"                                   \
    ".if %[stride] == 128\n\t"                                          \
    "prefetch.r 128(t0)\n\t" "prefetch.r 384(t0)\n\t"                      \
    "prefetch.r 640(t0)\n\t" "prefetch.r 896(t0)\n\t"                      \
    ".endif\n\t"                                                        \
    "prefetch.r 256(t0)\n\t" "prefetch.r 768(t0)\n\t"                      \
    "prefetch.r 0(t0)\n\t" "prefetch.r 512(t0)\n\t" "prefetch.r 1024(t0)\n\t" \
    "j 3f\n2:\n\t"                                                     \
    "beqz %[next], 3f\n\t" "prefetch.r 0(%[next])\n\t"                     \
    "prefetch.r 256(%[next])\n\t" "prefetch.r 512(%[next])\n\t"             \
    "addi %[next], %[next], 1088\n\t" "3:\n\t"
#else
#define FTT_Q8_IME2_PREFETCH
#endif

#define FTT_Q8_IME2_STEP                                                \
    FTT_Q8_IME2_PREFETCH                                                \
    "vle8.v v2, (%[a])\n\t" "vslidedown.vi v3, v2, 4\n\t"                \
    "vle16.v v15, (%[b])\n\t"                                           \
    FTT_Q8_IME2_DECODE_DOTS                                             \
    "addi %[b], %[b], 1088\n\t" "addi %[blocks], %[blocks], -1\n\t"

#define FTT_Q8_IME2_FINISH                                              \
    "flw ft0, 32(%[a])\n\t"                                              \
    FTT_Q8_IME2_DECODE_ACCUMULATE                                       \
    "addi %[a], %[a], 40\n\t"

template<int Lookahead = 2, int PrefetchStride = 256, bool Unroll = false>
[[gnu::always_inline]] inline void q8_ime2_dot(const Q8PanelV2 *b, const ActivationBlock *a, std::int64_t blocks, float *out,
                        const Q8PanelV2 *next = nullptr, std::int64_t lanes = q8_panel_n) {
    asm volatile(
        ".option push\n.option arch, +xsmtvdotii\n\t"
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        "vmv.v.i v24, 0\n\t"
        FTT_Q8_IME2_LOAD
        ".if %[unroll]\n\t"
        "li t2, 1\n\t" "ble %[blocks], t2, 5f\n\t"
        ".endif\n\t"
        ".p2align 4\n1:\n\t"
        ".if %[unroll]\n\t"
        FTT_Q8_IME2_STEP
        FTT_Q8_IME2_LOAD
        FTT_Q8_IME2_FINISH
        ".endif\n\t"
        FTT_Q8_IME2_STEP
        "beqz %[blocks], 6f\n\t"
        FTT_Q8_IME2_LOAD
        FTT_Q8_IME2_FINISH
        ".if %[unroll]\n\t"
        "bgt %[blocks], t2, 1b\n5:\n\t"
        FTT_Q8_IME2_STEP
        ".else\n\t"
        "j 1b\n\t"
        ".endif\n6:\n\t"
        FTT_Q8_IME2_FINISH
        "vsetvli zero, %[lanes], e32, m1, ta, ma\n\t"
        "vse32.v v24, (%[out])\n\t"
        ".option pop\n\t"
        : [a] "+&r"(a), [b] "+&r"(b), [blocks] "+&r"(blocks), [next] "+&r"(next)
        : [out] "r"(out), [lanes] "r"(lanes), [lookahead] "r"(std::int64_t(Lookahead)),
          [ahead_bytes] "r"(Lookahead * sizeof(Q8PanelV2)),
          [stride] "i"(PrefetchStride), [unroll] "i"(Unroll)
        : "t0", "t1", "t2", "ft0", FTT_Q8_VECTOR_CLOBBERS, "memory");
}

#undef FTT_Q8_IME2_PREFETCH
#undef FTT_Q8_IME2_STEP
#undef FTT_Q8_IME2_FINISH

template<bool SplitK = false, bool ContinueK = false>
inline void q8_ime2_dot_tcm(const Q8PanelV2 *b_tcm, const ActivationBlock *a_tcm,
                           std::int64_t blocks, float *out, std::int64_t cols_left, std::int64_t n_tiles,
                           std::int64_t out_stride = 0) {
    const ActivationBlock *a;
    asm volatile(
        ".option push\n.option arch, +xsmtvdotii\n\t"
        ".p2align 4\n1:\n\t"
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        ".if %[continue_k]\n\t"
        "vle32.v v24, (%[out])\n\t"
        ".else\n\t"
        "vmv.v.i v24, 0\n\t"
        ".endif\n\t"
        "mv t2, %[blocks]\n\t" "mv %[a], %[a_tcm]\n\t"
        ".p2align 4\n2:\n\t"
        FTT_Q8_IME2_LOAD
        "vle16.v v15, (%[b])\n\t" "vle8.v v2, (%[a])\n\t" "flw ft0, 32(%[a])\n\t"
        "vslidedown.vi v3, v2, 4\n\t"
        FTT_Q8_IME2_DECODE_DOTS
        ".if %[split_k]\n\t"
        FTT_Q8_IME2_DECODE_SCALE
        "vfmul.vv v0, v0, v16\n\t"
        "vse32.v v0, (%[out])\n\t" "addi %[out], %[out], 128\n\t"
        ".else\n\t"
        FTT_Q8_IME2_DECODE_ACCUMULATE
        ".endif\n\t"
        "addi %[b], %[b], 1088\n\t" "addi %[a], %[a], 40\n\t"
        "addi t2, t2, -1\n\t" "bnez t2, 2b\n\t"
        ".if %[split_k]\n\t"
        "add %[out], %[out], %[out_stride]\n\t"
        ".else\n\t"
        "li t1, 32\n\t" "min t0, %[cols], t1\n\t"
        "vsetvli t0, t0, e32, m1, ta, ma\n\t"
        "vse32.v v24, (%[out])\n\t"
        "addi %[out], %[out], 128\n\t" "addi %[cols], %[cols], -32\n\t"
        ".endif\n\t"
        "addi %[tiles], %[tiles], -1\n\t" "bnez %[tiles], 1b\n\t"
        ".option pop\n\t"
        : [b] "+&r"(b_tcm), [a] "=&r"(a), [out] "+&r"(out),
          [cols] "+&r"(cols_left), [tiles] "+&r"(n_tiles)
        : [a_tcm] "r"(a_tcm), [blocks] "r"(blocks), [split_k] "i"(SplitK), [continue_k] "i"(ContinueK),
          [out_stride] "r"(out_stride)
        : "t0", "t1", "t2", "ft0", FTT_Q8_VECTOR_CLOBBERS, "memory");
}

#undef FTT_Q8_IME2_DECODE_ACCUMULATE
#undef FTT_Q8_IME2_DECODE_SCALE
#undef FTT_Q8_IME2_DECODE_DOTS

inline void q8_ime2_gemm(const Q8PanelV2 *b, const Q8ActivationTile *a, std::int64_t blocks,
                         float *out, std::int64_t stride, std::int64_t lanes) {
    asm volatile(
        ".option push\n.option arch, +xsmtvdotii\n\t"
        "vsetvli t0, zero, e32, m8, ta, ma\n\t" "vmv.v.i v24, 0\n\t"
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        "vmv.v.i v12, 0\n\t" "vmv.v.i v13, 0\n\t"
        ".p2align 4\n1:\n\t"
        "addi t0, %[a], 32\n\t" "addi t1, %[a], 160\n\t"
        "vl1r.v v0, (t0)\n\t" "vl1r.v v1, (t1)\n\t" "vupack.vv v2, v0, v1, 1\n\t"
        FTT_Q8_IME2_LOAD
        FTT_Q8_IME2_DOTS
        "vpack.vv v4, v17, v19, 2\n\t" "vpack.vv v6, v21, v23, 2\n\t"
        "vpack.vv v16, v0, v2, 3\n\t" "vpack.vv v18, v1, v3, 3\n\t"
        "vpack.vv v20, v4, v6, 3\n\t" "vpack.vv v22, v5, v7, 3\n\t"
        "vsetvli t0, zero, e16, mf2, ta, ma\n\t"
        "vle16.v v15, (%[b])\n\t" "vfwcvt.f.f.v v14, v15\n\t"
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        "flw fa0, 0(%[a])\n\t" "vfcvt.f.x.v v16, v16\n\t"
        "flw fa1, 4(%[a])\n\t" "vfcvt.f.x.v v17, v17\n\t"
        "flw fa2, 8(%[a])\n\t" "vfcvt.f.x.v v18, v18\n\t"
        "flw fa3, 12(%[a])\n\t" "vfcvt.f.x.v v19, v19\n\t"
        "flw fa4, 16(%[a])\n\t" "vfcvt.f.x.v v20, v20\n\t"
        "flw fa5, 20(%[a])\n\t" "vfcvt.f.x.v v21, v21\n\t"
        "flw fa6, 24(%[a])\n\t" "vfcvt.f.x.v v22, v22\n\t"
        "flw fa7, 28(%[a])\n\t" "vfcvt.f.x.v v23, v23\n\t"
        "vfmul.vf v0, v14, fa0\n\t"
        "vfmul.vf v1, v14, fa1\n\t"
        "vfmul.vf v2, v14, fa2\n\t"
        "vfmul.vf v3, v14, fa3\n\t"
        "vfmul.vf v4, v14, fa4\n\t"
        "vfmul.vf v5, v14, fa5\n\t"
        "vfmul.vf v6, v14, fa6\n\t"
        "vfmul.vf v7, v14, fa7\n\t"
        "vfmul.vv v0, v0, v16\n\t"
        "vfmul.vv v1, v1, v17\n\t"
        "vfmul.vv v2, v2, v18\n\t"
        "vfmul.vv v3, v3, v19\n\t"
        "vfmul.vv v4, v4, v20\n\t"
        "vfmul.vv v5, v5, v21\n\t"
        "vfmul.vv v6, v6, v22\n\t"
        "vfmul.vv v7, v7, v23\n\t"
        "vfadd.vv v24, v24, v0\n\t"
        "vfadd.vv v25, v25, v1\n\t"
        "vfadd.vv v26, v26, v2\n\t"
        "vfadd.vv v27, v27, v3\n\t"
        "vfadd.vv v28, v28, v4\n\t"
        "vfadd.vv v29, v29, v5\n\t"
        "vfadd.vv v30, v30, v6\n\t"
        "vfadd.vv v31, v31, v7\n\t"
        "addi %[a], %[a], 320\n\t" "addi %[b], %[b], 1088\n\t"
        "addi %[blocks], %[blocks], -1\n\t" "bnez %[blocks], 1b\n\t"
        "vsetvli zero, %[lanes], e32, m1, ta, ma\n\t"
        "vse32.v v24, (%[out])\n\t" "add t0, %[out], %[stride]\n\t"
        "vse32.v v25, (t0)\n\t" "add t0, t0, %[stride]\n\t"
        "vse32.v v26, (t0)\n\t" "add t0, t0, %[stride]\n\t"
        "vse32.v v27, (t0)\n\t" "add t0, t0, %[stride]\n\t"
        "vse32.v v28, (t0)\n\t" "add t0, t0, %[stride]\n\t"
        "vse32.v v29, (t0)\n\t" "add t0, t0, %[stride]\n\t"
        "vse32.v v30, (t0)\n\t" "add t0, t0, %[stride]\n\t"
        "vse32.v v31, (t0)\n\t"
        ".option pop\n\t"
        : [a] "+&r"(a), [b] "+&r"(b), [blocks] "+&r"(blocks)
        : [out] "r"(out), [stride] "r"(stride * sizeof(float)), [lanes] "r"(lanes)
        : "t0", "t1", "fa0", "fa1", "fa2", "fa3", "fa4", "fa5", "fa6", "fa7", FTT_Q8_VECTOR_CLOBBERS, "memory");
}

// The microkernel loads a complete vector even for the final eight values.
inline float bf16_ime2_pack_input(_Float16 *out, const float *input, int width, float scale) {
    if (!scale) return 0.f;
    for (int i = 0; i < width; ++i) out[i] = static_cast<_Float16>(input[i] * scale);
    for (int i = 0; i < 64; ++i) out[width + i] = _Float16(0);
    return 1.f / scale;
}

template<int Lanes>
[[gnu::noinline]] inline void bf16_ime2_decode_dot(const _Float16 *a, const _Float16 *b, float *out,
                                                  int k, float scale, bool add = false) {
    static_assert(Lanes == 16 || Lanes == 32);
    int groups = k / 8;
    asm volatile(
        ".option push\n\t"
        ".option arch, +xsmtvdotii\n\t"
        "vsetvli t0, zero, e32, m8, ta, ma\n\t"
        "vmv.v.i v8, 0\n\t"
        "vsetvli t0, zero, e16, m1, ta, ma\n\t"
        "1:\n\t"
        "vle16.v v0, (%[a])\n\t"
        ".if %[lanes] == 32\n\t"
        "vl4re16.v v4, (%[b])\n\t"
        ".else\n\t"
        "vl2re16.v v4, (%[b])\n\t"
        ".endif\n\t"
        "addi %[a], %[a], 16\n\t"
        "addi %[b], %[b], %[stride]\n\t"
        "vfwmadot v8, v0, v4\n\t"
        "vfwmadot v10, v0, v5\n\t"
        ".if %[lanes] == 32\n\t"
        "vfwmadot v12, v0, v6\n\t"
        "vfwmadot v14, v0, v7\n\t"
        ".endif\n\t"
        "addi %[groups], %[groups], -1\n\t"
        "bnez %[groups], 1b\n\t"
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        "vpack.vv v0, v8, v10, 2\n\t"
        "vpack.vv v2, v12, v14, 2\n\t"
        "vpack.vv v16, v0, v2, 3\n\t"
        ".if %[lanes] == 16\n\t"
        "vsetivli zero, 16, e32, m1, ta, ma\n\t"
        ".endif\n\t"
        "vfmul.vf v16, v16, %[scale]\n\t"
        "beqz %[add], 2f\n\t"
        "vle32.v v4, (%[out])\n\t"
        "vfadd.vv v16, v16, v4\n\t"
        "2:\n\t"
        "vse32.v v16, (%[out])\n\t"
        ".option pop\n\t"
        : [a] "+&r"(a), [b] "+&r"(b), [groups] "+&r"(groups)
        : [out] "r"(out), [scale] "f"(scale), [add] "r"(add),
          [lanes] "i"(Lanes), [stride] "i"(16 * Lanes)
        : "memory", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17");
}


#undef FTT_Q8_IME2_DOTS
#undef FTT_Q8_IME2_PRODUCTS
#undef FTT_Q8_IME2_LOAD
#undef FTT_Q8_VECTOR_CLOBBERS

#endif

} // namespace ftt::k3
