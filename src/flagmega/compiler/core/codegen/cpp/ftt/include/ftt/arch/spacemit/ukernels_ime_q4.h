/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "ukernels_ime.h"

#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
namespace ftt::k3 {
// IME2 i4 takes signed high and unsigned low activation nibbles. Recombine
// their integer dots before applying the two independent Q4_K coefficients.
#define FTT_Q4_IME2_DOTS(lo, hi, w0, w1, w2, w3) \
    ".if %[prefetch] < 0\n\t" \
    "vxor.vv v16, v16, v16\n\t" "vxor.vv v18, v18, v18\n\t" \
    "vxor.vv v20, v20, v20\n\t" "vxor.vv v22, v22, v22\n\t" \
    ".else\n\t" \
    "vmv2r.v v16, v10\n\t" "vmv2r.v v18, v10\n\t" \
    "vmv2r.v v20, v10\n\t" "vmv2r.v v22, v10\n\t" \
    ".endif\n\t" \
    "vmadotsu v16, " #hi ", " #w0 ", i4\n\t" "vmadotsu v18, " #hi ", " #w1 ", i4\n\t" \
    "vmadotsu v20, " #hi ", " #w2 ", i4\n\t" "vmadotsu v22, " #hi ", " #w3 ", i4\n\t" \
    "vsll.vi v16, v16, 4\n\t" "vsll.vi v18, v18, 4\n\t" \
    "vsll.vi v20, v20, 4\n\t" "vsll.vi v22, v22, 4\n\t" \
    "vmadotu v16, " #lo ", " #w0 ", i4\n\t" "vmadotu v18, " #lo ", " #w1 ", i4\n\t" \
    "vmadotu v20, " #lo ", " #w2 ", i4\n\t" "vmadotu v22, " #lo ", " #w3 ", i4\n\t"

#define FTT_Q4_IME2_PACK(first, second, dot) \
    "vpack.vv " #first ", v16, v18, 2\n\t" "vpack.vv " #second ", v20, v22, 2\n\t" \
    "vpack.vv " #dot ", " #first ", " #second ", 3\n\t"

#define FTT_Q4_IME2_COEFFS(scale_ptr, min_ptr, scale, min, d, dmin) \
    "vle8.v v0, (" #scale_ptr ")\n\t" "vzext.vf4 " #scale ", v0\n\t" \
    "vle8.v v0, (" #min_ptr ")\n\t" "vzext.vf4 " #min ", v0\n\t" \
    "vfcvt.f.xu.v " #scale ", " #scale "\n\t" "vfcvt.f.xu.v " #min ", " #min "\n\t" \
    "vfmul.vv " #scale ", " #scale ", " #d "\n\t" "vfmul.vv " #min ", " #min ", " #dmin "\n\t" \
    "addi " #scale_ptr ", " #scale_ptr ", 32\n\t" "addi " #min_ptr ", " #min_ptr ", 32\n\t"

#define FTT_Q4_IME2_COEFFICIENTS FTT_Q4_IME2_COEFFS(t1, t2, v12, v13, v14, v15)

#define FTT_Q4_IME2_HEADER \
    "vsetvli t0, zero, e16, mf2, ta, ma\n\t" \
    "vle16.v v0, (%[b])\n\t" "addi t0, %[b], 64\n\t" "vle16.v v1, (t0)\n\t" \
    "vfwcvt.f.f.v v14, v0\n\t" "vfwcvt.f.f.v v15, v1\n\t" \
    "addi t1, %[b], 128\n\t" "addi t2, %[b], 384\n\t" "addi t3, %[b], 640\n\t" \
    "li t4, 8\n\t"

#define FTT_Q4_IME2_LOAD \
    "vl4r.v v4, (t3)\n\t" "addi t3, t3, 512\n\t"

#define FTT_Q4_IME2_NEXT \
    "addi t4, t4, -1\n\t" "bnez t4, 2b\n\t" \
    "mv %[b], t3\n\t" "addi %[blocks], %[blocks], -1\n\t" "bnez %[blocks], 1b\n\t"

#define FTT_Q4_IME2_ACCUMULATE(dot, acc, scale, min) \
    "vfcvt.f.x.v " #dot ", " #dot "\n\t" \
    "vfmul.vv " #dot ", " #dot ", " #scale "\n\t" \
    "vfmacc.vf " #dot ", ft1, " #min "\n\t" \
    "vfmacc.vf " #acc ", ft0, " #dot "\n\t"

#define FTT_Q4_VECTOR_CLOBBERS \
    "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", \
    "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", \
    "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", \
    "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31"

#define FTT_Q4_IME2_UNPACK \
    "vsetvli t0, zero, e8, m1, ta, ma\n\t" "vsrl.vi v1, v0, 4\n\t" \
    "vnpack4.vv v8, v0, v0, 3\n\t" "vnpack4.vv v9, v1, v1, 3\n\t"

#define FTT_Q4_IME2_ACTIVATION \
    "vsetvli t0, zero, e8, mf4, ta, ma\n\t" "vle8.v v0, (%[a])\n\t" \
    "flw ft0, 32(%[a])\n\t" "lw t0, 36(%[a])\n\t" "negw t0, t0\n\t" "fcvt.s.w ft1, t0\n\t" \
    "addi %[a], %[a], 40\n\t" \
    FTT_Q4_IME2_UNPACK \
    "vsetvli t0, zero, e32, m1, ta, ma\n\t"

#if defined(__riscv_zicbop)
#define FTT_Q4_PREFETCH_HEADER(base) \
    ".if %[prefetch] > 0\n\t" \
    "li t0, 1\n\t" "beq %[blocks], t0, 3f\n\t" \
    "li t0, 4736\n\t" "add t0, %[" #base "], t0\n\t" "prefetch.r 0(t0)\n\t" \
    "3:\n\t" \
    ".endif\n\t"
#define FTT_Q4_PREFETCH_SUBBLOCK(payload_ptr, remaining) \
    ".if %[prefetch] == 2\n\t" \
    "li t0, 1\n\t" "beq " #remaining ", t0, 4f\n\t" \
    "prefetch.r 512(" #payload_ptr ")\n\t" "4:\n\t" \
    ".endif\n\t"
#else
#define FTT_Q4_PREFETCH_HEADER(base)
#define FTT_Q4_PREFETCH_SUBBLOCK(payload_ptr, remaining)
#endif

template<int Prefetch>
[[gnu::always_inline]] inline void q4_ime2_dot_impl(const Q4PanelV2 *b, const ActivationBlock *a,
                                              std::int64_t blocks, float *out) {
    asm volatile(
        ".option push\n.option arch, +xsmtvdotii\n\t"
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        "vmv.v.i v24, 0\n\t"
        ".if %[prefetch] >= 0\n\t"
        "vmv.v.i v10, 0\n\t" "vmv.v.i v11, 0\n\t"
        ".endif\n\t"
        ".p2align 4\n1:\n\t"
        FTT_Q4_PREFETCH_HEADER(b)
        FTT_Q4_IME2_HEADER
        ".p2align 4\n2:\n\t"
        FTT_Q4_PREFETCH_SUBBLOCK(t3, t4)
        FTT_Q4_IME2_LOAD
        FTT_Q4_IME2_ACTIVATION
        FTT_Q4_IME2_COEFFICIENTS
        FTT_Q4_IME2_DOTS(v8, v9, v4, v5, v6, v7)
        FTT_Q4_IME2_PACK(v0, v2, v16)
        FTT_Q4_IME2_ACCUMULATE(v16, v24, v12, v13)
        FTT_Q4_IME2_NEXT
        "vse32.v v24, (%[out])\n\t"
        ".option pop\n\t"
        : [a] "+&r"(a), [b] "+&r"(b), [blocks] "+&r"(blocks)
        : [out] "r"(out), [prefetch] "i"(Prefetch)
        : "t0", "t1", "t2", "t3", "t4", "ft0", "ft1", FTT_Q4_VECTOR_CLOBBERS, "memory");
}

// One K subblock on A100 (VLEN = 1024 bits). Whole-register loads
// require only element alignment and every record is 16-byte aligned.
struct alignas(16) PackedQ4Act {
    std::uint8_t lo[128], hi[128];
    float scale, neg_sum;
};
static_assert(sizeof(PackedQ4Act) == 272 && offsetof(PackedQ4Act, hi) == 128 &&
              offsetof(PackedQ4Act, scale) == 256 && offsetof(PackedQ4Act, neg_sum) == 260);

inline void pack_q4_act_tcm(const ActivationBlock *src, PackedQ4Act *dst, std::int64_t count) {
    if (count <= 0) return;
    asm volatile(
        ".option push\n.option arch, +xsmtvdotii\n\t"
        ".p2align 4\n1:\n\t"
        "vsetvli t0, zero, e8, mf4, ta, ma\n\t" "vle8.v v0, (%[src])\n\t"
        "flw ft0, 32(%[src])\n\t" "lw t0, 36(%[src])\n\t" "negw t0, t0\n\t" "fcvt.s.w ft1, t0\n\t"
        FTT_Q4_IME2_UNPACK
        "vs2r.v v8, (%[dst])\n\t"
        "fsw ft0, 256(%[dst])\n\t" "fsw ft1, 260(%[dst])\n\t"
        "addi %[src], %[src], 40\n\t" "addi %[dst], %[dst], 272\n\t"
        "addi %[count], %[count], -1\n\t" "bnez %[count], 1b\n\t"
        ".option pop\n\t"
        : [src] "+&r"(src), [dst] "+&r"(dst), [count] "+&r"(count)
        :
        : "t0", "ft0", "ft1", "v0", "v1", "v8", "v9", "memory");
}

inline void q4_ime2_dot_tcm_prepacked(const Q4PanelV2 *b, const PackedQ4Act *pa,
                                      std::int64_t blocks, float *out) {
    asm volatile(
        ".option push\n.option arch, +xsmtvdotii\n\t"
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        "vmv.v.i v24, 0\n\t" "blez %[blocks], 3f\n\t"
        ".p2align 4\n1:\n\t"
        FTT_Q4_IME2_HEADER
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        ".p2align 4\n2:\n\t"
        FTT_Q4_IME2_LOAD
        "vl2r.v v8, (%[pa])\n\t"
        "flw ft0, 256(%[pa])\n\t" "flw ft1, 260(%[pa])\n\t"
        "addi %[pa], %[pa], 272\n\t"
        FTT_Q4_IME2_COEFFICIENTS
        FTT_Q4_IME2_DOTS(v8, v9, v4, v5, v6, v7)
        FTT_Q4_IME2_PACK(v0, v2, v16)
        FTT_Q4_IME2_ACCUMULATE(v16, v24, v12, v13)
        FTT_Q4_IME2_NEXT
        "3:\n\t"
        "vse32.v v24, (%[out])\n\t"
        ".option pop\n\t"
        : [pa] "+&r"(pa), [b] "+&r"(b), [blocks] "+&r"(blocks)
        : [out] "r"(out), [prefetch] "i"(-1)
        : "t0", "t1", "t2", "t3", "t4", "ft0", "ft1", FTT_Q4_VECTOR_CLOBBERS, "memory");
}

[[gnu::noinline]] inline void q4_ime2_dot2_tcm_prepacked(const Q4PanelV2 *w0, const Q4PanelV2 *w1,
    const PackedQ4Act *pa, std::int64_t blocks, float *out0, float *out1) {
    std::int64_t groups;
    asm volatile(
        ".option push\n.option arch, +xsmtvdotii\n\t"
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        "vmv.v.i v24, 0\n\t" "vmv.v.i v25, 0\n\t"
        "blez %[blocks], 3f\n\t"
        ".p2align 4\n1:\n\t"
        FTT_Q4_IME2_HEADER
        "vle16.v v0, (%[up])\n\t" "addi t0, %[up], 64\n\t" "vle16.v v1, (t0)\n\t"
        "vfwcvt.f.f.v v28, v0\n\t" "vfwcvt.f.f.v v29, v1\n\t"
        "addi t4, %[up], 128\n\t" "addi t5, %[up], 384\n\t" "addi t6, %[up], 640\n\t"
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        "li %[groups], 8\n\t"
        ".p2align 4\n2:\n\t"
        FTT_Q4_IME2_LOAD
        "vl2r.v v8, (%[pa])\n\t"
        "flw ft0, 256(%[pa])\n\t" "flw ft1, 260(%[pa])\n\t"
        "addi %[pa], %[pa], 272\n\t"
        FTT_Q4_IME2_COEFFICIENTS
        FTT_Q4_IME2_COEFFS(t4, t5, v30, v31, v28, v29)
        "vl4r.v v0, (t6)\n\t" "addi t6, t6, 512\n\t"
        FTT_Q4_IME2_DOTS(v8, v9, v4, v5, v6, v7)
        FTT_Q4_IME2_PACK(v4, v6, v26)
        FTT_Q4_IME2_DOTS(v8, v9, v0, v1, v2, v3)
        FTT_Q4_IME2_PACK(v4, v6, v16)
        FTT_Q4_IME2_ACCUMULATE(v26, v24, v12, v13)
        FTT_Q4_IME2_ACCUMULATE(v16, v25, v30, v31)
        "addi %[groups], %[groups], -1\n\t" "bnez %[groups], 2b\n\t"
        "mv %[b], t3\n\t" "mv %[up], t6\n\t"
        "addi %[blocks], %[blocks], -1\n\t" "bnez %[blocks], 1b\n\t"
        "3:\n\t"
        "vse32.v v24, (%[out0])\n\t" "vse32.v v25, (%[out1])\n\t"
        ".option pop\n\t"
        : [pa] "+&r"(pa), [b] "+&r"(w0), [up] "+&r"(w1), [blocks] "+&r"(blocks), [groups] "=&r"(groups)
        : [out0] "r"(out0), [out1] "r"(out1), [prefetch] "i"(-1)
        : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "ft0", "ft1", FTT_Q4_VECTOR_CLOBBERS, "memory");
}

inline void q4_ime2_dot_tcm(const Q4PanelV2 *b, const ActivationBlock *a, std::int64_t blocks, float *out) {
    q4_ime2_dot_impl<-1>(b, a, blocks, out);
}

#undef FTT_Q4_PREFETCH_HEADER
#undef FTT_Q4_PREFETCH_SUBBLOCK
#undef FTT_Q4_IME2_ACTIVATION
#undef FTT_Q4_IME2_UNPACK
#undef FTT_Q4_IME2_DOTS
#undef FTT_Q4_IME2_PACK
#undef FTT_Q4_IME2_COEFFICIENTS
#undef FTT_Q4_IME2_COEFFS
#undef FTT_Q4_IME2_HEADER
#undef FTT_Q4_IME2_LOAD
#undef FTT_Q4_IME2_NEXT
#undef FTT_Q4_IME2_ACCUMULATE
#undef FTT_Q4_VECTOR_CLOBBERS
} // namespace ftt::k3
#endif
