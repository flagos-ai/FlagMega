/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../../compiler_defs.h"

#if defined(FTT_SPACEMIT_IME2) && defined(FTT_RVV)
namespace ftt::arch::spacemit {
// One packed 8-query by 32-key score tile with 256 input features.
[[gnu::noinline]] inline void score_ime2_tile(const _Float16 *a, const _Float16 *b, float *scores, float scale) {
    int groups = 256 / 8;
    asm volatile(
        ".option push\n\t"
        ".option arch, +xsmtvdotii\n\t"
        "vsetvli t0, zero, e32, m8, ta, ma\n\t"
        "vmv.v.i v8, 0\n\t"
        "vsetvli t0, zero, e16, m1, ta, ma\n\t"
        "1:\n\t"
        "vl1re16.v v0, (%[a])\n\t"
        "vl4re16.v v4, (%[b])\n\t"
        "addi %[a], %[a], 128\n\t"
        "addi %[b], %[b], 512\n\t"
        "vfwmadot v8, v0, v4\n\t"
        "vfwmadot v10, v0, v5\n\t"
        "vfwmadot v12, v0, v6\n\t"
        "vfwmadot v14, v0, v7\n\t"
        "addi %[groups], %[groups], -1\n\t"
        "bnez %[groups], 1b\n\t"
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        "vpack.vv v0, v8, v10, 2\n\t"
        "vpack.vv v2, v12, v14, 2\n\t"
        "vpack.vv v4, v9, v11, 2\n\t"
        "vpack.vv v6, v13, v15, 2\n\t"
        "vpack.vv v16, v0, v2, 3\n\t"
        "vpack.vv v18, v1, v3, 3\n\t"
        "vpack.vv v20, v4, v6, 3\n\t"
        "vpack.vv v22, v5, v7, 3\n\t"
        "vsetvli t0, zero, e32, m8, ta, ma\n\t"
        "vfmul.vf v16, v16, %[scale]\n\t"
        "vs8r.v v16, (%[scores])\n\t"
        ".option pop\n\t"
        : [a] "+&r"(a), [b] "+&r"(b), [groups] "+&r"(groups)
        : [scores] "r"(scores), [scale] "f"(scale)
        : "memory", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
}
 } // namespace ftt::arch::spacemit
#endif
