/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <stdint.h>

#if __has_include("hexkl_micro.h")
#define FTT_HEXAGON_HMX 1
#include "HAP_compute_res.h"
#include "HAP_power.h"
#include "hexkl_micro.h"
#include <qurt_hvx.h>
#elif defined(FTT_HEXAGON_NATIVE_HMX)
// Native inline-asm HMX shim for Hexagon v73/v75/v79/v81 (no external HexKL library needed).
// Uses the exact FP16 HMX instructions from Hexagon SDK qhl_hmx / llama.cpp hmx-utils.h.
#define FTT_HEXAGON_HMX 1
#include "HAP_compute_res.h"
#include "HAP_power.h"
#include <qurt_hvx.h>

static inline uint32_t hexkl_micro_hmx_config_size(void) { return 256u; }

static inline int hexkl_micro_hmx_setup_acc_read_f16(uint8_t *vtcm_base, uint32_t cfg_offset) {
    uint8_t *scales = vtcm_base + cfg_offset;
    volatile HVX_Vector *pv = reinterpret_cast<volatile HVX_Vector *>(scales);
    // Low fp16 halfword = 1.0 (0x3c00) scale, high fp16 halfword = 0.0 bias; second vector = 0.
    pv[0] = Q6_V_vsplat_R(0x00003c00);
    pv[1] = Q6_V_vzero();
    __asm__ __volatile__("bias = mxmem2(%0)\n" :: "r"(scales) : "memory");
    return 0;
}

static inline void hexkl_micro_hmx_acc_clear_f16(void) {
    __asm__ __volatile__("mxclracc.hf\n" ::: "memory");
}

static inline int hexkl_micro_hmx_acc_read_f16(uint8_t *vtcm_base, uint32_t cfg_offset, uint32_t dst_offset) {
    (void)cfg_offset;
    uint8_t *dst = vtcm_base + dst_offset;
    __asm__ __volatile__("mxmem(%0, %1):after.hf = acc\n" :: "r"(dst), "r"(0u) : "memory");
    return 0;
}
#endif

#if defined(FTT_HEXAGON_HMX)
namespace ftt::hexagon {

constexpr unsigned hmx_tile_bytes = 2048;  // 32 x 32 FP16
constexpr unsigned hmx_deep_tiles = 32;    // tile pairs of one deep instruction pair at most

// activation x weight tile pairs [0, tiles) (tiles <= hmx_deep_tiles, both
// runs contiguous in VTCM) accumulated by one deep instruction pair.
inline void hmx_deep_mm(const unsigned char *activation, const unsigned char *weight, unsigned tiles) {
    const uint32_t range = hmx_tile_bytes * tiles - 1;
    __asm__ __volatile__("{ activation.hf = mxmem(%0, %1):deep\nweight.hf = mxmem(%2, %3) }\n"
                         :: "r"(activation), "r"(range), "r"(weight), "r"(range) : "memory");
}

} // namespace ftt::hexagon
#endif
