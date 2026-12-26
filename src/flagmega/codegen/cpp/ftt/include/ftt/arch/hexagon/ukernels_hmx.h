/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "memory.h"
#include <stdint.h>

#if defined(__hexagon__) && __has_include("hexkl_micro.h")
#define FTT_HEXAGON_HMX 1
#include "HAP_compute_res.h"
#include "HAP_power.h"
#include "hexkl_micro.h"
#include <qurt_hvx.h>
#elif defined(__hexagon__) && defined(FTT_HEXAGON_NATIVE_HMX)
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

class hmx_f16_tile : public hmx_session {
public:
    explicit operator bool() const {
        return hmx_session::operator bool() && hexkl_micro_hmx_setup_acc_read_f16(base(), 0) == 0;
    }
    void set_activation(int row, int col, uint16_t value) const {
        reinterpret_cast<uint16_t *>(base() + hmx_tile_bytes)[lane(row, col)] = value;
    }
    void set_weight(int row, int col, uint16_t value) const {
        reinterpret_cast<uint16_t *>(base() + 2 * hmx_tile_bytes)[lane(row, col)] = value;
    }
    static unsigned lane(int row, int col) { return (row / 2) * 64 + 2 * col + row % 2; }
    void clear() const { hexkl_micro_hmx_acc_clear_f16(); }
    void accumulate() const { hmx_deep_mm(base() + hmx_tile_bytes, base() + 2 * hmx_tile_bytes, 1); }
    void read() const {
        if (hexkl_micro_hmx_acc_read_f16(base(), 0, 3 * hmx_tile_bytes)) __builtin_trap();
        const auto *result = base() + 3 * hmx_tile_bytes;
        const auto ready = *reinterpret_cast<const volatile HVX_Vector *>(result);
        (void)ready;
    }
    uint16_t result(int row, int col) const {
        return reinterpret_cast<const uint16_t *>(base() + 3 * hmx_tile_bytes)[lane(row, col)];
    }
};

#if defined(FTT_HEXAGON_W8A8_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
// The fixed-point unit consumes unsigned activations in column-major runs,
// paired weight panels and four conversion banks for the high/low result bytes.
class hmx_i8_tile : public hmx_session {
public:
    static constexpr int extent = 64, depth = 32;

    void set_activation(int row, int col, int8_t code) const { base()[row * depth + col] = uint8_t(128 + code); }

    void set_weight(int row, int col, int8_t code) const {
        auto *weight = reinterpret_cast<int8_t *>(base() + 2048);
        weight[(col / 32) * 1024 + (row / 4) * 128 + (col % 32) * 4 + row % 4] = code;
    }

    int configure_column(int col, int sum, int magnitude) {
        const int clz = magnitude ? __builtin_clz(unsigned(magnitude * 128)) : 17;
        const int shift = clz < 17 ? 17 - clz : 0;
        const int factor = 1 << shift;
        auto *banks = reinterpret_cast<int32_t *>(base() + 4096);
        const int panel = col / 32, lane = col % 32;
        for (int part = 0; part < 2; ++part) {
            const int bank = 2 * panel + part;
            banks[64 * bank + lane] = (16 + 8 * part - shift) << 10;
            banks[64 * bank + 32 + lane] = 32768 * factor + factor / 2 - 128 * sum;
        }
        return factor;
    }

    void multiply() const {
        auto *banks = reinterpret_cast<int32_t *>(base() + 4096);
        for (unsigned bank = 0; bank < 4; ++bank) {
            const auto addr = reinterpret_cast<uintptr_t>(banks + 64 * bank) | bank;
            __asm__ __volatile__("bias = mxmem2(%0)\n" :: "r"(addr) : "memory");
        }
        __asm__ __volatile__("mxclracc\n"
                             "{ activation.ub = mxmem(%0, %2):deep:cm\n"
                             "weight.b = mxmem(%1, %2):deep }\n"
                             :: "r"(base()), "r"(base() + 2048), "r"(2047u) : "memory");
        constexpr unsigned range = 63u << 5;
        for (unsigned bank = 0; bank < 4; ++bank) {
            const unsigned lower = bank & 1;
            const unsigned ctrl = (1u << 15) | (bank << 12) | (lower << 1) | (1u ^ lower);
            auto *out = base() + (3 + bank) * 2048;
            __asm__ __volatile__("cvt.ub = acc(%0)\nmxmem(%1, %2):cm = cvt\n"
                                 :: "r"(ctrl), "r"(out), "r"(range) : "memory");
        }
        const auto ready = *reinterpret_cast<const volatile HVX_Vector *>(base() + 6 * 2048);
        (void)ready;
    }

    int result(int row, int col) const {
        const auto *hi = base() + (3 + 2 * (col / 32)) * 2048;
        const auto at = row * 32 + col % 32;
        return int(hi[at]) * 256 + hi[2048 + at] - 32768;
    }
};
#endif

} // namespace ftt::hexagon
#endif
