/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../compiler_defs.h"

namespace ftt::ukernels {
template <class Arch> struct u_packed_s8_dot {
    FTT_HOST_DEVICE static constexpr int apply(unsigned lhs, unsigned rhs, int acc) noexcept {
        for (unsigned lane = 0; lane < 32; lane += 8) {
            const int a = int((lhs >> lane) & 0xffu) ^ 0x80;
            const int b = int((rhs >> lane) & 0xffu) ^ 0x80;
            acc += (a - 128) * (b - 128);
        }
        return acc;
    }
};
} // namespace ftt::ukernels
