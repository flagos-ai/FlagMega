#pragma once
/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cstddef>
#include <cstdint>

namespace ftt {
namespace arch {
struct spacemit_k3 {
    static constexpr int warp_size = 1;
    static constexpr bool has_flat_sme_count_wait = false;
};
using current = spacemit_k3;
}

struct bfloat16_t { std::uint16_t bits; };
using float32_t = float;
using int32_t_ = std::int32_t;
}

namespace ftt::k3 {
using Byte = std::uint8_t;

// V2 bucket libraries can share the runner's worker group through the
// existing resolver callback, preserving the LaunchContext memory layout.
inline constexpr std::uint64_t shared_pool_request = UINT64_MAX;

struct LaunchContext {
    void *user;
    Byte *(*resolve)(void *, std::uint64_t);
    std::uint64_t *spans;
    std::size_t ordinal = 0;

    Byte *readonly_at(std::uint64_t offset) const { return resolve(user, offset); }
};
}
