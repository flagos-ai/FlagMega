/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "address_space.h"
#include "../parallel/context.h"

namespace ftt::memory {
// A specialization may enqueue copies. Each commit returns a ticket for that
// batch of operations. Waiting on a ticket makes its destinations readable.
template <class Arch = generic_arch> struct dma_channel {
    using ticket_type = size_t;

    FTT_HOST_DEVICE void copy_1d(void *dst, const void *src, size_t bytes) noexcept {
        if (bytes) {
            __builtin_memcpy(dst, src, bytes);
        }
    }
    FTT_HOST_DEVICE void copy_2d(void *dst, size_t dst_pitch, const void *src, size_t src_pitch,
                                 size_t row_bytes, size_t rows) noexcept {
        if (!row_bytes) {
            return;
        }
        auto *out = static_cast<unsigned char *>(dst);
        const auto *in = static_cast<const unsigned char *>(src);
        for (size_t row = 0; row < rows; ++row) {
            copy_1d(out + row * dst_pitch, in + row * src_pitch, row_bytes);
        }
    }
    template <class D, class S, address_space Dst, address_space Src>
    FTT_HOST_DEVICE void copy_1d(address_ptr<D, Dst> dst, address_ptr<S, Src> src, size_t bytes) noexcept {
        copy_1d(dst.get(), src.get(), bytes);
    }
    template <class D, class S, address_space Dst, address_space Src>
    FTT_HOST_DEVICE void copy_2d(address_ptr<D, Dst> dst, size_t dst_pitch, address_ptr<S, Src> src,
                                 size_t src_pitch, size_t row_bytes, size_t rows) noexcept {
        copy_2d(dst.get(), dst_pitch, src.get(), src_pitch, row_bytes, rows);
    }
    FTT_HOST_DEVICE constexpr ticket_type commit() noexcept { return 0; }
    FTT_HOST_DEVICE constexpr void wait(ticket_type) noexcept {}
};
} // namespace ftt::memory
