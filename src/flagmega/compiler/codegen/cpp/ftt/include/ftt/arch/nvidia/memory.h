/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "arch_types.h"
#include "../../memory/address_space.h"

namespace ftt::memory {
// A shared-memory destination is required. The owning CTA supplies barriers
// when different lanes issue and consume the copies.
struct sm80_copy {
    FTT_DEVICE_INLINE void copy16(local_ptr<unsigned char> destination,
                                  global_ptr<const unsigned char> source) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const auto shared = static_cast<unsigned>(__cvta_generic_to_shared(destination.get()));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(shared), "l"(source.get()) : "memory");
#else
        __builtin_memcpy(destination.get(), source.get(), 16);
#endif
    }
    FTT_DEVICE_INLINE void commit() noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;" ::: "memory");
#endif
    }
    FTT_DEVICE_INLINE void wait() noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
    }
};
} // namespace ftt::memory
