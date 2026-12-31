/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "arch_types.h"
#include "../../parallel/host_collectives.h"

#include <cmath>

namespace ftt::arch {
// Two multiply-accumulates from a pair of packed bf16 pairs, fp32 products
// and fp32 accumulator, matching the device instruction's precision
// contract: `acc + a[0]*b[0] + a[1]*b[1]` with each product widened to fp32
// before the multiply.
FTT_DEVICE_INLINE float bf16_pair_dot(unsigned int lhs, unsigned int rhs,
                                      float accumulator) {
    const auto widen = [](unsigned int word, int half) {
        const unsigned int bits = half ? (word & 0xffff0000u) : (word << 16);
        float value;
        __builtin_memcpy(&value, &bits, sizeof(value));
        return value;
    };
    return accumulator + widen(lhs, 0) * widen(rhs, 0)
           + widen(lhs, 1) * widen(rhs, 1);
}

// SME staging.  The capability advertises `supports_flat_sme_count_wait`, so
// the renderer selects the SME-prefetch template paths (packed gemv stages
// its K-group weight tiles through the arena) and these entry points are
// load-bearing, not stubs.  The device original is a flat 1 KB block load
// from `base + byte offset`; the staged region is contiguous in the packed
// weight layout (a 32N x 16K tile is 512 consecutive bf16 elements), so a
// plain memcpy is the faithful emulation.  The descriptor keeps the
// two-word shape of the device struct.
struct sme_source {
    int word[4];
};

FTT_DEVICE_INLINE void sme_copy_tile(void *destination, const void *source,
                                     int source_row_stride_bytes,
                                     int source_byte_offset = 0) {
    (void)source_row_stride_bytes;
    __builtin_memcpy(destination,
                     static_cast<const unsigned char *>(source) + source_byte_offset,
                     16 * 16 * 2);
}

FTT_DEVICE_INLINE void sme_copy_block(void *destination, const void *source,
                                      int source_row_stride_bytes,
                                      int source_byte_offset = 0) {
    (void)source_row_stride_bytes;
    __builtin_memcpy(destination,
                     static_cast<const unsigned char *>(source) + source_byte_offset,
                     1024);
}

FTT_DEVICE_INLINE sme_source sme_source_for(const void *base,
                                            int source_row_stride_bytes) {
    (void)source_row_stride_bytes;
    sme_source source{};
    const unsigned long long address =
        reinterpret_cast<unsigned long long>(base);
    source.word[0] = static_cast<int>(address & 0xffffffffu);
    source.word[1] = static_cast<int>(address >> 32);
    return source;
}

FTT_DEVICE_INLINE void sme_copy_block_from(void *destination,
                                           const sme_source &source,
                                           long long source_byte_offset) {
    const unsigned long long address =
        static_cast<unsigned long long>(static_cast<unsigned int>(source.word[0]))
        | (static_cast<unsigned long long>(static_cast<unsigned int>(source.word[1]))
           << 32);
    // Park the 1 KB copy instead of running it here: the issue site may be
    // reached while other lanes are still reading the destination slots (the
    // template emits the copies at the head of a tile loop whose previous
    // iteration reads the same slots).  The wait that follows executes the
    // copy between two warp rendezvous, restoring the device's
    // issue-then-wait ordering.
    cpu_detail::park_sme_copy(
        destination,
        reinterpret_cast<const unsigned char *>(address) + source_byte_offset);
}

// Recover the base pointer a `sme_source` descriptor was built from.  The
// CPU direct-read SME path (see kernels/_sme_batches.cpp.jinja) reads each
// lane's 16-byte slice straight from the weight instead of staging it, so
// it needs the pointer back rather than a copy.
FTT_DEVICE_INLINE const void *sme_source_ptr(const sme_source &source) {
    return reinterpret_cast<const void *>(
        static_cast<unsigned long long>(static_cast<unsigned int>(source.word[0]))
        | (static_cast<unsigned long long>(static_cast<unsigned int>(source.word[1]))
           << 32));
}

template <long long GroupStride>
FTT_DEVICE_INLINE void sme_copy_group_from(void *destination,
                                           const sme_source &source,
                                           long long group) {
    sme_copy_block_from(destination, source, group * GroupStride * 2LL);
}

// The SME wait points are the device's warp-synchronous ordering: a warp
// consumes the tile its own lane 0 staged, so the wait that publishes the
// staging must be warp-wide.  The device FIFOs are per-lane and empty for
// non-issuing lanes, so the templates call these from every lane of the
// warp (the issuer guard covers only the copies); the emulation turns each
// wait into the warp rendezvous that publishes the synchronous memcpy above
// to the whole warp.
FTT_DEVICE_INLINE void sme_drain() { cpu_detail::warp_arrive(0.0f); }
FTT_DEVICE_INLINE void sme_read_drain() { cpu_detail::warp_arrive(0.0f); }
FTT_DEVICE_INLINE void sme_wait() { cta_sync(); }

template <unsigned int Pending> FTT_DEVICE_INLINE void sme_wait_pending() {
    static_assert(Pending <= 63, "The G2S pending count has six bits.");
    // First rendezvous: every lane has finished the reads that precede this
    // wait, so the parked copies cannot land on slots still being consumed.
    cpu_detail::warp_arrive(0.0f);
    cpu_detail::run_parked_sme_copies();
    // Second rendezvous: the copies have landed and are visible before any
    // lane leaves the wait to read the staged slots.
    cpu_detail::warp_arrive(0.0f);
}

FTT_DEVICE_INLINE unsigned long long global_timer64() {
    return static_cast<unsigned long long>(
        std::chrono::steady_clock::now().time_since_epoch().count());
}

} // namespace ftt::arch

// The templates write CUDA's reduced-accuracy trig intrinsics directly; a
// host build substitutes the standard library forms, which clang lowers to
// the same NEON-adjacent calls.
inline float __cosf(float value) { return std::cos(value); }
inline float __sinf(float value) { return std::sin(value); }
