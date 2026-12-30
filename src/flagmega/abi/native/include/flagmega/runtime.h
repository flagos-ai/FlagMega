/* Copyright 2025- FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <stdint.h>
#include <ftt/compiler_defs.h>
#if !defined(FTT_ARCH_SPACEMIT_K3) && !defined(FTT_ARCH_ESPRESSIF_ESP32P4) && !defined(FTT_ARCH_HEXAGON)
// The multi-program ABI (NVIDIA program packages) is laid out for 64-bit
// pointers; ESP32-P4, Hexagon, and SpacemiT K3 use the unified single-entry ABI below.
#include "program_abi.h"
#endif
#if !defined(FTT_DEVICE_PASS) && defined(FTT_ARCH_CPU)
#include <ftt/arch/cpu/primitive_ops.h>
#endif

// FlagMega unified runtime ABI v3 for generated C++ packages.
//
// Every target (GPU, CPU, Hexagon DSP, SpacemiT K3, bare-metal MCU) and both
// static and dynamic shapes share one architecture-agnostic C entry point:
//
//   flagmega_launch(void **arguments, const flagmega_dim_t *dims,
//                   uint32_t dim_count, const FlagmegaLaunchContext *ctx)
//       `arguments` holds external buffer and memory-pool pointers in runtime
//       binding order (length = flagmega_argument_count()).
//       `dims` holds runtime dimension extents in sorted symbol order
//       (length = flagmega_dim_count(); NULL allowed when dim_count == 0).
//       `ctx` carries optional stream, barrier scratch, or platform context
//       (NULL allowed on synchronous targets that need none of them).
//
//   flagmega_argument_count()  -- expected length of `arguments`
//   flagmega_dim_count()       -- expected length of `dims` (0 for static)
//   flagmega_abi_version()     -- FLAGMEGA_CPP_ABI_VERSION (3)
//
// Return codes:
//   0   -- success
//   -1  -- ABI contract error (null pointer, struct_size/flags/dim_count mismatch)
//   -2  -- runtime dimension outside its compiled [min, max] bounds
//   > 0 -- backend driver error code

#define FLAGMEGA_CPP_ABI_VERSION 3

typedef int64_t flagmega_dim_t;

typedef struct FlagmegaLaunchContext {
    uint32_t struct_size;
    uint32_t flags;
    void *stream;
    void *scratch;
    void *platform_ctx;
} FlagmegaLaunchContext;

extern "C" {

int flagmega_launch(void **arguments,
                    const flagmega_dim_t *dims,
                    uint32_t dim_count,
                    const FlagmegaLaunchContext *ctx);
int flagmega_argument_count();
int flagmega_dim_count();
int flagmega_abi_version();

} // extern "C"

namespace ftt {
namespace runtime {

static_assert(sizeof(dim_t) == sizeof(flagmega_dim_t), "ftt::dim_t must be 64-bit signed");

inline int validate_launch(void **arguments, int expected_args,
                           const flagmega_dim_t *dims, uint32_t dim_count, uint32_t expected_dims,
                           const FlagmegaLaunchContext *ctx) {
    if (expected_args > 0 && arguments == nullptr) return -1;
    if (dim_count != expected_dims) return -1;
    if (expected_dims > 0 && dims == nullptr) return -1;
    if (ctx != nullptr && (ctx->struct_size != sizeof(*ctx) || ctx->flags != 0u)) return -1;
    return 0;
}

inline int bind_dim(const flagmega_dim_t *dims, uint32_t index,
                    flagmega_dim_t low, flagmega_dim_t high, dim_t &out) {
    const flagmega_dim_t value = dims[index];
    if (value < low || value > high) return -2;
    out = static_cast<dim_t>(value);
    return 0;
}

// Grid/block geometry for one generated entry.  The values come from the
// artifact's launch contract, so they are compile-time constants in the
// generated source rather than runtime parameters.
struct launch_geometry {
    int grid_x;
    int grid_y;
    int grid_z;
    int block_threads;
};

// Select this CTA's slice of a replicated byte pool.
//
// A `block`-scoped memory pool holds one independent copy per CTA, laid out
// contiguously, so a buffer at pool offset `o` lives at
// `scope_index * scope_nbytes + o` for this CTA.  The buffer plan's own
// offsets are relative to the slice, which is why the slice base is applied
// here rather than folded into each address.
FTT_DEVICE_INLINE unsigned char *block_scope_base(unsigned char *pool,
                                                  dim_t scope_nbytes) {
#if defined(FTT_DEVICE_PASS)
    return pool + static_cast<dim_t>(blockIdx.x) * scope_nbytes;
#else
    // Host emulation has no blockIdx; the emulated block identity installed
    // by set_cpu_thread is authoritative there. Outside a kernel it is 0,
    // preserving the raw pool base for host-side callers.
    return pool + static_cast<dim_t>(ftt::arch::block_id()) * scope_nbytes;
#endif
}

} // namespace runtime
} // namespace ftt
