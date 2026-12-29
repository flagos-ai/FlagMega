# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hexagon dispatch source."""

from __future__ import annotations

from flagmega.compiler.core.codegen.backend_options import validate_cpp_max_registers as validate_cpp_max_registers

# The external symbols of one generated Hexagon program (call_graph template).
_HEXAGON_PROGRAM_SYMBOLS = ("hexagon_forward_buffers", "main", "flagmega_launch", "flagmega_main",
                            "flagmega_abi_version", "flagmega_argument_count", "flagmega_dim_count",
                            "_ftt_grid_barrier_counters")

_HEXAGON_DISPATCH = """// Generated: the FastRPC entry of a multi-program FlagMega DSP library. The
// program is the reserved u32 of the request's first argument descriptor
// (bytes 8..11; single-program libraries ignore it).
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#if defined(FTT_HEXAGON_FASTRPC)
#include "HAP_mem.h"
#endif
{window_include}extern "C" {{
{declarations}
// Launch flags (high 16 bits of the program word; bit 0: skip the next-token head).
int ftt_hexagon_launch_flags = 0;
// Chain flags during 0xC4A1C4A1 chained dispatch: bit 0 = not first segment, bit 1 = not last segment.
int ftt_hexagon_chain_flags = 0;
// Active delayed-mmap rdata region tag (fd) and base VA so dynamic HAP_mmap VAs never alias or miss weight caches.
unsigned int ftt_hexagon_panel_tag = 0;
uintptr_t ftt_hexagon_panel_base = 0;
struct ftt_hexagon_panel_region {{
    uintptr_t base;
    uintptr_t end;
    unsigned int tag;
}};
ftt_hexagon_panel_region ftt_hexagon_panel_regions[16] = {{}};
unsigned int ftt_hexagon_panel_region_count = 0;
// Optional device-side W8A8 pre-packed weight arena slabs registered via program 0xFFFE / released via 0xFFFF.
// launch_flags == 0: permanently mapped slab; launch_flags == (prog + 1): per-program delayed HAP_mmap slab
// mapped only while `prog` executes so multi-part 1-session models can hold their whole packed W8A8 weights.
struct ftt_w8a8_arena_slab {{
    int fd;
    unsigned char *base;
    size_t capacity;
    size_t used;
    bool delayed;
    int bound_program;  // -1 = global permanent, >= 0 = delayed HAP_mmap bound to bound_mask programs
    unsigned long long bound_mask[2];
}};
static ftt_w8a8_arena_slab g_w8a8_arenas[32] = {{}};
static unsigned int g_w8a8_arena_count = 0;
static int g_w8a8_active_program = -1;
unsigned int ftt_hexagon_w8a8_arena_epoch = 0;
static inline bool ftt_w8a8_matches(const ftt_w8a8_arena_slab &s, int prog) {{
    if (s.bound_program < 0) return true;
    if (prog < 0) return false;
    if (prog < 128) return ((s.bound_mask[prog >> 6] >> (prog & 63)) & 1ull) != 0;
    return s.bound_program == prog;
}}
static inline void ftt_w8a8_ensure_mapped(unsigned int i) {{
#if defined(FTT_HEXAGON_FASTRPC)
    if (i < g_w8a8_arena_count && g_w8a8_arenas[i].base == nullptr
        && g_w8a8_arenas[i].bound_program >= 0 && ftt_w8a8_matches(g_w8a8_arenas[i], g_w8a8_active_program)) {{
        void *b = HAP_mmap(nullptr, static_cast<int>(g_w8a8_arenas[i].capacity), HAP_PROT_READ | HAP_PROT_WRITE, 0,
                           g_w8a8_arenas[i].fd, 0);
        if (b != nullptr && b != reinterpret_cast<void *>(-1)) {{
            g_w8a8_arenas[i].base = static_cast<unsigned char *>(b);
        }}
    }}
#else
    (void)i;
#endif
}}
unsigned char *ftt_hexagon_w8a8_slab_base(unsigned int slab_idx) {{
    ftt_w8a8_ensure_mapped(slab_idx);
    return (slab_idx < g_w8a8_arena_count) ? g_w8a8_arenas[slab_idx].base : nullptr;
}}
unsigned char *ftt_hexagon_w8a8_arena_alloc_off(size_t bytes, size_t align, unsigned int *slab_out, size_t *off_out) {{
    if (align < 256) align = 256;
    for (unsigned int i = 0; i < g_w8a8_arena_count; ++i) {{
        if (!ftt_w8a8_matches(g_w8a8_arenas[i], g_w8a8_active_program)) continue;
        ftt_w8a8_ensure_mapped(i);
        if (!g_w8a8_arenas[i].base) continue;
        size_t pos = (g_w8a8_arenas[i].used + align - 1) & ~(align - 1);
        if (pos + bytes <= g_w8a8_arenas[i].capacity) {{
            g_w8a8_arenas[i].used = pos + bytes;
            if (slab_out) *slab_out = i;
            if (off_out) *off_out = pos;
            return g_w8a8_arenas[i].base + pos;
        }}
    }}
    return nullptr;
}}
unsigned char *ftt_hexagon_w8a8_arena_alloc(size_t bytes, size_t align) {{
    return ftt_hexagon_w8a8_arena_alloc_off(bytes, align, nullptr, nullptr);
}}
static int ftt_w8a8_arena_ctrl(unsigned program, const unsigned char *in, int in_len, unsigned char *out,
                               int out_len, unsigned long long *us) {{
    if (out_len < 16) return 90;
    int status = 0;
#if defined(FTT_HEXAGON_FASTRPC)
    if (program == 0xFFFEu) {{
        unsigned int count = 0;
        if (in_len >= 4) memcpy(&count, in, 4);
        const int bound_prog = (ftt_hexagon_launch_flags > 0) ? (ftt_hexagon_launch_flags - 1) : -1;
        if (count < 1 || in_len < int(4 + 16 * count)) {{ status = 91; }}
        else {{
            for (unsigned int i = 0; i < count && status == 0; ++i) {{
                int fd = -1;
                unsigned long long cap = 0;
                memcpy(&fd, in + 4 + 16 * i, 4);
                memcpy(&cap, in + 12 + 16 * i, 8);
                if (fd < 0 || cap == 0 || g_w8a8_arena_count >= 32u) {{ status = 91; break; }}
                if (bound_prog >= 0) {{
                    // Share an existing delayed slab across additional programs (e.g. pf512 + pf1024).
                    bool merged = false;
                    for (unsigned int j = 0; j < g_w8a8_arena_count; ++j) {{
                        if (g_w8a8_arenas[j].fd == fd && g_w8a8_arenas[j].bound_program >= 0) {{
                            if (bound_prog < 128)
                                g_w8a8_arenas[j].bound_mask[bound_prog >> 6] |= (1ull << (bound_prog & 63));
                            merged = true;
                            break;
                        }}
                    }}
                    if (merged) continue;
                    // Delayed per-program slab: verify HAP_mmap succeeds once, then unmap until bound_prog runs.
                    void *probe = HAP_mmap(nullptr, static_cast<int>(cap), HAP_PROT_READ | HAP_PROT_WRITE, 0, fd, 0);
                    if (probe == nullptr || probe == reinterpret_cast<void *>(-1)) {{ status = 92; break; }}
                    HAP_munmap(probe, static_cast<int>(cap));
                    ftt_w8a8_arena_slab ns = {{fd, nullptr, size_t(cap), 0, true, bound_prog, {{0ull, 0ull}}}};
                    if (bound_prog < 128) ns.bound_mask[bound_prog >> 6] |= (1ull << (bound_prog & 63));
                    g_w8a8_arenas[g_w8a8_arena_count++] = ns;
                }} else {{
                    void *base = nullptr;
                    uint64 phys = 0;
                    bool delayed = false;
                    if (HAP_mmap_get(fd, &base, &phys) != 0 || base == nullptr) {{
                        base = HAP_mmap(nullptr, static_cast<int>(cap), HAP_PROT_READ | HAP_PROT_WRITE, 0, fd, 0);
                        if (base == nullptr || base == reinterpret_cast<void *>(-1)) {{ status = 92; break; }}
                        delayed = true;
                    }}
                    g_w8a8_arenas[g_w8a8_arena_count++] = {{
                        fd, static_cast<unsigned char *>(base), size_t(cap), 0, delayed, -1, {{0ull, 0ull}},
                    }};
                }}
            }}
        }}
    }} else if (program == 0xFFFFu) {{
        for (unsigned int i = 0; i < g_w8a8_arena_count; ++i) {{
            if (g_w8a8_arenas[i].delayed && g_w8a8_arenas[i].base)
                HAP_munmap(g_w8a8_arenas[i].base, static_cast<int>(g_w8a8_arenas[i].capacity));
            else if (!g_w8a8_arenas[i].delayed && g_w8a8_arenas[i].fd >= 0)
                HAP_mmap_put(g_w8a8_arenas[i].fd);
            g_w8a8_arenas[i] = {{-1, nullptr, 0, 0, false, -1, {{0ull, 0ull}}}};
        }}
        g_w8a8_arena_count = 0;
        ++ftt_hexagon_w8a8_arena_epoch;
    }}
#else
    (void)program; (void)in; (void)in_len;
    status = 96;
#endif
    const unsigned int zero = 0;
    const unsigned long long z64 = 0;
    memcpy(out, &status, 4);
    memcpy(out + 4, &zero, 4);
    memcpy(out + 8, &z64, 8);
    if (us) *us = 0;
    return 0;
}}
int main(int argc, char **argv) {{ (void)argc; (void)argv; return 0; }}
static int ftt_dispatch_one(const unsigned char *in, int in_len, unsigned char *out, int out_len,
                            unsigned long long *us);
// Kernel profiling builds (FTT_KERNEL_PROFILE) define this table; a reply longer than 16 bytes carries it.
__attribute__((weak)) unsigned long long ftt_kernel_profile[1024];
static void ftt_profile_reply(unsigned char *out, int out_len) {{
    if (out_len < 16 + int(sizeof(ftt_kernel_profile))) return;
    memcpy(out + 16, ftt_kernel_profile, sizeof(ftt_kernel_profile));
    memset(ftt_kernel_profile, 0, sizeof(ftt_kernel_profile));
}}
// A chained request runs several programs of this library in one call, in order: u32 magic 0xC4A1C4A1, u32
// segments, then per segment u32 program word, u32 argument count and its argument descriptors. The reply is
// the first failing segment's (or the last one's) with the summed entry microseconds.
int hexagon_forward_buffers(const unsigned char *in, int in_len, unsigned char *out, int out_len,
                            unsigned long long *us) {{
    unsigned magic = 0;
    if (in_len >= 8) memcpy(&magic, in, 4);
{window_release}    if (magic != 0xC4A1C4A1u) return ftt_dispatch_one(in, in_len, out, out_len, us);
    unsigned segments = 0;
    memcpy(&segments, in + 4, 4);
    int at = 8;
    unsigned long long total = 0;
    static unsigned char request[4 + 64 * 16];
{window_chain}    for (unsigned segment = 0; segment < segments; ++segment) {{
        unsigned word = 0, count = 0;
        if (at + 8 > in_len) return 97;
        memcpy(&word, in + at, 4);
        memcpy(&count, in + at + 4, 4);
        at += 8;
        if (count == 0 || count > 64 || at + int(16 * count) > in_len) return 98;
        memcpy(request, &count, 4);
        memcpy(request + 4, in + at, 16 * count);
        memcpy(request + 8, &word, 4);  // the program word in the first descriptor's reserved u32
        at += int(16 * count);
        unsigned long long segment_us = 0;
        ftt_hexagon_chain_flags = (segment > 0 ? 1 : 0) | (segment + 1 < segments ? 2 : 0);
{window_enter}        const int rc = ftt_dispatch_one(request, int(4 + 16 * count), out, out_len, &segment_us);
        ftt_hexagon_chain_flags = 0;
        total += segment_us;
        int status = 0;
        memcpy(&status, out, 4);
        if (rc || status) {{ *us = total; return rc; }}
    }}
    memcpy(out + 8, &total, 8);
    *us = total;
    ftt_profile_reply(out, out_len);
    return 0;
}}
static int ftt_dispatch_one(const unsigned char *in, int in_len, unsigned char *out, int out_len,
                            unsigned long long *us) {{
    unsigned program = 0;
    if (in_len >= 12) memcpy(&program, in + 8, 4);
    ftt_hexagon_launch_flags = int(program >> 16);
    program &= 0xffffu;
    if (program == 0xFFFEu || program == 0xFFFFu) return ftt_w8a8_arena_ctrl(program, in, in_len, out, out_len, us);
    g_w8a8_active_program = int(program);
    int rc = 96;
    switch (program) {{
{cases}
    default: rc = 96; break;
    }}
#if defined(FTT_HEXAGON_FASTRPC)
    for (unsigned int i = 0; i < g_w8a8_arena_count; ++i) {{
        auto &slab = g_w8a8_arenas[i];
        if (slab.bound_program >= 0 && ftt_w8a8_matches(slab, int(program)) && slab.base != nullptr) {{
            HAP_munmap(slab.base, static_cast<int>(slab.capacity));
            slab.base = nullptr;
        }}
    }}
#endif
    g_w8a8_active_program = -1;
    return rc;
}}
}}
"""

# The chained request's sliding window of weight mappings (ftt/arch/hexagon/memory.h), in a library with programs
# that report the weight chunks they are done with: the programs' own mapping calls are wrapped to take the window's.
_HEXAGON_MAP_CALLS = ("HAP_mmap", "HAP_munmap", "HAP_mmap_get", "HAP_mmap_put")
_HEXAGON_MAP_WINDOW = {
    "window_include": """#define FTT_HEXAGON_DEFINE_MAPPING_WINDOW
#include <ftt/arch/hexagon/memory.h>
#undef FTT_HEXAGON_DEFINE_MAPPING_WINDOW
// Programs that report their weight chunks.
static const bool ftt_reports_chunks[] = {@};
static bool ftt_reports(const unsigned char *in, int in_len) {
    unsigned program = ~0u;
    if (in_len >= 12) memcpy(&program, in + 8, 4);
    program &= 0xffffu;
    return program < sizeof(ftt_reports_chunks) / sizeof(ftt_reports_chunks[0]) && ftt_reports_chunks[program];
}
""",
    "window_release": "    if (magic != 0xC4A1C4A1u) ftt_window_release();\n",
    "window_chain": "    ftt_window_chain window(in, in_len, segments, ftt_reports(in, in_len));\n",
    "window_enter": "        window.enter(segment);\n",
}
