/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
// Exact DSP-side GDN speculative verification trace & state commit/rollback.
//
// When a multi-token verify program (M = 4 or M = 8) runs with
// FTT_SPEC_VERIFY_FLAG (bit 14 = 0x4000) in ftt_hexagon_launch_flags:
//   - convolution and recurrence compute all M outputs WITHOUT
//     modifying persistent gdn_state_0 (conv_state) or gdn_state_1 (S).
//   - Instead, they record each GDN layer's (state_fd, state_offset) together
//     with the M-token inputs (conv x, post-conv qkv, gates) into a reusable
//     DSP trace arena (~12 MB for 24L M=8).
//
// After the Host checks draft tokens and determines `accepted` (1 <= accepted <= M),
// it invokes the same verify chain with FTT_SPEC_COMMIT_FLAG (bit 15 = 0x8000)
// and `accepted` in the valid_rows bits (4..13). The entrypoint skips weight
// mapping and flagmega_launch, and calls gdn_spec_commit_segment() which:
//   1. Shifts each layer's conv_state by exactly `accepted` steps using x[0..accepted-1].
//   2. Updates each layer's S from S_0 -> S_{accepted} via the portable recurrence
//      with core=nullptr (zero weight reads, bit-exact to valid_rows=accepted).
#include "runtime.h"
#include "ukernels_projection.h"
#include <ftt/ops/recurrent/recurrent_rows.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

namespace ftt {
namespace hexagon {

constexpr int FTT_SPEC_VERIFY_FLAG = (1 << 14);
constexpr int FTT_SPEC_COMMIT_FLAG = (1 << 15);

inline bool gdn_spec_verify_active() {
    return (ftt_hexagon_launch_flags & FTT_SPEC_VERIFY_FLAG) != 0;
}

inline float *gdn_spec_shadow(float *state, size_t count) {
    if (!gdn_spec_verify_active() || count == 0) return state;
    static float *copy = nullptr;
    static size_t capacity = 0;
    if (count > capacity) {
        if (count > SIZE_MAX / sizeof(float)) __builtin_trap();
        void *block = nullptr;
        if (posix_memalign(&block, 128, count * sizeof(float))) __builtin_trap();
        free(copy);
        copy = static_cast<float *>(block);
        capacity = count;
    }
    memcpy(copy, state, count * sizeof(float));
    return copy;
}

constexpr unsigned GDN_SPEC_MAX_LAYERS = 64;
constexpr unsigned GDN_SPEC_MAX_ARGS = 64;

struct gdn_spec_conv_entry {
    int state_fd;
    unsigned arg_idx;
    size_t state_off;
    int64_t channels;
    int64_t history;
    int64_t tokens;
    size_t x_off;  // offset into arena (tokens * channels floats)
    bool committed;
};

struct gdn_spec_rec_entry {
    int state_fd;
    unsigned arg_idx;
    size_t state_off;
    int64_t qkv_cols;
    int64_t tokens;
    int64_t value_heads;
    int64_t key_heads;
    int64_t repeats;
    int64_t value_dim;
    bool tiled;
    bool norm_add;
    float epsilon;
    float query_scale;
    size_t qkv_off;    // offset into arena (tokens * qkv_cols floats)
    size_t gates_off;  // offset into arena (tokens * 2 * value_heads floats)
    bool committed;
};

struct gdn_spec_state {
    // Active segment argument table (set by hexagon_forward_buffers before flagmega_launch)
    int arg_fds[GDN_SPEC_MAX_ARGS];
    uintptr_t arg_bases[GDN_SPEC_MAX_ARGS];
    unsigned arg_count;

    // Reusable trace arena (allocated once, grown lazily)
    unsigned char *arena;
    size_t arena_cap;
    size_t arena_used;

    gdn_spec_conv_entry convs[GDN_SPEC_MAX_LAYERS];
    unsigned conv_count;
    gdn_spec_rec_entry recs[GDN_SPEC_MAX_LAYERS];
    unsigned rec_count;
    bool overflow;
};

inline gdn_spec_state g_gdn_spec;

inline void gdn_spec_begin_segment(const int *fds, void *const *bases, unsigned count, bool first_segment) {
    gdn_spec_state &s = g_gdn_spec;
    if (first_segment) {
        s.arena_used = 0;
        s.conv_count = 0;
        s.rec_count = 0;
        s.overflow = false;
    }
    s.arg_count = count < GDN_SPEC_MAX_ARGS ? count : GDN_SPEC_MAX_ARGS;
    for (unsigned i = 0; i < s.arg_count; ++i) {
        s.arg_fds[i] = fds[i];
        s.arg_bases[i] = reinterpret_cast<uintptr_t>(bases[i]);
    }
}

inline bool gdn_spec_find_fd(const void *ptr, int &fd_out, unsigned &idx_out, size_t &off_out) {
    const gdn_spec_state &s = g_gdn_spec;
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    int best_fd = -1;
    unsigned best_idx = 0;
    size_t best_off = ~size_t(0);
    for (unsigned i = 0; i < s.arg_count; ++i) {
        if (s.arg_fds[i] < 0 || s.arg_bases[i] == 0) continue;
        if (p >= s.arg_bases[i]) {
            const size_t diff = size_t(p - s.arg_bases[i]);
            if (diff < best_off && diff < (size_t(512) << 20)) {
                best_off = diff;
                best_fd = s.arg_fds[i];
                best_idx = i;
            }
        }
    }
    if (best_fd < 0) return false;
    fd_out = best_fd;
    idx_out = best_idx;
    off_out = best_off;
    return true;
}

inline size_t gdn_spec_arena_alloc(size_t bytes) {
    gdn_spec_state &s = g_gdn_spec;
    const size_t aligned_used = (s.arena_used + 127u) & ~size_t(127u);
    const size_t need = aligned_used + bytes;
    if (need > s.arena_cap) {
        size_t new_cap = (need + (size_t(1) << 20) - 1u) & ~((size_t(1) << 20) - 1u);
        unsigned char *next = static_cast<unsigned char *>(realloc(s.arena, new_cap));
        if (!next) {
            s.overflow = true;
            return ~size_t(0);
        }
        s.arena = next;
        s.arena_cap = new_cap;
    }
    s.arena_used = need;
    return aligned_used;
}

inline void gdn_spec_copy_rows(float *dst, const float *src, int64_t tokens, int64_t cols, int64_t src_stride) {
    for (int64_t t = 0; t < tokens; ++t)
        memcpy(dst + t * cols, src + t * src_stride, size_t(cols) * sizeof(float));
}

inline void gdn_spec_record_conv(const float *x, float *state, int64_t channels, int64_t history,
                                 int64_t tokens, int64_t x_stride) {
    gdn_spec_state &s = g_gdn_spec;
    if (s.overflow || s.conv_count >= GDN_SPEC_MAX_LAYERS || tokens < 1 || tokens > 32) {
        s.overflow = true;
        return;
    }
    int fd = -1;
    unsigned idx = 0;
    size_t off = 0;
    if (!gdn_spec_find_fd(state, fd, idx, off)) {
        s.overflow = true;
        return;
    }
    const size_t bytes = size_t(tokens) * size_t(channels) * sizeof(float);
    const size_t x_off = gdn_spec_arena_alloc(bytes);
    if (x_off == ~size_t(0)) return;
    float *dst = reinterpret_cast<float *>(s.arena + x_off);
    gdn_spec_copy_rows(dst, x, tokens, channels, x_stride);
    s.convs[s.conv_count++] = gdn_spec_conv_entry{fd, idx, off, channels, history, tokens, x_off, false};
}

inline void gdn_spec_record_rec(const float *qkv, int64_t qkv_stride, float *state, const float *gates,
                                int64_t tokens, int64_t value_heads, int64_t key_heads, int64_t repeats,
                                int64_t value_dim, bool tiled, float epsilon, bool norm_add, float query_scale) {
    gdn_spec_state &s = g_gdn_spec;
    if (s.overflow || s.rec_count >= GDN_SPEC_MAX_LAYERS || tokens < 1 || tokens > 32) {
        s.overflow = true;
        return;
    }
    int fd = -1;
    unsigned idx = 0;
    size_t off = 0;
    if (!gdn_spec_find_fd(state, fd, idx, off)) {
        s.overflow = true;
        return;
    }
    const int64_t qkv_cols = (2 * key_heads + value_heads) * 128;
    const size_t qkv_bytes = size_t(tokens) * size_t(qkv_cols) * sizeof(float);
    const size_t gates_bytes = size_t(tokens) * size_t(2 * value_heads) * sizeof(float);
    const size_t qkv_off = gdn_spec_arena_alloc(qkv_bytes);
    const size_t gates_off = gdn_spec_arena_alloc(gates_bytes);
    if (qkv_off == ~size_t(0) || gates_off == ~size_t(0)) return;
    float *qdst = reinterpret_cast<float *>(s.arena + qkv_off);
    gdn_spec_copy_rows(qdst, qkv, tokens, qkv_cols, qkv_stride);
    memcpy(s.arena + gates_off, gates, gates_bytes);
    s.recs[s.rec_count++] = gdn_spec_rec_entry{
        fd, idx, off, qkv_cols, tokens, value_heads, key_heads, repeats, value_dim,
        tiled, norm_add, epsilon, query_scale, qkv_off, gates_off, false
    };
}

inline float *gdn_spec_resolve_ptr(int fd, unsigned arg_idx, size_t off, const int *fds, void *const *bases, unsigned count) {
    if (arg_idx < count && fds[arg_idx] == fd && bases[arg_idx] != nullptr) {
        return reinterpret_cast<float *>(reinterpret_cast<unsigned char *>(bases[arg_idx]) + off);
    }
    for (unsigned i = 0; i < count; ++i) {
        if (fds[i] == fd && bases[i] != nullptr) {
            return reinterpret_cast<float *>(reinterpret_cast<unsigned char *>(bases[i]) + off);
        }
    }
    return nullptr;
}

inline void gdn_spec_commit_conv_entry(const gdn_spec_conv_entry &e, float *state, int64_t accepted) {
    const int64_t k = accepted < e.tokens ? accepted : e.tokens;
    if (k <= 0) return;
    const float *x_saved = reinterpret_cast<const float *>(g_gdn_spec.arena + e.x_off);
    const int64_t H = e.history;
    const int64_t groups = e.channels / 8;
    parallel_for(groups, [&](int64_t begin, int64_t end) {
        for (int64_t g = begin; g < end; ++g) {
            float *st = state + g * H * 8;
            // Shift old history slots left by k (in ascending h order: safe in-place since k >= 1).
            for (int64_t h = 0; h < H; ++h) {
                const int64_t src_idx = k + h;
                if (src_idx < H) {
                    memcpy(st + h * 8, st + src_idx * 8, 8 * sizeof(float));
                } else {
                    const int64_t tok = src_idx - H;
                    memcpy(st + h * 8, x_saved + tok * e.channels + g * 8, 8 * sizeof(float));
                }
            }
        }
    });
}

inline int gdn_spec_commit_segment(int accepted, const int *fds, void *const *bases, unsigned count) {
    gdn_spec_state &s = g_gdn_spec;
    if (s.overflow) return 94;
    if (accepted <= 0) return 0;
    for (unsigned i = 0; i < s.conv_count; ++i) {
        if (s.convs[i].committed) continue;
        float *st = gdn_spec_resolve_ptr(s.convs[i].state_fd, s.convs[i].arg_idx, s.convs[i].state_off, fds, bases, count);
        if (st) {
            gdn_spec_commit_conv_entry(s.convs[i], st, accepted);
            s.convs[i].committed = true;
        }
    }
    for (unsigned i = 0; i < s.rec_count; ++i) {
        gdn_spec_rec_entry &e = s.recs[i];
        if (e.committed) continue;
        float *st = gdn_spec_resolve_ptr(e.state_fd, e.arg_idx, e.state_off, fds, bases, count);
        if (!st) continue;
        const int64_t k = accepted < e.tokens ? accepted : e.tokens;
        const float *qkv = reinterpret_cast<const float *>(s.arena + e.qkv_off);
        const float *gates = reinterpret_cast<const float *>(s.arena + e.gates_off);
        if (!kernels::gdn_chunk_rows<arch::hexagon::policy, 128>(qkv, e.qkv_cols, st, nullptr, 0, gates, k, e.value_heads, e.key_heads, e.repeats,
                                  e.value_dim, e.tiled, e.epsilon, e.norm_add, e.query_scale)) {
            return 95;
        }
        e.committed = true;
    }
    return 0;
}

}  // namespace hexagon
}  // namespace ftt

#if defined(FTT_HEXAGON_FASTRPC)

// FastRPC entry used by the device runtime (hexagon_buffer_runner transport).
// Request: u32 count, then count x {i32 dmabuf fd, u32 0, u64 byte offset}; a
// negative fd is a null argument. Every fd is mapped into this session by the
// AP side (fastrpc_mmap) and resolved here with HAP_mmap_get. Reply: i32
// flagmega_launch status, u32 0, u64 entry microseconds.
#include "HAP_mem.h"
#include "HAP_perf.h"
#include "qurt_memory.h"
#include "HAP_power.h"
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
#include "HAP_dcvs.h"
#endif
// Decode streams the weights once per token: run the DSP core and its bus at
// their maximum corners with sleep disabled for the life of the session (as
// the bandwidth measurements did), voted once on the first launch.
#if defined(FTT_HEXAGON_LIBRARY_POWER_VOTE)
// One power client for the whole DSP library (the op library: ~150 programs).
// A client per program made the cDSP refuse the apptype request of every
// program after about the 90th (HAP_power_set fails: launch status 93).
extern "C" __attribute__((weak)) unsigned ftt_hexagon_power_client = 0;
extern "C" __attribute__((weak)) int ftt_hexagon_power_voted = 0;
#endif
static int _ftt_hexagon_power_vote() {
#if defined(FTT_HEXAGON_LIBRARY_POWER_VOTE)
    unsigned &client = ftt_hexagon_power_client;
    int &voted = ftt_hexagon_power_voted;
#else
    static unsigned client;
    static int voted;
#endif
    if (voted) return 0;
    HAP_power_request_t request;
    __builtin_memset(&request, 0, sizeof(request));
    request.type = HAP_power_set_apptype;
    request.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    if (HAP_power_set(&client, &request)) return 93;
    __builtin_memset(&request, 0, sizeof(request));
    request.type = HAP_power_set_DCVS_v3;
    request.dcvs_v3.set_dcvs_enable = TRUE;
    request.dcvs_v3.dcvs_enable = FALSE;
    request.dcvs_v3.set_bus_params = TRUE;
    request.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_MAX;
    request.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_MAX;
    request.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_MAX;
    request.dcvs_v3.set_core_params = TRUE;
    request.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_MAX;
    request.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_MAX;
    request.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
    request.dcvs_v3.set_sleep_disable = TRUE;
    request.dcvs_v3.sleep_disable = TRUE;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    HAP_set_dcvs_v3_protected_bus_corners(&request, 1);
    HAP_set_ddr_perf_mode(&request, 1);
#endif
    if (HAP_power_set(&client, &request)) return 94;
    __builtin_memset(&request, 0, sizeof(request));
    request.type = HAP_power_set_HVX;
    request.hvx.power_up = TRUE;
    HAP_power_set(&client, &request);
    voted = 1;
    return 0;
}

extern "C" __attribute__((weak)) int ftt_hexagon_launch_flags;
extern "C" __attribute__((weak)) int ftt_hexagon_chain_flags = 0;
extern "C" __attribute__((weak)) unsigned int ftt_hexagon_panel_tag = 0;
extern "C" __attribute__((weak)) uintptr_t ftt_hexagon_panel_base = 0;
#ifndef FTT_HEXAGON_PANEL_REGION_DEFINED
#define FTT_HEXAGON_PANEL_REGION_DEFINED
struct ftt_hexagon_panel_region {
    uintptr_t base;
    uintptr_t end;
    unsigned int tag;
};
#endif
extern "C" __attribute__((weak)) ftt_hexagon_panel_region ftt_hexagon_panel_regions[16] = {};
extern "C" __attribute__((weak)) unsigned int ftt_hexagon_panel_region_count = 0;

namespace ftt::hexagon {
template <unsigned int ArgCount, class Launch, class BindChunks>
int forward_buffers(const unsigned char *in, int in_len, unsigned char *out, int out_len,
                    unsigned long long *us, Launch launch, BindChunks bind_chunks) {
    if (in_len < 4 || out_len < 16) return 90;
    unsigned int count;
    __builtin_memcpy(&count, in, 4);
    if (count != ArgCount || in_len < static_cast<int>(4 + 16 * count)) return 91;
    void *arguments[ArgCount];
    int mapped[ArgCount];
    void *delayed_base[ArgCount] = {};
    unsigned int delayed_len[ArgCount] = {};
    int status = 0;
    unsigned int resolved = 0;
    unsigned int seg_tag = 0;
    uintptr_t seg_base = 0;
    unsigned int seg_regions = 0;
    const unsigned long long start = HAP_perf_get_time_us();
    for (; resolved < count; ++resolved) {
        int fd;
        unsigned int rsv;
        unsigned long long offset;
        __builtin_memcpy(&fd, in + 4 + 16 * resolved, 4);
        __builtin_memcpy(&rsv, in + 8 + 16 * resolved, 4);
        __builtin_memcpy(&offset, in + 12 + 16 * resolved, 8);
        mapped[resolved] = fd;
        if (fd < 0) { arguments[resolved] = nullptr; continue; }
        void *base = nullptr;
        uint64 physical = 0;
        const unsigned int tag_hi = (resolved > 0) ? static_cast<unsigned int>(offset >> 32) : 0u;
        const unsigned long long byte_off = (resolved > 0) ? (offset & 0xFFFFFFFFULL) : offset;
        if (resolved > 0 && rsv > 0) {
            if ((ftt_hexagon_launch_flags & ftt::hexagon::FTT_SPEC_COMMIT_FLAG) != 0) {
                mapped[resolved] = -1;
                arguments[resolved] = nullptr;
                continue;
            }
            base = HAP_mmap(nullptr, static_cast<int>(rsv), HAP_PROT_READ | HAP_PROT_WRITE, 0, fd, 0);
            if (base == nullptr || base == reinterpret_cast<void *>(-1)) { status = 92; break; }
            mapped[resolved] = -1;
            delayed_base[resolved] = base;
            delayed_len[resolved] = rsv;
            seg_tag = tag_hi ? (static_cast<unsigned int>(fd) ^ (tag_hi * 2654435761u)) : static_cast<unsigned int>(fd);
            seg_base = reinterpret_cast<uintptr_t>(base);
            if (seg_regions < 16u) {
                ftt_hexagon_panel_regions[seg_regions++] = {seg_base, seg_base + static_cast<uintptr_t>(rsv), seg_tag};
            }
        } else if (HAP_mmap_get(fd, &base, &physical) != 0 || base == nullptr) {
            status = 92; break;
        } else if (tag_hi != 0u) {
            seg_tag = static_cast<unsigned int>(fd) ^ (tag_hi * 2654435761u);
            seg_base = reinterpret_cast<uintptr_t>(base);
        }
        arguments[resolved] = static_cast<unsigned char *>(base) + byte_off;
    }
    if (status == 0) bind_chunks(arguments);
    ftt_hexagon_panel_tag = seg_tag;
    ftt_hexagon_panel_base = seg_base;
    ftt_hexagon_panel_region_count = seg_regions;
    // The buffers are dmabuf shared with the CPU, which syncs its side around
    // the call; the DSP data cache is not coherent with it. Clean and
    // invalidate the whole DSP data cache (a fixed cost: the cache, not the
    // buffers) so the entry reads what the CPU wrote and the CPU, and any other
    // session on this DSP, sees everything the entry wrote.
    if (status == 0) status = _ftt_hexagon_power_vote();
    if (status == 0 && !(ftt_hexagon_chain_flags & 1)) {
        qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
    }
    if (status == 0) {
        if ((ftt_hexagon_launch_flags & ftt::hexagon::FTT_SPEC_COMMIT_FLAG) != 0) {
            const int accepted = (ftt_hexagon_launch_flags >> 4) & 0x3ff;
            status = ftt::hexagon::gdn_spec_commit_segment(accepted, mapped, arguments, count);
        } else {
            if ((ftt_hexagon_launch_flags & ftt::hexagon::FTT_SPEC_VERIFY_FLAG) != 0)
                ftt::hexagon::gdn_spec_begin_segment(mapped, arguments, count, !(ftt_hexagon_chain_flags & 1));
            status = launch(arguments);
        }
    }
    const bool release_end = (status != 0) || !(ftt_hexagon_chain_flags & 2);
    if (release_end) qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
    for (unsigned int i = 0; i < resolved; ++i) {
        if (delayed_base[i] != nullptr) HAP_munmap(delayed_base[i], static_cast<int>(delayed_len[i]));
        else if (mapped[i] >= 0) HAP_mmap_put(mapped[i]);
    }
    const unsigned long long elapsed = HAP_perf_get_time_us() - start;
    const unsigned int zero = 0;
    __builtin_memcpy(out, &status, 4);
    __builtin_memcpy(out + 4, &zero, 4);
    __builtin_memcpy(out + 8, &elapsed, 8);
    *us = elapsed;
    return 0;
}
} // namespace ftt::hexagon
#endif // FTT_HEXAGON_FASTRPC
