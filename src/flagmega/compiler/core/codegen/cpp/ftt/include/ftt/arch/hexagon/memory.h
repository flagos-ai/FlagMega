/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <stdint.h>

#if defined(__hexagon__) && defined(FTT_ARCH_HEXAGON) && !defined(FTT_HEXAGON_DEFINE_MAPPING_WINDOW)
#include <stdlib.h>
#include <string.h>
#include "runtime.h"

namespace ftt::hexagon {

// ---- UDMA streaming into VTCM ----------------------------------------------
struct alignas(64) udma_descriptor {  // v73 2D UDMA descriptor (16-bit fields)
    void *next;
    uint32_t reserved0 : 24, desc_size : 2, dst_comp : 1, src_comp : 1, dst_bypass : 1, src_bypass : 1, order : 1,
        done : 1;
    const void *src;
    void *dst;
    uint32_t desc_type : 8, reserved1 : 24;
    uint32_t row_size : 16, nrows : 16;
    uint32_t src_stride : 16, dst_stride : 16;
    uint32_t src_offset : 16, dst_offset : 16;
};
static_assert(sizeof(udma_descriptor) == 64, "UDMA descriptor");
#ifndef FTT_HEXAGON_UDMA_IN_FLIGHT
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
#define FTT_HEXAGON_UDMA_IN_FLIGHT 5
#else
#define FTT_HEXAGON_UDMA_IN_FLIGHT 3
#endif
#endif
constexpr unsigned udma_in_flight = FTT_HEXAGON_UDMA_IN_FLIGHT;
constexpr unsigned udma_ring_size = udma_in_flight + 1 < 32 ? 32 : udma_in_flight + 1;  // shared across kernels on one HW thread

struct alignas(128) udma_ring {
    udma_descriptor descriptors[udma_ring_size];
    udma_descriptor *tail;  // null: the ring starts at its last (zero) descriptor
    unsigned next;
};
inline udma_ring g_udma_rings[pool_parts];

inline udma_descriptor *udma_push(udma_ring &ring, const void *source, void *target, unsigned bytes) {
    unsigned nrows = 1, row_size = bytes;
    while (row_size > 0xffffu) {
        if (row_size & 1u) __builtin_trap();
        row_size >>= 1;
        nrows <<= 1;
    }
    if (nrows > 0xffffu) __builtin_trap();
    if (!ring.tail) ring.tail = &ring.descriptors[udma_ring_size - 1];
    udma_descriptor *descriptor = &ring.descriptors[ring.next++ % udma_ring_size];
    memset(descriptor, 0, sizeof(*descriptor));
    descriptor->desc_size = 1;  // 2D transfer (nrows=1 when bytes <= 0xffff)
    descriptor->src_bypass = 1; // stream past L2
    descriptor->dst_bypass = 1;
    descriptor->src = source;
    descriptor->dst = target;
    descriptor->row_size = row_size;
    descriptor->nrows = nrows;
    descriptor->src_stride = row_size;
    descriptor->dst_stride = row_size;
    __asm__ __volatile__(" release(%0):at" : : "r"(descriptor) : "memory");
    __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(ring.tail), "r"(descriptor) : "memory");
    ring.tail = descriptor;
    return descriptor;
}

// n transfers of `bytes` consecutive bytes through descriptors of the caller's, which outlive the ring's reuse of its
// own, linked as one chain.
inline void udma_push_chain(udma_ring &ring, udma_descriptor *d, unsigned n, const unsigned char *source,
                            unsigned char *target, unsigned bytes) {
    if (bytes > 0xffffu) __builtin_trap();
    if (!n) return;
    if (!ring.tail) ring.tail = &ring.descriptors[udma_ring_size - 1];
    for (unsigned i = 0; i < n; ++i) {
        memset(&d[i], 0, sizeof(d[i]));
        d[i].next = i + 1 < n ? &d[i + 1] : nullptr;
        d[i].desc_size = 1;
        d[i].src_bypass = 1;
        d[i].dst_bypass = 1;
        d[i].src = source + i * bytes;
        d[i].dst = target + i * bytes;
        d[i].row_size = bytes;
        d[i].nrows = 1;
        d[i].src_stride = bytes;
        d[i].dst_stride = bytes;
    }
    __asm__ __volatile__(" release(%0):at" : : "r"(d) : "memory");
    __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(ring.tail), "r"(d) : "memory");
    ring.tail = &d[n - 1];
}
// One transfer through a descriptor of the caller's: `rows` rows of `bytes` bytes, packed at the target.
__attribute__((always_inline)) inline void udma_push_at(udma_ring &ring, udma_descriptor *descriptor, const void *source, void *target, unsigned bytes,
                                                        unsigned rows = 1, unsigned source_stride = 0) {
    if (bytes > 0xffffu) __builtin_trap();
    if (!ring.tail) ring.tail = &ring.descriptors[udma_ring_size - 1];
    memset(descriptor, 0, sizeof(*descriptor));
    descriptor->desc_size = 1;
    descriptor->src_bypass = 1;
    descriptor->dst_bypass = 1;
    descriptor->src = source;
    descriptor->dst = target;
    descriptor->row_size = bytes;
    descriptor->nrows = rows;
    descriptor->src_stride = rows > 1 ? source_stride : bytes;
    descriptor->dst_stride = bytes;
    __asm__ __volatile__(" release(%0):at" : : "r"(descriptor) : "memory");
    __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(ring.tail), "r"(descriptor) : "memory");
    ring.tail = descriptor;
}

// L2-coherent UDMA transfer (src_bypass=0, dst_bypass=0): safe for activations recently written by HVX/HMX.
inline udma_descriptor *udma_push_l2(udma_ring &ring, const void *source, void *target, unsigned bytes) {
    unsigned nrows = 1, row_size = bytes;
    while (row_size > 0xffffu) {
        if (row_size & 1u) __builtin_trap();
        row_size >>= 1;
        nrows <<= 1;
    }
    if (nrows > 0xffffu) __builtin_trap();
    if (!ring.tail) ring.tail = &ring.descriptors[udma_ring_size - 1];
    udma_descriptor *descriptor = &ring.descriptors[ring.next++ % udma_ring_size];
    memset(descriptor, 0, sizeof(*descriptor));
    descriptor->desc_size = 1;
    descriptor->src_bypass = 0;
    descriptor->dst_bypass = 0;
    descriptor->src = source;
    descriptor->dst = target;
    descriptor->row_size = row_size;
    descriptor->nrows = nrows;
    descriptor->src_stride = row_size;
    descriptor->dst_stride = row_size;
    __asm__ __volatile__(" release(%0):at" : : "r"(descriptor) : "memory");
    __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(ring.tail), "r"(descriptor) : "memory");
    ring.tail = descriptor;
    return descriptor;
}

inline void udma_wait(const udma_descriptor *descriptor) {
    while (!static_cast<const volatile udma_descriptor *>(descriptor)->done) {
        unsigned status;
        __asm__ __volatile__(" %0 = dmpoll" : "=r"(status) : : "memory");
        (void)status;
    }
}

} // namespace ftt::hexagon
#endif

#if defined(__hexagon__) && !defined(FTT_HEXAGON_DEFINE_MAPPING_WINDOW) && \
    (defined(FTT_HEXAGON_NATIVE_HMX) || __has_include("hexkl_micro.h"))
#include "HAP_compute_res.h"
#include "HAP_power.h"
#include <qurt_hvx.h>

namespace ftt::hexagon {
// One lease per sequential tile stream. Setup and teardown do not depend
// on the lifetime of a FastRPC mapping or on any other kernel's scratch.
class hmx_session {
public:
    hmx_session() {
        static unsigned power_client;
        static bool powered = false;
        if (!powered) {
            HAP_power_request_t request{};
            request.type = HAP_power_set_HMX;
            request.hmx.power_up = TRUE;
            if (HAP_power_set(&power_client, &request)) return;
            powered = true;
        }
        compute_res_attr_t attributes;
        constexpr unsigned bytes = 8 * 1024 * 1024;
        if (HAP_compute_res_attr_init(&attributes) ||
            HAP_compute_res_attr_set_serialize(&attributes, 0) ||
            HAP_compute_res_attr_set_hmx_param(&attributes, 1) ||
            HAP_compute_res_attr_set_vtcm_param_v2(&attributes, bytes, bytes, bytes)) return;
        resource_ = HAP_compute_res_acquire(&attributes, 100000);
        if (!resource_) return;
        void *base = nullptr;
        unsigned size = 0;
        if (HAP_compute_res_attr_get_vtcm_ptr_v2(&attributes, &base, &size) ||
            !base || size < 16 * 1024) return;
        if (qurt_hvx_get_lock_val() != QURT_HVX_LOCKED) {
            hvx_locked_ = qurt_hvx_lock(QURT_HVX_MODE_128B) == 0;
            if (!hvx_locked_) return;
        }
        hmx_locked_ = HAP_compute_res_hmx_lock(resource_) == 0;
        if (!hmx_locked_) return;
        vtcm_ = static_cast<unsigned char *>(base);
    }

    ~hmx_session() {
        if (hmx_locked_) HAP_compute_res_hmx_unlock(resource_);
        if (hvx_locked_) qurt_hvx_unlock();
        if (resource_) HAP_compute_res_release(resource_);
    }
    hmx_session(const hmx_session &) = delete;
    hmx_session &operator=(const hmx_session &) = delete;

    explicit operator bool() const { return vtcm_ != nullptr; }
protected:
    unsigned char *base() const { return vtcm_; }

private:
    unsigned resource_ = 0;
    unsigned char *vtcm_ = nullptr;
    bool hvx_locked_ = false;
    bool hmx_locked_ = false;
};

 } // namespace ftt::hexagon
#endif

#if defined(FTT_HEXAGON_FASTRPC) && defined(FTT_HEXAGON_DEFINE_MAPPING_WINDOW)
#include <string.h>
#include "HAP_mem.h"
#include "HAP_perf.h"
#include "qurt.h"
// The weights of a chain of programs, in a sliding window of mappings. Mapping and unmapping a part's weights costs
// ~0.3 ms, and the DSP has ~2.75 GB of address space for mappings: two parts do not fit. A helper thread unmaps each
// chunk after the last layer that reads it (ftt_hexagon_chunk_done) and maps the next program's chunks into the room.
// Programs that never report a chunk are unmapped at their end, as before.
extern "C" void *__real_HAP_mmap(void *, int, int, int, int, long);
extern "C" int __real_HAP_munmap(void *, int);
struct ftt_window_chunk { int fd, len; unsigned char *base; unsigned done; };
struct ftt_window_set { int n; ftt_window_chunk c[16]; };
static struct {
    qurt_sem_t work;
    qurt_thread_t thread;
    unsigned posted, finished;  // ticks asked for and completed
    ftt_window_set sets[2];     // [current], [current ^ 1]: the next program's, or what is left of the previous one's
    unsigned current;
    bool active, running, stop;
    bool tail;  // the round after a call: its response leaves first (mapping holds it up)
} g_window;
alignas(8) static unsigned char g_window_stack[16 * 1024];
constexpr long long window_bytes_max = 2500ll << 20;  // the rest of the address space stays for the heap
static long long g_window_bytes;
static bool ftt_window_map(ftt_window_chunk &c) {
    if (g_window_bytes + c.len > window_bytes_max) return false;
    void *p = __real_HAP_mmap(nullptr, c.len, HAP_PROT_READ | HAP_PROT_WRITE, 0, c.fd, 0);
    if (p == nullptr || p == reinterpret_cast<void *>(-1)) return false;
    g_window_bytes += c.len;
    c.done = 0;
    __atomic_store_n(&c.base, static_cast<unsigned char *>(p), __ATOMIC_RELEASE);
    return true;
}
static void ftt_window_unmap(ftt_window_chunk &c) {
    if (!c.base) return;
    __real_HAP_munmap(c.base, c.len);
    g_window_bytes -= c.len;
    c.base = nullptr;
}
static struct { int n; ftt_window_chunk c[48]; } g_window_old;  // chunks of finished programs still to unmap
static void ftt_window_step() {     // one round of the helper
    for (int i = 0; i < g_window_old.n; ++i) ftt_window_unmap(g_window_old.c[i]);
    g_window_old.n = 0;
    ftt_window_set &cur = g_window.sets[g_window.current], &next = g_window.sets[g_window.current ^ 1];
    for (int i = 0; i < cur.n; ++i)
        if (cur.c[i].base && __atomic_load_n(&cur.c[i].done, __ATOMIC_ACQUIRE)) ftt_window_unmap(cur.c[i]);
    for (int i = 0; i < next.n; ++i)
        if (!next.c[i].base && !ftt_window_map(next.c[i])) break;  // no room yet
}
static void ftt_window_worker(void *) {
    for (;;) {
        qurt_sem_down(&g_window.work);
        if (g_window.stop) break;
        if (__atomic_load_n(&g_window.tail, __ATOMIC_ACQUIRE)) {
            g_window.tail = false;
            qurt_timer_sleep(400);
        }
        ftt_window_step();
        __atomic_fetch_add(&g_window.finished, 1u, __ATOMIC_RELEASE);
    }
    qurt_thread_exit(0);
}
static void ftt_window_post() {
    ++g_window.posted;
    qurt_sem_up(&g_window.work);
}
static void ftt_window_wait() {
    while (__atomic_load_n(&g_window.finished, __ATOMIC_ACQUIRE) != g_window.posted)
        __asm__ __volatile__("pause(#8)" ::: "memory");
}
// No later layer of the running program reads the chunk mapped at `base`.
extern "C" void ftt_hexagon_chunk_done(const void *base) {
    if (!g_window.active) return;
    ftt_window_set &cur = g_window.sets[g_window.current];
    for (int i = 0; i < cur.n; ++i)
        if (cur.c[i].base == base && base) {
            // The next program is in place already: the helper unmaps this one after the switch, nothing waits for it.
            const ftt_window_set &next = g_window.sets[g_window.current ^ 1];
            bool ready = true;
            for (int k = 0; k < next.n; ++k) ready = ready && __atomic_load_n(&next.c[k].base, __ATOMIC_ACQUIRE);
            if (ready) return;
            __atomic_store_n(&cur.c[i].done, 1u, __ATOMIC_RELEASE);
            ftt_window_post();
            return;
        }
}
// The programs map and unmap their weights themselves: they get the window's mappings.
extern "C" void *__wrap_HAP_mmap(void *addr, int len, int prot, int flags, int fd, long offset) {
    if (g_window.active) {
        ftt_window_set &cur = g_window.sets[g_window.current];
        for (int i = 0; i < cur.n; ++i)
            if (cur.c[i].fd == fd && cur.c[i].len == len && cur.c[i].base) return cur.c[i].base;
    }
    return __real_HAP_mmap(addr, len, prot, flags, fd, offset);
}
static struct { unsigned char *base[16]; int n; } g_window_lent;  // bases handed to the running program
extern "C" int __wrap_HAP_munmap(void *addr, int len) {
    for (int i = 0; i < g_window_lent.n; ++i)
        if (g_window_lent.base[i] == addr) return 0;
    return __real_HAP_munmap(addr, len);
}
// The programs' other buffers stay looked up until ftt_window_release (a lookup and its return cost ~6 us, 12 per program).
extern "C" int __real_HAP_mmap_get(int, void **, uint64 *);
extern "C" int __real_HAP_mmap_put(int);
static struct { int n; struct { int fd; void *base; uint64 physical; } b[256]; } g_window_buffers;
extern "C" int __wrap_HAP_mmap_get(int fd, void **base, uint64 *physical) {
    if (!g_window.active) return __real_HAP_mmap_get(fd, base, physical);
    for (int i = 0; i < g_window_buffers.n; ++i)
        if (g_window_buffers.b[i].fd == fd) {
            *base = g_window_buffers.b[i].base;
            if (physical) *physical = g_window_buffers.b[i].physical;
            return 0;
        }
    uint64 at = 0;
    const int rc = __real_HAP_mmap_get(fd, base, &at);
    if (physical) *physical = at;
    if (rc == 0 && *base && g_window_buffers.n < 256) g_window_buffers.b[g_window_buffers.n++] = {fd, *base, at};
    return rc;
}
extern "C" int __wrap_HAP_mmap_put(int fd) {
    for (int i = 0; i < g_window_buffers.n; ++i)
        if (g_window_buffers.b[i].fd == fd) return 0;
    return __real_HAP_mmap_put(fd);
}
static bool ftt_window_start() {
    if (g_window.running) return true;
    qurt_sem_init_val(&g_window.work, 0);
    qurt_thread_attr_t attr;
    qurt_thread_attr_init(&attr);
    qurt_thread_attr_set_stack_addr(&attr, g_window_stack);
    qurt_thread_attr_set_stack_size(&attr, sizeof(g_window_stack));
    qurt_thread_attr_set_priority(&attr, static_cast<unsigned short>(qurt_thread_get_priority(qurt_thread_get_id())));
    g_window.running = qurt_thread_create(&g_window.thread, &attr, ftt_window_worker, nullptr) == QURT_EOK;
    return g_window.running;
}
static void ftt_window_release();
__attribute__((destructor)) static void ftt_window_unload() {
    if (!g_window.running) return;
    ftt_window_release();
    g_window.stop = true;
    qurt_sem_up(&g_window.work);
    int status = 0;
    qurt_thread_join(g_window.thread, &status);
    g_window.running = false;
}
static ftt_window_set g_window_first;  // what the helper maps between two calls: the first program's chunks
// Every mapping of the window away: other requests need the address space, and the host asks for it (a chain of no
// segments) before it unmaps a buffer, whose fd a later one may get.
static void ftt_window_release() {
    if (!g_window.running || !g_window_first.n) return;
    ftt_window_wait();
    for (auto &s : g_window.sets) { for (int i = 0; i < s.n; ++i) ftt_window_unmap(s.c[i]); s.n = 0; }
    for (int i = 0; i < g_window_old.n; ++i) ftt_window_unmap(g_window_old.c[i]);
    g_window_old.n = g_window_first.n = 0;
    for (int i = 0; i < g_window_buffers.n; ++i) __real_HAP_mmap_put(g_window_buffers.b[i].fd);
    g_window_buffers.n = 0;
}
struct ftt_window_chain {  // the window over one chained request
    const unsigned char *in;
    int in_len, next_at = 8;
    unsigned segments;
    bool on;
    ftt_window_chain(const unsigned char *in_, int len, unsigned n, bool reports) : in(in_), in_len(len), segments(n) {
        // Programs that report their chunks, after the first calls: those still lay the weights out, with heap memory.
        static unsigned warm;
        ftt_window_set first;
        first.n = 0;
        if (n > 1 && reports && ++warm > 2) parse(first);
        on = first.n && ftt_window_start();  // weights the host maps itself need no window
        if (!on) {
            ftt_window_release();
            return;
        }
        bool held = g_window_first.n == first.n;
        for (int i = 0; held && i < first.n; ++i)
            held = first.c[i].fd == g_window_first.c[i].fd && first.c[i].len == g_window_first.c[i].len;
        if (held) {
            ftt_window_wait();
            return;
        }
        ftt_window_release();
        g_window_first = first;
        g_window.current = 1;
        g_window.sets[1].n = 0;
        g_window.sets[0] = first;
    }
    void parse(ftt_window_set &s) {
        s.n = 0;
        unsigned count = 0;
        if (next_at + 8 > in_len) return;
        memcpy(&count, in + next_at + 4, 4);
        const int args = next_at + 8;
        if (count == 0 || count > 64 || args + int(16 * count) > in_len) return;
        next_at = args + int(16 * count);
        for (unsigned i = 1; i < count && s.n < 16; ++i) {
            int fd, len;
            memcpy(&fd, in + args + 16 * i, 4);
            memcpy(&len, in + args + 16 * i + 4, 4);
            if (fd >= 0 && len > 0) s.c[s.n++] = {fd, len, nullptr, 0};
        }
    }
    static bool complete(const ftt_window_set &s) {
        for (int i = 0; i < s.n; ++i) if (!s.c[i].base) return false;
        return true;
    }
    static void move_to_old(ftt_window_set &s) {
        for (int i = 0; i < s.n; ++i) if (s.c[i].base) g_window_old.c[g_window_old.n++] = s.c[i];
        s.n = 0;
    }
    void enter(unsigned k) {  // program k is about to run
        if (!on) return;
        ftt_window_wait();
        g_window.active = false;
        move_to_old(g_window.sets[g_window.current]);
        g_window.current ^= 1;
        ftt_window_set &cur = g_window.sets[g_window.current];
        if (!complete(cur)) {  // not enough room while the previous program ran: one program at a time
            for (int i = 0; i < g_window_old.n; ++i) ftt_window_unmap(g_window_old.c[i]);
            g_window_old.n = 0;
            bool ok = true;
            for (int i = 0; i < cur.n; ++i) ok = (cur.c[i].base || ftt_window_map(cur.c[i])) && ok;
            if (!ok) {  // fragmented: map all of it again
                for (int i = 0; i < cur.n; ++i) ftt_window_unmap(cur.c[i]);
                for (int i = 0; i < cur.n; ++i) ftt_window_map(cur.c[i]);
            }
        }
        g_window_lent.n = 0;
        for (int i = 0; i < cur.n; ++i) if (cur.c[i].base) g_window_lent.base[g_window_lent.n++] = cur.c[i].base;
        if (k + 1 < segments) parse(g_window.sets[g_window.current ^ 1]);
        g_window.active = true;
        ftt_window_post();
    }
    ~ftt_window_chain() {  // the helper puts the last mappings away and maps the first program's for the next call
        if (!on) return;
        ftt_window_wait();
        g_window.active = false;
        g_window_lent.n = 0;
        for (auto &s : g_window.sets) move_to_old(s);
        g_window.current = 1;
        g_window.sets[0] = g_window_first;
        for (int i = 0; i < g_window_first.n; ++i) g_window.sets[0].c[i].base = nullptr;
        __atomic_store_n(&g_window.tail, true, __ATOMIC_RELEASE);
        ftt_window_post();
    }
};
#else  // no FastRPC: the caller's pointers are the weights
inline void ftt_window_release() {}
struct ftt_window_chain {
    ftt_window_chain(const unsigned char *, int, unsigned, bool) {}
    void enter(unsigned) {}
};
#endif
