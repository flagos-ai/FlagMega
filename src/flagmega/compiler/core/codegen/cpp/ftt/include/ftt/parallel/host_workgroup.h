/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "host_wait.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <type_traits>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace ftt {
namespace arch {
// The emulated launch context: the thread's linear position in the OpenMP
// team plus the block geometry the shim launched with.  Block-local
// identities are derived once here, inside the parallel region.
inline thread_local int cpu_linear = 0;
inline thread_local int cpu_block_id = 0;
inline thread_local int cpu_thread_id = 0;
inline thread_local int cpu_block_threads = 0;

namespace cpu_detail {
inline void reset_thread_diagnostics();
}

inline void set_cpu_thread(int block_threads) {
#if defined(_OPENMP)
    cpu_linear = omp_get_thread_num();
#else
    cpu_linear = 0;
#endif
    cpu_block_threads = block_threads;
    cpu_block_id = block_threads > 0 ? cpu_linear / block_threads : 0;
    cpu_thread_id = block_threads > 0 ? cpu_linear % block_threads : cpu_linear;
    cpu_detail::reset_thread_diagnostics();
}

// Launch tracing helpers: `FTT_CPU_TRACE=1` prints one line per launch from
// the host shim so slow or stuck kernels are visible without a debugger.
inline bool cpu_trace_enabled() {
    static const bool enabled = [] {
        const char *value = std::getenv("FTT_CPU_TRACE");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    return enabled;
}

// Stuck-barrier watchdog.  A wait longer than this reports one diagnostic
// line per rendezvous (from the designated reporter thread), which identifies
// a barrier that can never complete instead of leaving 16k parked threads and
// no clue.
#ifndef FTT_CPU_BARRIER_STUCK_SECONDS
#define FTT_CPU_BARRIER_STUCK_SECONDS 10.0
#endif
constexpr double CPU_BARRIER_STUCK_SECONDS = FTT_CPU_BARRIER_STUCK_SECONDS;

inline std::chrono::steady_clock::time_point cpu_trace_clock() {
    return std::chrono::steady_clock::now();
}

inline double cpu_trace_seconds(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
        .count();
}

FTT_DEVICE_INLINE int thread_id() {
#if defined(_OPENMP)
    if (cpu_block_threads > 0) {
        return cpu_thread_id;
    }
    return omp_get_thread_num();
#else
    return 0;
#endif
}

FTT_DEVICE_INLINE int lane_id() {
    return thread_id() % cpu_aarch64::warp_size;
}

FTT_DEVICE_INLINE int warp_id() {
    return thread_id() / cpu_aarch64::warp_size;
}

FTT_DEVICE_INLINE int block_id() { return cpu_block_id; }

// GPU shared memory is per-CTA. The function-local `__shared__` arrays in the
// generated kernels are inter-thread within one block (lane 0 of each warp
// writes a slot, the block's thread 0 reads the slots after a barrier), so the
// CPU emulation gives each block its own storage. The (T, N) instantiation is
// the identity the barrier-separated schedule already relies on for the SME
// arena: two sites with the same signature reuse a slot only across the
// barriers their schedule emits between them.
template <class T, int N>
struct cpu_shared_pool {
    static inline T storage[CPU_MAX_EMULATED_BLOCKS][N] = {};
};

template <class T, int N>
FTT_DEVICE_INLINE T *cpu_shared() {
    return cpu_shared_pool<T, N>::storage[cpu_block_id];
}

namespace cpu_detail {

inline std::mutex launch_mutex;
inline std::atomic<int> launch_status{0};

inline void abort_launch(int status) {
    int expected = 0;
    launch_status.compare_exchange_strong(expected, status, std::memory_order_acq_rel);
}

inline bool launch_failed() {
    return launch_status.load(std::memory_order_acquire) != 0;
}

inline bool validate_launch_team(int requested, int actual, int linear) {
    if (requested <= 0 || actual != requested || linear < 0 || linear >= requested) {
        abort_launch(-2);
        return false;
    }
    return true;
}

// Monotonic-ticket rendezvous state: `arrivals` only ever increments, a
// barrier round is `arrivals / participants`, and the ticket that completes a
// round is `ticket % participants == participants - 1`.  Resetting the
// counter after a flip (the classic sense-reversing form) opens a window
// where woken fast threads already fetch_add into the next round before the
// reset lands and their arrivals are wiped: the next round then never sees
// its last ticket and the whole warp/CTA deadlocks with arrivals stuck at
// exactly the fast-group size.  The monotonic counter closes that window;
// the round number also replaces the phase word as the scratch parity.
struct exchange_state {
    std::atomic<unsigned> arrivals{0};
    // Published waiter count for `cta_sync`'s gated wake (see `gate_wakes`).
    std::atomic<unsigned> waiters{0};
};

// Lane-group rendezvous counters, one array per group width.  A GPU warp
// primitive with a lane-group mask exchanges only within the `Width` lanes of
// the group -- the rest of the warp is free to be elsewhere (the gemv
// templates stride work so only some lanes enter a reduce at all).  So the
// emulation must rendezvous exactly the group, not the whole warp: pooling
// all widths into one warp-wide barrier deadlocks whenever a template guards
// a reduce by a loop trip count that not every lane takes.  The width keys
// the pool so two group widths cannot share a counter; within one width the
// group id is the team-linear position divided by the width, and the group's
// own members are exactly the lanes that index that counter.
template <int Width>
struct group_exchange_pool {
    static inline std::atomic<unsigned> arrivals[CPU_MAX_TEAM_THREADS / Width] = {};
    // Published waiter count per group for the gated wake (see `gate_wakes`).
    static inline std::atomic<unsigned> waiters[CPU_MAX_TEAM_THREADS / Width] = {};
};

// Exchange scratch, pooled per group width.  A width's double-buffer parity
// comes from its own arrivals counter, so widths sharing one scratch array
// drift into opposite parities and one primitive's arrival-slot write can
// land in a buffer another width's reader is still consuming.  Separate
// storage per width makes each primitive's round/parity pairing closed.
template <int Width>
struct group_scratch_pool {
    // Eight slots per lane so a vector exchange (see `group_arrive_v`) can
    // carry up to that many values in one round; the scalar form uses slot
    // `linear`, the vector form `linear * V + i`.
    static inline float slots[2][CPU_MAX_TEAM_THREADS * 8];
};

inline std::atomic<unsigned> grid_completions[CPU_MAX_TEAM_THREADS] = {};

template <int Width>
inline void reset_group_exchanges() {
    for (int index = 0; index < CPU_MAX_TEAM_THREADS / Width; ++index) {
        group_exchange_pool<Width>::arrivals[index].store(0, std::memory_order_relaxed);
        group_exchange_pool<Width>::waiters[index].store(0, std::memory_order_relaxed);
    }
}

// One barrier per emulated block for `cta_sync`; indexed by the block id.
// Exchange scratch is pooled per lane-group width (see `group_scratch_pool`).
inline exchange_state block_state[CPU_MAX_EMULATED_BLOCKS];

// Parked SME staging copies, one queue per emulated warp.  A copy is issued
// by a single lane while the other lanes are still consuming the slots it
// targets, so issuing it as an immediate memcpy races with those reads; the
// queue defers the actual copy into `sme_wait_pending`, which brackets it
// with two warp rendezvous: the first proves every lane's prior reads are
// done, the second that the copy has landed before any lane reads the slots.
struct sme_pending_copy {
    void *destination;
    const unsigned char *source;
};
inline sme_pending_copy sme_pending[CPU_MAX_TEAM_THREADS / 64][8];
inline int sme_pending_count[CPU_MAX_TEAM_THREADS / 64] = {};

inline void park_sme_copy(void *destination, const unsigned char *source) {
    const int warp = cpu_linear / 64;
    if (sme_pending_count[warp] < 8) {
        // The template issuers are serialized with themselves (one issuer per
        // warp per batch), so the plain store is ordered by the issuer's own
        // rendezvous arrival, not by a concurrent writer.
        sme_pending[warp][sme_pending_count[warp]++] =
            sme_pending_copy{destination, source};
    }
}

inline void run_parked_sme_copies() {
    const int warp = cpu_linear / 64;
    if (cpu_linear % 64 == 0) {
        for (int index = 0; index < sme_pending_count[warp]; ++index) {
            __builtin_memcpy(sme_pending[warp][index].destination,
                             sme_pending[warp][index].source, 1024);
        }
        // The reset is ordered against the next park by the second rendezvous
        // of the wait that called here: the issuer only parks again after it
        // returns from that rendezvous.
        sme_pending_count[warp] = 0;
    }
}

// Deferred index stores.  Some generated kernels advance cross-CTA metadata
// (sequence lengths, slot mappings) at the tail of a kernel that every CTA
// reads at entry, with no barrier between: on the device that is safe only
// under fair CTA scheduling (the single writer needs a whole kernel's work to
// outrun the readers' first instructions).  Host OpenMP has no such fairness,
// so the CPU path parks those stores here instead of executing them, and the
// grid barrier publishes the parked batch at its completion point: every CTA's
// entry read happens before it reaches the barrier, and every later consumer
// runs behind it.  The stores keep device order (oldest batch first) because
// one owner writes each field.
struct deferred_index_store {
    std::atomic<void *> target{nullptr};
    std::atomic<int> kind{0}; // 0 empty, 1 int, 2 long long
    long long value;
};

inline deferred_index_store deferred_stores[64];
inline std::atomic<int> deferred_count{0};

template <class T>
inline void push_deferred_index_store(T *target, long long value) {
    int slot = deferred_count.fetch_add(1, std::memory_order_acq_rel);
    if (slot >= 64) {
        abort_launch(-5);
        return;
    }
    deferred_stores[slot].value = value;
    deferred_stores[slot].kind.store(
        std::is_same<T, int>::value ? 1 : 2, std::memory_order_release);
    deferred_stores[slot].target.store(target, std::memory_order_release);
}

inline void flush_deferred_stores() {
    const int count = deferred_count.load(std::memory_order_acquire);
    for (int slot = 0; slot < count && slot < 64; ++slot) {
        void *target = deferred_stores[slot].target.load(
            std::memory_order_acquire);
        if (target == nullptr) {
            continue;
        }
        const int kind = deferred_stores[slot].kind.load(
            std::memory_order_acquire);
        if (kind == 1) {
            *static_cast<int *>(target) =
                static_cast<int>(deferred_stores[slot].value);
        } else if (kind == 2) {
            *static_cast<long long *>(target) = deferred_stores[slot].value;
        }
        deferred_stores[slot].target.store(nullptr, std::memory_order_release);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    deferred_count.store(0, std::memory_order_release);
}

// Optional workspace snapshots at grid-barrier completion points, for
// numerically localizing which stage of a launch first diverges.  Enabled by
// FTT_SNAPSHOT_DIR: the shim publishes the workspace window once, and every
// barrier completion writes one numbered binary snapshot of it.
inline unsigned char *snapshot_base = nullptr;
inline unsigned char *snapshot_limit = nullptr;
inline unsigned char *snapshot_base2 = nullptr;
inline unsigned char *snapshot_limit2 = nullptr;
// One sequence per barrier width: full-grid and subgroup completions share a
// single counter otherwise, and the interleaving of a subgroup completion
// between two full-grid ones drifts between runs, misaligning run-to-run
// comparisons by file number.
inline std::atomic<int> snapshot_seqs[33]{};

inline bool snapshot_enabled() {
    static const bool enabled = [] {
        const char *dir = std::getenv("FTT_SNAPSHOT_DIR");
        return dir != nullptr && dir[0] != '\0';
    }();
    return enabled;
}

inline void snapshot_write(int seq, const char *suffix, int group,
                           const unsigned char *base,
                           const unsigned char *limit) {
    if (base == nullptr || limit == nullptr) {
        return;
    }
    char path[512];
    const char *dir = std::getenv("FTT_SNAPSHOT_DIR");
    std::snprintf(path, sizeof(path), "%s/snap_%03d%s_g%d.bin", dir, seq,
                  suffix, group);
    std::FILE *file = std::fopen(path, "wb");
    if (file == nullptr) {
        return;
    }
    std::fwrite(base, 1, static_cast<size_t>(limit - base), file);
    std::fclose(file);
}

inline void snapshot_workspace(int group) {
    if (!snapshot_enabled()) {
        return;
    }
    // Read the sequence number once: two loads straddle other completers'
    // increments and would interleave the _bl twin with the wrong round.
    const int seq =
        (group > 0 && group < 33)
            ? snapshot_seqs[group].fetch_add(1)
            : 0;
    const size_t workspace_bytes =
        snapshot_base && snapshot_limit
            ? static_cast<size_t>(snapshot_limit - snapshot_base)
            : 0;
    const size_t block_local_bytes =
        snapshot_base2 && snapshot_limit2
            ? static_cast<size_t>(snapshot_limit2 - snapshot_base2)
            : 0;
    std::fprintf(stderr,
                 "[fmS] snap_%03d g%d blk=%d workspace=%p/%zu block_local=%p/%zu\n",
                 seq, group, cpu_block_id, (void *)snapshot_base, workspace_bytes,
                 (void *)snapshot_base2, block_local_bytes);
    snapshot_write(seq, "", group, snapshot_base, snapshot_limit);
    snapshot_write(seq, "_bl", group, snapshot_base2, snapshot_limit2);
}

#if defined(_OPENMP)
// Rendezvous of the worker team's event list. libomp's barrier costs about
// 1.5 us on eight A720 cores, this sense-reversing flag about 0.9. Every
// generated loop is `nowait`, so it never interleaves with a libomp barrier.
inline std::atomic<int> team_arrivals{0};
inline std::atomic<unsigned> team_generation{0};

inline void team_barrier() {
    const int threads = omp_get_num_threads();
    const unsigned generation = team_generation.load(std::memory_order_acquire);
    if (team_arrivals.fetch_add(1, std::memory_order_acq_rel) + 1 == threads) {
        team_arrivals.store(0, std::memory_order_relaxed);
        team_generation.store(generation + 1, std::memory_order_release);
    } else {
        // A thread that aborted inside an event never arrives; the launch
        // status releases its peers, and `prepare_launch` resets the count.
        while (team_generation.load(std::memory_order_acquire) == generation
               && !launch_failed()) {
            cpu_pause();
        }
    }
}
#endif

inline void prepare_launch() {
    launch_status.store(0, std::memory_order_release);
#if defined(_OPENMP)
    team_arrivals.store(0, std::memory_order_relaxed);
#endif
    reset_group_exchanges<1>();
    reset_group_exchanges<2>();
    reset_group_exchanges<4>();
    reset_group_exchanges<8>();
    reset_group_exchanges<16>();
    reset_group_exchanges<32>();
    reset_group_exchanges<64>();
    for (exchange_state &state : block_state) {
        state.arrivals.store(0, std::memory_order_relaxed);
        state.waiters.store(0, std::memory_order_relaxed);
    }
    for (std::atomic<unsigned> &completion : grid_completions) {
        completion.store(0, std::memory_order_relaxed);
    }
    for (int &count : sme_pending_count) {
        count = 0;
    }
    deferred_count.store(0, std::memory_order_relaxed);
    for (deferred_index_store &store : deferred_stores) {
        store.target.store(nullptr, std::memory_order_relaxed);
        store.kind.store(0, std::memory_order_relaxed);
        store.value = 0;
    }
    for (std::atomic<int> &sequence : snapshot_seqs) {
        sequence.store(0, std::memory_order_relaxed);
    }
}

} // namespace cpu_detail
} // namespace arch
} // namespace ftt
