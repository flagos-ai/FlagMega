/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <time.h>

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace ftt::arch::cpu_detail {
// Backoff state for the spin waits below.  A team may hold thousands more
// threads than the host has cores; a bare sched_yield there is a convoy -- the
// runnable spinners reschedule each other and starve the last arrival the
// barrier is waiting for.  So the wait yields a few times and then sleeps in
// growing microsecond steps.  `spin_reset` is called when a wait completes so
// the next rendezvous starts with cheap spins again.
inline thread_local unsigned cpu_spin_rounds = 0;

inline void spin_reset() { cpu_spin_rounds = 0; }

// Forensics for divergent-barrier diagnosis: every warp/CTA primitive entry
// bumps `cpu_prim_seq`, so a thread blocked in a rendezvous can report how
// many primitives it executed.  Two groups of threads blocked with different
// sequences is the signature of a branch that splits the block's warp
// participation, which the GPU originals require to stay uniform.
inline thread_local unsigned cpu_prim_seq = 0;
inline thread_local bool cpu_stuck_reported = false;

inline void reset_thread_diagnostics() {
    cpu_prim_seq = 0;
    cpu_stuck_reported = false;
}

inline void spin_relax() {
    ++cpu_spin_rounds;
    if (cpu_spin_rounds < 8) {
#if defined(__aarch64__)
        __asm__ volatile("yield");
#else
        std::this_thread::yield();
#endif
        return;
    }
    const unsigned level = cpu_spin_rounds - 8;
    const unsigned microseconds = level < 10u ? (1u << level) : 1024u;
    std::this_thread::sleep_for(std::chrono::microseconds(microseconds));
}

inline std::chrono::steady_clock::time_point clock_now() {
    return std::chrono::steady_clock::now();
}

// Barrier-mix statistics, gated by FTT_BARRIER_STATS=1: counts and total
// wait time per rendezvous class, so a slow launch shows which primitive
// (group exchange, CTA sync, grid sync) the time disappears into.  The
// counters are relaxed atomics touched only while waiting, so the disabled
// path costs one cached load per wait.
// Tag 0 = group (warp / lane-group), 1 = cta_sync, 2 = grid_barrier.
inline std::atomic<unsigned long long> barrier_stat_counts[3]{};
inline std::atomic<unsigned long long> barrier_stat_parks[3]{};
inline std::atomic<unsigned long long> barrier_stat_wakes[3]{};
inline std::atomic<unsigned long long> barrier_stat_ns[3]{};
inline std::atomic<unsigned long long> barrier_stat_park_woken[3]{};
inline std::atomic<unsigned long long> barrier_stat_park_timeout[3]{};
inline std::atomic<unsigned long long> barrier_stat_park_eagain[3]{};
// Group-rendezvous attribution by lane-group width: index is log2(Width).
// Rounds counts completions (one per round); waits counts wait episodes.
inline std::atomic<unsigned long long> barrier_stat_w_rounds[8]{};
inline std::atomic<unsigned long long> barrier_stat_w_waits[8]{};
inline std::atomic<unsigned long long> barrier_stat_w_ns[8]{};

inline bool barrier_stats_enabled() {
    static const bool enabled = [] {
        const char *value = std::getenv("FTT_BARRIER_STATS");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    return enabled;
}

inline void barrier_stat_wait(int tag, std::chrono::steady_clock::time_point start) {
    if (!barrier_stats_enabled()) {
        return;
    }
    const unsigned long long ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start)
            .count();
    barrier_stat_ns[tag].fetch_add(ns, std::memory_order_relaxed);
    barrier_stat_counts[tag].fetch_add(1, std::memory_order_relaxed);
}

inline void barrier_stat_park(int tag) {
    if (barrier_stats_enabled()) {
        barrier_stat_parks[tag].fetch_add(1, std::memory_order_relaxed);
    }
}

inline void barrier_stat_wake(int tag) {
    if (barrier_stats_enabled()) {
        barrier_stat_wakes[tag].fetch_add(1, std::memory_order_relaxed);
    }
}

inline void barrier_stats_report() {
    if (!barrier_stats_enabled()) {
        return;
    }
    const char *names[3] = {"group", "cta", "grid"};
    for (int tag = 0; tag < 3; ++tag) {
        const unsigned long long waits = barrier_stat_counts[tag].load();
        const unsigned long long parks = barrier_stat_parks[tag].load();
        const unsigned long long wakes = barrier_stat_wakes[tag].load();
        const unsigned long long woken =
            barrier_stat_park_woken[tag].load();
        const unsigned long long timedout =
            barrier_stat_park_timeout[tag].load();
        const unsigned long long eagain =
            barrier_stat_park_eagain[tag].load();
        const unsigned long long ns = barrier_stat_ns[tag].load();
        std::fprintf(stderr,
                     "[ftt-stats] %s: waits=%llu parks=%llu (woken=%llu "
                     "timeout=%llu eagain=%llu) wakes=%llu wait_ns=%llu "
                     "(%.3fs, %.1fus/wait avg)\n",
                     names[tag], waits, parks, woken, timedout, eagain, wakes,
                     ns, ns / 1e9,
                     waits ? double(ns) / double(waits) / 1e3 : 0.0);
    }
    for (int w = 0; w < 8; ++w) {
        const unsigned long long wrounds = barrier_stat_w_rounds[w].load();
        const unsigned long long wwaits = barrier_stat_w_waits[w].load();
        if (wrounds != 0 || wwaits != 0) {
            const unsigned long long wns = barrier_stat_w_ns[w].load();
            std::fprintf(stderr,
                         "[ftt-stats] group width=%d: rounds=%llu "
                         "waits=%llu wait_ns=%llu (%.3fs, %.1fus/wait avg)\n",
                         1 << w, wrounds, wwaits, wns, wns / 1e9,
                         wwaits ? double(wns) / double(wwaits) / 1e3 : 0.0);
        }
    }
}

// Totals print once at process exit (the runtime keeps the generated .so
// loaded for the interpreter's lifetime), covering every launch.
struct BarrierStatsReporter {
    ~BarrierStatsReporter() { barrier_stats_report(); }
};
inline BarrierStatsReporter barrier_stats_reporter{};

inline double clock_seconds(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
        .count();
}

// Park-path tuning.  Rounds of a lane-group or CTA rendezvous usually
// complete within microseconds of the last arrival; under heavy thread
// oversubscription a futex park costs a full sleep/wake reschedule while the
// machine still has idle cores, so a short bounded userspace spin before the
// first park of a wait removes most of those syscalls.  One spin phase per
// wait episode: if the round did not finish within the budget, the straggler
// is scheduler-latency-bound and further spinning would burn cores.
inline int park_spin_us() {
    static const int budget = [] {
        const char *value = std::getenv("FTT_CPU_PARK_SPIN_US");
        return (value != nullptr && value[0] != '\0')
            ? std::atoi(value)
            : 0;
    }();
    return budget;
}

// The round-completing thread wakes the counter word unconditionally by
// default; with a published waiter count it can skip the syscall when every
// waiter is still running (arrived, checked, not yet parked).  The pairing
// is Dekker-style: the waiter publishes itself before its first predicate
// check and the completer checks after its ticket flip, so one side always
// observes the other and no completion can strand a parked waiter.
inline bool gate_wakes() {
    static const bool enabled = [] {
        const char *value = std::getenv("FTT_CPU_GATE_WAKE");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    return enabled;
}

inline void cpu_pause() {
#if defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}


#if defined(__linux__)
// Park the calling thread on `word` until its value leaves `expected` (or the
// 100ms timeout returns; the callers recheck their predicate in a loop, so a
// timeout is only a lost-wakeup safety net, not a correctness dependency).
inline void futex_wait_timed(void *word, unsigned expected) {
    timespec timeout{0, 100 * 1000 * 1000};
    syscall(SYS_futex, static_cast<int *>(word), 0 /*FUTEX_WAIT*/,
            static_cast<int>(expected), &timeout, nullptr, 0);
}

inline void futex_wake_all(void *word) {
    syscall(SYS_futex, static_cast<int *>(word), 1 /*FUTEX_WAKE*/, 0x7fffffff);
}
#endif

inline void park_word(void *word, unsigned expected, int tag = 0) {
    barrier_stat_park(tag);
#if defined(__linux__)
    // Timeout is only a lost-wakeup safety net (callers recheck their
    // predicate), so it is tunable: a shorter one bounds the damage of a
    // missed wake at the cost of periodic recheck syscalls.
    static const long long timeout_ms = [] {
        const char *value = std::getenv("FTT_CPU_FUTEX_TIMEOUT_MS");
        return (value != nullptr && value[0] != '\0')
            ? std::atoll(value)
            : 100;
    }();
    timespec timeout{0, timeout_ms * 1000 * 1000};
    const long rc =
        syscall(SYS_futex, static_cast<int *>(word), 0 /*FUTEX_WAIT*/,
                static_cast<int>(expected), &timeout, nullptr, 0);
    if (barrier_stats_enabled()) {
        if (rc == 0) {
            barrier_stat_park_woken[tag].fetch_add(1, std::memory_order_relaxed);
        } else if (rc == -110 /*ETIMEDOUT*/) {
            barrier_stat_park_timeout[tag].fetch_add(1, std::memory_order_relaxed);
        } else if (rc == -11 /*EAGAIN*/) {
            barrier_stat_park_eagain[tag].fetch_add(1, std::memory_order_relaxed);
        }
    }
#else
    spin_relax();
#endif
}

inline void wake_word(void *word, int tag = 0) {
    barrier_stat_wake(tag);
#if defined(__linux__)
    futex_wake_all(word);
#else
#endif
}

} // namespace ftt::arch::cpu_detail
