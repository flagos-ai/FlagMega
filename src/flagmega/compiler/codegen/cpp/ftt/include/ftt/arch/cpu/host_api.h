// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../ftt.h"

#include <cstdio>
#include <mutex>

namespace ftt::arch {

struct launch_snapshot {
    unsigned char *base = nullptr;
    unsigned char *limit = nullptr;
};

// The entire emulated grid stays resident in one OpenMP team.
template <class Run>
int launch_grid(void **arguments, int ftt_emulated_blocks, int ftt_block_threads, unsigned int *counters,
                int counter_slots, launch_snapshot workspace, launch_snapshot block_local, const char *symbol,
                Run run) {
    if (arguments == nullptr) {
        return -1;
    }
    const int ftt_requested_threads = ftt_emulated_blocks * ftt_block_threads;
    if (ftt_requested_threads <= 0 || ftt_requested_threads > ftt::arch::CPU_MAX_TEAM_THREADS) {
        return -2;
    }
    if (counter_slots > ftt::arch::CPU_MAX_TEAM_THREADS) {
        return -2;
    }
    std::lock_guard<std::mutex> ftt_launch_guard(ftt::arch::cpu_detail::launch_mutex);
    ftt::arch::cpu_detail::prepare_launch();
    for (int index = 0; index < counter_slots; ++index) {
        counters[index] = 0;
    }
    const bool ftt_trace = ftt::arch::cpu_trace_enabled();
    const auto ftt_t0 = ftt::arch::cpu_trace_clock();
    if (ftt_trace) {
        std::fprintf(stderr, "[ftt-cpu] enter %s blocks=%d threads=%d\n", symbol, ftt_emulated_blocks,
                     ftt_block_threads);
    }
    ftt::arch::cpu_detail::snapshot_base = workspace.base;
    ftt::arch::cpu_detail::snapshot_limit = workspace.limit;
    ftt::arch::cpu_detail::snapshot_base2 = block_local.base;
    ftt::arch::cpu_detail::snapshot_limit2 = block_local.limit;
#pragma omp parallel num_threads(ftt_requested_threads)
    {
#if defined(_OPENMP)
        const int actual_threads = omp_get_num_threads();
        const int linear = omp_get_thread_num();
#else
        const int actual_threads = 1;
        const int linear = 0;
#endif
        ftt::arch::cpu_detail::validate_launch_team(ftt_requested_threads, actual_threads, linear);
#pragma omp barrier
        if (!ftt::arch::cpu_detail::launch_failed()) {
            ftt::arch::set_cpu_thread(ftt_block_threads);
            run();
        }
    }
    if (!ftt::arch::cpu_detail::launch_failed()) {
        ftt::arch::cpu_detail::flush_deferred_stores();
    }
    if (ftt_trace) {
        std::fprintf(stderr, "[ftt-cpu] %s blocks=%d threads=%d %.3fs status=%d\n", symbol, ftt_emulated_blocks,
                     ftt_block_threads, ftt::arch::cpu_trace_seconds(ftt_t0),
                     ftt::arch::cpu_detail::launch_status.load());
    }
    return ftt::arch::cpu_detail::launch_status.load();
}

template <class Run>
int launch_workers(void **arguments, int ftt_compiled_workers, const int &selected_workers,
                   const char *symbol, Run run) {
    if (arguments == nullptr) {
        return -1;
    }
    if (ftt_compiled_workers <= 0
        || ftt_compiled_workers > ftt::arch::CPU_MAX_TEAM_THREADS) {
        return -2;
    }
    std::lock_guard<std::mutex> ftt_launch_guard(ftt::arch::cpu_detail::launch_mutex);
    const int ftt_requested_workers = selected_workers;
    if (ftt_requested_workers <= 0 || ftt_requested_workers > ftt_compiled_workers) {
        return -2;
    }
    ftt::arch::cpu_detail::prepare_launch();
    const bool ftt_trace = ftt::arch::cpu_trace_enabled();
    const auto ftt_t0 = ftt::arch::cpu_trace_clock();
    if (ftt_trace) {
        std::fprintf(stderr, "[ftt-cpu-worker] enter %s workers=%d\n",
                     symbol, ftt_requested_workers);
    }
#pragma omp parallel num_threads(ftt_requested_workers)
    {
        run();
    }
    if (ftt_trace) {
        std::fprintf(stderr, "[ftt-cpu-worker] %s workers=%d %.3fs status=%d\n",
                     symbol, ftt_requested_workers, ftt::arch::cpu_trace_seconds(ftt_t0),
                     ftt::arch::cpu_detail::launch_status.load());
    }
    return ftt::arch::cpu_detail::launch_status.load();
}

} // namespace ftt::arch
