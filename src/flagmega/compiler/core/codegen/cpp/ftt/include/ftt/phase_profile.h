// Phase-level wall-clock attribution for CPU kernels.  A kernel registers one
// Series per symbol; the entrypoint's profile dump walks the registry and
// prints each bucket.  Buckets are accumulated by worker 0 between marks that
// follow the kernel's team barriers, so each bucket is thread-0 wall time and
// includes the barrier wait.
#ifndef FTT_PHASE_PROFILE_H
#define FTT_PHASE_PROFILE_H

#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace ftt::phase_profile {

struct Series {
    const char *symbol;
    const char *const *phase_names;
    double *seconds;
    int phase_count;
    Series *next;
};

inline std::atomic<Series *> registry_head{nullptr};

// Lock-free prepend: kernels' first calls may overlap (adjacent events without
// a barrier run concurrently).
inline void register_series(Series *series) {
    Series *head = registry_head.load(std::memory_order_relaxed);
    do {
        series->next = head;
    } while (!registry_head.compare_exchange_weak(head, series, std::memory_order_release,
                                                  std::memory_order_relaxed));
}

inline bool enabled() {
    static const bool value = [] {
        const char *flag = std::getenv("FTT_CPU_SITE_PROFILE");
        return flag != nullptr && flag[0] != '\0' && flag[0] != '0';
    }();
    return value;
}

inline void dump(bool enabled, int count, const char *const *ftt_site_names, const double *ftt_site_seconds) {
    if (!enabled) {
        std::fprintf(stderr, "[ftt-site] profiling disabled (set FTT_CPU_SITE_PROFILE=1)\n");
        return;
    }
    double total = 0.0;
    for (int ftt_site = 0; ftt_site < count; ++ftt_site) {
        total += ftt_site_seconds[ftt_site];
    }
    for (int ftt_site = 0; ftt_site < count; ++ftt_site) {
        if (ftt_site_seconds[ftt_site] <= 0.0) {
            continue;
        }
        std::fprintf(stderr, "[ftt-site] %8.1f ms (%5.1f%%)  %s\n",
                     ftt_site_seconds[ftt_site] * 1e3,
                     ftt_site_seconds[ftt_site] / (total > 0.0 ? total : 1.0) * 100.0,
                     ftt_site_names[ftt_site]);
    }
    std::fprintf(stderr, "[ftt-site] total %8.1f ms\n", total * 1e3);
    for (const ftt::phase_profile::Series *ftt_phase_series =
             ftt::phase_profile::registry_head.load(std::memory_order_acquire);
         ftt_phase_series != nullptr; ftt_phase_series = ftt_phase_series->next) {
        double ftt_phase_total = 0.0;
        for (int ftt_phase = 0; ftt_phase < ftt_phase_series->phase_count; ++ftt_phase) {
            ftt_phase_total += ftt_phase_series->seconds[ftt_phase];
        }
        std::fprintf(stderr, "[ftt-phase] %8.1f ms  %s", ftt_phase_total * 1e3, ftt_phase_series->symbol);
        for (int ftt_phase = 0; ftt_phase < ftt_phase_series->phase_count; ++ftt_phase) {
            std::fprintf(stderr, "  %s %.1f", ftt_phase_series->phase_names[ftt_phase],
                         ftt_phase_series->seconds[ftt_phase] * 1e3);
        }
        std::fprintf(stderr, "\n");
    }
}

}  // namespace ftt::phase_profile

#endif
