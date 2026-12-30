// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ftt/compiler_defs.h>
#include <ftt/phase_profile.h>

#include <chrono>
#include <cstdio>
#if defined(__linux__)
#include <sched.h>
#endif

namespace ftt::kernels {

// Keep the decode phase series and worker traces at the same measurement
// boundaries as the team's barriers.
class moe_decode_profile {
    using clock = std::chrono::steady_clock;
    static constexpr const char *names[] = {"A_router", "B_topk", "C_gate_up", "D_down", "D_merge"};
    static constexpr int max_workers = 32;
    double seconds_[5]{};
    phase_profile::Series series_;
    double wall_[max_workers][5]{};
    double busy_[max_workers][5]{};
    int launches_[max_workers]{};

  public:
    explicit moe_decode_profile(const char *symbol) : series_{symbol, names, seconds_, 5, nullptr} {
        phase_profile::register_series(&series_);
    }

    class worker {
        moe_decode_profile &profile_;
        long long thread_;
        bool enabled_;
        clock::time_point last_;

      public:
        worker(moe_decode_profile &profile, long long thread)
            : profile_(profile), thread_(thread), enabled_(phase_profile::enabled()),
              last_(enabled_ ? clock::now() : clock::time_point{}) {}

        void busy(int phase) {
            if (enabled_ && thread_ < max_workers)
                profile_.busy_[thread_][phase] += std::chrono::duration<double>(clock::now() - last_).count();
        }

        void mark(int phase) {
            if (!enabled_) return;
            const auto now = clock::now();
            const double delta = std::chrono::duration<double>(now - last_).count();
            if (thread_ == 0) profile_.seconds_[phase] += delta;
            if (thread_ < max_workers) profile_.wall_[thread_][phase] += delta;
            last_ = now;
        }

        void finish() {
            static const int trace_launches = [] {
                const char *value = std::getenv("FTT_MOE_WORKER_TRACE");
                return value ? std::atoi(value) : 0;
            }();
            if (!enabled_ || trace_launches <= 0 || thread_ >= max_workers) return;
            int &launch = profile_.launches_[thread_];
            const auto &wall = profile_.wall_[thread_];
            const auto &busy = profile_.busy_[thread_];
#if defined(__linux__)
            const int cpu = sched_getcpu();
#else
            const int cpu = -1;
#endif
            std::fprintf(stderr,
                         "[ftt-moe-w] %s launch=%d w=%lld cpu=%d A=%.3f B=%.3f C=%.3f D=%.3f M=%.3f "
                         "busyA=%.3f busyB=%.3f busyC=%.3f busyD=%.3f busyM=%.3f\n",
                         profile_.series_.symbol, launch, thread_, cpu, wall[0] * 1e3, wall[1] * 1e3, wall[2] * 1e3,
                         wall[3] * 1e3, wall[4] * 1e3, busy[0] * 1e3, busy[1] * 1e3, busy[2] * 1e3, busy[3] * 1e3,
                         busy[4] * 1e3);
            for (int phase = 0; phase < 5; ++phase) {
                profile_.wall_[thread_][phase] = 0.0;
                profile_.busy_[thread_][phase] = 0.0;
            }
            ++launch;
        }
    };

    worker start(long long thread) { return worker(*this, thread); }
};

} // namespace ftt::kernels
