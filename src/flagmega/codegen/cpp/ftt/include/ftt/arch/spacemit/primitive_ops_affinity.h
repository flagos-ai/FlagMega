/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../../parallel/host_thread_pool.h"

#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <system_error>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace ftt::arch {
inline thread_local int g_a100_core_idx = -1;
inline thread_local bool g_is_a100_worker = false;

inline void a100_pause() noexcept {
#if defined(__riscv) || defined(__x86_64__)
    asm volatile("pause");
#elif defined(__aarch64__)
    asm volatile("yield");
#endif
}

inline double k3_x100_weight() {
    static const double value = [] {
        const char *weight = std::getenv("FLAGMEGA_K3_X100_WEIGHT");
        const double parsed = weight ? std::strtod(weight, nullptr) : 1.15;
        return std::isfinite(parsed) && parsed > 0 ? std::clamp(parsed, 0.01, 100.0) : 1.15;
    }();
    return value;
}

inline double k3_decode_share(const char *name, double fallback) {
    const char *setting = std::getenv(name);
    if (!setting) return fallback;
    char *end = nullptr;
    const double value = std::strtod(setting, &end);
    return end != setting && *end == '\0' && std::isfinite(value) && value >= 0 && value <= .5
        ? value : fallback;
}

#if defined(__linux__) && defined(__riscv)
struct CallerAffinity {
    cpu_set_t original{};
    int cpu = -1;

    cpu_set_t allowed() const {
        cpu_set_t mask;
        const int error = pthread_getaffinity_np(pthread_self(), sizeof(mask), &mask);
        if (error) throw std::system_error(error, std::generic_category(), "read K3 CPU affinity");
        if (cpu >= 0 && CPU_COUNT(&mask) == 1 && CPU_ISSET(cpu, &mask)) return original;
        return mask;
    }

    void pin(int target) {
        if (cpu == target) return;
        const auto mask = allowed();
        if (!CPU_ISSET(target, &mask)) return;
        cpu_set_t single;
        CPU_ZERO(&single);
        CPU_SET(target, &single);
        const int error = pthread_setaffinity_np(pthread_self(), sizeof(single), &single);
        if (error) throw std::system_error(error, std::generic_category(), "pin K3 caller");
        original = mask;
        cpu = target;
    }
};
inline thread_local CallerAffinity caller_affinity;
#endif

struct K3HostWorkers {
    static constexpr int capacity = 16;
    int count;
    int primary_count;
    double secondary_weight = k3_x100_weight();

    K3HostWorkers() {
        const char *configured = std::getenv("FLAGMEGA_K3_THREADS");
#if defined(__linux__) && defined(__riscv)
        const auto allowed = caller_affinity.allowed();
        int available = 0;
        // Reserve A100 workers for libspert. Use other permitted CPUs when the
        // caller's affinity contains no X100 cores.
        for (int cpu = 0; cpu < 8; ++cpu) {
            if (CPU_ISSET(cpu, &allowed)) cpus_[available++] = cpu;
        }
        if (!available) {
            for (int cpu = 8; cpu < CPU_SETSIZE && available < capacity; ++cpu) {
                if (CPU_ISSET(cpu, &allowed)) cpus_[available++] = cpu;
            }
        }
        if (!available) throw std::runtime_error("no permitted CPUs for K3 thread pool");
        count = configured ? std::clamp(std::atoi(configured), 1, available) : available;
        primary_count = 0;
#else
        const unsigned available = std::thread::hardware_concurrency();
        count = configured ? std::clamp(std::atoi(configured), 1, capacity)
                           : static_cast<int>(std::clamp(available, 1u, unsigned(capacity)));
        primary_count = std::min(count, 8);
#endif
    }

    void pin_worker(std::thread &worker, int id) const {
#if defined(__linux__) && defined(__riscv)
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(cpus_[id], &mask);
        const int error = pthread_setaffinity_np(worker.native_handle(), sizeof(mask), &mask);
        if (error) throw std::system_error(error, std::generic_category(), "pin K3 worker");
#else
        (void)worker;
        (void)id;
#endif
    }

    void pin_caller() const {
#if defined(__linux__) && defined(__riscv)
        caller_affinity.pin(cpus_[0]);
#endif
    }

    static bool in_external_dispatch() { return g_is_a100_worker; }
    static void pause() { a100_pause(); }

private:
#if defined(__linux__) && defined(__riscv)
    std::array<int, capacity> cpus_{};
#endif
};

using HostWorkers = parallel::host_thread_pool<K3HostWorkers, K3HostWorkers::capacity>;
class ThreadPool : public HostWorkers {
public:
    static bool on_a100_worker() { return g_is_a100_worker; }
    int x100_workers() const { return secondary_workers(); }
};
using ThreadPoolScope = HostWorkers::binding;

} // namespace ftt::arch
