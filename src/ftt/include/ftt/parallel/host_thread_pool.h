/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <exception>
#include <thread>
#include <utility>

namespace ftt::parallel {
// Hosted synchronous worker pool. Platform supplies topology, pinning and the
// pause operation. Each invocation joins before its stack-owned job expires.
template <class Platform, int Capacity> class host_thread_pool {
public:
    using Index = std::int64_t;
    enum class Policy { all, dynamic, secondary };

    class binding {
    public:
        explicit binding(host_thread_pool *pool) : previous_(bound_) {
            if (pool) bound_ = pool;
        }
        ~binding() { bound_ = previous_; }
        binding(const binding &) = delete;
        binding &operator=(const binding &) = delete;

    private:
        host_thread_pool *previous_;
    };

    host_thread_pool() {
        try {
            if (platform_.count > 1) {
                for (int i = 1; i < platform_.count; ++i) {
                    workers_[i] = std::thread([this, i] { worker(i); });
                    platform_.pin_worker(workers_[i], i);
                }
                platform_.pin_caller();
            }
        } catch (...) {
            stop();
            throw;
        }
    }

    ~host_thread_pool() { stop(); }

    static host_thread_pool *bound() { return bound_; }
    static bool in_dispatch() { return in_worker_ || Platform::in_external_dispatch(); }
    int secondary_workers() const { return platform_.count - platform_.primary_count; }

    template<class Task>
    void run(Index begin, Index end, Task &&task, Policy policy, Index min_grain) {
        const Index size = end - begin;
        if (size <= 0) return;
        if (size < min_grain || size == 1 || platform_.count == 1 || in_dispatch() ||
            (policy == Policy::secondary && !secondary_workers())) {
            for (Index i = begin; i < end; ++i) task(i);
            return;
        }
        platform_.pin_caller();
        unsigned spins = 0;
        while (submit_.test_and_set(std::memory_order_acquire)) relax(spins);
        const int first = policy == Policy::secondary ? platform_.primary_count : 0;
        const int active = first + std::min<Index>(size, platform_.count - first);
        unsigned mask = 0;
        const bool mixed = first < platform_.primary_count && active > platform_.primary_count;
        const double total = mixed ? platform_.primary_count - first + (active - platform_.primary_count) * platform_.secondary_weight : active - first;
        double prefix = 0;
        Index start = begin;
        for (int i = first; i < active; ++i) {
            mask |= 1u << i;
            prefix += i < platform_.primary_count ? 1.0 : platform_.secondary_weight;
            const Index limit = i + 1 == active ? end : begin + (mixed
                ? Index(size * (prefix / total)) : size * (i - first + 1) / (active - first));
            ranges_[i] = {start, limit};
            start = limit;
            errors_[i] = {};
        }
        next_.store(begin, std::memory_order_relaxed);
        end_ = end;
        dynamic_ = policy == Policy::dynamic;
        auto dispatch = [this, &task](int id) { consume(id, task); };
        context_ = &dispatch;
        invoke_ = [](void *context, int id) { (*static_cast<decltype(dispatch) *>(context))(id); };
        const bool caller_participates = first == 0;
        pending_.store(active - first - caller_participates, std::memory_order_relaxed);
        generation_ += std::uint64_t{1} << Capacity;
        ticket_.store(generation_ | mask, std::memory_order_release);
        if (caller_participates) {
            try {
                dispatch(0);
            } catch (...) {
                errors_[0] = std::current_exception();
            }
        }
        spins = 0;
        while (pending_.load(std::memory_order_acquire)) relax(spins);
        std::exception_ptr error;
        for (int i = first; i < active && !error; ++i) error = errors_[i];
        submit_.clear(std::memory_order_release);
        if (error) std::rethrow_exception(error);
    }

private:
    static void relax(unsigned &spins) {
        if (++spins >= 32768) {
            std::this_thread::yield();
            spins = 0;
        } else {
            Platform::pause();
        }
    }

    void stop() {
        ticket_.store(stop_ticket, std::memory_order_release);
        for (auto &thread : workers_) if (thread.joinable()) thread.join();
    }

    template<class Task>
    void consume(int id, Task &task) {
        binding scope(this);
        struct WorkerScope {
            bool previous;
            ~WorkerScope() { in_worker_ = previous; }
        } worker{in_worker_};
        in_worker_ = true;
        if (dynamic_) {
            for (;;) {
                const auto i = next_.fetch_add(1, std::memory_order_relaxed);
                if (i >= end_) break;
                task(i);
            }
        } else {
            const auto [begin, end] = ranges_[id];
            for (Index i = begin; i < end; ++i) task(i);
        }
    }

    void worker(int id) {
        in_worker_ = true;
        std::uint64_t seen = 0;
        unsigned spins = 0;
        for (;;) {
            const auto ticket = ticket_.load(std::memory_order_acquire);
            if (ticket == seen) {
                relax(spins);
                continue;
            }
            if (ticket == stop_ticket) return;
            seen = ticket;
            spins = 0;
            if (!(ticket & (1u << id))) continue;
            try {
                invoke_(context_, id);
            } catch (...) {
                errors_[id] = std::current_exception();
            }
            pending_.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    static_assert(Capacity > 0 && Capacity <= 32);
    static inline thread_local host_thread_pool *bound_ = nullptr;
    static constexpr std::uint64_t stop_ticket = UINT64_MAX;
    static inline thread_local bool in_worker_ = false;
    alignas(64) std::atomic<std::uint64_t> ticket_{0};
    alignas(64) std::atomic<int> pending_{0};
    alignas(64) std::atomic<Index> next_{0};
    std::atomic_flag submit_ = ATOMIC_FLAG_INIT;
    std::array<std::thread, Capacity> workers_{};
    std::array<std::pair<Index, Index>, Capacity> ranges_{};
    std::array<std::exception_ptr, Capacity> errors_{};
    void (*invoke_)(void *, int) = nullptr;
    void *context_ = nullptr;
    std::uint64_t generation_ = 0;
    Index end_ = 0;
    Platform platform_{};
    bool dynamic_ = false;
};

} // namespace ftt::parallel
