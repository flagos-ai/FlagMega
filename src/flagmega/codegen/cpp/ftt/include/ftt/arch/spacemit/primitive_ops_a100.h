#pragma once
/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <new>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#if defined(FTT_SPACEMIT_SPERT)
#include <spert.hpp>
#else
namespace spert { class Stream; class Context; }
#endif

#include "primitive_ops_affinity.h"

namespace ftt::arch {
inline constexpr int a100_workers = 8;

struct A100TeamCancelled {};

struct A100TeamWorkspace {
    struct Slot {
        void *data = nullptr;
        std::size_t bytes = 0;

        ~Slot() { ::operator delete(data, std::align_val_t{64}); }

        void reserve(std::size_t size) {
            if (size <= bytes) return;
            auto *next = ::operator new(size, std::align_val_t{64});
            ::operator delete(data, std::align_val_t{64});
            data = next;
            bytes = size;
        }
    };
    std::array<Slot, 8> slots{};

    A100TeamWorkspace() = default;
    A100TeamWorkspace(const A100TeamWorkspace &) = delete;
    A100TeamWorkspace &operator=(const A100TeamWorkspace &) = delete;
};

struct A100Team {
    spert::Stream *stream = nullptr;
    A100TeamWorkspace *workspace = nullptr;
    alignas(64) std::atomic<int> arrived{0};
    alignas(64) std::atomic<int> sense{0};
    std::atomic<bool> failed{false};

    void barrier(int &local_sense) {
        if (failed.load(std::memory_order_acquire)) throw A100TeamCancelled{};
        local_sense ^= 1;
        if (arrived.fetch_add(1, std::memory_order_acq_rel) == a100_workers - 1) {
            arrived.store(0, std::memory_order_relaxed);
            sense.store(local_sense, std::memory_order_release);
        } else {
            while (sense.load(std::memory_order_acquire) != local_sense) {
                if (failed.load(std::memory_order_acquire)) throw A100TeamCancelled{};
                a100_pause();
            }
        }
    }

    struct alignas(64) Turn {
        std::atomic<int> value{0};
    };

    // The dense ticket ring retains its reset protocol. Cluster rings remove
    // each worker from the pending mask on release, leaving an empty ring.
    auto &shared_turns() { return turns; }
    std::atomic<bool> &shared_flag() { return flag; }
    auto &shared_turns(int parity) { return copy_turns[parity]; }
    auto &shared_copy_status(int parity) { return copy_status[parity]; }

    template<class T>
    std::span<T> shared_scratch(std::size_t count, std::size_t slot = 0);

    std::array<Turn, a100_workers / 2> turns{};
    alignas(64) std::atomic<bool> flag{false};
    std::array<std::array<Turn, a100_workers / 2>, 2> copy_turns{};
    std::array<std::array<bool, a100_workers>, 2> copy_status{};
};

struct A100TeamWorker {
    A100Team *team = nullptr;
    spert::Context *ctx = nullptr;
    int id = 0;
    int workers = a100_workers;
    int local_sense = 0;
    int copy_parity = 0;

    void barrier() { team->barrier(local_sense); }

    // Functions invoked inside a collective must not themselves use collectives.
    template<class Fn>
    void run_single(Fn &&fn) {
        barrier();
        if (id == 0) fn();
        barrier();
    }

    template<class Fn>
    void run_range(std::int64_t begin, std::int64_t end, Fn &&fn) {
        const auto first = begin + id * (end - begin) / workers;
        const auto last = begin + (id + 1) * (end - begin) / workers;
        if (first < last) fn(first, last);
    }

    template<class Fn>
    void run_parallel(std::int64_t count, Fn &&fn) {
        run_range(0, count, fn);
        barrier();
    }

    void reset_shared_dispatch() {
        run_single([&] {
            for (auto &turn : team->shared_turns()) turn.value.store(0, std::memory_order_relaxed);
            team->shared_flag().store(false, std::memory_order_relaxed);
        });
    }
};

inline thread_local A100TeamWorker *g_a100_team_worker = nullptr;
inline A100TeamWorker *a100_team() { return g_a100_team_worker; }

class A100TeamScope {
public:
    explicit A100TeamScope(A100TeamWorker *worker)
        : previous_(std::exchange(g_a100_team_worker, worker)) {}
    ~A100TeamScope() { g_a100_team_worker = previous_; }

    A100TeamScope(const A100TeamScope &) = delete;
    A100TeamScope &operator=(const A100TeamScope &) = delete;

private:
    A100TeamWorker *previous_;
};

// Every worker requests the same size and slot. Slot storage remains live
// until the next collective reservation of that slot.
template<class T>
inline std::span<T> A100Team::shared_scratch(std::size_t count, std::size_t slot) {
    static_assert(std::is_trivial_v<T> && alignof(T) <= 64);
    auto &buffer = workspace->slots.at(slot);
    if (count > SIZE_MAX / sizeof(T)) throw std::bad_array_new_length{};
    a100_team()->run_single([&] { buffer.reserve(count * sizeof(T)); });
    return {static_cast<T *>(buffer.data), count};
}

inline bool a100_team_enabled() {
#if defined(FTT_SPACEMIT_SPERT)
    const char *value = std::getenv("FLAGMEGA_K3_A100_TEAM");
    return value && value[0] == '1' && value[1] == '\0';
#else
    return false;
#endif
}

template<class Fn>
inline void a100_single(Fn &&fn) {
    if (auto *worker = a100_team()) worker->run_single(fn);
    else fn();
}

inline ThreadPool &thread_pool() {
    if (auto *pool = ThreadPool::bound()) return *static_cast<ThreadPool *>(pool);
    static ThreadPool pool;
    return pool;
}

template <class Task>
inline void parallel_for_16(std::int64_t begin, std::int64_t end, Task &&task, std::int64_t min_grain = 2) {
    if (end <= begin) return;
    if (auto *worker = a100_team()) {
        if (end - begin == 1) {
            worker->run_single([&] { task(begin); });
        } else {
            worker->run_range(begin, end, [&](auto first, auto last) {
                for (auto i = first; i < last; ++i) task(i);
            });
            worker->barrier();
        }
        return;
    }
    thread_pool().run(begin, end, task, ThreadPool::Policy::all, min_grain);
}

template <class Task>
inline void parallel_for_x100(std::int64_t begin, std::int64_t end, Task &&task) {
    if (a100_team()) return parallel_for_16(begin, end, task);
    thread_pool().run(begin, end, task, ThreadPool::Policy::secondary, 2);
}

#if defined(FTT_SPACEMIT_SPERT)
inline int a100_core_index(spert::Context *ctx) {
#if defined(__linux__) && defined(__riscv)
    (void)ctx;
    return sched_getcpu() - 8;
#else
    return ctx->program_id();
#endif
}

inline std::atomic<spert::Stream *> shared_a100_stream{nullptr};

inline spert::Stream *a100_stream() {
    if (auto *worker = a100_team()) return worker->team->stream;
    static const auto backend = spert::backend("spacemit-k3");
    static const auto info = spert::backend_info(backend);
    if (info.core_arch_id != 0xa064 || info.vlen != 128 || info.num_cores != a100_workers) return nullptr;
    static spert::Stream stream(backend);
    static auto *const valid_stream = [] {
        auto *value = stream.valid() ? &stream : nullptr;
        shared_a100_stream.store(value, std::memory_order_release);
        return value;
    }();
    return valid_stream;
}

// A resident launch holds one scheduler tile per A100 core. Per-dispatch
// completion lives here because libspert's Future tracks the entire launch.
class ResidentA100 {
public:
    struct Completion {
        ResidentA100 *pool = nullptr;
        mutable std::unique_lock<std::mutex> submission;
        std::uint64_t generation = 0;
        mutable spert::Status status = spert::Status::InvalidArg;
        mutable A100TeamWorker *team_worker = nullptr;
        mutable spert::Future future;

        bool valid() const { return pool || team_worker || future.valid() || status != spert::Status::InvalidArg; }

        spert::Status sync() const {
            if (auto *worker = std::exchange(team_worker, nullptr)) worker->barrier();
            if (future.valid()) {
                status = future.sync();
                future = {};
                if (submission.owns_lock()) submission.unlock();
                return status;
            }
            if (!pool) return status;
            if (!submission.owns_lock()) return status;
            for (const auto &worker : pool->workers_) {
                while (worker.done.load(std::memory_order_acquire) != generation) pause();
                if (worker.error) status = spert::Status::Failed;
            }
            pool->ticket_.store(generation | idle, std::memory_order_release);
            submission.unlock();
            return status;
        }

        Completion() = default;
        Completion(ResidentA100 *pool, std::unique_lock<std::mutex> submission, std::uint64_t generation)
            : pool(pool), submission(std::move(submission)), generation(generation), status(spert::Status::Ok) {}
        explicit Completion(A100TeamWorker *worker) : status(spert::Status::Ok), team_worker(worker) {}
        Completion(spert::Future future, std::unique_lock<std::mutex> submission)
            : submission(std::move(submission)), future(std::move(future)) {}
        Completion(Completion &&other) noexcept
            : pool(std::exchange(other.pool, nullptr)), submission(std::move(other.submission)),
              generation(std::exchange(other.generation, 0)),
              status(std::exchange(other.status, spert::Status::InvalidArg)),
              team_worker(std::exchange(other.team_worker, nullptr)), future(std::move(other.future)) {}
        ~Completion() {
            // A callback throwing before its explicit sync must be able to
            // reach the team scope's cancellation handler without waiting.
            if (team_worker && std::uncaught_exceptions()) return;
            try {
                if (team_worker || future.valid() || (pool && submission.owns_lock())) (void)sync();
            } catch (const A100TeamCancelled &) {}
        }
    };

    ~ResidentA100() { retire(); }

    void retire() { (void)quiesce(); }

    std::unique_lock<std::mutex> quiesce() {
        std::unique_lock lock(submit_);
        stop();
        return lock;
    }

    Completion launch(spert::Stream &stream, std::int64_t begin, std::int64_t end,
                      const void *task, void (*invoke)(const void *, std::int64_t, std::int64_t, spert::Context *)) {
        if (g_is_a100_worker) return {};
        std::unique_lock lock(submit_);
        auto expected = ticket_.load(std::memory_order_acquire);
        begin_ = begin;
        end_ = end;
        task_ = task;
        invoke_ = invoke;
        const auto generation = (++sequence_) << 1;
        // Only worker zero can retire an idle burst. The CAS decides whether
        // it retires or sees this dispatch. No worker can exit mid-dispatch.
        if (expected == stopped ||
            !ticket_.compare_exchange_strong(expected, generation, std::memory_order_release)) {
            stop();
            ready_.store(0, std::memory_order_relaxed);
            // Startup can overlap worker scheduling. Only start the idle
            // retirement timer after the first dispatch has completed.
            ticket_.store(starting, std::memory_order_relaxed);
            future_ = stream.launch(spert::Grid{a100_workers}, [this](spert::Context *ctx) { worker(ctx); });
            if (!future_.valid()) {
                ticket_.store(stopped, std::memory_order_relaxed);
                return {};
            }
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
            unsigned spins = 0;
            while (ready_.load(std::memory_order_acquire) != a100_workers) {
                pause();
                if (++spins % 8192 == 0 &&
                    (future_.sync(1) != spert::Status::Timeout || std::chrono::steady_clock::now() >= deadline)) {
                    stop();
                    return {};
                }
            }
            expected = starting;
            if (!ticket_.compare_exchange_strong(expected, generation, std::memory_order_release)) {
                stop();
                return {};
            }
        }
        return {this, std::move(lock), generation};
    }

private:
    static constexpr std::uint64_t stopped = 0, idle = 1, starting = UINT64_MAX;

    static void pause() { a100_pause(); }

    void stop() {
        ticket_.store(stopped, std::memory_order_release);
        if (future_.valid()) (void)future_.sync();
        future_ = {};
    }

    void worker(spert::Context *ctx) {
        const auto id = ctx->program_id();
        auto &worker = workers_[id];
        struct WorkerScope {
            bool previous_worker = g_is_a100_worker;
            int previous_core = g_a100_core_idx;
            ~WorkerScope() {
                g_is_a100_worker = previous_worker;
                g_a100_core_idx = previous_core;
            }
        } scope;
        g_is_a100_worker = true;
        g_a100_core_idx = a100_core_index(ctx);
        std::uint64_t seen = 0, idle_ticket = 0;
        std::chrono::steady_clock::time_point deadline;
        unsigned spins = 0;
        ready_.fetch_add(1, std::memory_order_release);
        for (;;) {
            auto ticket = ticket_.load(std::memory_order_acquire);
            if (ticket == stopped) return;
            if (ticket == starting) {
                pause();
                continue;
            }
            if (!(ticket & idle) && ticket != seen) {
                seen = ticket;
                const auto first = begin_ + id * (end_ - begin_) / a100_workers;
                const auto last = begin_ + (id + 1) * (end_ - begin_) / a100_workers;
                worker.error = false;
                try {
                    if (first < last) invoke_(task_, first, last, ctx);
                } catch (...) {
                    worker.error = true;
                }
                worker.done.store(ticket, std::memory_order_release);
            } else if (id == 0 && (ticket & idle) && ++spins == 256) {
                spins = 0;
                const auto now = std::chrono::steady_clock::now();
                if (ticket != idle_ticket) {
                    idle_ticket = ticket;
                    deadline = now + std::chrono::milliseconds(10);
                } else if (now >= deadline &&
                           ticket_.compare_exchange_strong(ticket, stopped, std::memory_order_acq_rel)) {
                    return;
                }
            } else {
                pause();
            }
        }
    }

    struct alignas(64) Worker {
        std::atomic<std::uint64_t> done{0};
        bool error = false;
    };

    alignas(64) std::atomic<std::uint64_t> ticket_{stopped};
    alignas(64) std::array<Worker, a100_workers> workers_{};
    std::atomic<int> ready_{0};
    std::mutex submit_;
    spert::Future future_;
    std::uint64_t sequence_ = 0;
    std::int64_t begin_ = 0, end_ = 0;
    const void *task_ = nullptr;
    void (*invoke_)(const void *, std::int64_t, std::int64_t, spert::Context *) = nullptr;
};

inline ResidentA100 &resident_a100() {
    static ResidentA100 pool;
    return pool;
}

template <class Task>
inline auto launch_a100(spert::Stream &stream, std::int64_t begin, std::int64_t end, Task task) {
    if (auto *worker = a100_team()) {
        worker->run_range(begin, end, [&](auto first, auto last) { task(first, last, worker->ctx); });
        return ResidentA100::Completion(worker);
    }
    if (g_is_a100_worker) return ResidentA100::Completion{};
    std::unique_lock<std::mutex> submission;
    if (&stream == shared_a100_stream.load(std::memory_order_acquire))
        submission = resident_a100().quiesce();
    auto future = stream.launch(spert::Grid{a100_workers}, [=](spert::Context *ctx) {
        const auto id = ctx->program_id();
        const auto first = begin + id * (end - begin) / a100_workers;
        const auto last = begin + (id + 1) * (end - begin) / a100_workers;
        if (first < last) task(first, last, ctx);
    });
    return ResidentA100::Completion(std::move(future), std::move(submission));
}

struct ResidentDispatch {};
inline constexpr ResidentDispatch resident_dispatch;

// The caller keeps its named closure alive until sync or handle destruction.
template <class Task>
inline auto launch_a100(spert::Stream &stream, std::int64_t begin, std::int64_t end, Task &task,
                        ResidentDispatch) {
    if (auto *worker = a100_team()) {
        worker->run_range(begin, end, [&](auto first, auto last) { task(first, last, worker->ctx); });
        return ResidentA100::Completion(worker);
    }
    if (&stream != shared_a100_stream.load(std::memory_order_acquire)) return ResidentA100::Completion{};
    return resident_a100().launch(stream, begin, end, &task,
        [](const void *opaque, std::int64_t first, std::int64_t last, spert::Context *ctx) {
            (*static_cast<const Task *>(opaque))(first, last, ctx);
        });
}

template<class Body>
inline bool run_in_a100_team(spert::Stream *stream, Body &&body) {
    if (!a100_team_enabled() || !stream || ThreadPool::in_dispatch()) return false;

    thread_local A100TeamWorkspace workspace;
    A100Team team;
    team.stream = stream;
    team.workspace = &workspace;
    std::array<std::exception_ptr, a100_workers> errors{};
    auto *pool = ThreadPool::bound();
    const auto dispatch = [&](std::int64_t, std::int64_t, spert::Context *ctx) {
        A100TeamWorker worker{&team, ctx, static_cast<int>(ctx->program_id())};
        A100TeamScope scope(&worker);
        ThreadPoolScope pool_scope(pool);
        try {
            body();
            worker.barrier();
        } catch (...) {
            // Cancellation at a barrier follows publication of the original error.
            if (!team.failed.load(std::memory_order_acquire)) {
                errors[worker.id] = std::current_exception();
                team.failed.store(true, std::memory_order_release);
            }
        }
    };
    auto work = launch_a100(*stream, 0, a100_workers, dispatch, resident_dispatch);
    if (!work.valid()) return false;
    const auto status = work.sync();
    for (const auto &error : errors) if (error) std::rethrow_exception(error);
    if (status != spert::Status::Ok) throw std::runtime_error("K3 A100 decode team failed");
    return true;
}

#endif

} // namespace ftt::arch
