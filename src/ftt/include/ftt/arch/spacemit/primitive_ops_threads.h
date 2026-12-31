/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "primitive_ops_a100.h"

namespace ftt::arch {
// The optional second argument is per-A100 scratch, valid only for this task.
template <class Task>
inline void parallel_for_all_16(std::int64_t count, Task &&task) {
    const auto invoke = [&](std::int64_t index, std::span<float> scratch = {}) {
        if constexpr (std::is_invocable_v<Task &, std::int64_t, std::span<float>>) task(index, scratch);
        else task(index);
    };
#if defined(FTT_SPACEMIT_SPERT)
    if (auto *worker = a100_team()) {
        const auto shared = worker->ctx->shared_buffer();
        const auto scratch = shared.data
            ? std::span(static_cast<float *>(shared.data), shared.size / sizeof(float)) : std::span<float>{};
        worker->run_parallel(count, [&](auto begin, auto end) {
            for (auto i = begin; i < end; ++i) invoke(i, scratch);
        });
        return;
    }
    if (count >= a100_workers && !ThreadPool::in_dispatch()) {
        if (auto *stream = a100_stream()) {
            const int host_workers = thread_pool().x100_workers();
            const double a100_share = a100_workers / (a100_workers + host_workers * k3_x100_weight());
            const auto split = host_workers == a100_workers && count == 2 * (a100_workers + host_workers)
                ? count / 2 : std::clamp<std::int64_t>(std::llround(count * a100_share), 1, count);
            std::array<std::exception_ptr, a100_workers> errors{};
            const auto dispatch = [&](auto first, auto last, spert::Context *ctx) {
                try {
                    const auto shared = ctx->shared_buffer();
                    const auto scratch = shared.data
                        ? std::span(static_cast<float *>(shared.data), shared.size / sizeof(float)) : std::span<float>{};
                    for (auto i = first; i < last; ++i) invoke(i, scratch);
                } catch (...) {
                    errors[ctx->program_id()] = std::current_exception();
                }
            };
            auto work = launch_a100(*stream, 0, split, dispatch, resident_dispatch);
            if (!work.valid()) {
                parallel_for_16(0, count, [&](auto i) { invoke(i); });
                return;
            }
            std::exception_ptr host_error;
            try {
                parallel_for_x100(split, count, [&](auto i) { invoke(i); });
            } catch (...) {
                host_error = std::current_exception();
            }
            if (work.sync() != spert::Status::Ok) throw std::runtime_error("K3 hybrid dispatch failed");
            if (host_error) std::rethrow_exception(host_error);
            for (const auto &error : errors) if (error) std::rethrow_exception(error);
            return;
        }
    }
#endif
    parallel_for_16(0, count, [&](auto i) { invoke(i); });
}

template <class Task>
inline bool parallel_for_a100(std::int64_t begin, std::int64_t end, Task &&task) {
    if (end <= begin) return true;
#if defined(FTT_SPACEMIT_SPERT)
    if (auto *worker = a100_team()) {
        const auto dispatch = [&](auto first, auto last, spert::Context *) {
            for (auto i = first; i < last; ++i) {
                if constexpr (std::is_invocable_v<Task &, std::int64_t, int>) task(i, g_a100_core_idx);
                else task(i);
            }
        };
        auto work = launch_a100(*worker->team->stream, begin, end, dispatch, resident_dispatch);
        return work.sync() == spert::Status::Ok;
    }
    if (ThreadPool::in_dispatch()) return false;
    if (auto *stream = a100_stream()) {
        const auto dispatch = [&](std::int64_t first, std::int64_t last, spert::Context *ctx) {
            const int core = g_a100_core_idx >= 0 && g_a100_core_idx < a100_workers
                ? g_a100_core_idx : a100_core_index(ctx);
            if (core < 0 || core >= a100_workers) throw std::runtime_error("unexpected K3 A100 worker");
            g_a100_core_idx = core;
            g_is_a100_worker = true;
            for (auto i = first; i < last; ++i) {
                if constexpr (std::is_invocable_v<Task &, std::int64_t, int>) task(i, g_a100_core_idx);
                else task(i);
            }
        };
        auto work = launch_a100(*stream, begin, end, dispatch, resident_dispatch);
        if (!work.valid()) return false;
        if (work.sync() != spert::Status::Ok) throw std::runtime_error("K3 A100 dispatch failed");
        return true;
    }
#endif
    return false;
}

template <class Task>
inline void parallel_for_dynamic(std::int64_t total_tasks, Task &&task) {
    if (a100_team()) return parallel_for_16(0, total_tasks, task);
    thread_pool().run(0, total_tasks, task, ThreadPool::Policy::dynamic, 2);
}

template <class Task>
inline void parallel_for(std::int64_t count, Task &&task) {
    parallel_for_16(0, count, task);
}

template <class Task>
inline void parallel_for(std::int64_t begin, std::int64_t end, Task &&task) {
    parallel_for_16(begin, end, task);
}
}
