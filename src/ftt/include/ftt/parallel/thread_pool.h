/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "dispatch.h"

namespace ftt {
// A synchronous, non-owning interface. A backend runs the task once for
// each worker ID [0, count) and joins before returning.
class thread_pool {
  public:
    using task_type = void (*)(void *, dim_t);
    using run_type = void (*)(void *, dim_t, task_type, void *);

    constexpr thread_pool(dim_t workers = 1, run_type run = nullptr, void *state = nullptr) noexcept
        : workers_(workers), run_(run), state_(state) { detail::require(workers > 0); }
    constexpr dim_t size() const noexcept { return workers_; }

    void run(task_type task, void *argument) const {
        if (run_) {
            run_(state_, workers_, task, argument);
            return;
        }
        for (dim_t worker = 0; worker < workers_; ++worker) {
            task(argument, worker);
        }
    }
    template <class F> void run(F &&body) const {
        // Store the reference in a mutable, stack-owned callable so const
        // functors and noncopyable functors both work with the task ABI.
        auto task = [&](dim_t worker) { body(worker); };
        run([](void *arg, dim_t worker) { (*static_cast<decltype(task) *>(arg))(worker); }, &task);
    }

  private:
    dim_t workers_;
    run_type run_;
    void *state_;
};
} // namespace ftt
