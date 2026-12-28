/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../std_containers.h"
#include "context.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <thread>
#include <type_traits>

namespace ftt::parallel {
namespace host_dispatch {
using index = std::int64_t;
using job = void (*)(void *, index, span<float>);
using range_job = void (*)(void *, index, index);
using task = void (*)(void *);
enum class workers { host, accelerator, combined, dynamic };

// Adapters own the worker implementation and temporary storage. Dispatch is
// synchronous, so callbacks may refer to data on the calling frame.
struct collective {
    void (*single)(task, void *);
    void (*range)(index, range_job, void *);
    void *(*scratch)(std::size_t, std::size_t);

    template<class Fn> void run_single(Fn fn) const {
        single([](void *p) { (*static_cast<Fn *>(p))(); }, &fn);
    }
    template<class Fn> void run_parallel(index count, Fn fn) const {
        range(count, [](void *p, index lo, index hi) { (*static_cast<Fn *>(p))(lo, hi); }, &fn);
    }
    template<class T> span<T> shared_scratch(std::size_t count, std::size_t slot = 0) const {
        static_assert(alignof(T) <= 64 && std::is_trivial_v<T>);
        ftt::detail::require(count <= SIZE_MAX / sizeof(T));
        return {static_cast<T *>(scratch(count * sizeof(T), slot)), count};
    }
};

struct policy {
    bool (*dispatch)(workers, index, index, job, void *);
    const collective *(*team)();
    bool (*in_dispatch)();
    bool (*on_accelerator)();
    int (*host_workers)();
    bool (*panel_q4)(const void *, const void *, index, float *);
    bool (*panel_q8)(const void *, const void *, index, float *);
    bool (*panel_f16)(const void *, const float *, int, int, float *, float);
    void (*sigmoid)(bool, const float *, float *, index, const float *);
    index (*argmax)(const float *, index);
    bool (*score_f16)(const void *, const void *, float *, float);
    bool (*use_half_state)();
    void (*half_recurrent_step)(void *, const float *, const float *, const float *, float, float, float *);
};

inline thread_local const policy *active = nullptr;

struct binding {
    explicit binding(const policy &next) : previous(active) { active = &next; }
    ~binding() { active = previous; }
    binding(const binding &) = delete;
    binding &operator=(const binding &) = delete;
private:
    const policy *previous;
};

template<class Fn>
bool dispatch(workers use, index begin, index end, Fn &fn) {
    const auto invoke = [](void *p, index i, span<float> scratch) {
        if constexpr (std::is_invocable_v<Fn &, index, span<float>>) (*static_cast<Fn *>(p))(i, scratch);
        else (*static_cast<Fn *>(p))(i);
    };
    if (active && active->dispatch(use, begin, end, invoke, &fn)) return true;
    if (use == workers::accelerator) return false;
    for (auto i = begin; i < end; ++i) invoke(&fn, i, {});
    return true;
}

template<class Fn> void parallel_host(index begin, index end, Fn fn) {
    dispatch(workers::host, begin, end, fn);
}
template<class Fn> bool parallel_accelerator(index begin, index end, Fn fn) {
    return dispatch(workers::accelerator, begin, end, fn);
}
template<class Fn> void parallel_combined(index begin, index end, Fn fn) {
    dispatch(workers::combined, begin, end, fn);
}
template<class Fn> void parallel_all(index count, Fn fn) { parallel_combined(0, count, fn); }
template<class Fn> void parallel_for(index count, Fn fn) { parallel_host(0, count, fn); }
template<class Fn> void parallel_for(index begin, index end, Fn fn) { parallel_host(begin, end, fn); }
template<class Fn> void parallel_for_dynamic(index count, Fn fn) {
    dispatch(workers::dynamic, 0, count, fn);
}

inline const collective *team() { return active ? active->team() : nullptr; }
template<class Fn> void single(Fn fn) {
    if (const auto *group = team()) group->run_single(fn);
    else fn();
}

inline constexpr int accelerator_workers = 8;
inline int host_workers() { return active ? active->host_workers() : 1; }
inline bool in_dispatch() { return active && active->in_dispatch(); }
inline bool on_accelerator() { return active && active->on_accelerator(); }
inline void pause() { std::this_thread::yield(); }

inline double work_share(const char *name, double fallback) {
    const char *value = std::getenv(name);
    if (!value) return fallback;
    char *end = nullptr;
    const double share = std::strtod(value, &end);
    return end != value && *end == '\0' && std::isfinite(share) && share >= 0 && share <= .5 ? share : fallback;
}
} // namespace host_dispatch
} // namespace ftt::parallel
