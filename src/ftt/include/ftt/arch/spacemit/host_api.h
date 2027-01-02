#pragma once
/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "../../ftt.h"
#include <flagmega/runtime.h>
#include <ftt/ops/fused/strided_ops.h>
#include "arch_types.h"
#include "memory.h"
#include "primitive_ops_threads.h"
#include "ukernels_ime_q4.h"
#include "../riscv64/ukernels.h"
#include "ukernels_ime_scores.h"

#include <ctime>
#include <deque>
#include <unordered_map>
#include <vector>

#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
#define FTT_SPACEMIT_SUPER_WORKERS 1
#endif

namespace ftt::k3 {
using kernels::strided::Index;
using kernels::strided::Tensor;
using kernels::strided::Type;
using quantized::GGML;
inline std::uint64_t monotonic_ns() {
    timespec value{};
    clock_gettime(CLOCK_MONOTONIC, &value);
    return std::uint64_t(value.tv_sec) * 1000000000 + value.tv_nsec;
}

struct OperatorTimer {
    LaunchContext &context;
    std::uint64_t start = context.spans ? monotonic_ns() : 0;

    ~OperatorTimer() {
        if (context.spans) {
            context.spans[2 * context.ordinal] = start;
            context.spans[2 * context.ordinal + 1] = monotonic_ns();
        }
        ++context.ordinal;
    }
};

inline constexpr std::uint64_t compact_readonly_tag = std::uint64_t{1} << 63;
inline constexpr std::uint64_t panel_readonly_tag = std::uint64_t{1} << 62;

inline constexpr std::uint64_t pointer_readonly_tag = std::uint64_t{1} << 61;

inline Tensor readonly_tensor(LaunchContext &context, std::uint64_t offset, Type type,
                              std::initializer_list<Index> shape, std::initializer_list<Index> stride) {
    auto *data = context.readonly_at(offset);
    if (type == Type::f32 && context.readonly_at(offset | compact_readonly_tag)) type = Type::bf16;
    const auto *panel = (type == Type::u8 || type == Type::bf16 || type == Type::f32)
        ? context.readonly_at(offset | panel_readonly_tag) : nullptr;
    return Tensor(data, type, shape, stride, panel);
}

struct BoundSlot {
    Byte *data = nullptr;
    const Byte *panel = nullptr;
    Type type = Type::u8;
    dense::BF16Ime2Panel ime2_desc{};

    Tensor tensor(std::initializer_list<Index> shape, std::initializer_list<Index> stride) const {
        return Tensor(data, type, shape, stride, panel);
    }
};

class BindingCache {
    struct Sample {
        std::uint64_t key = shared_pool_request;
        Byte *value = nullptr;
    };

    LaunchContext source_{};
    void *first_arg_ = nullptr;
    std::vector<flagmega_dim_t> dims_;
    bool ready_ = false;
    std::vector<std::uint64_t> arguments_;
    Sample sample_{};
    std::unordered_map<std::uint64_t, Byte *> pending_;
    std::deque<Q8CompactTailRegistration> q8_tails_;

    Byte *resolve(std::uint64_t key) {
        if (auto it = pending_.find(key); it != pending_.end()) return it->second;
        auto *value = source_.readonly_at(key);
        pending_.emplace(key, value);
        if (sample_.key == shared_pool_request) sample_ = {key, value};
        return value;
    }

    void register_q8_tail(const void *ptr, int rows, int blocks) {
        const auto tail = q8_hc_down_tail_bytes(rows, blocks);
        if (tail) q8_tails_.emplace_back().attach(ptr, q8_hc_down_panel_bytes + tail, rows, blocks);
    }

public:
    bool validate_or_reset(const LaunchContext &source, void *first_arg,
                           std::span<const flagmega_dim_t> dims = {},
                           std::span<const std::uint64_t> arguments = {}) {
        // Launch has joined all readers before the caller can reuse the cache.
        const bool same_source = ready_ && source.user == source_.user && source.resolve == source_.resolve
            && first_arg == first_arg_ && std::ranges::equal(dims, dims_)
            && std::ranges::equal(arguments, arguments_);
        if (same_source) {
            if (sample_.key == shared_pool_request || source.readonly_at(sample_.key) == sample_.value)
                return true;
            sample_.value = source.readonly_at(sample_.key);
            pending_.emplace(sample_.key, sample_.value);
        } else {
            pending_.clear();
            sample_ = {};
        }
        q8_tails_.clear();
        ready_ = false;
        source_ = {source.user, source.resolve, nullptr};
        first_arg_ = first_arg;
        dims_.assign(dims.begin(), dims.end());
        arguments_.assign(arguments.begin(), arguments.end());
        return false;
    }

    void finish() {
        pending_.clear();
        ready_ = true;
    }

    void bind_readonly(BoundSlot &slot, std::uint64_t offset, Type type = Type::u8) {
        slot.data = resolve(offset);
        slot.panel = nullptr;
        slot.type = type;
    }

    void bind_packed(BoundSlot &slot, Byte *ptr, Type type, PackedPanelKind kind, int rows, int cols) {
        slot.type = type;
        switch (kind) {
        case PackedPanelKind::Direct:
            slot.data = ptr;
            slot.panel = ptr;
            return;
        case PackedPanelKind::Q8Tail:
            register_q8_tail(ptr, rows, cols / q8_block_bytes);
            slot.data = ptr;
            slot.panel = ptr;
            return;
        case PackedPanelKind::Bf16Outer:
            slot.data = ptr;
            slot.panel = reinterpret_cast<const Byte *>(
                dense::tag_bf16_outer(reinterpret_cast<const std::uint16_t *>(ptr)));
            return;
        case PackedPanelKind::Bf16Ime2: {
            const auto *hdr = reinterpret_cast<const BF16Ime2BundleHeader *>(ptr);
            if (hdr->magic != k3_bf16_ime2_bundle_magic)
                throw std::runtime_error("corrupt BF16Ime2BundleHeader in rdata.bin");
            auto *canonical = ptr + hdr->canonical_off;
            const auto *ime2 = reinterpret_cast<const _Float16 *>(ptr + hdr->ime2_off);
            const auto *q8 = (hdr->flags & 1u) && hdr->q8_off
                ? reinterpret_cast<const Q8PanelV2 *>(ptr + hdr->q8_off) : nullptr;
            if (q8 && (hdr->flags & 2u)) register_q8_tail(q8, hdr->n, hdr->k / 32);
            slot.ime2_desc = {ime2, reinterpret_cast<const std::uint16_t *>(canonical), hdr->output_scale, q8};
            slot.data = canonical;
            slot.panel = reinterpret_cast<const Byte *>(dense::tag_bf16_ime2(&slot.ime2_desc));
            slot.type = Type::bf16;
            return;
        }
        case PackedPanelKind::DenseQ8:
            slot.data = ptr;
            slot.panel = reinterpret_cast<const Byte *>(
                tag_dense_q8_panel(reinterpret_cast<const Q8PanelV2 *>(ptr)));
            return;
        case PackedPanelKind::DenseQ8Tail:
            register_q8_tail(ptr, rows, cols / 32);
            slot.data = ptr;
            slot.panel = reinterpret_cast<const Byte *>(
                tag_dense_q8_panel(reinterpret_cast<const Q8PanelV2 *>(ptr)));
            return;
        }
    }

    void bind_packed_readonly(BoundSlot &slot, std::uint64_t offset, Type type,
                              PackedPanelKind kind, int rows, int cols) {
        bind_packed(slot, resolve(offset), type, kind, rows, cols);
    }
};

template<class T>
std::uint64_t argument_bits(T value) {
    static_assert(sizeof(T) <= sizeof(std::uint64_t));
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(value));
    return bits;
}

inline bool records_operators() {
    auto *worker = ftt::arch::a100_team();
    return !worker || worker->id == 0;
}
} // namespace ftt::k3

namespace ftt::arch::spacemit {
namespace dispatch = parallel::host_dispatch;
inline thread_local ftt::span<float> worker_scratch;

#if defined(FTT_SPACEMIT_SUPER_WORKERS)
template<class Panel>
const Panel *stage_panel(const void *weights, dispatch::index blocks) {
    const auto *source = static_cast<const Panel *>(weights);
    const auto bytes = sizeof(Panel) * std::size_t(blocks);
    auto *scratch = worker_scratch.data();
    if (!scratch || reinterpret_cast<uintptr_t>(scratch) % alignof(Panel) || worker_scratch.size_bytes() < bytes)
        return source;
    k3::memcpy_tcm_u4(scratch, source, bytes);
    return reinterpret_cast<const Panel *>(scratch);
}
#endif

inline const dispatch::policy host_policy{
    [](dispatch::workers use, dispatch::index begin, dispatch::index end, dispatch::job job, void *context) {
        const auto *selected = dispatch::active;
        const auto run = [&](dispatch::index i, ftt::span<float> scratch = {}) {
            const dispatch::binding bind(*selected);
            struct scratch_binding {
                ftt::span<float> previous;
                ~scratch_binding() { worker_scratch = previous; }
            } scope{worker_scratch};
            worker_scratch = scratch;
            job(context, i, scratch);
        };
        const auto item = [&](dispatch::index i) { run(i); };
        switch (use) {
        case dispatch::workers::accelerator: return arch::parallel_for_a100(begin, end, item);
        case dispatch::workers::combined:
            arch::parallel_for_all_16(end - begin, [&](dispatch::index i, std::span<float> scratch) {
                run(i + begin, {scratch.data(), scratch.size()});
            });
            break;
        case dispatch::workers::dynamic:
            arch::parallel_for_dynamic(end - begin, [&](auto i) { item(i + begin); });
            break;
        case dispatch::workers::host: arch::parallel_for_16(begin, end, item); break;
        }
        return true;
    },
    []() -> const dispatch::collective * {
        static constexpr dispatch::collective team{
            [](dispatch::task fn, void *p) { arch::a100_team()->run_single([&] { fn(p); }); },
            [](dispatch::index size, dispatch::range_job fn, void *p) {
                arch::a100_team()->run_parallel(size, [&](auto lo, auto hi) { fn(p, lo, hi); });
            },
            [](std::size_t bytes, std::size_t slot) -> void * {
                return arch::a100_team()->team->shared_scratch<std::byte>(bytes, slot).data();
            },
        };
        return arch::a100_team() ? &team : nullptr;
    },
    [] { return arch::ThreadPool::in_dispatch(); },
    [] { return arch::ThreadPool::on_a100_worker(); },
    [] { return arch::thread_pool().x100_workers(); },
#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
    [](const void *weights, const void *activation, dispatch::index blocks, float *out) {
        if (!blocks || !arch::ThreadPool::on_a100_worker()) return false;
        k3::q4_ime2_dot_impl<1>(stage_panel<k3::Q4PanelV2>(weights, blocks),
                               static_cast<const k3::ActivationBlock *>(activation), blocks, out);
        return true;
    },
    [](const void *weights, const void *activation, dispatch::index blocks, float *out) {
        if (!blocks || !arch::ThreadPool::on_a100_worker()) return false;
        k3::q8_ime2_dot(stage_panel<k3::Q8PanelV2>(weights, blocks),
                        static_cast<const k3::ActivationBlock *>(activation), blocks, out);
        return true;
    },
    [](const void *weights, const float *input, int width, int lanes, float *out, float weight_scale) {
        static const bool enabled = [] {
            const char *value = std::getenv("FLAGMEGA_K3_BF16_IME2_FP16");
            return !value || std::string_view(value) != "0";
        }();
        if (!enabled || !arch::ThreadPool::on_a100_worker() || width <= 0 || width % 8 || (lanes != 16 && lanes != 32))
            return false;
        const auto scale = kernels::strided::dense::ime2_activation_scale(input, width, 1, 0, width);
        if (!scale) return false;
        thread_local memory::host_scratch<_Float16> workspace;
        auto packed = workspace.get(width + 64);
        const float inverse = k3::bf16_ime2_pack_input(packed.data(), input, width, scale);
        const auto *panel = static_cast<const _Float16 *>(weights);
        if (lanes == 16) k3::bf16_ime2_decode_dot<16>(packed.data(), panel, out, width, weight_scale * inverse);
        else k3::bf16_ime2_decode_dot<32>(packed.data(), panel, out, width, weight_scale * inverse);
        return true;
    },
#else
    nullptr, nullptr, nullptr,
#endif
    [](bool silu, const float *src, float *dst, dispatch::index count, const float *gate) {
        if (silu) kernels::sigmoid_span<true, spacemit_k3, math_policy::fast>(src, dst, count, gate);
        else kernels::sigmoid_span<false, spacemit_k3, math_policy::fast>(src, dst, count, gate);
    },
    [](const float *values, dispatch::index count) -> dispatch::index {
        return kernels::ordered_argmax<spacemit_k3>(values, count);
    },
#if defined(FTT_SPACEMIT_IME2) && defined(FTT_RVV)
    [](const void *a, const void *b, float *scores, float scale) {
        static const bool enabled = [] {
            const char *value = std::getenv("FLAGMEGA_K3_ATTN_IME2");
            return !value || std::string_view(value) != "0";
        }();
        if (!enabled || __riscv_vsetvlmax_e16m1() != 64) return false;
        score_ime2_tile(static_cast<const _Float16 *>(a), static_cast<const _Float16 *>(b), scores, scale);
        return true;
    },
#else
    nullptr,
#endif
#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(__riscv_zvfh)
    [] {
        const char *value = std::getenv("FLAGMEGA_K3_GDN_FP16_STATE");
        return !value || std::string_view(value) != "0";
    },
    [](void *state, const float *q, const float *k, const float *v, float beta, float decay, float *out) {
        ftt::riscv64::gdn_step_fp16(static_cast<_Float16 *>(state), q, k, v, beta, decay, out);
    },
#else
    nullptr, nullptr,
#endif

};

using binding = dispatch::binding;
} // namespace ftt::arch::spacemit
