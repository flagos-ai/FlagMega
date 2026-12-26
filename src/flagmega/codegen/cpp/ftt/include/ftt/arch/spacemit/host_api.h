#pragma once
/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "kernels.h"

#include <ctime>
#include <deque>
#include <unordered_map>
#include <vector>

namespace ftt::k3 {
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
    int tokens_ = 0;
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
    bool validate_or_reset(const LaunchContext &source, void *first_arg, int tokens,
                           std::span<const std::uint64_t> arguments = {}) {
        // Launch has joined all readers before the caller can reuse the cache.
        const bool same_source = ready_ && source.user == source_.user && source.resolve == source_.resolve
            && first_arg == first_arg_ && tokens == tokens_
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
        tokens_ = tokens;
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
