/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/ops/moe/fused_moe.h>
#include <ftt/ops/attention/strided_attention.h>

namespace ftt::kernels::strided {
inline void mlp_hc_prepare(const Tensor &source, const Tensor &branch, const Tensor &injected,
                           const RmsNormMul &affine, const std::array<float, 4> &beta, float epsilon,
                           ActivationBlock *down_act, float *normalized) {
    constexpr int width = 2048, half = width / 2;
    static const bool prep8 = [] {
        const auto *setting = std::getenv("FLAGMEGA_K3_MLP_HC_PREP8");
        return !setting || std::string_view(setting) != "0";
    }();
    const auto view = super_f32(injected.floats(), {1, 4, width}, {4 * width, width, 1});
    const auto normalize = [&](Index at, Index first, Index count, float square) {
        const float inverse = 1.f / std::sqrt(std::max(square / width, 0.f) + epsilon);
        rms_affine_quantize_row(injected.floats() + at, count, affine,
                                affine.multiplier.broadcast_offset(view, at), inverse,
                                down_act + (at + first) / 32, normalized + at + first, first);
    };
    // Each half must have its own worker. A limited pool or a nested dispatch
    // can run multiple tasks on one thread, which cannot wait for its partner.
    if (prep8 && !schedule::in_dispatch() && schedule::host_workers() >= 8) {
        float partial_sq[8];
        std::atomic<int> pair_done[4]{};
        schedule::parallel_host(0, 8, [&](Index task) {
            const Index stream = task / 2, at = stream * width, first = task % 2 * half;
            partial_sq[task] = hc_inject_square(source.floats() + at + first, branch.floats() + first,
                                               injected.floats() + at + first, half, beta[stream]);
            auto &done = pair_done[stream];
            if (done.fetch_add(1, std::memory_order_acq_rel) == 0)
                while (done.load(std::memory_order_acquire) != 2) schedule::pause();
            normalize(at, first, half, partial_sq[2 * stream] + partial_sq[2 * stream + 1]);
        });
    } else {
        schedule::parallel_host(0, 4, [&](Index stream) {
            const Index at = stream * width;
            const float square = hc_inject_square(source.floats() + at, branch.floats(), injected.floats() + at,
                                                  width, beta[stream]);
            normalize(at, 0, width, square);
        });
    }
}

template<bool Quantized>
inline void hc_pre_block(Args inputs, Args outputs, float epsilon, bool scaled_mix,
                         bool readonly_unit_scale, bool readonly_zero_bias) {
    const auto &down_weight = arg(inputs, 0), &up_weight = arg(inputs, 1), &slice_scale = arg(inputs, 2);
    const auto *mix_scale = scaled_mix ? &arg(inputs, 3) : nullptr;
    const unsigned start = scaled_mix ? 4 : 3;
    const auto &source = arg(inputs, start), &out = arg(outputs, 0), &down = arg(outputs, 1);
    const auto rows = out.shape[0];
    auto *worker = schedule::team();
    thread_local Scratch<float> storage;
    const auto memory = worker ? worker->shared_scratch<float>(rows * 8192, 2) : storage.get(rows * 8192);
    const auto normalized = Quantized && outputs.size() == 3 ? arg(outputs, 2)
        : super_f32(memory.data(), {rows, 4, 2048}, {8192, 2048, 1});
    const auto flat_norm = super_f32(normalized.floats(), {rows, 8192}, {8192, 1});
    const Tensor crop(down.data, Type::f32, {rows, 256}, {down.stride[0], 1});
    const unsigned affine_at = start + (Quantized ? 1 : 5);
    const auto &multiplier = arg(inputs, affine_at), &scale = arg(inputs, affine_at + 1);
    const auto *bias = inputs.size() > affine_at + 2 ? &arg(inputs, affine_at + 2) : nullptr;

    if constexpr (Quantized) {
        const auto normalize_inputs = [&](Args args) {
            if (rows == 1) rms_norm_mul_q8_hc_down(args, {down, normalized}, epsilon, readonly_unit_scale, readonly_zero_bias);
            else {
                if (bias) rms_norm_mul({source, multiplier, scale, *bias}, {normalized},
                                       epsilon, readonly_unit_scale, readonly_zero_bias);
                else rms_norm_mul({source, multiplier, scale}, {normalized}, epsilon, readonly_unit_scale);
                quantized_matmul({flat_norm, down_weight}, {down}, "Q8_0", "q8_0_rne_f32");
            }
        };
        if (bias) normalize_inputs({down_weight, source, multiplier, scale, *bias});
        else normalize_inputs({down_weight, source, multiplier, scale});
    } else {
        const auto &branch = arg(inputs, start + 1), &injection = arg(inputs, start + 2);
        const auto &s1 = arg(inputs, start + 3), &s2 = arg(inputs, start + 4), &injected = arg(outputs, 2);
        if (bias) hc_post_inject_rms_norm({source, branch, injection, s1, s2, multiplier, scale, *bias},
                                         {injected, normalized}, epsilon, readonly_unit_scale, readonly_zero_bias);
        else hc_post_inject_rms_norm({source, branch, injection, s1, s2, multiplier, scale},
                                     {injected, normalized}, epsilon, readonly_unit_scale);
        matmul({flat_norm, down_weight}, {down}, false, true);
    }
    if (mix_scale) hc_up_pre_mix<Quantized>({normalized, crop, up_weight, slice_scale, *mix_scale}, {out}, true);
    else hc_up_pre_mix<Quantized>({normalized, crop, up_weight, slice_scale}, {out}, true);
}

inline void attn_hc_pre_block(Args inputs, Args outputs, float epsilon, bool scaled_mix,
                              bool readonly_unit_scale = false, bool readonly_zero_bias = false) {
    hc_pre_block<true>(inputs, outputs, epsilon, scaled_mix, readonly_unit_scale, readonly_zero_bias);
}

inline void mlp_hc_pre_block(Args inputs, Args outputs, float epsilon, bool scaled_mix,
                              bool readonly_unit_scale = false, bool readonly_zero_bias = false) {
    hc_pre_block<false>(inputs, outputs, epsilon, scaled_mix, readonly_unit_scale, readonly_zero_bias);
}

// A single key row is smaller than an A100 dispatch. Use the same cache
// address, conversion, and metadata updates as cache_update.
template<class CacheArgs = Args>
inline void qsa_cache_key_row(const Tensor &key, CacheArgs inputs, CacheArgs outputs) {
    const auto &cache = arg(outputs, 1);
    const auto base = arg(inputs, 5).integer(0);
    if (base < 0 || base >= cache.shape[0] * cache.shape[3]) ftt::detail::host_error<std::out_of_range>("paged cache capacity");
    const auto &blocks = arg(inputs, 7);
    const auto layer = arg(inputs, 8).integer(0);
    const auto at = cache_position(cache, blocks, layer, 0, base);
    Index col = 0;
    for (; col < key.width(); ++col) cache.set_at(at + col, key.get(col));
    arg(outputs, 4).set_int(0, base);
    arg(outputs, 2).set_int(0, 0);
    arg(outputs, 2).set_int(1, 1);
    if (arg(inputs, 9).integer(0)) arg(outputs, 3).set_int(0, base + 1);
}

// Dependent cache arguments resolve the cache helpers from attention.h at instantiation.
template<class CacheArgs = Args>
inline void qsa_bf16_pair_cached(Args inputs, Args outputs, std::string_view kind) {
    const auto &x = arg(inputs, 0), &key_weight = arg(inputs, 1), &query_weight = arg(inputs, 2);
    const auto &query = arg(outputs, 0);
    const auto rows = x.shape[0];
    auto *worker = schedule::team();
    thread_local Scratch<float> storage;
    const auto scratch = worker ? worker->shared_scratch<float>(rows * 128, 2) : storage.get(rows * 128);
    const auto raw = super_f32(scratch.data(), {rows, 128}, {128, 1});
    const auto slots = super_f32(scratch.data(), {rows, 1, 128}, {128, 128, 1});
    const auto update = [&] {
        cache_update(CacheArgs{slots, arg(inputs, 3), arg(inputs, 4), arg(inputs, 5), arg(inputs, 6),
                               arg(inputs, 7), arg(inputs, 8), arg(inputs, 9)},
                     CacheArgs{arg(outputs, 1), arg(outputs, 2), arg(outputs, 3), arg(outputs, 4), arg(outputs, 5)}, kind);
    };
    const auto *k_q8 = unwrap_dense_q8_panel(key_weight.panel);
    const auto *q_q8 = unwrap_dense_q8_panel(query_weight.panel);
    if (rows == 1 && kind == "key" && k_q8 && q_q8 && x.dense_f32() && x.width() == 2048 &&
        query.dense_f32() && query.width() == 512) {
        constexpr int blocks = 2048 / 32;
        const auto cache_key = [&] { qsa_cache_key_row<CacheArgs>(raw, inputs, outputs); };
        const auto act = quantize(x, false, "q8_0_rne_f32");
        const auto store = [](Index, Index, float) {};
        q8_matmul(nullptr, k_q8, 0, act.data(), 1, 128, blocks, raw.floats(), store);
        q8_matmul(nullptr, q_q8, 0, act.data(), 1, 512, blocks, query.floats(), store);
        schedule::single(cache_key);
        return;
    }
    matmul({x, key_weight}, {raw}, false, true);
    update();
    matmul({x, query_weight}, {query}, false, true);
}
} // namespace ftt::kernels::strided
