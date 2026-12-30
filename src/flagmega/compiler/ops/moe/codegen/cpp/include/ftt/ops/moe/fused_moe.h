/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/ops/moe/fused_rows.h>
#include <ftt/ops/matmul/packed_q8_epilogue.h>

namespace ftt::kernels::strided {
inline void silu_mul(Args inputs, Args outputs) {
    const auto &x = arg(inputs, 0), &up = arg(inputs, 1), &out = arg(outputs, 0);
    const auto width = x.width(), rows = x.shape[0];
    fused_rows(rows, x.size() / width, x.size(), [&](Index row) {
        const Index at = row * width;
        sigmoid_range<true>(x.floats() + at, out.floats() + at, width, up.floats() + at);
    });
}

[[gnu::noinline]] inline void quantized_matmul_gate_up_silu(Args inputs, Args outputs, std::string_view encoding,
                                                           std::string_view mode) {
    const auto &x = arg(inputs, 0), &out = arg(outputs, 0);
    if (out.dense_f32() && project_q8_pair(inputs, encoding, mode,
            [&](Index at, const float *gate, const float *up) {
                sigmoid_range<true>(gate, out.floats() + at, q8_panel_n, up);
            })) return;

    const Index cols = out.width(), rows = out.size() / cols;
    thread_local Scratch<float> storage;
    auto *worker = schedule::team();
    auto memory = worker ? worker->shared_scratch<float>(2 * out.size(), 3)
                         : storage.get(2 * out.size());
    const Tensor gate(reinterpret_cast<Byte *>(memory.data()), Type::f32, {rows, cols}, {cols, 1});
    const Tensor up(reinterpret_cast<Byte *>(memory.data() + out.size()), Type::f32, {rows, cols}, {cols, 1});
    quantized_matmul({x, arg(inputs, 1), arg(inputs, 2)}, {gate}, encoding, mode);
    quantized_matmul({x, arg(inputs, 3), arg(inputs, 4)}, {up}, encoding, mode);
    silu_mul({gate, up}, outputs);
}

template<class OnPrepare = std::nullptr_t, class OnEpilogue = std::nullptr_t>
inline void shared_moe_mlp_impl(Args inputs, Args outputs, std::string_view encoding,
                                std::string_view mode, OnPrepare on_prepare = nullptr,
                                OnEpilogue epilogue = nullptr) {
    const auto &x = arg(inputs, 0), &gate = arg(inputs, 1), &up = arg(inputs, 3), &down = arg(inputs, 5);
    const auto &out = arg(outputs, 0);
    const auto finish = [&] {
        if constexpr (!std::is_same_v<OnEpilogue, std::nullptr_t>) {
            fused_hc_ranges(1, out.width(), out.size(), [&](Index, Index first, Index end) {
                epilogue(first, end - first, out.floats() + first);
            });
        }
    };
    if (schedule::active && schedule::active->panel_q8 && encoding == "Q8_0" &&
        mode == "q8_0_rne_f32" && x.size() == 2048 && out.size() == 2048 &&
        out.dense_f32() && gate.panel && up.panel && down.panel &&
        gate.shape[0] == 512 && up.shape[0] == 512 && down.shape[0] == 2048) {
        if constexpr (!std::is_same_v<OnPrepare, std::nullptr_t>) on_prepare();
        const auto activation = quantize(x, false, mode);
        const auto activate = [](const float *g, const float *u, ActivationBlock &dst) {
            float values[q8_panel_n];
            sigmoid_range<true>(g, values, q8_panel_n, u);
            q8_quantize_f32_block(values, dst);
        };
        q8_shared_mlp_row(reinterpret_cast<const Q8PanelV2 *>(gate.panel),
                          reinterpret_cast<const Q8PanelV2 *>(up.panel),
                          reinterpret_cast<const Q8PanelV2 *>(down.panel),
                          activation.data(), out.floats(), activate);
        finish();
        return;
    }
    if constexpr (!std::is_same_v<OnPrepare, std::nullptr_t>) on_prepare();
    alignas(64) float intermediate[512];
    auto *worker = schedule::team();
    auto *hidden = worker ? worker->shared_scratch<float>(512, 5).data() : intermediate;
    const Tensor values(reinterpret_cast<Byte *>(hidden), Type::f32, {1, 512}, {512, 1});
    quantized_matmul_gate_up_silu({x, gate, arg(inputs, 2), up, arg(inputs, 4)}, {values}, encoding, mode);
    quantized_matmul({values, down}, outputs, encoding, mode);
    finish();
}

[[gnu::noinline]] inline void shared_moe_mlp(Args inputs, Args outputs, std::string_view encoding,
                                            std::string_view mode) {
    shared_moe_mlp_impl(inputs, outputs, encoding, mode);
}

inline void sigmoid_scale_add_row(const Tensor &moe, const Tensor &shared, const Tensor &out,
                                   Index row, Index first, Index end, float logit) {
    const Index width = out.width();
    float scale;
    sigmoid_range<false>(&logit, &scale, 1);
    const Index at = row * width;
    for (Index j = at + first; j < at + end; ++j)
        out.floats()[j] = moe.floats()[j] + shared.floats()[j] * scale;
}

template<bool Dot = false, class Logit>
inline void sigmoid_scale_add_impl(Args inputs, Args outputs, Logit logit_at) {
    const auto &moe = arg(inputs, 0), &shared = arg(inputs, 1), &out = arg(outputs, 0);
    const auto width = out.width(), rows = out.shape[0];
    const auto scale_add_row = [&](Index row, Index first, Index end, float logit) {
        sigmoid_scale_add_row(moe, shared, out, row, first, end, logit);
    };
    const auto apply_row = [&](Index row) { scale_add_row(row, 0, width, logit_at(row)); };
    if (auto *worker = schedule::team()) {
        auto logits = worker->shared_scratch<float>(rows);
        worker->run_parallel(rows, [&](Index first, Index end) {
            for (Index row = first; row < end; ++row) logits[row] = logit_at(row);
        });
        // Reuse the row implementation with shared logits when converting
        // a decoded row to independent column ranges.
        fused_hc_ranges(rows, width, out.size(), [&](Index row, Index first, Index end) {
            scale_add_row(row, first, end, logits[row]);
        });
    } else if (rows == 1) {
        const float logit = logit_at(0);
        if (out.size() <= 2048) scale_add_row(0, 0, width, logit);
        else fused_hc_ranges(rows, width, out.size(), [&](Index row, Index first, Index end) {
            scale_add_row(row, first, end, logit);
        });
    } else if constexpr (Dot) {
        // Match f32_gate's row placement as well as its reduction routine.
        // The two K3 clusters can have different RVV lane counts.
        if (rows < 32) {
            schedule::parallel_host(0, rows, apply_row);
        } else {
            const int workers = rows >= 64 ? 8 : 16;
            dense::dense_parallel([&](int id) {
                for (Index row = rows * id / workers; row < rows * (id + 1) / workers; ++row) apply_row(row);
            }, workers);
        }
    } else {
        fused_rows(rows, rows, out.size(), apply_row);
    }
}

inline void sigmoid_scale_add(Args inputs, Args outputs) {
    sigmoid_scale_add_impl(inputs, outputs, [&](Index row) { return arg(inputs, 2).get(row); });
}

inline void sigmoid_scale_add_dot(Args inputs, Args outputs) {
    const auto &x = arg(inputs, 2), &weights = arg(inputs, 3);
    if (!x.dense_f32() || !weights.dense_f32() || weights.panel) {
        const Index rows = x.shape[0];
        thread_local Scratch<float> storage;
        auto *worker = schedule::team();
        auto memory = worker ? worker->shared_scratch<float>(rows, 4) : storage.get(rows);
        const Tensor logits(reinterpret_cast<Byte *>(memory.data()), Type::f32, {rows, 1}, {1, 1});
        matmul({x, weights}, {logits}, false, true);
        sigmoid_scale_add({arg(inputs, 0), arg(inputs, 1), logits}, outputs);
        return;
    }
    sigmoid_scale_add_impl<true>(inputs, outputs, [&](Index row) {
        const Index width = x.width();
        return dense::f32_dot(x.floats() + row * width, weights.floats(), 0, width);
    });
}

inline void shared_moe_mlp_add_gate(Args inputs, Args outputs, std::string_view encoding, std::string_view mode) {
    const auto &x = arg(inputs, 0), &moe = arg(inputs, 6), &weights = arg(inputs, 7), &out = arg(outputs, 0);
    alignas(64) float local[2048];
    auto *worker = schedule::team();
    auto *memory = worker ? worker->shared_scratch<float>(2048, 6).data() : local;
    const Tensor shared(reinterpret_cast<Byte *>(memory), Type::f32, {1, 2048}, {2048, 1});
    const bool inline_gate = x.dense_f32() && weights.dense_f32() && !weights.panel;
    const auto dot = [&] { return dense::f32_dot(x.floats(), weights.floats(), 0, 2048); };
    float logit = 0.f;
    shared_moe_mlp_impl({x, arg(inputs, 1), arg(inputs, 2), arg(inputs, 3), arg(inputs, 4), arg(inputs, 5)},
                        {shared}, encoding, mode, [&] {
        if (inline_gate && !worker) logit = dot();
    });
    if (!inline_gate) {
        sigmoid_scale_add_dot({moe, shared, x, weights}, outputs);
    } else {
        schedule::single([&] { sigmoid_scale_add_row(moe, shared, out, 0, 0, 2048, worker ? dot() : logit); });
    }
}

inline void slice_scale_silu(Args inputs, Args outputs) {
    const auto &slice = arg(inputs, 0), &scale = arg(inputs, 1), &out = arg(outputs, 0);
    const auto width = out.width(), rows = out.shape[0];
    const bool scalar = scale.width() == 1, uniform = scalar && scale.size() == 1;
    const float uniform_alpha = uniform ? scale.get_at(0) : 0.f;
    const auto apply = [&](Index row, Index first, Index end) {
        const Index offset = scale.broadcast_offset(out, row * width);
        const float alpha = uniform ? uniform_alpha : scalar ? scale.get_at(offset) : 0.f;
        const auto *source = slice.floats() + slice.offset(row * width);
        auto *target = out.floats() + row * width;
        for (Index j = first; j < end; ++j)
            target[j] = elementwise_value<elementwise_op::silu_accurate>(source[j] * (scalar ? alpha : scale.get_at(offset + j * scale.stride[scale.rank - 1])));
    };
    if (!schedule::team() && rows == 1 && out.size() <= 512) apply(0, 0, width);
    else fused_hc_ranges(rows, width, out.size(), apply);
}


template<bool Quantized>
inline void hc_up_pre_mix(Args inputs, Args outputs, bool activate) {
    const auto &streams = arg(inputs, 0), &x = arg(inputs, 1), &weight = arg(inputs, 2), &out = arg(outputs, 0);
    const auto *q8 = Quantized ? reinterpret_cast<const Q8PanelV2 *>(weight.panel) : unwrap_dense_q8_panel(weight.panel);
    const auto scale_index = activate ? 4u : 3u;
    const auto *mix_scale = inputs.size() > scale_index ? &arg(inputs, scale_index) : nullptr;
    const Index rows = out.shape[0], inner = x.width(), columns = 4 * out.width();
    const Index activation_size = activate ? rows * inner : 0;
    thread_local Scratch<float> storage;
    auto *worker = schedule::team();
    auto scratch = worker ? worker->shared_scratch<float>(activation_size + rows * columns, 6)
                          : storage.get(activation_size + rows * columns);
    const Tensor activated(reinterpret_cast<Byte *>(scratch.data()), Type::f32, {rows, inner}, {inner, 1});
    const auto &source = activate ? activated : x;
    const auto prepare_source = [&] { if (activate) slice_scale_silu({x, arg(inputs, 3)}, {activated}); };
    if (rows == 1 && inner == 256 && columns == 8192 && weight.panel &&
        source.dense_f32() && streams.dense_f32() && out.dense_f32() &&
        (!mix_scale || mix_scale->dense_f32())) {
        const bool uniform_scale = mix_scale && mix_scale->size() == 1;
        const float uniform_alpha = uniform_scale ? mix_scale->get_at(0) : 0.f;
        const auto *scale = mix_scale ? mix_scale->floats() : nullptr;
        const auto apply_sigmoid = [](float *gate, Index n) { sigmoid_range<false>(gate, gate, n); };
        if (q8 && schedule::active && schedule::active->panel_q8) {
            prepare_source();
            const auto activation = quantize(source, false, "q8_0_rne_f32");
            q8_hc_up_pre_mix_row(q8, activation.data(), streams.floats(), scale, uniform_scale,
                                 uniform_alpha, out.floats(), apply_sigmoid);
            return;
        }
        if (!q8 && weight.type == Type::bf16) {
            const dense::BF16PanelV2 panel(reinterpret_cast<const std::uint16_t *>(weight.panel), 256, 8192);
            if (panel.outer_width == 128) {
                prepare_source();
                dense::bf16_hc_up_pre_mix_outer128(panel, source.floats(), streams.floats(),
                                                   scale, uniform_scale, uniform_alpha, out.floats(), apply_sigmoid);
                return;
            }
        }
    }
    prepare_source();
    const Tensor gates(reinterpret_cast<Byte *>(scratch.data() + activation_size), Type::f32,
                       {rows, columns}, {columns, 1});
    if constexpr (Quantized) quantized_matmul({source, weight}, {gates}, "Q8_0", "q8_0_rne_f32");
    else matmul({source, weight}, {gates}, false, true);
    // A decode lane-zero alias is safe: each column reads every stream
    // lane before publishing its result. The gate buffer is private.
    const auto reduce = rows > 1 && streams.data == out.data ? hc_pre_mix_reduce_staged : hc_pre_mix_reduce;
    if (mix_scale) reduce({streams, gates, *mix_scale}, outputs);
    else reduce({streams, gates}, outputs);
}

inline void hc_up_pre_mix_q8(Args inputs, Args outputs, bool activate) {
    hc_up_pre_mix<true>(inputs, outputs, activate);
}

inline void hc_up_pre_mix_bf16(Args inputs, Args outputs, bool activate) {
    hc_up_pre_mix<false>(inputs, outputs, activate);
}

inline void shared_moe_mlp_add_inject(Args inputs, Args outputs, std::string_view encoding, std::string_view mode) {
    const auto &x = arg(inputs, 0), &moe = arg(inputs, 6), &weights = arg(inputs, 7);
    const auto &streams = arg(inputs, 8), &injection = arg(inputs, 9);
    const auto &s1 = arg(inputs, 10), &s2 = arg(inputs, 11), &out = arg(outputs, 0);
    constexpr Index width = 2048;
    alignas(64) float local[width];
    auto *worker = schedule::team();
    auto *memory = worker ? worker->shared_scratch<float>(width, 7).data() : local;
    const Tensor branch(reinterpret_cast<Byte *>(memory), Type::f32, {1, width}, {width, 1});
    const auto &gate = arg(inputs, 1), &up = arg(inputs, 3), &down = arg(inputs, 5);
    if (!x.dense_f32() || !weights.dense_f32() || weights.panel) {
        shared_moe_mlp_add_gate(inputs, {branch}, encoding, mode);
        hc_post_inject_add({streams, branch, injection, s1, s2}, outputs);
        return;
    }

    float alpha;
    std::array<float, 4> beta;
    const auto prepare_epilogue = [&] {
        const float logit = dense::f32_dot(x.floats(), weights.floats(), 0, width);
        sigmoid_range<false>(&logit, &alpha, 1);
        beta = hc_injection_weights(injection, s1, s2, 0);
    };
    const auto epilogue = [&](Index first, Index count, const float *shared) {
        for (Index j = 0; j < count; ++j) {
            const float mixed = moe.floats()[first + j] + alpha * shared[j];
            for (Index s = 0; s < 4; ++s) {
                const auto offset = s * width + first + j;
                out.floats()[offset] = streams.floats()[offset] + beta[s] * mixed;
            }
        }
    };
    shared_moe_mlp_impl({x, gate, arg(inputs, 2), up, arg(inputs, 4), down},
                        {branch}, encoding, mode, prepare_epilogue, epilogue);
}

inline void routed_moe_mlp(Args inputs, Args outputs, std::string_view encoding, std::string_view mode) {
    const auto &x = arg(inputs, 0), &ids = arg(inputs, 1), &gate = arg(inputs, 2), &up = arg(inputs, 3);
    const auto &down = arg(inputs, 4), &scores = arg(inputs, 5), &out = arg(outputs, 0);
    const Index rows = ids.size(), inner = gate.shape[1];
    if (x.shape[0] == 1 && rows == routed_q4::routes && ids.width() == rows &&
        encoding == "Q4_K" && mode == "q8_1_rne_hp" && x.width() > 0 && x.width() % 256 == 0 &&
        gate.shape[0] == down.shape[0] && gate.shape[0] == up.shape[0] &&
        inner == routed_q4::inner && up.shape[1] == inner &&
        down.shape[1] == routed_q4::columns && out.width() == routed_q4::columns && out.dense_f32()) {
        const ExpertRows experts(ids, gate.shape[0]);
        if (experts.active.size() == routed_q4::routes) {
            std::array<Index, routed_q4::routes> expert_ids;
            std::array<float, routed_q4::routes> route_weights;
            for (Index slot = 0; slot < rows; ++slot) {
                expert_ids[slot] = ids.integer(slot);
                route_weights[slot] = scores.get(slot);
            }
            const auto silu_gate = [](const float *g, const float *u, float *y, int count) {
                sigmoid_range<true>(g, y, count, u);
            };
            if (!schedule::team() && gate.panel && up.panel && down.panel) {
                thread_local Scratch<ActivationBlock> q_storage;
                const auto activation = q_storage.get(x.size() / 32);
                q4_routed_moe_decode(q4_bank(gate), q4_bank(up), q4_bank(down), activation.data(), x.width() / 256,
                                     {expert_ids.data(), expert_ids.size()}, {route_weights.data(), route_weights.size()}, out.floats(), silu_gate,
                                     [&] { quantize_into(x, true, mode, activation); });
                return;
            }
            const auto activation = quantize(x, true, mode);
            q4_routed_moe_decode(q4_bank(gate), q4_bank(up), q4_bank(down), activation.data(), x.width() / 256,
                                 {expert_ids.data(), expert_ids.size()}, {route_weights.data(), route_weights.size()}, out.floats(), silu_gate);
            return;
        }
    }
    thread_local Scratch<float> storage;
    auto *worker = schedule::team();
    auto memory = worker ? worker->shared_scratch<float>(rows * inner, 3) : storage.get(rows * inner);
    const Tensor hidden(reinterpret_cast<Byte *>(memory.data()), Type::f32, {rows, inner}, {inner, 1});
    routed_gate_up({x, ids, gate, up}, {hidden}, encoding, mode);
    routed_down({hidden, ids, down, scores}, outputs, encoding, mode);
}

inline Tensor super_f32(float *data, std::initializer_list<Index> shape,
                        std::initializer_list<Index> strides) {
    return Tensor(reinterpret_cast<Byte *>(data), Type::f32, shape, strides);
}

inline Tensor moe_row(const Tensor &tensor, Index row) {
    if (tensor.rank < 2 || tensor.shape[0] == 1) return tensor;
    auto view = tensor;
    view.data += row * view.stride[0] * sizeof(float);
    view.shape[0] = 1;
    return view;
}

inline void moe_super_block(Args inputs, Args outputs, int k, float scaling,
                            std::string_view scoring, bool normalize, bool wide_ids) {
    const auto &x = arg(inputs, 0), &router = arg(inputs, 1);
    const auto &bank_gate = arg(inputs, 2), &bank_up = arg(inputs, 3), &bank_down = arg(inputs, 4);
    const auto &gate = arg(inputs, 5), &up = arg(inputs, 6), &down = arg(inputs, 7);
    const auto &shared_gate = arg(inputs, 8), &streams = arg(inputs, 9), &injection = arg(inputs, 10);
    const auto &s1 = arg(inputs, 11), &s2 = arg(inputs, 12);
    constexpr int width = 2048, routes = 8;
    struct alignas(64) Workspace {
        std::int64_t ids64[routes];
        std::int32_t ids32[routes];
        float scores[routes], moe[width];
    };
    Workspace local;
    auto *worker = schedule::team();
    auto &scratch = worker ? worker->shared_scratch<Workspace>(1, 2).front() : local;
    const auto scores = super_f32(scratch.scores, {1, routes}, {routes, 1});
    const Tensor ids(wide_ids ? reinterpret_cast<Byte *>(scratch.ids64) : reinterpret_cast<Byte *>(scratch.ids32),
                     wide_ids ? Type::i64 : Type::i32, {1, routes}, {routes, 1});

    const auto moe = super_f32(scratch.moe, {1, width}, {width, 1});
    const Tensor unused;
    for (Index row = 0; row < x.shape[0]; ++row) {
        const auto activation = moe_row(x, row);
        router_logits_top_k({activation, router}, {scores, ids}, k, scaling, scoring, normalize);
        routed_moe_mlp({activation, ids, bank_gate, bank_up, bank_down, scores}, {moe}, "Q4_K", "q8_1_rne_hp");
        shared_moe_mlp_add_inject({activation, gate, unused, up, unused, down, moe, shared_gate,
                                  moe_row(streams, row), moe_row(injection, row), moe_row(s1, row), moe_row(s2, row)},
                                 {moe_row(arg(outputs, 0), row)}, "Q8_0", "q8_0_rne_f32");
    }
}
} // namespace ftt::kernels::strided
