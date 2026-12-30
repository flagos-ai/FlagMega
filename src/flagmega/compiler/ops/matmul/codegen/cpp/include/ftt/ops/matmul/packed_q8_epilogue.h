/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/ops/matmul/packed_q8_matmul.h>

namespace ftt::kernels::strided {

template<class GateActivation, class Prepare = std::nullptr_t, class Epilogue = std::nullptr_t>
bool q8_shared_mlp_row(const Q8PanelV2 *gate, const Q8PanelV2 *up, const Q8PanelV2 *down,
                       const ActivationBlock *activation, float *out, GateActivation apply,
                       Prepare prepare = nullptr, Epilogue epilogue = nullptr) {
    constexpr Index width = 2048, inner = 512, tile = q8_panel_n, input_blocks = width / 32;
    constexpr Index hidden_blocks = inner / 32, batch = 256;
    alignas(64) ActivationBlock local[hidden_blocks];
    auto *worker = schedule::team();
    auto *hidden = worker ? worker->shared_scratch<ActivationBlock>(hidden_blocks, 5).data() : local;
    ActivationReady ready(prepare);
    ready.run();
    schedule::parallel_all(inner / tile, [&](Index n) {
        float g[tile], u[tile];
        q8_dot(gate + n * input_blocks, activation, input_blocks, g);
        q8_dot(up + n * input_blocks, activation, input_blocks, u);
        apply(g, u, hidden[n]);
    });
    schedule::parallel_all(width / batch, [&](Index i) {
        float values[batch];
        for (Index n = 0; n < batch / tile; ++n)
            q8_dot(down + (i * batch / tile + n) * hidden_blocks, hidden, hidden_blocks, values + n * tile);
        if (out) std::copy_n(values, batch, out + i * batch);
        if constexpr (!std::is_same_v<Epilogue, std::nullptr_t>) epilogue(i * batch, batch, values);
    });
    return true;
}

template<class ApplySigmoid, class Prepare = std::nullptr_t>
bool q8_hc_up_pre_mix_row(const Q8PanelV2 *weight, const ActivationBlock *activation, const float *streams,
                         const float *scale, bool uniform_scale, float alpha, float *out,
                         ApplySigmoid sigmoid, Prepare prepare = nullptr) {
    constexpr Index width = 2048, blocks = 256 / 32;
    ActivationReady ready(prepare);
    ready.run();
    schedule::parallel_all(width / q8_panel_n, [&](Index tile) {
        float sum[q8_panel_n]{};
        const Index first = tile * q8_panel_n;
        for (Index stream = 0; stream < 4; ++stream) {
            float p[q8_panel_n];
            const Index offset = stream * width + first;
            q8_dot(weight + offset / q8_panel_n * blocks, activation, blocks, p);
            sigmoid(p, q8_panel_n);
            for (Index i = 0; i < q8_panel_n; ++i) sum[i] = std::fma(streams[offset+i], p[i], sum[i]);
        }
        for (Index i = 0; i < q8_panel_n; ++i)
            out[first+i] = sum[i] * (uniform_scale ? alpha : scale ? scale[first+i] : 1.f);
    });
    return true;
}

} // namespace ftt::kernels::strided
