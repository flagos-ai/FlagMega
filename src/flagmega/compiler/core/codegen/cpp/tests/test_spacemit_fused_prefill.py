# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import platform
from pathlib import Path



from flagmega.compiler.core.codegen.cpp.tests.spacemit_support import _compile


def test_slot1_fusions_match_unfused_bitwise(tmp_path):
    model = Path("/proc/device-tree/model")
    native_k3 = platform.machine() == "riscv64" and model.is_file() and b"K3" in model.read_bytes().upper()
    _compile(tmp_path, r"""
#include <cassert>
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>
using namespace ftt::kernels::strided;

using Data = std::vector<float>;

Data values(Index size, unsigned seed) {
    Data data(size);
    for (auto &v : data) {
        seed = seed * 1664525u + 1013904223u;
        v = float(int(seed >> 16) - 32768) / 65536.f;
    }
    return data;
}

Tensor matrix(Data &v, Index rows, Index width) {
    return Tensor(reinterpret_cast<Byte *>(v.data()), Type::f32, {rows, width}, {width, 1});
}

Tensor streams(Data &v, Index rows, Index width) {
    return Tensor(reinterpret_cast<Byte *>(v.data()), Type::f32, {rows, 4, width}, {4 * width, width, 1});
}

void exact(const Data &actual, const Data &expected) {
    assert(actual.size() == expected.size());
    assert(std::all_of(actual.begin(), actual.end(), [](float v) { return std::isfinite(v); }));
    assert(std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)) == 0);
}

void post_rms(Index rows, bool inplace) {
    constexpr Index width = 2048;
    auto x = values(rows * 4 * width, 1), branch = values(rows * width, 2), beta = values(rows * 4, 3);
    auto mult = values(4 * width, 4), weight = values(width, 5), bias = values(width, 6);
    auto one = Data(1, 1.f), two = Data(4, 2.f);
    Data injected(x.size()), expected(x.size()), out(x.size()), actual_streams(x);
    const auto injected_tensor = matrix(injected, rows, 4 * width);
    const auto b = matrix(branch, rows, width), control = matrix(beta, rows, 4);
    const auto s1 = matrix(one, 1, 1), s2 = matrix(two, 1, 4);
    const auto affine = streams(mult, 1, width), w = matrix(weight, 1, width), z = matrix(bias, 1, width);
    hc_post_inject_add({matrix(x, rows, 4 * width), b, control, s1, s2}, {injected_tensor});
    rms_norm_mul({streams(injected, rows, width), affine, w, z}, {streams(expected, rows, width)}, 1e-6f);
    const auto output = matrix(actual_streams, rows, 4 * width);
    hc_post_inject_rms_norm({inplace ? output : matrix(x, rows, 4 * width), b, control, s1, s2, affine, w, z},
                            {output, streams(out, rows, width)}, 1e-6f);
    exact(actual_streams, injected);
    exact(out, expected);
}

void router() {
    constexpr Index width = 2048, experts = 256;
    auto x = values(width, 7), w = values(experts * width, 8);
    // Deliberate ties, including ties between more than eight experts.
    std::fill_n(w.begin(), 12 * width, 0.f);
    Data logits(experts), scores(8), expected(8);
    std::array<std::int32_t, 8> ids{}, expected_ids{};
    const auto input = matrix(x, 1, width), weights = matrix(w, experts, width);
    const auto dot = matrix(logits, 1, experts);
    const Tensor indices(reinterpret_cast<Byte *>(ids.data()), Type::i32, {1, 8}, {8, 1});
    const Tensor reference(reinterpret_cast<Byte *>(expected_ids.data()), Type::i32, {1, 8}, {8, 1});
    for (bool ties : {false, true}) {
        if (ties) std::fill(w.begin(), w.end(), 0.f);
        matmul({input, weights}, {dot}, false, true);
        for (auto scoring : {"softmax", "sigmoid"}) {
            for (bool normalize : {false, true}) {
                routing({dot}, {matrix(expected, 1, 8), reference}, 8, 1.25f, scoring, normalize);
                router_logits_top_k({input, weights}, {matrix(scores, 1, 8), indices}, 8, 1.25f, scoring, normalize);
                assert(ids == expected_ids);
                exact(scores, expected);
            }
        }
    }
    // Distinct negative logits around zero can produce the same rounded
    // softmax score, including across the eighth-place cutoff.
    std::fill(logits.begin(), logits.end(), -10.f);
    for (Index i = 0; i < 12; ++i) logits[i] = -float(11 - i) * 0x1p-29f;
    route_row(dot, matrix(expected, 1, 8), reference, 0, 8, 1.25f, "softmax", true);
    route_row_top8_256(dot, matrix(scores, 1, 8), indices, 1.25f, "softmax", true);
    assert(ids == expected_ids);
    exact(scores, expected);
}

void shared_mlp_epilogue() {
    constexpr Index width = 2048, hidden = 512, block = 34;
    auto x = values(width, 9), gate_weights = values(width, 10), moe = values(width, 11);
    Data mlp(width), expected(width), actual(width);
    const auto encoded = [](Index count, int seed) {
        std::vector<Byte> data(count * block);
        const _Float16 scale = 0.001f;
        for (Index i = 0; i < count; ++i) {
            auto *start = data.data() + i * block;
            std::memcpy(start, &scale, 2);
            for (Index j = 2; j < block; ++j) start[j] = Byte((seed * i + 3 * j) % 29 - 14);
        }
        return data;
    };
    auto gate = encoded(hidden * width / 32, 11), up = encoded(hidden * width / 32, 13);
    auto down = encoded(width * hidden / 32, 17);
    const auto packed = [](std::vector<Byte> &data, Index rows, Index inner) {
        const Index bytes = inner / 32 * block;
        return Tensor(data.data(), Type::u8, {rows, bytes}, {bytes, 1});
    };
    const auto input = matrix(x, 1, width), gw = matrix(gate_weights, 1, width), residual = matrix(moe, 1, width);
    const auto g = packed(gate, hidden, width), u = packed(up, hidden, width), d = packed(down, width, hidden);
    const auto intermediate = matrix(mlp, 1, width), nil = Tensor::scalar(0);
    shared_moe_mlp({input, g, nil, u, nil, d}, {intermediate}, "Q8_0", "q8_0_rne_f32");
    assert(std::any_of(mlp.begin(), mlp.end(), [](float v) { return v != 0.f; }));
    sigmoid_scale_add_dot({residual, intermediate, input, gw}, {matrix(expected, 1, width)});
    shared_moe_mlp_add_gate({input, g, nil, u, nil, d, residual, gw}, {matrix(actual, 1, width)},
                            "Q8_0", "q8_0_rne_f32");
    exact(actual, expected);
    auto original = values(4 * width, 32), control = values(4, 33);
    auto one = Data{0.75f}, two = Data{1.1f, 1.2f, .8f, .9f};
    auto injected = Data(4 * width), inplace = original, separate = Data(4 * width);
    const auto src = matrix(original, 1, 4 * width), inout = matrix(inplace, 1, 4 * width);
    const auto inject = matrix(control, 1, 4), s1 = matrix(one, 1, 1), s2 = matrix(two, 1, 4);
    hc_post_inject_add({src, matrix(expected, 1, width), inject, s1, s2}, {matrix(injected, 1, 4 * width)});
    shared_moe_mlp_add_inject({input, g, nil, u, nil, d, residual, gw, src, inject, s1, s2},
                              {matrix(separate, 1, 4 * width)}, "Q8_0", "q8_0_rne_f32");
    exact(separate, injected);
    shared_moe_mlp_add_inject({input, g, nil, u, nil, d, residual, gw, inout, inject, s1, s2},
                              {inout}, "Q8_0", "q8_0_rne_f32");
    exact(inplace, injected);
    shared_moe_mlp_add_gate({input, g, nil, u, nil, d, residual, gw}, {residual}, "Q8_0", "q8_0_rne_f32");
    exact(moe, expected);
}

void hc_up(bool q8, bool activate, bool alias, Index rows) {
    constexpr Index width = 2048, n = 4 * width, k = 256, packed = 272;
    auto src = values(rows * n, 19), x = values(rows * k, 21), scale = values(width, 22);
    auto raw = values(n * k, 23), activated = Data(rows * k), gate = Data(rows * n);
    auto expected = Data(rows * width), output = Data(rows * width);
    auto inplace = src;
    auto activation_scale = Data{.75f};
    std::vector<Byte> bytes(n * packed);
    std::vector<ftt::bfloat16_t> bf16(n * k);
    for (Index i = 0; i < n * 8; ++i) {
        auto *p = bytes.data() + i * 34;
        const _Float16 s = .002f;
        std::memcpy(p, &s, 2);
        for (Index j = 2; j < 34; ++j) p[j] = Byte((i + 7 * j) % 37 - 18);
    }
    for (Index i = 0; i < n * k; ++i) bf16[i] = ftt::to_bfloat16(raw[i]);
    const auto weight = q8 ? Tensor(bytes.data(), Type::u8, {n, packed}, {packed, 1})
        : Tensor(reinterpret_cast<Byte *>(bf16.data()), Type::bf16, {n, k}, {k, 1});
    const auto input = matrix(x, rows, k), a = matrix(activated, rows, k);
    const auto factor = matrix(activation_scale, 1, 1), mix_scale = matrix(scale, 1, width);
    if (activate) slice_scale_silu({input, factor}, {a});
    const auto gates = matrix(gate, rows, n);
    if (q8) quantized_matmul({activate ? a : input, weight}, {gates}, "Q8_0", "q8_0_rne_f32");
    else matmul({activate ? a : input, weight}, {gates}, false, true);
    hc_pre_mix_reduce({streams(src, rows, width), gates, mix_scale}, {matrix(expected, rows, width)});
    const auto target = matrix(alias ? inplace : output, rows, width);
    const auto activations = streams(alias ? inplace : src, rows, width);
    const auto kernel = q8 ? hc_up_pre_mix_q8 : hc_up_pre_mix_bf16;
    if (activate) kernel({activations, input, weight, factor, mix_scale}, {target}, true);
    else kernel({activations, input, weight, mix_scale}, {target}, false);
    if (alias) {
        assert(std::equal(inplace.begin() + width, inplace.end(), src.begin() + width));
        inplace.resize(width);
    }
    exact(alias ? inplace : output, expected);
}

int main() {
    post_rms(1, false);
    post_rms(1, true);
    post_rms(3, true);
    router();
    shared_mlp_epilogue();
    for (bool q8 : {false, true}) {
        hc_up(q8, false, false, 1);
        hc_up(q8, true, true, 1);
        hc_up(q8, true, false, 2);
    }
}
""", native_k3=native_k3)


def test_super_blocks_match_separate_ops_bitwise_on_host(tmp_path):
    _compile(tmp_path, r"""
#include <cassert>
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>
#include <ftt/arch/spacemit/runtime.h>
using namespace ftt::kernels::strided;
using Data = std::vector<float>;

Data values(Index count, int seed) {
    Data result(count);
    for (Index i = 0; i < count; ++i) result[i] = float((i * 37 + seed * 53 + i / 32) % 127 - 63) / 128;
    return result;
}
Tensor row(Data &data) {
    const Index width = data.size();
    return Tensor(reinterpret_cast<Byte *>(data.data()), Type::f32, {1, width}, {width, 1});
}
void exact(const Data &actual, const Data &expected) {
    assert(actual.size() == expected.size());
    assert(std::all_of(actual.begin(), actual.end(), [](float x) { return std::isfinite(x); }));
    assert(std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)) == 0);
}

struct Weight {
    std::vector<Byte> bytes;
    Index cols, stride;
    std::vector<Q8PanelV2> panels;
    Type type;
    Weight(Index n, Index k, bool quantized) : bytes(n * (quantized ? k / 32 * 34 : k * 2)),
        cols(n), stride(quantized ? k / 32 * 34 : k), type(quantized ? Type::u8 : Type::bf16) {
        if (quantized) {
            for (Index i = 0; i < n * k / 32; ++i) {
                const _Float16 d = .001f * (1 + i % 5);
                auto *block = bytes.data() + i * 34;
                std::memcpy(block, &d, 2);
                for (Index j = 0; j < 32; ++j) block[2 + j] = Byte((i * 7 + j * 13) % 57 - 28);
            }
        } else {
            auto data = values(n * k, 21);
            for (Index i = 0; i < n * k; ++i) {
                const auto value = ftt::to_bfloat16(data[i]);
                std::memcpy(bytes.data() + i * 2, &value, 2);
            }
        }
    }
    void compact() {
        const Index blocks = stride / 32, tiles = (cols + 31) / 32;
        panels.resize(tiles * blocks);
        const auto *weights = reinterpret_cast<const std::uint16_t *>(bytes.data());
        for (Index tile = 0; tile < tiles; ++tile)
            assert(pack_dense_q8_tile(panels.data() + tile * blocks, weights + tile * 32 * stride, stride,
                                      int(std::min<Index>(32, cols - tile * 32))));
    }
    Tensor tensor() {
        return Tensor(bytes.data(), type, {cols, stride}, {stride, 1},
                      panels.empty() ? nullptr : static_cast<const Byte *>(tag_dense_q8_panel(panels.data())));
    }
    Tensor q8_tensor() {
        return Tensor(nullptr, Type::u8, {cols, stride / 32 * 34}, {stride / 32 * 34, 1}, reinterpret_cast<const Byte *>(panels.data()));
    }
};

void moe(bool compact) {
    constexpr Index width = 2048, hidden = 512, routes = 8, experts = 256;
    auto activation = values(width, 1), router = Data(experts * width, 0.f);
    auto shared_gate = values(width, 3), control = values(4, 4), one = Data{.75f}, two = values(4, 6);
    auto streams = values(4 * width, 7), expected = streams, actual = streams;
    Weight g(hidden, width, true), u(hidden, width, true), d(width, hidden, true);
    const auto bank = [](Index k, Index n) {
        const Index stride = k / 256 * 144;
        std::vector<Byte> data(routes * n * stride);
        for (Index at = 0; at < Index(data.size()); at += 144) {
            const _Float16 scale = .002f;
            std::memcpy(data.data() + at, &scale, 2);
            std::memcpy(data.data() + at + 2, &scale, 2);
            for (Index j = 4; j < 16; ++j) data[at + j] = 1 + (at / 144 + j) % 15;
            for (Index j = 16; j < 144; ++j) data[at + j] = Byte(at / 144 + 13 * j);
        }
        return data;
    };
    auto gate_bank = bank(width, hidden), up_bank = bank(width, hidden), down_bank = bank(hidden, width);
    const auto q4_tensor = [](auto &data, Index k, Index n) {
        const Index stride = k / 256 * 144;
        return Tensor(data.data(), Type::u8, {routes, n, stride}, {n * stride, stride, 1});
    };
    const auto bg = q4_tensor(gate_bank, width, hidden), bu = q4_tensor(up_bank, width, hidden);
    const auto bd = q4_tensor(down_bank, hidden, width);
    std::vector<Q8PanelV2> panels(experts / 32 * (width / 32));
    auto *raw_router = reinterpret_cast<Byte *>(router.data());
    const Tensor router_weight(raw_router, Type::f32, {experts, width}, {width, 1},
                               compact ? static_cast<const Byte *>(tag_dense_q8_panel(panels.data())) : nullptr);
    const Tensor packed_router(nullptr, Type::u8, {experts, width / 32 * 34}, {width / 32 * 34, 1}, reinterpret_cast<const Byte *>(panels.data()));
    Data logits(experts);
    const auto x = row(activation), alpha = row(shared_gate), beta = row(control), s1 = row(one), s2 = row(two);
    const Tensor nil;
    Data scores(routes), routed(width);
    std::array<Index, routes> id_data;
    const Tensor ids(reinterpret_cast<Byte *>(id_data.data()), Type::i64, {1, routes}, {routes, 1});
    for (bool wide_ids : {true, false}) {
        if (!wide_ids) {
            // Select the same experts in reverse order, with a gap at the cutoff.
            for (Index i = 0; i < routes; ++i) router[i * width] = float(i + 1) / activation[0];
        }
        if (compact) {
            for (Index tile = 0; tile < experts / 32; ++tile)
                assert(pack_dense_q8_tile(panels.data() + tile * (width / 32),
                                          router.data() + tile * 32 * width, width, 32));
        }
        for (auto scoring : {"softmax", "sigmoid"}) {
            expected = actual = streams;
            if (compact) {
                quantized_matmul({x, packed_router}, {row(logits)}, "Q8_0", "q8_0_rne_f32");
                route_row(row(logits), row(scores), ids, 0, routes, 1.25f, scoring, true);
            } else {
                router_logits_top_k({x, router_weight}, {row(scores), ids}, routes, 1.25f, scoring, true);
            }
            for (Index i = 0; i < routes; ++i) assert(id_data[i] == (wide_ids ? i : routes - 1 - i));
            routed_moe_mlp({x, ids, bg, bu, bd, row(scores)}, {row(routed)}, "Q4_K", "q8_1_rne_hp");
            assert(std::any_of(routed.begin(), routed.end(), [](float x) { return x != 0.f; }));
            const auto ref = row(expected), dest = row(actual);
            shared_moe_mlp_add_inject({x, g.tensor(), nil, u.tensor(), nil, d.tensor(), row(routed), alpha, ref, beta, s1, s2},
                                     {ref}, "Q8_0", "q8_0_rne_f32");
            moe_super_block({x, router_weight, bg, bu, bd, g.tensor(), u.tensor(), d.tensor(), alpha, dest, beta, s1, s2},
                            {dest}, routes, 1.25f, scoring, true, wide_ids);
            exact(actual, expected);
        }
    }
}

void hc(bool quantized, bool compact = false) {
    constexpr Index width = 2048, n = 8192;
    auto source = values(n, 8), branch = values(width, 9), control = values(4, 10);
    auto scale = values(width, 11), bias = values(width, 12), mult = values(n, 13);
    auto one = Data{.75f}, two = values(4, 14), slice_scale = values(256, 15);
    Data expected(width), actual(width), norm(n), retained(n), expected_down(260), actual_down(260), up_input(256);
    Data expected_streams(source), actual_streams(source);
    constexpr float epsilon = 1e-6f;
    Weight dw(260, n, quantized), uw(n, 256, quantized);
    if (compact) {
        dw.compact();
        uw.compact();
    }
    const auto as_streams = [](Data &data) {
        return Tensor(reinterpret_cast<Byte *>(data.data()), Type::f32, {1, 4, width}, {n, width, 1});
    };
    const auto multiplier = as_streams(mult), affine = row(scale), b = row(bias), s = row(slice_scale);
    const auto ref = row(expected_streams), dest = row(actual_streams);
    const Tensor crop(reinterpret_cast<Byte *>(expected_down.data()), Type::f32, {1, 256}, {260, 1});
    const auto tail = [](Data &data) {
        return Tensor(reinterpret_cast<Byte *>(data.data() + 256), Type::f32, {1, 4}, {260, 1});
    };
    if (quantized) {
        rms_norm_mul({as_streams(source), multiplier, affine, b}, {as_streams(norm)}, epsilon);
        quantized_matmul({row(norm), dw.tensor()}, {row(expected_down)}, "Q8_0", "q8_0_rne_f32");
        slice_scale_silu({crop, s}, {row(up_input)});
        hc_up_pre_mix_q8({as_streams(norm), row(up_input), uw.tensor(), row(one)}, {row(expected)}, false);
        attn_hc_pre_block({dw.tensor(), uw.tensor(), s, row(one), as_streams(source), multiplier, affine, b},
                          {row(actual), row(actual_down), as_streams(retained)}, epsilon, true);
        exact(retained, norm);
        exact(actual, expected);
        exact(actual_down, expected_down);
        std::fill(actual.begin(), actual.end(), std::numeric_limits<float>::quiet_NaN());
        std::fill(actual_down.begin(), actual_down.end(), std::numeric_limits<float>::quiet_NaN());
        attn_hc_pre_block({dw.tensor(), uw.tensor(), s, row(one), as_streams(source), multiplier, affine, b},
                          {row(actual), row(actual_down)}, epsilon, true);
    } else {
        // The old injection tail can share all four addresses with the new tail.
        std::copy(control.begin(), control.end(), actual_down.begin() + 256);
        hc_post_inject_rms_norm({ref, row(branch), row(control), row(one), row(two), multiplier, affine, b},
                                {ref, as_streams(norm)}, epsilon);
        if (compact) quantized_matmul({row(norm), dw.q8_tensor()}, {row(expected_down)}, "Q8_0", "q8_0_rne_f32");
        else matmul({row(norm), dw.tensor()}, {row(expected_down)}, false, true);
        slice_scale_silu({crop, s}, {row(up_input)});
        if (compact) hc_up_pre_mix_q8({as_streams(norm), row(up_input), uw.q8_tensor()}, {row(expected)}, false);
        else hc_up_pre_mix_bf16({as_streams(norm), row(up_input), uw.tensor()}, {row(expected)}, false);
        mlp_hc_pre_block({dw.tensor(), uw.tensor(), s, dest, row(branch), tail(actual_down),
                         row(one), row(two), multiplier, affine, b}, {row(actual), row(actual_down), dest}, epsilon, false);
        exact(actual_streams, expected_streams);
    }
    exact(actual, expected);
    exact(actual_down, expected_down);
}

void qsa(bool compact) {
    auto x = values(2048, 16);
    Data shared(512), expected(512), key(128);
    Weight key_weight(128, 2048, false), query_weight(512, 2048, false);
    if (compact) {
        key_weight.compact();
        query_weight.compact();
    }
    const auto project = [&](Weight &weight, Data &out) {
        if (compact) quantized_matmul({row(x), weight.q8_tensor()}, {row(out)}, "Q8_0", "q8_0_rne_f32");
        else matmul({row(x), weight.tensor()}, {row(out)}, false, true);
    };
    struct State {
        std::array<ftt::bfloat16_t, 2 * 4 * 128> cache{};
        std::array<int, 2> starts{-1, -1};
        int length = 1, mapping = -1, blocks = 0;
        Tensor kv() {
            return Tensor(reinterpret_cast<Byte *>(cache.data()), Type::bf16,
                          {1, 1, 2, 4, 1, 128}, {1024, 1024, 512, 128, 128, 1});
        }
        Tensor ints(int *p, Index count) { return Tensor(reinterpret_cast<Byte *>(p), Type::i32, {count}, {1}); }
        Tensor start() { return ints(starts.data(), 2); }
        Tensor len() { return ints(&length, 1); }
        Tensor map() { return ints(&mapping, 1); }
        Tensor block() { return ints(&blocks, 1); }
    };
    for (int advance : {0, 1}) {
        State reference, actual, serial;
        const auto layer = Tensor::scalar(0), step = Tensor::scalar(advance);
        const Tensor slots(reinterpret_cast<Byte *>(key.data()), Type::f32, {1, 1, 128}, {128, 128, 1});
        project(key_weight, key);
        cache_update({slots, reference.kv(), reference.start(), reference.len(), reference.map(), reference.block(),
                      layer, step}, {reference.kv(), reference.start(), reference.len(), reference.map(),
                                    reference.block()}, "key");
        project(query_weight, expected);
        qsa_bf16_pair_cached({row(x), key_weight.tensor(), query_weight.tensor(), actual.kv(), actual.start(),
                             actual.len(), actual.map(), actual.block(), layer, step},
                            {row(shared), actual.kv(), actual.start(), actual.len(), actual.map(), actual.block()}, "key");
        qsa_cache_key_row(row(key), {row(x), key_weight.tensor(), query_weight.tensor(), serial.kv(), serial.start(),
                                   serial.len(), serial.map(), serial.block(), layer, step},
                          {row(shared), serial.kv(), serial.start(), serial.len(), serial.map(), serial.block()});
        exact(shared, expected);
        for (const auto *state : {&actual, &serial}) {
            assert(state->starts == reference.starts && state->length == reference.length &&
                   state->mapping == reference.mapping && state->blocks == reference.blocks);
            assert(std::memcmp(state->cache.data(), reference.cache.data(), sizeof(state->cache)) == 0);
        }
    }
}

int main() {
    moe(false);
    moe(true);
    hc(false);
    hc(false, true);
    hc(true);
    qsa(false);
    qsa(true);
}
""")
