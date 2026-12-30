# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0




from flagmega.compiler.core.codegen.cpp.tests.spacemit_support import _compile


def test_fused_kernels_against_unfused_and_single_row(tmp_path):
    _compile(tmp_path, """
#include <cassert>
#include <vector>
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>

using namespace ftt::kernels::strided;
using Data = std::vector<float>;

Tensor tensor(Data &data, std::initializer_list<Index> shape,
              std::initializer_list<Index> strides, Index start = 0) {
    return Tensor(reinterpret_cast<Byte *>(data.data() + start), Type::f32, shape, strides);
}

Data values(Index count, int phase) {
    Data result(count);
    for (Index i = 0; i < count; ++i) result[i] = float((i * 19 + phase) % 257 - 128) / 87.f;
    return result;
}

void check(const Data &actual, const Data &expected) {
    assert(actual.size() == expected.size());
    for (Index i = 0; i < Index(actual.size()); ++i)
        assert(std::abs(actual[i] - expected[i]) <= 4e-6f * (1 + std::abs(expected[i])));
}

void test(Index rows) {
    constexpr Index width = 2048, packed = 4 * width;
    auto x = values(rows * packed, 5), u = values(rows * packed, 13), branch = values(rows * width, 9);
    auto down = values(rows * 260, 21), scale = values(packed, 31), bias = values(width, 41);
    auto gate = values(rows, 15);
    Data s1{.25f}, s2{2.f}, norm_weights(width, 1.f), no_bias(width, 0.f);
    Data mixed(rows * width), staged(rows * width), activated(rows * 256), normalized(rows * packed);
    Data post = x, shared = branch, swiglu(rows * 512);
    Data ref_mixed(mixed.size()), ref_active(activated.size()), ref_norm(normalized.size());
    Data ref_post(post.size()), ref_shared(shared.size()), ref_swiglu(swiglu.size());
    const Tensor a = tensor(x, {rows, 4, width}, {packed, width, 1});
    const Tensor u4 = tensor(u, {rows, packed}, {packed, 1});
    const Tensor branch_t = tensor(branch, {rows, width}, {width, 1});
    const Tensor s1_t = tensor(s1, {1}, {1}), s2_t = tensor(s2, {1}, {1});
    const Tensor scale_t = tensor(scale, {1, 4, width}, {packed, width, 1});
    const Tensor identity = tensor(norm_weights, {width}, {1});
    const Tensor general = tensor(scale, {width}, {1});
    const Tensor zero = tensor(no_bias, {width}, {1}), b = tensor(bias, {width}, {1});
    const Tensor down_tail = tensor(down, {rows, 4}, {260, 1}, 256);
    const Tensor down_head = tensor(down, {rows, 256}, {260, 1});
    const Tensor a512 = tensor(x, {rows, 512}, {512, 1}), u512 = tensor(u, {rows, 512}, {512, 1});
    const Tensor post_t = tensor(post, {rows, packed}, {packed, 1});
    const Tensor shared_t = tensor(shared, {rows, width}, {width, 1});
    hc_post_inject_add({post_t, branch_t, down_tail, s1_t, s2_t}, {post_t});
    rms_norm_mul({a, scale_t, general, b}, {tensor(normalized, {rows, 4, width}, {packed, width, 1})}, 1e-6f);
    hc_pre_mix_reduce({a, u4, s1_t}, {tensor(mixed, {rows, width}, {width, 1})});
    sigmoid_scale_add({shared_t, branch_t, tensor(gate, {rows, 1}, {1, 1})}, {shared_t});
    slice_scale_silu({down_head, s1_t}, {tensor(activated, {rows, 256}, {256, 1})});
    silu_mul({a512, u512}, {tensor(swiglu, {rows, 512}, {512, 1})});
    auto recycled = u;
    hc_pre_mix_reduce_staged({a, tensor(recycled, {rows, packed}, {packed, 1}), s1_t},
                             {tensor(recycled, {rows, width}, {width, 1}, 3 * rows * width)});
    std::copy_n(recycled.end() - staged.size(), staged.size(), staged.begin());
    assert(staged == mixed);

    for (Index t = 0; t < rows; ++t) {
        for (Index s = 0; s < 4; ++s) {
            const Index at = t * packed + s * width;
            const float beta = 2.f * ftt::sigmoid(down[t * 260 + 256 + s] * .25f);
            float square = 0;
            for (Index j = 0; j < width; ++j) square += x[at + j] * x[at + j];
            const float inverse = 1.f / std::sqrt(square / width + 1e-6f);
            for (Index j = 0; j < width; ++j) {
                ref_post[at + j] = x[at + j] + beta * branch[t * width + j];
                ref_norm[at + j] = (x[at + j] * inverse * scale[j] + bias[j]) * scale[s * width + j];
                ref_mixed[t * width + j] += x[at + j] * ftt::sigmoid(u[at + j]);
            }
        }
        for (Index j = 0; j < width; ++j) {
            const Index i = t * width + j;
            ref_mixed[i] *= .25f;
            ref_shared[i] = branch[i] + branch[i] * ftt::sigmoid(gate[t]);
        }
        for (Index j = 0; j < 256; ++j) ref_active[t * 256 + j] = ftt::silu(down[t * 260 + j] * .25f);
        for (Index j = 0; j < 512; ++j) ref_swiglu[t * 512 + j] = ftt::silu(x[t * 512 + j]) * u[t * 512 + j];
    }
    check(post, ref_post);
    check(normalized, ref_norm);
    check(mixed, ref_mixed);
    check(shared, ref_shared);
    check(activated, ref_active);
    check(swiglu, ref_swiglu);

    Data stats(rows * 4), normed(rows * packed), expected(rows * packed);
    const Tensor stats_t = tensor(stats, {rows, 4}, {4, 1});
    const Tensor normed_t = tensor(normed, {rows, 4, width}, {packed, width, 1});
    norm_stats({a}, {stats_t}, -1, false);
    norm_apply({a, stats_t, identity, zero}, {normed_t}, -1, 1e-6f, false);
    mul({normed_t, scale_t}, {tensor(expected, {rows, 4, width}, {packed, width, 1})});
    rms_norm_mul({a, scale_t, identity, zero}, {tensor(normalized, {rows, 4, width}, {packed, width, 1})}, 1e-6f);
    assert(expected == normalized);

    // Compare the same token positions under the single-row dispatch.
    if (rows == 16) for (Index t = 0; t < rows; ++t) {
        Data out_packed(packed), out_width(width), out_256(256), out_512(512);
        const Tensor a_row = tensor(x, {1, 4, width}, {packed, width, 1}, t * packed);
        const Tensor stream_row = tensor(x, {1, packed}, {packed, 1}, t * packed);
        const Tensor branch_row = tensor(branch, {1, width}, {width, 1}, t * width);
        const auto eq = [t](const Data &row, const Data &batch) {
            assert(std::equal(row.begin(), row.end(), batch.begin() + t * row.size()));
        };
        hc_post_inject_add({stream_row, branch_row, tensor(down, {1, 4}, {260, 1}, t * 260 + 256), s1_t, s2_t},
                           {tensor(out_packed, {1, packed}, {packed, 1})});
        eq(out_packed, post);
        rms_norm_mul({a_row, scale_t, identity, zero}, {tensor(out_packed, {1, 4, width}, {packed, width, 1})},
                     1e-6f);
        eq(out_packed, normalized);
        hc_pre_mix_reduce({a_row, tensor(u, {1, packed}, {packed, 1}, t * packed), s1_t},
                          {tensor(out_width, {1, width}, {width, 1})});
        eq(out_width, mixed);
        sigmoid_scale_add({branch_row, branch_row, tensor(gate, {1, 1}, {1, 1}, t)},
                          {tensor(out_width, {1, width}, {width, 1})});
        eq(out_width, shared);
        slice_scale_silu({tensor(down, {1, 256}, {260, 1}, t * 260), s1_t},
                         {tensor(out_256, {1, 256}, {256, 1})});
        eq(out_256, activated);
        silu_mul({tensor(x, {1, 512}, {512, 1}, t * 512), tensor(u, {1, 512}, {512, 1}, t * 512)},
                 {tensor(out_512, {1, 512}, {512, 1})});
        eq(out_512, swiglu);
    }

    Data qg = values(rows * 8192, 56), query(rows * 4096), rope_ref(query.size()), rope(query.size());
    Data phase_cos(rows * 64, .9f), phase_sin(rows * 64, .4f), rope_weights(256, 1.f);
    for (Index head = 0; head < rows * 16; ++head)
        std::copy_n(qg.data() + head * 512, 256, query.data() + head * 256);
    const Tensor cosine = tensor(phase_cos, {rows, 64}, {64, 1});
    const Tensor sine = tensor(phase_sin, {rows, 64}, {64, 1});
    const Tensor w = tensor(rope_weights, {256}, {1});
    const Tensor view = tensor(qg, {rows, 16, 256}, {8192, 512, 1});
    norm_rope({view, w, cosine, sine}, {tensor(rope, {rows, 16, 256}, {4096, 256, 1})}, 1e-6f, 128, 0.f);
    norm_rope({tensor(query, {rows, 16, 256}, {4096, 256, 1}), w, cosine, sine},
              {tensor(rope_ref, {rows, 16, 256}, {4096, 256, 1})}, 1e-6f, 128, 0.f);
    assert(rope == rope_ref);

    if (rows == 1) {
        auto in_place = x;
        hc_pre_mix_reduce({tensor(in_place, {1, 4, width}, {packed, width, 1}), u4, s1_t},
                          {tensor(in_place, {1, width}, {width, 1})});
        assert(std::equal(mixed.begin(), mixed.end(), in_place.begin()));
        assert(std::equal(x.begin() + width, x.end(), in_place.begin() + width));

        // Reuse both addresses with changed interior values.
        norm_weights[width / 2] = .75f;
        no_bias[width / 2 + 1] = .125f;
        norm_apply({a, stats_t, identity, zero}, {normed_t}, -1, 1e-6f, false);
        mul({normed_t, scale_t}, {tensor(expected, {rows, 4, width}, {packed, width, 1})});
        rms_norm_mul({a, scale_t, identity, zero},
                     {tensor(normalized, {rows, 4, width}, {packed, width, 1})}, 1e-6f);
        assert(expected == normalized);
    }
}

int main() {
    for (Index rows : {1, 7, 8, 16, 512}) test(rows);
}
""")


def test_hc_pre_mix_decode_tile_width(tmp_path):
    _compile(tmp_path, """
#include <cassert>
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>

int main() {
    using namespace ftt::kernels::strided;
    constexpr Index width = 2049;
    std::atomic<int> tiles{0};
    fused_hc_ranges(1, width, 4 * width, [&](Index row, Index begin, Index end) {
        assert(row == 0 && begin % 256 == 0 && end == std::min(begin + 256, width));
        ++tiles;
    });
    assert(tiles == 9);
}
""")


def test_k3_fused_routed_and_gate_dot_match_unfused(tmp_path):
    _compile(tmp_path, r"""
#include <cassert>
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>
using namespace ftt::kernels::strided;

int main() {
    constexpr Index experts = 8, k = 8, width = 256, cols = 37;
    std::vector<float> input(2 * width), hidden(2 * k * width), expected(2 * cols), actual(2 * cols);
    std::vector<Index> ids(2 * k);
    std::vector<float> scores(2 * k);
    std::vector<Byte> gate(experts * width * 144), up(gate.size()), down(experts * cols * 144);
    const auto fill_bank = [](std::vector<Byte> &bank, int seed) {
        for (std::size_t i = 0; i < bank.size(); i += 144) {
            const _Float16 d = .001f, minimum = .0003f;
            std::memcpy(bank.data() + i, &d, 2);
            std::memcpy(bank.data() + i + 2, &minimum, 2);
            for (std::size_t b = 4; b < 144; ++b) bank[i + b] = (i / 144 * 7 + b * seed) % 255;
        }
    };
    fill_bank(gate, 2);
    fill_bank(up, 3);
    fill_bank(down, 5);
    for (Index i = 0; i < 2 * width; ++i) input[i] = float(i % 61 - 32) / 63;
    for (Index i = 0; i < 2 * k; ++i) scores[i] = float(i % k + 1) / 36;
    const Tensor g(gate.data(), Type::u8, {experts, width, 144}, {width * 144, 144, 1});
    const Tensor u(up.data(), Type::u8, {experts, width, 144}, {width * 144, 144, 1});
    const Tensor d(down.data(), Type::u8, {experts, cols, 144}, {cols * 144, 144, 1});
    const auto test = [&](Index tokens, bool repeat) {
        for (Index i = 0; i < tokens * k; ++i) ids[i] = (7 - i % k) % (repeat ? 4 : 8);
        const Tensor x(reinterpret_cast<Byte *>(input.data()), Type::f32, {tokens, width}, {width, 1});
        const Tensor route(reinterpret_cast<Byte *>(ids.data()), Type::i64, {tokens, k}, {k, 1});
        const Tensor prob(reinterpret_cast<Byte *>(scores.data()), Type::f32, {tokens, k}, {k, 1});
        const Tensor temp(reinterpret_cast<Byte *>(hidden.data()), Type::f32, {tokens * k, width}, {width, 1});
        const Tensor reference(reinterpret_cast<Byte *>(expected.data()), Type::f32, {tokens, cols}, {cols, 1});
        const Tensor result(reinterpret_cast<Byte *>(actual.data()), Type::f32, {tokens, cols}, {cols, 1});
        routed_gate_up({x, route, g, u}, {temp}, "Q4_K", "q8_1_rne_hp");
        routed_down({temp, route, d, prob}, {reference}, "Q4_K", "q8_1_rne_hp");
        routed_moe_mlp({x, route, g, u, d, prob}, {result}, "Q4_K", "q8_1_rne_hp");
        assert(std::any_of(expected.begin(), expected.begin() + tokens * cols, [](float v) { return v != 0.f; }));
        assert(std::memcmp(actual.data(), expected.data(), tokens * cols * sizeof(float)) == 0);
    };
    test(1, false);
    test(1, true);
    test(2, false);

    float dots[2]{}, shared[2 * cols], moe[2 * cols];
    for (Index i = 0; i < 2 * cols; ++i) {
        shared[i] = float(i - 33) / 87;
        moe[i] = float(i % 37) / 23;
    }
    const Tensor x(reinterpret_cast<Byte *>(input.data()), Type::f32, {2, width}, {width, 1});
    const Tensor w(reinterpret_cast<Byte *>(input.data() + width), Type::f32, {1, width}, {width, 1});
    const Tensor logits(reinterpret_cast<Byte *>(dots), Type::f32, {2, 1}, {1, 1});
    const Tensor s(reinterpret_cast<Byte *>(shared), Type::f32, {2, cols}, {cols, 1});
    const Tensor m(reinterpret_cast<Byte *>(moe), Type::f32, {2, cols}, {cols, 1});
    const Tensor reference(reinterpret_cast<Byte *>(expected.data()), Type::f32, {2, cols}, {cols, 1});
    matmul({x, w}, {logits}, false, true);
    sigmoid_scale_add({m, s, logits}, {reference});
    sigmoid_scale_add_dot({m, s, x, w}, {m});
    assert(std::memcmp(moe, expected.data(), sizeof(moe)) == 0);
}
""")


def test_rms_norm_hc_down_numerical_parity(tmp_path):
    _compile(tmp_path, """
#include <cassert>
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>

int main() {
    using namespace ftt::kernels::strided;
    constexpr Index size = 8192, blocks = size / 32, bytes = blocks * 34, cols = 260;
    std::vector<float> x(size), normalized(size), retained(size), multiplier(size), scale(size), bias(size);
    std::vector<float> expected(cols), actual(cols);
    std::vector<Byte> weight(cols * bytes);
    for (Index i = 0; i < size; ++i) {
        x[i] = float((i * 19 + i / 32) % 73 - 36) / 32;
        multiplier[i] = float(i % 47 - 23) / 16;
        scale[i] = 1.f + float(i % 71) / 64;
        bias[i] = float(i % 13 - 6) / 128;
    }
    for (Index i = 0; i < cols * blocks; ++i) {
        const _Float16 d = 0.001f * (1 + i % 7);
        std::memcpy(weight.data() + i * 34, &d, 2);
        for (Index j = 0; j < 32; ++j) weight[i * 34 + 2 + j] = Byte((i + 11 * j) % 127 - 63);
    }
    const Tensor w(weight.data(), Type::u8, {cols, bytes}, {bytes, 1});
    const auto matrix = [](auto &data, Index width) {
        return Tensor(reinterpret_cast<Byte *>(data.data()), Type::f32, {1, width}, {width, 1});
    };
    const auto streams = [&](auto &data, bool flat) {
        if (flat) return matrix(data, size);
        return Tensor(reinterpret_cast<Byte *>(data.data()), Type::f32, {1, 4, 2048}, {8192, 2048, 1});
    };
    for (bool flat : {false, true}) {
        const auto input = streams(x, flat), norm = streams(normalized, flat);
        const auto mult = streams(multiplier, flat);
        const auto s = matrix(scale, input.width()), b = matrix(bias, input.width());
        for (bool with_bias : {false, true}) {
            if (with_bias) rms_norm_mul({input, mult, s, b}, {norm}, 1e-6f);
            else rms_norm_mul({input, mult, s}, {norm}, 1e-6f);
            quantized_matmul({matrix(normalized, size), w}, {matrix(expected, cols)}, "Q8_0", "q8_0_rne_f32");
            if (with_bias) rms_norm_mul_q8_hc_down({w, input, mult, s, b}, {matrix(actual, cols)}, 1e-6f);
            else rms_norm_mul_q8_hc_down({w, input, mult, s}, {matrix(actual, cols)}, 1e-6f);
            assert(std::any_of(expected.begin(), expected.end(), [](float v) { return v != 0.f; }));
            assert(actual == expected);
            std::fill(actual.begin(), actual.end(), 0.f);
            if (with_bias)
                rms_norm_mul_q8_hc_down({w, input, mult, s, b}, {matrix(actual, cols), streams(retained, flat)}, 1e-6f);
            else
                rms_norm_mul_q8_hc_down({w, input, mult, s}, {matrix(actual, cols), streams(retained, flat)}, 1e-6f);
            assert(actual == expected);
            assert(retained == normalized);
        }
    }
}
""")
