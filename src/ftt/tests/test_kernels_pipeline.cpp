/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <ftt/ftt_v2.h>
#include <ftt/ops/matmul/matmul_partition.h>
#include <ftt/ops/norm/norm_partition.h>
#include <cassert>

using namespace ftt;
using namespace ftt::kernels;
constexpr exec_context<> serial{};

static void near(float actual, float expected, float tolerance = 0.00001f) {
    assert(__builtin_fabsf(actual - expected) <= tolerance);
}

struct deferred_dma {
    using ticket_type = size_t;
    int *destinations[7]{};
    int values[7]{};
    size_t submitted = 0;
    size_t completed = 0;

    void prefetch(int &dst, int value) {
        for (size_t i = completed; i < submitted; ++i) {
            assert(destinations[i] != &dst);
        }
        destinations[submitted] = &dst;
        values[submitted] = value;
    }
    ticket_type commit() { return submitted++; }
    void wait(ticket_type ticket) {
        assert(ticket == completed && ticket < submitted);
        *destinations[ticket] = values[ticket];
        ++completed;
    }
};

static void test_affine_normalization() {
    const auto layer = norm_from_sums<true>(4.0f, 20.0f, 2.0f);
    near(layer.mean, 2.0f);
    near(layer.variance, 6.0f);
    const auto rms = norm_from_sums<false>(4.0f, 20.0f, 2.0f);
    near(rms.mean, 0.0f);
    near(rms.variance, 10.0f);
    near(norm_from_sums<true>(4.0f, 7.999f, 2.0f).variance, 0.0f);

    const auto truncate = [](float value) { return float(static_cast<int>(value)); };
    near(affine_normalization<true>(5.5f, 3.0f, -1.0f, layer.mean, 0.5f, truncate), 2.0f);
    near(affine_normalization<false>(5.5f, 3.0f, -1.0f, layer.mean, 0.5f, truncate), 4.25f);

    using Policy = ukernels::u_affine_norm_row<generic_arch>;
    const float x[] = {2.0f, 3.5f}, scale[] = {2.0f, 4.0f}, bias[] = {1.0f, 3.0f};
    float output[2]{};
    Policy::apply<2>(x, scale, bias, output, layer.mean, 0.5f);
    near(output[0], 1.0f);
    near(output[1], 6.0f);
}

static void test_partition_folds() {
    const norm_partial partials[]{{4.0f, -2.0f}, {9.0f, 3.0f}, {16.0f, 4.0f}};
    const auto read_partial = [&](dim_t i) { return partials[i]; };
    const auto layer = norm_gather<true>(3, read_partial);
    near(layer.square, 29.0f);
    near(layer.sum, 5.0f);
    near(norm_gather<false>(3, read_partial).sum, 0.0f);

    near(stream_projection<2>(4, [](dim_t k, float &accumulator) {
        accumulator += float(k + 1);
    }), 10.0f);
}

struct test_cache_geometry {
    static constexpr dim_t value_offset = 6;

    static const float *key(const float *cache, const int *pages, dim_t, dim_t, dim_t token) {
        return cache + pages[token] * 2;
    }

    static void prefetch(const float *, const int *, dim_t, dim_t, dim_t, dim_t, dim_t) {}
};

static void test_buffered_attention() {
    const float query[] = {1.0f, 2.0f};
    const float cache[] = {1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f,
                           1.0f, 3.0f, 4.0f, 2.0f, 6.0f, 5.0f};
    const int pages[] = {2, 0, 1};
    float maximum, sum, values[2];
    const auto query_at = [&](dim_t d) { return &query[d]; };
    const auto value_at = [&](dim_t d) { return &values[d]; };
    const auto run = [&](dim_t begin, dim_t end) {
        return buffered_attention<generic_arch, 2, 3, test_cache_geometry>(
            query_at, cache, pages, 0, 0, begin, end, 1.0f, &maximum, &sum, value_at);
    };
    assert(run(0, 3));
    const float small = __builtin_expf(-2.0f), middle = __builtin_expf(-1.0f);
    near(maximum, 3.0f);
    near(sum, 1.0f + small + middle);
    near(values[0], 6.0f + small + 4.0f * middle);
    near(values[1], 5.0f + 3.0f * small + 2.0f * middle);
    assert(run(1, 1));
    assert(maximum == -__builtin_huge_valf());
    near(sum, 0.0f);
    near(values[0], 0.0f);
    near(values[1], 0.0f);
}

static void test_argmax_partitions() {
    const auto dispatch = [](auto run) {
        for (int part = 3; part >= 0; --part) run(part);
    };
    const float values[] = {1.0f, 5.0f, 5.0f, __builtin_nanf(""), 7.0f, __builtin_nanf("")};
    const auto best = argmax_partitions<generic_arch, 4>(values, 6, dispatch);
    assert(best.value != best.value && best.index == 3);
    const auto tied = argmax_partitions<generic_arch, 4>(values, 3, dispatch);
    assert(tied.value == 5.0f && tied.index == 1);

    dense_argmax_layout layout;
    float maximum = -__builtin_huge_valf();
    dim_t index = 3;
    const auto present = [](dim_t) { return true; };
    const auto logical = [](dim_t i) { return i; };
    const auto at = [&](dim_t i) { return values + i; };
    assert((try_argmax_dense<generic_arch, 3, 4>(present, at, logical, maximum, index, dispatch, layout)));
    assert(maximum == 5.0f && index == 1);
    assert(layout.base == values && layout.valid);

}

static void test_causal_conv1d_step() {
    const auto identity = [](float value) { return value; };
    float history[] = {1.0f, 99.0f, 2.0f, 99.0f, 3.0f, 99.0f};
    const float coefficients[] = {1.0f, 2.0f, 3.0f};
    const auto result = causal_conv1d_step<3, 3, 2, false, false>(
        4.0f, history, 2, coefficients, 1, identity, identity, identity);
    near(result, 19.0f);
    near(history[0], 2.0f);
    near(history[2], 3.0f);
    near(history[4], 4.0f);
    near(history[3], 99.0f);
}

static void test_pipeline() {
    memory::double_buffer_pipeline<3, int> pipe;
    for (size_t n : {size_t{0}, size_t{1}, size_t{7}}) {
        deferred_dma channel;
        size_t consumed = 0;
        pipe.run(n, channel,
            [](auto &dma, int &slot, size_t index) { dma.prefetch(slot, int(index * 11)); },
            [&](int value, size_t index) {
                assert(channel.submitted == size_t(min(dim_t(n), dim_t(index + 3))));
                assert(value == int(index * 11) && consumed++ == index);
            });
        assert(consumed == n && channel.completed == n && channel.submitted == n);
    }
}

struct test_matmul_arch {};
template <> struct ftt::ukernels::u_matmul_m1_policy<test_matmul_arch, void, float, float>
    : ftt::ukernels::u_matmul_policy<test_matmul_arch, void, float, float> {
    template <class A, class B> static float dot(float acc, const A &a, const B &b) {
        return 10 + u_matmul_policy::dot(acc, a, b);
    }
};

static void test_matmul() {
    auto a = make_fixed_tensor<float, 1, 3>();
    auto b = make_fixed_tensor<float, 3, 2>();
    auto c = make_fixed_tensor<float, 1, 2>();
    auto bias = make_fixed_tensor<float, 2>();
    a(0, 0) = 1; a(0, 1) = 2; a(0, 2) = 3;
    b(0, 0) = 1; b(1, 0) = 2; b(2, 0) = 3;
    b(0, 1) = -1; b(1, 1) = -2; b(2, 1) = -3;
    bias(0) = 4; bias(1) = 20;
    const auto post = post_ops::compose(post_ops::bias_add(bias.view()), [](float x) { return 2 * x; });
    matmul(exec_context<test_matmul_arch>{}, a.view(), b.view(), c, post);
    near(c(0, 0), 56);
    near(c(0, 1), 32);

    float as[17 * 37]{};
    float bs[3 * 37]{};
    float cs[17 * 3]{};
    auto left = make_tensor_view(as, make_shape(17, fixed_dim_v<37>));
    auto right = make_tensor_view(bs, fixed_shape_v<3, 37>);
    auto output = make_tensor_view(cs, make_shape(17, fixed_dim_v<3>));
    for (dim_t row = 0; row < 17; ++row) {
        for (dim_t k = 0; k < 37; ++k) {
            left(row, k) = float(row + k % 5);
        }
    }
    for (dim_t col = 0; col < 3; ++col) {
        for (dim_t k = 0; k < 37; ++k) {
            right(col, k) = float((col + 1) * (k % 3 - 1));
        }
    }
    for (dim_t team = 0; team < 3; ++team) {
        matmul<true>(exec_context<>{team, 3}, left, right, output);
    }
    for (dim_t row = 0; row < 17; ++row) {
        for (dim_t col = 0; col < 3; ++col) {
            float expected = 0;
            for (dim_t k = 0; k < 37; ++k) {
                expected += left(row, k) * right(col, k);
            }
            near(output(row, col), expected);
        }
    }

    auto batches = make_fixed_tensor<float, 2, 1, 3>();
    auto batch_out = make_fixed_tensor<float, 2, 1, 2>();
    tfill(batches, 1);
    matmul(serial, batches, b, batch_out,
        [](float v, const auto &i) { return v + float(i.at(0)); });
    near(batch_out(0, 0, 0), 6);
    near(batch_out(1, 0, 1), -5);
    auto empty_lhs = make_fixed_tensor<float, 1, 0>();
    auto empty_rhs = make_fixed_tensor<float, 0, 2>();
    matmul(serial, empty_lhs, empty_rhs, c);
    near(c(0, 0), 0);
}

static void test_quantized_and_grouped() {
    using namespace ftt::quant;
    using Layout = packed_panel_layout<1, 2, 2, 2>;
    uint8_t bytes[8 * q4_0::block_bytes]{};
    for (size_t n = 0; n < 2; ++n) {
        for (size_t k = 0; k < 3; ++k) {
            const auto block = Layout::block_index(n, k, 3);
            auto *out = bytes + block * q4_0::block_bytes;
            out[1] = 0x3c;
            for (size_t i = 2; i < q4_0::block_bytes; ++i) {
                out[i] = uint8_t(0x11 * (9 + n + k));
            }
        }
    }
    const quant_tensor_view<q4_0, fixed_shape_t<2, 96>, Layout> weights(bytes);
    static_assert(is_quant_tensor_v<decltype(weights)>);
    assert(weights.size_bytes() == sizeof(bytes) && weights.block(1, 2) == bytes + 5 * q4_0::block_bytes);
    float values[17 * 96]{};
    auto input = make_tensor_view(values, make_shape(17, fixed_dim_v<96>));
    auto result = make_fixed_tensor<float, 17, 2>();
    tfill(input, 1);
    quantized_matmul(serial, input, weights, result);
    for (dim_t row = 0; row < 17; ++row) {
        near(result(row, 0), 192);
        near(result(row, 1), 288);
    }
    auto single = make_fixed_tensor<float, 1, 2>();
    quantized_matmul(serial, input.slice<1>(0), weights, single);
    near(single(0, 1), 288);

    const int offsets[] = {0, 1, 1, 17};
    grouped_matmul(serial, input, make_tensor_view(offsets, fixed_shape_v<4>),
        [&](dim_t expert) {
            assert(expert == 0 || expert == 2);
            return weights;
        }, result, [](float x, const auto &index) { return x + float(index.at(0)); });
    near(result(16, 1), 304);

    const float a[] = {2, 3, 4};
    const float matrices[] = {5, 7};
    int dense_offsets[] = {0, 2, 3};
    auto dense_result = make_fixed_tensor<float, 3, 1>();
    const auto expert_weights = make_tensor_view(matrices, fixed_shape_v<2, 1, 1>);
    grouped_matmul(serial, make_tensor_view(a, make_shape(3, 1)), make_tensor_view(dense_offsets, fixed_shape_v<3>),
                   [&](dim_t i) { return expert_weights.view(make_dims(i)); }, dense_result);
    near(dense_result(0, 0), 10);
    near(dense_result(1, 0), 15);
    near(dense_result(2, 0), 28);
}

static void test_norm_and_reduce() {
    const float values[] = {3, 4, 1000, 1000};
    const auto input = make_tensor_view(values, make_shape(2, fixed_dim_v<2>));
    auto output = make_fixed_tensor<float, 2, 2>();
    float scale[] = {1, 2};
    const auto weights = make_tensor_view(scale, fixed_shape_v<2>);
    rms_norm(serial, input, weights, output, 0);
    near(output(0, 0), 3.0f / __builtin_sqrtf(12.5f));
    near(output(0, 1), 8.0f / __builtin_sqrtf(12.5f));
    layer_norm(serial, input, weights, weights, output, 0);
    near(output(0, 0), 0);
    near(output(0, 1), 4);
    l2_norm(serial, input, output, 0);
    near(output(0, 1), 0.8f);
    const auto residual = post_ops::residual_add(input);
    l2_norm(serial, input, output, 0, residual);
    near(output(0, 1), 4.8f);
    float sum_squares = 0;
    const auto square = post_ops::rms_acc(sum_squares);
    near(square(3), 3);
    near(sum_squares, 9);
    near(post_ops::silu{}(0), 0);
    near(post_ops::gelu{}(0), 0);
    near(post_ops::swiglu(input)(0, make_dims(0, 0)), 0);

    softmax(serial, input, output);
    near(output(0, 1), 1 / (1 + __builtin_expf(-1)));
    near(output(1, 0), 0.5f);
    auto sums = make_fixed_tensor<float, 2>();
    reduce<0>(serial, input, sums, 0.0f, [](float x, float y) { return x + y; });
    near(sums(0), 1003);
    near(sums(1), 1004);
    assert(argmax(output.row(1)) == 0 && sample(output.row(1), 0.75f) == 1);
    auto row = make_fixed_tensor<float, 32>();
    tfill(row, 1);
    uint8_t packed[quant::q8_1::block_bytes]{};
    post_ops::quantize_q8<>{}(row, packed);
    assert(packed[4] == 127 && packed[35] == 127);
}

static void test_recurrence() {
    float q[] = {1, 2, 3};
    float k[] = {1, 1, 1};
    float v[] = {2, 4, 6};
    float decay[] = {1, 0.5f, 0.25f};
    float beta[] = {1, 0.5f, 0.5f};
    const auto query = make_tensor_view(q, make_shape(3, fixed_dim_v<1>));
    const auto key = make_tensor_view(k, make_shape(3, fixed_dim_v<1>));
    const auto value = make_tensor_view(v, make_shape(3, fixed_dim_v<1>));
    const auto factors = make_tensor_view(decay, make_shape(3));
    const auto betas = make_tensor_view(beta, make_shape(3));
    auto state = make_fixed_tensor<float, 1, 1>();
    auto result = make_fixed_tensor<float, 3, 1>();
    gated_delta_rule<2>(serial, query, key, value, factors, betas, state, result);
    near(result(0, 0), 2);
    near(result(1, 0), 5);
    near(result(2, 0), 9.9375f);
    const auto saved = state(0, 0);
    tfill(state, 0);
    for (dim_t i = 0; i < 3; ++i) {
        gated_delta_rule(serial, query.slice<1>(i), key.slice<1>(i), value.slice<1>(i),
                         factors.slice<1>(i).unsqueeze(fixed_dims_v<1>), betas.slice<1>(i), state, result.slice<1>(i));
    }
    near(state(0, 0), saved);

    const float kernel[] = {1, 2, 3};
    auto history = make_fixed_tensor<float, 2, 1>();
    history(0, 0) = 4; history(1, 0) = 5;
    conv1d(serial, query, make_tensor_view(kernel, fixed_shape_v<1, 3>), history, result);
    near(result(0, 0), 17);
    near(result(1, 0), 13);
    near(result(2, 0), 14);
    near(history(0, 0), 2);
    near(history(1, 0), 3);
}

static void test_cache_attention() {
    const float data[] = {4, 7, 10};
    const int slots[] = {2, 0, -1};
    auto cache = make_fixed_tensor<float, 2, 2, 1>();
    kv_cache_update(serial, make_tensor_view(data, fixed_shape_v<3, 1>),
        make_tensor_view(slots, fixed_shape_v<3>), cache);
    near(cache(1, 0, 0), 4);
    near(cache(0, 0, 0), 7);
    near(cache(1, 1, 0), 0);
    const int page_table[] = {1, 0};
    const int sequences[] = {0, 0, 0};
    const int prefixes[] = {1, 3, 0};
    auto keys = make_fixed_tensor<float, 2, 2, 1>();
    auto acc = make_fixed_tensor<float, 3, 1>();
    auto output = make_fixed_tensor<float, 3, 1>();
    const auto queries = make_tensor_view(data, make_shape(3, fixed_dim_v<1>));
    ragged_paged_attention(serial, queries, keys, cache, make_tensor_view(page_table, fixed_shape_v<1, 2>),
        make_tensor_view(sequences, fixed_shape_v<3>), make_tensor_view(prefixes, fixed_shape_v<3>), 1, acc, output);
    near(output(0, 0), 4);
    near(output(1, 0), 11.0f / 3.0f);
    near(output(2, 0), 0);
}

static void test_routing_and_layout() {
    auto scores = make_fixed_tensor<float, 1, 4>();
    scores(0, 0) = 2; scores(0, 1) = 2; scores(0, 2) = 4; scores(0, 3) = 1;
    auto weights = make_fixed_tensor<float, 1, 2>();
    auto ids = make_fixed_tensor<int, 1, 2>();
    moe_route(serial, scores, weights, ids);
    assert(ids(0, 0) == 2 && ids(0, 1) == 0);
    near(weights(0, 0), 2.0f / 3.0f);
    auto masked = make_fixed_tensor<float, 4>();
    moe_group_mask(scores.row(0), masked, 2, 1);
    assert(masked(0) == -__builtin_huge_valf() && masked(2) == 4);
    auto experts = make_fixed_tensor<float, 1, 2, 1>();
    experts(0, 0, 0) = 3; experts(0, 1, 0) = 6;
    auto combined = make_fixed_tensor<float, 1, 1>();
    moe_combine(serial, experts, weights, combined);
    near(combined(0, 0), 4);

    auto gathered = make_fixed_tensor<float, 1, 2>();
    gather<1>(scores, ids.row(0), gathered);
    near(gathered(0, 0), 4);
    near(gathered(0, 1), 2);
    auto scattered = make_fixed_tensor<float, 1, 4>();
    scatter<1>(gathered, ids.row(0), scattered);
    near(scattered(0, 2), 4);
    near(scattered(0, 3), 0);
    auto joined = make_fixed_tensor<float, 1, 4>();
    concat<1>(joined, gathered, gathered);
    near(joined(0, 2), 4);
    auto narrowed = make_fixed_tensor<float, 1, 2>();
    slice<1>(joined, 1, narrowed);
    near(narrowed(0, 0), 2);
    near(narrowed(0, 1), 4);
    auto padded = make_fixed_tensor<float, 3, 4>();
    pad(gathered, fixed_dims_v<1, 1>, padded, 7);
    near(padded(0, 0), 7);
    near(padded(1, 1), 4);
    auto transposed = make_fixed_tensor<float, 4, 3>();
    transpose(padded, transposed, fixed_dims_v<1, 0>);
    near(transposed(1, 1), 4);
    near(transposed(2, 1), 2);
    auto packed = make_fixed_tensor<float, 3, 4>();
    pack(transposed.transpose(fixed_dims_v<1, 0>), packed);
    unpack(packed, transposed.transpose(fixed_dims_v<1, 0>));
    near(transposed(1, 1), 4);
    elementwise([](float a, float b) { return a + b; }, gathered, gathered, combined);
    near(gathered(0, 0), 8);

    const float cosine[] = {0};
    const float sine[] = {1};
    ukernels::u_rope(gathered.row(0), gathered.row(0), make_tensor_view(cosine, fixed_shape_v<1>),
                    make_tensor_view(sine, fixed_shape_v<1>));
    near(gathered(0, 0), -6);
    near(gathered(0, 1), 8);
}

static void test_indexed_transform() {
    int data[]{10, 11, 12, 13, 14, 15, 16, 17};
    for (dim_t lane = 0; lane < 2; ++lane) {
        transform_indexed(exec_context<>{0, 1, lane, 2}, 2, 7,
            [](dim_t i) { return i != 4; },
            [&](dim_t i) { return data[i]; },
            [&](dim_t i, int value) { data[i] = value; },
            [](int value, dim_t i) { return value * 2 + int(i); });
    }
    constexpr int expected[]{10, 11, 26, 29, 14, 35, 38, 17};
    for (dim_t i = 0; i < 8; ++i) {
        assert(data[i] == expected[i]);
    }
}

extern "C" int main() {
    test_affine_normalization();
    test_partition_folds();
    test_buffered_attention();
    test_argmax_partitions();
    test_causal_conv1d_step();
    test_pipeline();
    test_matmul();
    test_quantized_and_grouped();
    test_norm_and_reduce();
    test_recurrence();
    test_cache_attention();
    test_routing_and_layout();
    test_indexed_transform();
    return 0;
}
