/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <ftt/ftt_v2.h>
#include <ftt/arch/canaan/arch_types.h>
#include <ftt/arch/riscv64/arch_types.h>
#include <ftt/arch/riscv64/primitive_ops.h>
#include <ftt/arch/riscv64/primitive_ops_math.h>
#include <ftt/arch/riscv64/ukernels.h>
#include <ftt/arch/spacemit/arch_types.h>
#include <ftt/ops/attention/platforms/riscv64/rvv/qkv_rope.h>
#include <ftt/ops/elementwise/elementwise_transform.h>
#include <ftt/ops/elementwise/platforms/riscv64/rvv/add.h>
#include <ftt/ops/matmul/platforms/riscv64/rvv/silu_product.h>
#include <ftt/ops/norm/platforms/riscv64/rvv/rms_norm.h>
#include <ftt/ops/norm/rms_norm.h>
#include <ftt/ops/sampling/platforms/riscv64/rvv/greedy_sample.h>

#include <cassert>
#include <cstdint>

namespace {

struct mock_simd_arch {};

struct mock_counters {
    int loads = 0;
    int stores = 0;
    int adds = 0;
    int subs = 0;
    int muls = 0;
    int fmas = 0;
    int fast_sigmoid_2d = 0;
    int reduce_sums = 0;
    int reduce_maxs = 0;

    void reset() { *this = mock_counters{}; }
};

mock_counters g_counters{};

bool near(float actual, float expected, float tolerance = 1e-5f) {
    return __builtin_fabsf(actual - expected) <= tolerance;
}

template <class A, class B>
struct legacy_add2 {
    FTT_HOST_DEVICE constexpr auto operator()(const A &a, const B &b) const noexcept { return a + b; }
};

}  // namespace

namespace ftt {

template <>
struct native_vector_traits<mock_simd_arch, float> {
    static constexpr dim_t lanes = 4;
    static constexpr dim_t unroll = 2;
    static constexpr size_t align_bytes = 16;
    static constexpr bool has_native_vector = true;
};

template <>
struct vector_io_traits<float, fixed_shape_t<4>, mock_simd_arch> {
    using vec_t = arch_vector<mock_simd_arch, float, 4>;

    static vec_t load(const float *src) noexcept {
        ++g_counters.loads;
        vec_t out{};
        for (dim_t i = 0; i < 4; ++i) out.flat_at(i) = src[i];
        return out;
    }
    static vec_t load_unaligned(const float *src) noexcept { return load(src); }
    static void store(float *dst, const vec_t &v) noexcept {
        ++g_counters.stores;
        for (dim_t i = 0; i < 4; ++i) dst[i] = v.flat_at(i);
    }
    static void store_unaligned(float *dst, const vec_t &v) noexcept { store(dst, v); }
    static void store_nt(float *dst, const vec_t &v) noexcept { store(dst, v); }
    static vec_t load_masked(const float *src, dim_t valid, float fill = 0.0f) noexcept {
        ++g_counters.loads;
        if (valid <= 0) return vec_t::from_scalar(fill);
        vec_t out{};
        for (dim_t i = 0; i < 4; ++i) out.flat_at(i) = i < valid ? src[i] : fill;
        return out;
    }
    static void store_masked(float *dst, const vec_t &v, dim_t valid) noexcept {
        ++g_counters.stores;
        if (valid <= 0) return;
        for (dim_t i = 0; i < 4 && i < valid; ++i) dst[i] = v.flat_at(i);
    }
};

namespace vops {
using mock_f32x4 = arch_vector<mock_simd_arch, float, 4>;
using mock_f32x2x4 = arch_vector<mock_simd_arch, float, 2, 4>;

template <>
struct add<mock_f32x4, mock_f32x4, mock_simd_arch> {
    mock_f32x4 operator()(const mock_f32x4 &a, const mock_f32x4 &b) const noexcept {
        ++g_counters.adds;
        mock_f32x4 out{};
        for (dim_t i = 0; i < 4; ++i) out(i) = a(i) + b(i);
        return out;
    }
};
template <>
struct add<mock_f32x4, float, mock_simd_arch> {
    mock_f32x4 operator()(const mock_f32x4 &a, float b) const noexcept {
        ++g_counters.adds;
        mock_f32x4 out{};
        for (dim_t i = 0; i < 4; ++i) out(i) = a(i) + b;
        return out;
    }
};
template <>
struct sub<mock_f32x4, mock_f32x4, mock_simd_arch> {
    mock_f32x4 operator()(const mock_f32x4 &a, const mock_f32x4 &b) const noexcept {
        ++g_counters.subs;
        mock_f32x4 out{};
        for (dim_t i = 0; i < 4; ++i) out(i) = a(i) - b(i);
        return out;
    }
};
template <>
struct sub<mock_f32x4, float, mock_simd_arch> {
    mock_f32x4 operator()(const mock_f32x4 &a, float b) const noexcept {
        ++g_counters.subs;
        mock_f32x4 out{};
        for (dim_t i = 0; i < 4; ++i) out(i) = a(i) - b;
        return out;
    }
};
template <>
struct mul<mock_f32x4, mock_f32x4, mock_simd_arch> {
    mock_f32x4 operator()(const mock_f32x4 &a, const mock_f32x4 &b) const noexcept {
        ++g_counters.muls;
        mock_f32x4 out{};
        for (dim_t i = 0; i < 4; ++i) out(i) = a(i) * b(i);
        return out;
    }
};
template <>
struct mul<mock_f32x4, float, mock_simd_arch> {
    mock_f32x4 operator()(const mock_f32x4 &a, float b) const noexcept {
        ++g_counters.muls;
        mock_f32x4 out{};
        for (dim_t i = 0; i < 4; ++i) out(i) = a(i) * b;
        return out;
    }
};
template <>
struct mul_add<mock_f32x4, mock_f32x4, mock_f32x4, mock_simd_arch> {
    mock_f32x4 operator()(const mock_f32x4 &a, const mock_f32x4 &b, const mock_f32x4 &c) const noexcept {
        ++g_counters.fmas;
        mock_f32x4 out{};
        for (dim_t i = 0; i < 4; ++i) out(i) = a(i) * b(i) + c(i);
        return out;
    }
};
template <>
struct sigmoid<mock_f32x2x4, mock_simd_arch, math_policy::fast> {
    mock_f32x2x4 operator()(const mock_f32x2x4 &v) const noexcept {
        ++g_counters.fast_sigmoid_2d;
        mock_f32x2x4 out{};
        for (dim_t r = 0; r < 2; ++r) {
            for (dim_t c = 0; c < 4; ++c) {
                out(r, c) = 1.0f / (1.0f + __builtin_expf(-v(r, c)));
            }
        }
        return out;
    }
};
template <>
struct reduce<add, float, mock_f32x4, mock_simd_arch> {
    float operator()(const mock_f32x4 &v, float seed) const noexcept {
        ++g_counters.reduce_sums;
        for (dim_t i = 0; i < 4; ++i) seed += v(i);
        return seed;
    }
    float operator()(const mock_f32x4 &v) const noexcept { return (*this)(v, 0.0f); }
};
template <>
struct reduce<max, float, mock_f32x4, mock_simd_arch> {
    float operator()(const mock_f32x4 &v, float seed) const noexcept {
        ++g_counters.reduce_maxs;
        for (dim_t i = 0; i < 4; ++i) seed = v(i) > seed ? v(i) : seed;
        return seed;
    }
    float operator()(const mock_f32x4 &v) const noexcept {
        ++g_counters.reduce_maxs;
        float peak = v(0);
        for (dim_t i = 1; i < 4; ++i) peak = v(i) > peak ? v(i) : peak;
        return peak;
    }
};

}  // namespace vops
}  // namespace ftt

namespace {

void test_core_vector_ops_and_vmma() {
    using namespace ftt;
    // Portable vector<T, ...> always stays constexpr regardless of target headers.
    constexpr auto cvec = vector<float, 4>::from_scalar(2.0f);
    static_assert(cvec(0) == 2.0f && cvec(3) == 2.0f);

    // Constexpr grouped masked loads must never form out-of-bounds pointers.
    constexpr float one_elem[1] = {7.0f};
    constexpr auto m1 = vload_masked<vector<float, 2, 4>>(one_elem, 1, -1.0f);
    static_assert(m1(0, 0) == 7.0f && m1(0, 1) == -1.0f && m1(1, 0) == -1.0f && m1(1, 3) == -1.0f);
    constexpr auto m0 = vload_masked<vector<float, 2, 4>>(static_cast<const float *>(nullptr), 0, 3.0f);
    static_assert(m0(0, 0) == 3.0f && m0(1, 3) == 3.0f);
    constexpr auto mneg = vload_masked<vector<float, 2, 4>>(static_cast<const float *>(nullptr), -3, 5.0f);
    static_assert(mneg(0, 0) == 5.0f && mneg(1, 3) == 5.0f);

    // Scalar reduce & legacy 2-parameter reducer API compatibility.
    static_assert(reduce_sum<float>(3.5f, 1.0f) == 4.5f);
    static_assert(reduce_sum<float>(3.5f) == 3.5f);
    static_assert(reduce<legacy_add2, float>(cvec, 1.0f) == 9.0f);
    static_assert(reduce<legacy_add2, float>(cvec) == 8.0f);

    vector<float, 4> a{};
    vector<float, 4> b{};
    for (dim_t i = 0; i < 4; ++i) {
        a(i) = float(i + 1);
        b(i) = float(4 - i);
    }
    const auto sum = a + b;
    for (dim_t i = 0; i < 4; ++i) assert(near(sum(i), 5.0f));
    const auto scaled = a * 2.0f;
    assert(near(scaled(3), 8.0f));
    assert(near(reduce_sum<float>(a), 10.0f));
    assert(near(reduce_max<float>(a), 4.0f));
    assert(near(reduce_min<float>(a), 1.0f));
    assert(near(inner_product(a, b), 1.0f * 4 + 2.0f * 3 + 3.0f * 2 + 4.0f * 1));

    const auto sig = sigmoid(a);
    const auto sl = silu(a);
    for (dim_t i = 0; i < 4; ++i) {
        const float expected_sig = 1.0f / (1.0f + __builtin_expf(-a(i)));
        assert(near(sig(i), expected_sig));
        assert(near(sl(i), a(i) * expected_sig));
    }

    // Cast widen & narrow.
    vector<uint8_t, 4> bytes{};
    for (dim_t i = 0; i < 4; ++i) bytes(i) = static_cast<uint8_t>(i + 10);
    const auto widened = cast_elem<uint16_t>(bytes);
    static_assert(decltype(widened)::rank() == 2 && decltype(widened)::shape().at(0) == 2);
    const auto narrowed = cast_elem<uint8_t>(widened);
    for (dim_t i = 0; i < 4; ++i) assert(narrowed(i) == bytes(i));

    // Outer product and vmma (including AccC and TransA).
    const auto op = outer_product(a, b);
    assert(near(op(2, 1), 3.0f * 3.0f));

    vector<float, 2, 2> ma{}, mb{}, mc{};
    ma(0, 0) = 1; ma(0, 1) = 2; ma(1, 0) = 3; ma(1, 1) = 4;
    mb(0, 0) = 5; mb(0, 1) = 6; mb(1, 0) = 7; mb(1, 1) = 8;
    mc(0, 0) = 1; mc(0, 1) = 1; mc(1, 0) = 1; mc(1, 1) = 1;
    const auto prod = vmma<false>(ma, mb, mc);
    assert(near(prod(0, 0), 19.0f) && near(prod(0, 1), 22.0f));
    assert(near(prod(1, 0), 43.0f) && near(prod(1, 1), 50.0f));
    const auto acc = vmma<true>(ma, mb, mc);
    assert(near(acc(0, 0), 20.0f) && near(acc(1, 1), 51.0f));
    const auto trans = vmma<false, true>(ma, mb, mc);
    assert(near(trans(0, 0), 1 * 5 + 3 * 7) && near(trans(1, 1), 2 * 6 + 4 * 8));
}

void test_vector_io_and_tensor_bridge() {
    using namespace ftt;
    static_assert(has_native_vector_v<mock_simd_arch, float>);
    static_assert(!has_native_vector_v<generic_arch, float>);
    static_assert(native_vector_align_v<mock_simd_arch, float> == 16);
    g_counters.reset();
    float src[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    float dst[10] = {};

    const auto v2d = vload_unaligned<native_vector_group_t<mock_simd_arch, float>, mock_simd_arch>(src);
    assert(g_counters.loads == 2);
    const auto v2d_scaled = vmul<mock_simd_arch>(v2d, 3.0f);
    assert(g_counters.muls == 2);
    vstore_unaligned<mock_simd_arch>(dst, v2d_scaled);
    assert(g_counters.stores == 2);
    for (int i = 0; i < 8; ++i) assert(near(dst[i], src[i] * 3.0f));

    // Masked tail load/store (including valid <= 0 with nullptr).
    const auto tail = vload_masked<native_vector_t<mock_simd_arch, float>, mock_simd_arch>(src + 8, 2, -1.0f);
    assert(near(tail(0), 9.0f) && near(tail(1), 10.0f) && near(tail(2), -1.0f) && near(tail(3), -1.0f));
    float masked_out[4] = {-9, -9, -9, -9};
    vstore_masked<mock_simd_arch>(masked_out, tail, 2);
    assert(near(masked_out[0], 9.0f) && near(masked_out[1], 10.0f) && near(masked_out[2], -9.0f));
    vstore_masked<mock_simd_arch>(static_cast<float *>(nullptr), tail, 0);

    // Strided tensor view bridge.
    auto strided = make_tensor_view_from_address(src, make_shape(dim_t{4}), make_strides(dim_t{2}));
    const auto sv = vload_at<native_vector_t<mock_simd_arch, float>, mock_simd_arch>(strided, 0);
    assert(near(sv(0), 1.0f) && near(sv(1), 3.0f) && near(sv(2), 5.0f) && near(sv(3), 7.0f));

    // Chunking schedule counts (13 = 1*8 + 1*4 + 1*1).
    int groups = 0, vecs = 0, scalars = 0;
    for_each_vector_chunk<mock_simd_arch, float>(
        13,
        [&](dim_t) { ++groups; },
        [&](dim_t) { ++vecs; },
        [&](dim_t) { ++scalars; });
    assert(groups == 1 && vecs == 1 && scalars == 1);
}

void test_vectorized_ukernels_and_ops() {
    using namespace ftt;
    constexpr dim_t kLen = 19;
    float a[kLen], b[kLen], scale[kLen], bias[kLen];
    for (dim_t i = 0; i < kLen; ++i) {
        a[i] = float(i - 9) * 0.25f;
        b[i] = float((i % 5) - 2) * 0.5f;
        scale[i] = 1.0f + float(i) * 0.05f;
        bias[i] = -0.2f + float(i) * 0.03f;
    }

    // 1. u_affine_norm_row: exact (bit-identical) and fast (FMA).
    g_counters.reset();
    float ref_aff[kLen]{}, exact_aff[kLen]{}, fast_aff[kLen]{};
    ukernels::u_affine_norm_row<generic_arch>::apply<kLen>(a, scale, bias, ref_aff, 0.25f, 0.8f);
    ukernels::u_affine_norm_row<mock_simd_arch>::apply<kLen, math_policy::exact>(a, scale, bias, exact_aff, 0.25f, 0.8f);
    assert(g_counters.adds > 0 && g_counters.muls > 0 && g_counters.fmas == 0);
    for (dim_t i = 0; i < kLen; ++i) assert(exact_aff[i] == ref_aff[i]);
    ukernels::u_affine_norm_row<mock_simd_arch>::apply<kLen, math_policy::fast>(a, scale, bias, fast_aff, 0.25f, 0.8f);
    assert(g_counters.fmas > 0);
    for (dim_t i = 0; i < kLen; ++i) assert(near(fast_aff[i], ref_aff[i], 1e-5f));

    // 2. u_moments (normal + near-FLT_MAX overflow resistance).
    g_counters.reset();
    auto av = make_tensor_view(a, make_shape(kLen));
    const auto m_ref = ukernels::u_moments<generic_arch>(av);
    const auto m_vec = ukernels::u_moments<mock_simd_arch>(av);
    assert(g_counters.fmas > 0 && g_counters.reduce_sums > 0);
    assert(near(m_vec.mean, m_ref.mean, 1e-5f));
    assert(near(m_vec.square_sum, m_ref.square_sum, 1e-4f));
    assert(near(m_vec.centered_sum, m_ref.centered_sum, 1e-4f));

    const float huge[4] = {0x1p127f, 0x1p127f, 0x1p127f, 0x1p127f};
    const auto mh_vec = ukernels::u_moments<mock_simd_arch>(make_tensor_view(huge, make_shape(dim_t{4})));
    assert(mh_vec.mean == 0x1p127f && mh_vec.centered_sum == 0.0f);

    // 3. u_softmax (normal, all -inf, NaN row, +inf row, mixed -inf/finite).
    g_counters.reset();
    float sm_ref[kLen]{}, sm_vec[kLen]{};
    ukernels::u_softmax<generic_arch>(av, make_tensor_view(sm_ref, make_shape(kLen)));
    ukernels::u_softmax<mock_simd_arch>(av, make_tensor_view(sm_vec, make_shape(kLen)));
    assert(g_counters.reduce_maxs > 0 && g_counters.reduce_sums > 0);
    for (dim_t i = 0; i < kLen; ++i) assert(near(sm_vec[i], sm_ref[i], 1e-5f));

    const float neg_inf = -__builtin_huge_valf();
    const float pos_inf = __builtin_huge_valf();
    const float all_neg[5] = {neg_inf, neg_inf, neg_inf, neg_inf, neg_inf};
    float out5[5] = {1, 1, 1, 1, 1};
    ukernels::u_softmax<mock_simd_arch>(make_tensor_view(all_neg, make_shape(dim_t{5})),
                                        make_tensor_view(out5, make_shape(dim_t{5})));
    for (int i = 0; i < 5; ++i) assert(out5[i] == 0.0f);

    const float nan_row[4] = {neg_inf, neg_inf, neg_inf, __builtin_nanf("")};
    float nan_out[4]{};
    ukernels::u_softmax<mock_simd_arch>(make_tensor_view(nan_row, make_shape(dim_t{4})),
                                        make_tensor_view(nan_out, make_shape(dim_t{4})));
    for (int i = 0; i < 4; ++i) assert(!(nan_out[i] == nan_out[i]));

    const float pos_row[4] = {pos_inf, 0.0f, pos_inf, neg_inf};
    float pos_out[4]{};
    ukernels::u_softmax<mock_simd_arch>(make_tensor_view(pos_row, make_shape(dim_t{4})),
                                        make_tensor_view(pos_out, make_shape(dim_t{4})));
    assert(near(pos_out[0], 0.5f) && pos_out[1] == 0.0f && near(pos_out[2], 0.5f) && pos_out[3] == 0.0f);

    const float mix_row[4] = {neg_inf, 0.0f, neg_inf, 0.0f};
    float mix_out[4]{};
    ukernels::u_softmax<mock_simd_arch>(make_tensor_view(mix_row, make_shape(dim_t{4})),
                                        make_tensor_view(mix_out, make_shape(dim_t{4})));
    assert(mix_out[0] == 0.0f && near(mix_out[1], 0.5f) && mix_out[2] == 0.0f && near(mix_out[3], 0.5f));

    // 4. u_sigmoid_span with 2D fast specialization
    g_counters.reset();
    float sig_ref[kLen]{}, sig_vec[kLen]{};
    ukernels::u_sigmoid_span<generic_arch>::apply<false>(a, sig_ref, kLen, b);
    ukernels::u_sigmoid_span<mock_simd_arch>::apply<false, math_policy::fast>(a, sig_vec, kLen, b);
    assert(g_counters.fast_sigmoid_2d == 2);
    for (dim_t i = 0; i < kLen; ++i) assert(near(sig_vec[i], sig_ref[i], 1e-5f));

    // 5. ops::rms_norm_contiguous: exact matches scalar bit-for-bit, fast runs SIMD.
    const float tricky[8] = {4096.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    const float ones[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    float rms_scalar[8]{}, rms_exact[8]{}, rms_fast[8]{};
    ops::rms_norm_contiguous<generic_arch>(1, 8, tricky, ones, rms_scalar, 0.0f);
    g_counters.reset();
    ops::rms_norm_contiguous<mock_simd_arch, math_policy::exact>(1, 8, tricky, ones, rms_exact, 0.0f);
    assert(g_counters.fmas == 0);
    for (int i = 0; i < 8; ++i) assert(rms_exact[i] == rms_scalar[i]);
    ops::rms_norm_contiguous<mock_simd_arch, math_policy::fast>(1, 8, tricky, ones, rms_fast, 0.0f);
    assert(g_counters.fmas > 0 && g_counters.reduce_sums > 0 && g_counters.stores > 0);
    for (int i = 0; i < 8; ++i) assert(near(rms_fast[i], rms_scalar[i], 1e-4f));

    // 6. ops::vector_add / vector_mul / vector_silu_mul
    g_counters.reset();
    float vadd_out[kLen]{}, vmul_out[kLen]{}, vsilu_out[kLen]{};
    ops::vector_add<mock_simd_arch>(a, b, vadd_out, kLen);
    ops::vector_mul<mock_simd_arch>(a, b, vmul_out, kLen);
    ops::vector_silu_mul<mock_simd_arch>(a, b, vsilu_out, kLen);
    assert(g_counters.adds > 0 && g_counters.muls > 0);
    for (dim_t i = 0; i < kLen; ++i) {
        assert(near(vadd_out[i], a[i] + b[i]));
        assert(near(vmul_out[i], a[i] * b[i]));
        const float expected = (a[i] / (1.0f + __builtin_expf(-a[i]))) * b[i];
        assert(near(vsilu_out[i], expected, 1e-5f));
    }
}

void test_shared_riscv64_rvv_hierarchy_and_ops() {
    using namespace ftt;
    static_assert(arch::is_rvv_arch_v<arch::riscv64_rvv>);
    static_assert(arch::is_rvv_arch_v<arch::canaan_k230>);
    static_assert(arch::is_rvv_arch_v<arch::spacemit_k3>);
    static_assert(!arch::is_rvv_arch_v<generic_arch>);
    static_assert(!arch::is_rvv_arch_v<mock_simd_arch>);

    // Shared add_f32
    const float lhs[4] = {1.0f, -2.0f, 3.5f, 0.25f};
    const float rhs[4] = {4.0f, 2.0f, -1.5f, 0.75f};
    float out[4]{};
    ops::riscv64_rvv::add_f32(lhs, rhs, 4, out);
    assert(out[0] == 5.0f && out[1] == 0.0f && out[2] == 2.0f && out[3] == 1.0f);

    // Shared mean_square_row_f32 & rms_scale_row_f32 (bias vs no-bias signed-zero parity)
    const float ms = ops::riscv64_rvv::mean_square_row_f32(lhs, 4);
    assert(near(ms, (1.0f + 4.0f + 12.25f + 0.0625f) / 4.0f, 1e-6f));
    const float w[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    ops::riscv64_rvv::rms_scale_row_f32(lhs, w, 4, 0.5f, 1.0f, out);
    assert(near(out[0], 1.0f * 0.5f * 2.0f) && near(out[3], 0.25f * 0.5f * 5.0f));
    const float pos_one[1] = {1.0f};
    const float neg_zero[1] = {-0.0f};
    float sz_bias[1]{}, sz_direct[1]{};
    ops::riscv64_rvv::rms_scale_row_f32(pos_one, neg_zero, 1, 1.0f, 0.0f, sz_bias);
    ops::riscv64_rvv::rms_scale_row_f32(pos_one, neg_zero, 1, 1.0f, sz_direct);
    assert(detail::copy_bits<uint32_t>(sz_bias[0]) == 0x00000000u);
    assert(detail::copy_bits<uint32_t>(sz_direct[0]) == 0x80000000u);

    // Shared argmax_row_f32 & u_ordered_argmax: empty null-backed spans, ties across chunks, both NaN policies
    assert(ops::riscv64_rvv::argmax_row_f32(nullptr, 0) == 0);
    assert(ukernels::u_ordered_argmax<arch::riscv64_rvv>::scan(nullptr, 0) == 0);
    assert(ukernels::u_ordered_argmax<arch::canaan_k230>::scan(nullptr, 0) == 0);
    float tied_chunks[35]{};
    for (int i = 0; i < 35; ++i) tied_chunks[i] = 1.0f;
    tied_chunks[3] = 7.5f;
    tied_chunks[29] = 7.5f;
    assert(ops::riscv64_rvv::argmax_row_f32(tied_chunks, 35) == 3);
    assert(ukernels::u_ordered_argmax<arch::riscv64_rvv>::scan(tied_chunks, 35) == 3);
    float nan_first[20]{};
    for (int i = 0; i < 20; ++i) nan_first[i] = static_cast<float>(i);
    nan_first[17] = __builtin_nanf("");
    assert(ops::riscv64_rvv::argmax_row_f32(nan_first, 20) == 17);
    assert(ukernels::u_ordered_argmax<arch::riscv64_rvv>::scan(nan_first, 20) == 19);
    float lead_nan[4] = {__builtin_nanf(""), 1.0f, 2.0f, 3.0f};
    assert(ops::riscv64_rvv::argmax_row_f32(lead_nan, 4) == 0);
    assert(ukernels::u_ordered_argmax<arch::riscv64_rvv>::scan(lead_nan, 4) == 0);

    // Shared normalize_and_rotate_f32 (float + uint16_t FP16)
    const float q[4] = {2.0f, 4.0f, 6.0f, 8.0f};
    const float sc[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    const float cosv[2] = {1.0f, 0.0f};
    const float sinv[2] = {0.0f, 1.0f};
    float qout[4]{};
    uint16_t kout[4]{};
    ops::riscv64_rvv::normalize_and_rotate_f32(q, sc, cosv, sinv, 2, 0.5f, qout);
    assert(near(qout[0], 1.0f) && near(qout[2], 3.0f) && near(qout[1], -4.0f) && near(qout[3], 2.0f));
    ops::riscv64_rvv::normalize_and_rotate_f32(q, sc, cosv, sinv, 2, 0.5f, kout);
    assert(kout[0] == riscv64::narrow_f16(1.0f) && kout[1] == riscv64::narrow_f16(-4.0f));

    // Shared silu_product_f32
    ops::riscv64_rvv::silu_product_f32<math_policy::exact>(lhs, rhs, 4, out);
    for (int i = 0; i < 4; ++i) {
        const float expected = (lhs[i] / (1.0f + __builtin_expf(-lhs[i]))) * rhs[i];
        assert(near(out[i], expected, 1e-5f));
    }

#if defined(__riscv_vector) || defined(FTT_RVV)
    // Wide-vector RVV activation repair regression (m4 + m2 across all 4 exceptional regions + every lane checked)
    {
        const float inf = __builtin_inff();
        const float nan = __builtin_nanf("");
        float span_in[65]{}, span_out_m4[65]{}, span_out_m2[65]{};
        for (int i = 0; i < 65; ++i) span_in[i] = static_cast<float>(i - 32) * 0.25f;
        span_in[0] = -inf;
        span_in[7] = -87.5f;             // interior of subnormal-sigmoid strip (-0x1.62e430p+6, -87)
        span_in[13] = -0x1.62e42ep+6f;   // last FP32 x where expf(-x) is finite (~3.4028e38)
        span_in[14] = -0x1.62e430p+6f;   // first FP32 x where expf(-x) overflows to +Inf
        span_in[17] = -100.0f;           // deep underflow (< -ln(FLT_MAX))
        span_in[33] = nan;
        span_in[49] = 100.0f;            // positive saturation (> 87)
        span_in[64] = inf;

        for (bool silu : {false, true}) {
            // Exercise m4 path via sigmoid_or_silu_span across all 65 elements
            riscv64::sigmoid_or_silu_span<math_policy::exact>(span_in, span_out_m4, 65, silu);
            // Exercise m2 path explicitly across all 65 elements (handles up to 64 lanes per iter at VLEN=1024)
            for (size_t i = 0; i < 65;) {
                const size_t vl = __riscv_vsetvl_e32m2(65 - i);
                const auto vx = __riscv_vle32_v_f32m2(span_in + i, vl);
                __riscv_vse32_v_f32m2(span_out_m2 + i, riscv64::sigmoid_or_silu_f32m2<math_policy::exact>(vx, vl, silu), vl);
                i += vl;
            }
            for (int i = 0; i < 65; ++i) {
                const float ref = (silu ? span_in[i] : 1.0f) / (1.0f + __builtin_expf(-span_in[i]));
                for (float actual : {span_out_m4[i], span_out_m2[i]}) {
                    if (ref != ref) {
                        assert(actual != actual);
                    } else if (ref == inf || ref == -inf) {
                        assert(actual == ref);
                    } else if (ref == 0.0f) {
                        assert(detail::copy_bits<uint32_t>(actual) == detail::copy_bits<uint32_t>(ref));
                    } else {
                        // Relative accuracy check (strictly rejects zero throughout the subnormal strip)
                        const float tol = __builtin_fabsf(ref) * 1e-4f + 4.0f * 0x1p-149f;
                        assert(actual != 0.0f && near(actual, ref, tol));
                    }
                }
            }
            // Explicit strip-nonzero, cutoff-boundary, and signed-zero assertions
            assert(span_out_m4[7] != 0.0f && span_out_m2[7] != 0.0f);
            assert(span_out_m4[13] != 0.0f && span_out_m2[13] != 0.0f);
            if (silu) {
                assert(span_out_m4[0] != span_out_m4[0] && span_out_m2[0] != span_out_m2[0]);
                assert(detail::copy_bits<uint32_t>(span_out_m4[14]) == 0x80000000u);
                assert(detail::copy_bits<uint32_t>(span_out_m2[14]) == 0x80000000u);
                assert(detail::copy_bits<uint32_t>(span_out_m4[17]) == 0x80000000u);
                assert(detail::copy_bits<uint32_t>(span_out_m2[17]) == 0x80000000u);
                assert(span_out_m4[49] == 100.0f && span_out_m2[49] == 100.0f);
                assert(span_out_m4[64] == inf && span_out_m2[64] == inf);
            } else {
                assert(detail::copy_bits<uint32_t>(span_out_m4[0]) == 0x00000000u);
                assert(detail::copy_bits<uint32_t>(span_out_m2[0]) == 0x00000000u);
                assert(detail::copy_bits<uint32_t>(span_out_m4[14]) == 0x00000000u);
                assert(detail::copy_bits<uint32_t>(span_out_m2[14]) == 0x00000000u);
                assert(detail::copy_bits<uint32_t>(span_out_m4[17]) == 0x00000000u);
                assert(detail::copy_bits<uint32_t>(span_out_m2[17]) == 0x00000000u);
                assert(span_out_m4[49] == 1.0f && span_out_m2[49] == 1.0f);
                assert(span_out_m4[64] == 1.0f && span_out_m2[64] == 1.0f);
            }
        }
    }

    // In-place and out-of-place expf_rows_rvv with -Inf, +Inf, NaN, and finite lanes in the same chunk
    {
        const float inf = __builtin_inff();
        const float nan = __builtin_nanf("");
        const float src[16] = {
            -inf, -1.0f, 0.0f, nan, inf, 1.0f, -100.0f, 2.0f,
            -2.0f, 0.5f, 3.0f, -0.5f, -50.0f, 10.0f, -inf, 0.25f,
        };
        float out_of_place[16]{};
        float in_place[16]{};
        for (int i = 0; i < 16; ++i) in_place[i] = src[i];
        riscv64::expf_rows_rvv<math_policy::exact>(src, out_of_place, 16);
        riscv64::expf_rows_rvv<math_policy::exact>(in_place, in_place, 16);
        for (int i = 0; i < 16; ++i) {
            const float ref = __builtin_expf(src[i]);
            if (ref != ref) {
                assert(out_of_place[i] != out_of_place[i]);
                assert(in_place[i] != in_place[i]);
            } else if (ref == inf) {
                assert(out_of_place[i] == inf && in_place[i] == inf);
            } else {
                assert(detail::copy_bits<uint32_t>(in_place[i]) == detail::copy_bits<uint32_t>(out_of_place[i]));
                assert(near(in_place[i], ref, ref * 1e-5f + 1e-7f));
            }
        }
        assert(in_place[0] == 0.0f && in_place[14] == 0.0f);
    }
#endif
}

}  // namespace

extern "C" int main() {
    test_core_vector_ops_and_vmma();
    test_vector_io_and_tensor_bridge();
    test_vectorized_ukernels_and_ops();
    test_shared_riscv64_rvv_hierarchy_and_ops();
    return 0;
}
