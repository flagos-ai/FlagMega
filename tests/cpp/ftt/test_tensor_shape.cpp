/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#define FTT_ENABLE_V2 1
#include <ftt/ftt.h>
#include <cassert>
#include <type_traits>

using namespace ftt;
static_assert(sizeof(span<float, 16>) == sizeof(float *));
static_assert(sizeof(tensor_view<float, fixed_shape_t<4, 128>>) == sizeof(float *));
static_assert(sizeof(tensor_view<float, fixed_shape<4, 128>>) == sizeof(float *));
static_assert(tensor_view<float, fixed_shape<4, 8>>::stride(0) == 8);

using Mixed = shape_t<dim_t, fixed_dim<8>>;
static_assert(sizeof(span<float>) == sizeof(float *) + sizeof(size_t));
static_assert(is_tensor_v<const tensor<float, fixed_shape_t<2, 3>> &>);
static_assert(!is_tensor_view_v<tensor<float, fixed_shape_t<2, 3>>>);
static_assert(is_tensor_view_v<tensor_view<float, Mixed>>);
static_assert(is_vector_v<vector<float, 4>>);
static_assert(std::is_same_v<element_or_scalar_t<vector<float, 4>>, float>);
#if __cplusplus >= 202002L
static_assert(Dimension<dim_t> && FixedDimension<fixed_dim<1>> && Dimensions<Mixed> && Shape<Mixed>);
static_assert(Strides<fixed_strides<1>> && Vector<vector<float, 4>> && PostOp<identity_post_op>);
static_assert(Tensor<tensor_view<float, Mixed>>);
#endif

static void legacy_views() {
    float values[24]{};
    auto legacy = make_tensor_view<float, fixed_shape<3, 8>>(values);
    auto sliced = legacy.slice<2>(1);
    static_assert(std::is_same_v<typename decltype(sliced)::shape_type, fixed_shape_t<2, 8>>);
    assert(sliced.size() == 16 && sliced.data() == values + 8);
}

static void mixed_views() {
    float values[24]{};
    auto t = make_tensor_view(values, Mixed(3, fixed_dim_v<8>));
    t(-1, -1) = 23;
    t(make_dims(1, 2)) = 10;
    assert(t.extent(-1) == 8 && t.stride(0) == 8 && t.size() == 24);
    assert(t.elements().size() == 24 && t.buffer().data() == values);
    assert(t.view().data() == values && t.row(1)(2) == 10);
    assert(t.view(make_dims(-1))(7) == 23);
    assert(t.view(make_dims(-1, -1), make_shape(1, 1))(0, 0) == 23);
    assert(t.slice<-1>(-2, fixed_dim_v<2>)(2, 1) == 23);
    assert((t.subtile<2, 4>(1, 4)(1, 3) == 23));
    const auto transposed = t.transpose(fixed_dims_v<-1, 0>);
    static_assert(std::is_same_v<typename decltype(transposed)::shape_type, shape_t<fixed_dim<8>, dim_t>>);
    assert(transposed(7, 2) == 23);
    assert(t.transpose(make_dims(1, 0))(7, 2) == 23);
    const auto unsqueezed = t.unsqueeze(fixed_dims_v<0, -1>);
    assert(unsqueezed(0, 2, 7, 0) == 23);
    assert(unsqueezed.squeeze(fixed_dims_v<-1, 0>)(2, 7) == 23);
    assert(t.unsqueeze(make_dims(0, -1)).squeeze(make_dims(-1, 0))(2, 7) == 23);
    assert(t.reshape(make_shape(2, fixed_dim_v<12>))(1, 11) == 23);

    const auto broadcast = t.slice<0>(2, dim_one).broadcast_to(make_shape(2, 5, 8));
    assert(broadcast.stride(0) == 0 && broadcast.stride(1) == 0 && broadcast(1, 4, 7) == 23);
    assert(broadcast.elements().size() == 8);
    const auto read_only = t.as_const();
    static_assert(std::is_same_v<decltype(read_only(2, 7)), const float &>);
    tensor_view<const float, Mixed> converted = t;
    assert(converted.data() == values);
    const auto empty = make_tensor_view_from_address(static_cast<float *>(nullptr), make_shape(0, 8));
    assert(empty.empty() && empty.elements().size() == 0 && empty.elements().end() == nullptr);
    assert(empty.slice<1>(8, 0).empty() && empty.reshape(make_shape(2, 0)).data() == nullptr);
    const auto empty_rows = make_tensor_view_from_address(static_cast<float *>(nullptr), make_shape(3, 0));
    assert(empty_rows.row(-1).data() == nullptr);
}

static void owned_and_strided() {
    auto tile = make_tensor<float>(fixed_shape_v<2, 2>, fixed_strides_v<5, 2>);
    assert(tile.size() == 4 && tile.elements().size() == 8);
    tile.transpose(fixed_dims_v<1, 0>)(1, 1) = 7;
    tile(make_dims(0, 1)) = 4;
    assert(tile.elements()[7] == 7 && tile.elements()[2] == 4);
    static_assert(std::is_same_v<decltype(static_cast<const decltype(tile) &>(tile).row(0)(1)), const float &>);
    const auto singleton = make_tensor_view_from_address(tile.data(), fixed_shape_v<1, 2>, fixed_strides_v<9, 1>);
    assert(singleton.reshape(fixed_shape_v<2>).data() == tile.data());
    auto packed = make_fixed_tensor<float, 2, 2>();
    tcopy(tile, packed);
    assert(packed.reshape<fixed_shape<4>>()(3) == 7);
    packed.reshape(make_shape(4))(0) = 2;
    assert(packed(0, 0) == 2);
    float strided_data[12]{};
    auto target = make_tensor_view<float>(span<float>(strided_data, 12), make_shape(2, 2), make_strides(4, 2));
    tcopy(packed, target);
    assert(strided_data[6] == 7);
    auto scalar = make_fixed_tensor<float>();
    scalar() = 5;
    assert(scalar.view()() == 5 && scalar.broadcast_to(make_shape(0)).elements().size() == 0);
    const auto loaded = tload<tensor<float, fixed_shape_t<2, 2>>>(packed.data());
    assert(loaded(0, 0) == 2);
    const auto filled = tload_scalar<tensor<int, fixed_shape_t<2, 2>>>(9);
    int stored[4]{};
    tstore(filled, stored);
    assert(stored[3] == 9);
}

static void shape_inference() {
    static_assert(shape_infer::matmul(fixed_shape_v<4, 1, 2, 3>, fixed_shape_v<6, 3, 5>) == fixed_shape_v<4, 6, 2, 5>);
    static_assert(shape_infer::matmul<true, true>(fixed_shape_v<3, 2>, fixed_shape_v<5, 3>) == fixed_shape_v<2, 5>);
    static_assert(shape_infer::broadcast(fixed_shape_v<0>, fixed_shape_v<1>) == fixed_shape_v<0>);
    static_assert(shape_infer::reduce<true>(fixed_shape_v<2, 3, 4>, fixed_dims_v<-1, 0>) == fixed_shape_v<1, 3, 1>);
    static_assert(shape_infer::vectorize<1>(fixed_shape_v<2, 16>, fixed_dim_v<4>) == fixed_shape_v<2, 4>);
    static_assert(shape_infer::devectorize<-1>(fixed_shape_v<2, 4>, fixed_dim_v<4>) == fixed_shape_v<2, 16>);
    const auto windows = shape_infer::window(make_shape(7, 2), fixed_shape_v<3, 5>, fixed_shape_v<2, 2>,
        fixed_shape_v<2, 1>, fixed_shape_v<2, 0>, fixed_shape_v<1, 0>);
    assert((windows == fixed_shape_v<3, 0>));

    dim_t elements = 0;
    tile<2, 3, 2>(make_shape(3, 7, 3), [&](const auto &origin, const auto &block) {
        assert(origin.at(0) % 2 == 0 && origin.at(1) % 3 == 0);
        elements += block.length();
    });
    assert(elements == 63);
}

extern "C" int main() {
    legacy_views();
    mixed_views();
    owned_and_strided();
    shape_inference();
    return 0;
}
