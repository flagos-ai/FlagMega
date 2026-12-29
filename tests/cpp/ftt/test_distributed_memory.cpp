/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <ftt/ftt_v2.h>
#include <cassert>
#include <stdint.h>

using namespace ftt;

struct test_arch {};
template <> struct ftt::parallel_policy<test_arch> {
    static int reduce_sum(const exec_context<test_arch> &ctx, int value) {
        return int(ctx.lane_count) * value;
    }
    static int reduce_max(const exec_context<test_arch> &, int value) { return value; }
    static void barrier(const exec_context<test_arch> &) {}
};

static void test_scratch_dma() {
    alignas(32) unsigned char scratch[97]{};
    memory::scratch_arena arena(scratch + 1, 96);
    auto *aligned = arena.allocate_bytes(32, 32);
    assert(aligned == scratch + 32 && arena.remaining() == 33);
    const auto mark = arena.mark();
    assert(arena.allocate_bytes(3, 3) == nullptr && arena.allocate_bytes(34) == nullptr);
    assert(arena.allocate<uint64_t>(size_t(-1)) == nullptr && arena.mark() == mark);
    auto *region = arena.allocate<unsigned char>(16);
    assert(region == scratch + 64);
    for (size_t i = 0; i < 16; ++i) {
        region[i] = 255;
    }
    const unsigned char source[10] = {2, 3, 4, 0, 0, 6, 7, 8, 0, 0};
    memory::dma_channel<> dma;
    dma.copy_2d(memory::local_ptr<unsigned char>(region), 4,
        memory::global_ptr<const unsigned char>(source), 5, 3, 2);
    auto ticket = dma.commit();
    dma.wait(ticket);
    assert(region[0] == 2 && region[2] == 4 && region[3] == 255 && region[4] == 6 && region[6] == 8);
    dma.copy_1d(memory::local_ptr<unsigned char>(region) + 8,
        memory::global_ptr<const unsigned char>(source) + 5, 3);
    dma.wait(dma.commit());
    assert(region[8] == 6 && region[10] == 8 && region[11] == 255);
    arena.reset(mark);
    assert(arena.allocate<unsigned char>(16) == region);
    arena.reset();
    assert(arena.remaining() == 96);
}

struct transport {
    int reads = 0;
    template <class R, class T>
    void read(dim_t device, const R &region, T &&destination) {
        ++reads;
        assert(device == 1 && region.origin.at(0) == 0 && region.origin.at(1) == 3);
        assert(destination.shape() == region.shape);
        tfill(destination, 42);
    }
};

static void test_sharding() {
    using namespace ftt::distributed;
    const auto devices = mesh(make_shape(fixed_dim_v<2>, dim_t{3}));
    assert(devices.size() == 6 && devices.device_id(make_dims(1, -1)) == 5);
    assert((devices.coordinate(4) == make_shape(1, 1)));
    const auto split = sharding(devices, fixed_dims_v<0, 1>);
    const auto global = make_shape(5, 7);
    const auto region = split.local_region(global, make_dims(1, 2));
    assert((region.shape == fixed_shape_v<2, 2> && region.origin == fixed_dims_v<3, 5>));
    float data[4]{};
    const auto shard = make_sharded_tensor_view_from_address(data, global, split, 5);
    assert(shard.device_id() == 5 && shard.local().data() == data && shard.shape() == global);
    shard.local()(1, 1) = 8;
    assert(data[3] == 8);
    const auto remote = shard.remote(make_dims(0, 1));
    auto destination = make_fixed_tensor<float, 3, 2>();
    transport backend{};
    remote.read(backend, destination);
    assert(destination(2, 1) == 42 && backend.reads == 1);

    const auto flat_split = sharding(devices, fixed_dims_v<0, 0>);
    const auto empty = flat_split.local_region(fixed_shape_v<5, 8>, make_dims(1, 2));
    assert((empty.shape == fixed_shape_v<0, 8> && empty.origin == fixed_dims_v<5, 0>));
    const auto unsplit = sharding(devices, fixed_dims_v<broadcast_axis, partial_sum_axis>);
    assert(unsplit.local_region(global, make_dims(1, 2)).shape == global);
    const topology geometry{devices, dim_t{3}};
    assert(geometry.domain(3, 3) == communication_domain::same_device);
    assert(geometry.domain(1, 2) == communication_domain::same_node);
    assert(geometry.domain(1, 4) == communication_domain::inter_node);
}

static void test_dispatch() {
    unsigned visits[3][5]{};
    const thread_pool workers(3);
    workers.run([&](dim_t team) {
        for (dim_t lane = 0; lane < 2; ++lane) {
            const exec_context<test_arch> ctx{team, workers.size(), lane, 2, nullptr};
            assert(warp_reduce_sum(ctx, 3) == 6 && warp_reduce_max(ctx, 9) == 9);
            block_barrier(ctx);
            parallel_for_2d(ctx, 3, 5, [&](dim_t i, dim_t j) { ++visits[i][j]; });
            parallel_for_2d(ctx, 3, 0, [](dim_t, dim_t) { assert(false); });
        }
    });
    for (const auto &row : visits) {
        for (auto count : row) {
            assert(count == 1);
        }
    }

    int calls = 0;
    const thread_pool custom(2, [](void *state, dim_t count, thread_pool::task_type task, void *arg) {
        ++*static_cast<int *>(state);
        for (dim_t i = count; i > 0; --i) {
            task(arg, i - 1);
        }
    }, &calls);
    int members = 0;
    const auto task = [&](dim_t worker) { members = members * 10 + int(worker + 1); };
    custom.run(task);
    assert(members == 21 && calls == 1);
}

extern "C" int main() {
    test_scratch_dma();
    test_sharding();
    test_dispatch();
    return 0;
}
