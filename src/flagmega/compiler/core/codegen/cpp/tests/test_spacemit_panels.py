# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import platform
from pathlib import Path

import pytest


from flagmega.compiler.core.codegen.cpp.tests.spacemit_support import _compile


def test_a100_cluster_copy_ring_reuses_turns(tmp_path):
    _compile(tmp_path, r"""
#include <cassert>
#include <ftt/arch/spacemit/memory.h>
using namespace ftt::k3;

int main() {
    ftt::arch::A100Team team;
    std::array<std::thread, ftt::arch::a100_workers> threads;
    std::array<std::atomic<int>, ftt::arch::a100_workers / 2> active{};
    for (int id = 0; id < ftt::arch::a100_workers; ++id) {
        threads[id] = std::thread([&, id] {
            ftt::arch::A100TeamWorker worker{&team, nullptr, id};
            ftt::arch::A100TeamScope scope(&worker);
            for (int step = 0; step < 100; ++step) {
                ClusterCopyRing ring(true, true);
                ring.set_unstageable(id, step % 2 && id == 4);
                for (int burst = 0; burst <= id % 3; ++burst) {
                    ring.burst(id, [&] {
                        assert(active[id / 2].fetch_add(1) == 0);
                        std::this_thread::yield();
                        assert(active[id / 2].fetch_sub(1) == 1);
                    });
                }
                worker.barrier();
                assert(ring.unstageable() == (step % 2 != 0));
            }
        });
    }
    for (auto &thread : threads) thread.join();
}
""")


def test_q4_prepacked_dot2_matches_single_tiles_on_k3(tmp_path):
    model = Path("/proc/device-tree/model")
    if platform.machine() != "riscv64" or not model.is_file() or b"K3" not in model.read_bytes().upper():
        pytest.skip("A100 IME2 hardware required")
    _compile(tmp_path, r"""
#include <cassert>
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>
using namespace ftt::kernels::strided;

int main() {
    constexpr int blocks = 8;
    alignas(64) Q4PanelV2 weights[2 * blocks];
    alignas(64) ActivationBlock input[blocks * 8];
    for (int b = 0; b < 2 * blocks; ++b) {
        auto &w = weights[b];
        for (int n = 0; n < 32; ++n) {
            w.d[n] = static_cast<_Float16>(.00390625f * (1 + (b + n) % 7));
            w.dmin[n] = static_cast<_Float16>(.001953125f * (1 + (2 * b + n) % 5));
            for (int g = 0; g < 8; ++g) {
                w.scale[g][n] = (b + n + 3 * g) % 64;
                w.min[g][n] = (3 * b + 5 * n + g) % 64;
                for (int k = 0; k < 16; ++k) w.qs[g][n][k] = Byte(b + 13 * n + 5 * g + 7 * k);
            }
        }
    }
    for (int g = 0; g < blocks * 8; ++g) {
        input[g].scale = .015625f * (1 + g % 7);
        input[g].sum = 0;
        for (int j = 0; j < 32; ++j) {
            input[g].qs[j] = (g * 13 + j * 7) % 255 - 127;
            input[g].sum += input[g].qs[j];
        }
    }
    auto *stream = ftt::arch::a100_stream();
    assert(stream);
    const auto dispatch = [&](int first, int end, spert::Context *ctx) {
        if (first == end) return;
        const auto shared = ctx->shared_buffer();
        assert(shared.data && shared.size >= sizeof(weights) + blocks * 8 * sizeof(PackedQ4Act));
        auto *w = static_cast<Q4PanelV2 *>(shared.data);
        auto *pa = reinterpret_cast<PackedQ4Act *>(w + 2 * blocks);
        memcpy_tcm_u4(w, weights, sizeof(weights));
        pack_q4_act_tcm(input, pa, blocks * 8);
        for (int count : {0, 1, 2, blocks}) {
            float actual[64], expected[64];
            q4_ime2_dot_tcm_prepacked(w, pa, count, expected);
            q4_ime2_dot_tcm_prepacked(w + blocks, pa, count, expected + 32);
            q4_ime2_dot2_tcm_prepacked(w, w + blocks, pa, count, actual, actual + 32);
            assert(std::memcmp(actual, expected, sizeof(actual)) == 0);
        }
    };
    auto work = ftt::arch::launch_a100(*stream, 0, 1, dispatch, ftt::arch::resident_dispatch);
    assert(work.valid() && work.sync() == spert::Status::Ok);
}
""", native_k3=True)
