# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


import pytest



def test_k3_persistent_a100_team_launches_nested_work_and_recovers(tmp_path):
    import shutil
    import subprocess

    from flagmega.compiler.core.codegen.cpp.build import FTT_INCLUDE_DIR
    from flagmega.compiler.core.codegen.cpp.renderer import CPP_RENDERER_VERSION, render_cpp_package

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    (tmp_path / "spert.hpp").write_text(r"""
#pragma once
#include <chrono>
#include <future>
#include <latch>
#include <thread>
#include <utility>
#include <vector>

namespace spert {
enum class Status { Ok, InvalidArg, Failed, Timeout };
struct Grid { int workers; };
struct Context {
    int id;
    std::latch *entered;
    int program_id() {
        if (auto *start = std::exchange(entered, nullptr)) start->count_down();
        return id;
    }
    struct Buffer { void *data; std::size_t size; };
    Buffer shared_buffer() const { return {nullptr, 0}; }
};
struct Future {
    std::shared_future<void> done;
    bool valid() const { return done.valid(); }
    Status sync(int milliseconds = 0) const {
        if (milliseconds && done.wait_for(std::chrono::milliseconds(milliseconds)) != std::future_status::ready)
            return Status::Timeout;
        done.get();
        return Status::Ok;
    }
};
inline int backend(const char *) { return 0; }
struct Info { int core_arch_id, vlen, num_cores; };
inline Info backend_info(int) { return {0xa064, 128, 8}; }
inline int launches = 0;
struct Stream {
    explicit Stream(int) {}
    bool valid() const { return true; }
    template<class Task>
    Future launch(Grid grid, Task task) {
        ++launches;
        auto entered = std::make_shared<std::latch>(grid.workers);
        std::vector<std::thread> threads;
        for (int i = 0; i < grid.workers; ++i) {
            threads.emplace_back([=] {
                Context ctx{i, entered.get()};
                task(&ctx);
            });
        }
        entered->wait();
        // Model a caller descheduled longer than the resident idle timeout
        // while all eight workers are still starting the first dispatch.
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        return {std::async(std::launch::async, [threads = std::move(threads)]() mutable {
            for (auto &thread : threads) thread.join();
        }).share()};
    }
};
}
""")
    source, binary = tmp_path / "team.cc", tmp_path / "team"
    launcher = render_cpp_package({
        "platform": "spacemit", "entry_template": "entrypoints/platforms/spacemit/k3/launch.cpp.jinja",
        "entry_function": "decode", "constant_recipes": [],
        "native_runtime_dimensions": [{"name": "dim_tokens", "runtime_dim_bounds": [1, 4]}],
        "native_runner": {"arguments": [{"dtype": "uint8"}]},
        "device_functions": [{
            "name": "decode", "arguments": ["data"], "scalar": {}, "dimensions": {"tokens": "dim_tokens"},
            "team_safe": "true",
            "statements": [
                {"nested": False, "empty_count": 3},
                {"nested": False, "kernel": "routing",
                 "values": ["{Tensor(context.readonly_at(0), Type::f32, {1, 4}, {4, 1})}",
                            "{Tensor(data + 16, Type::f32, {1, 1}, {1, 1}), "
                            "Tensor(data + 20, Type::i32, {1, 1}, {1, 1})}", "1", "1.f", '"sigmoid"', "true"]},
            ],
        }],
    }, CPP_RENDERER_VERSION)
    source.write_text(launcher + r"""
#include <cassert>
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>
using namespace ftt::arch;
using namespace ftt::kernels::strided;

int main() {
    unsetenv("FLAGMEGA_K3_A100_TEAM");
    assert(!a100_team_enabled());
    setenv("FLAGMEGA_K3_A100_TEAM", "0", 1);
    auto *stream = a100_stream();
    assert(!run_in_a100_team(stream, [] { std::abort(); }));
    setenv("FLAGMEGA_K3_A100_TEAM", "1", 1);
    int visits[17] = {}, single_count = 0;
    const auto run = [&] {
        auto *w = a100_team();
        assert(w && w->ctx->program_id() == w->id);
        auto data = w->team->shared_scratch<int>(w->workers);
        for (int repeat = 0; repeat < 100; ++repeat) {
            data[w->id] = repeat + w->id;
            w->run_single([&] {
                ++single_count;
                for (int i = 0; i < w->workers; ++i) assert(data[i] == repeat + i);
            });
        }
        const auto task = [&](auto first, auto last, spert::Context *ctx) {
            assert(ctx == w->ctx && first == 3 + w->id * 13 / 8 && last == 3 + (w->id + 1) * 13 / 8);
            for (auto i = first; i < last; ++i) ++visits[i];
        };
        assert(launch_a100(*stream, 3, 16, task).sync() == spert::Status::Ok);
        assert(launch_a100(*stream, 3, 16, task, resident_dispatch).sync() == spert::Status::Ok);
        assert(parallel_for_a100(0, 17, [&](auto i, int id) {
            assert(id >= 0 && id < 8);
            ++visits[i];
        }));
        w->run_single([&] {
            w->team->shared_flag().store(true);
            w->team->shared_turns()[0].value.store(1);
        });
        w->reset_shared_dispatch();
        assert(!w->team->shared_flag().load() && w->team->shared_turns()[0].value.load() == 0);
        w->run_parallel(3, [&](auto first, auto last) {
            for (auto i = first; i < last; ++i) ++visits[i];
        });
        w->run_single([&] {
            for (int i = 0; i < 17; ++i) assert(visits[i] == (i < 3 ? 2 : i < 16 ? 3 : 1));
        });
    };
    assert(run_in_a100_team(stream, run));
    assert(single_count == 100 && spert::launches == 1 && !a100_team());
    for (int failing_id : {0, 5}) {
        try {
            run_in_a100_team(stream, [&] {
                auto *w = a100_team();
                if (failing_id == 0) {
                    w->run_single([] { throw std::logic_error("single failure"); });
                } else {
                    auto completion = launch_a100(*stream, 0, 8, [](auto, auto, auto *) {});
                    if (w->id == failing_id) throw std::logic_error("nested failure");
                    (void)completion.sync();
                }
            });
            assert(false);
        } catch (const std::logic_error &) {}
        assert(run_in_a100_team(stream, [] {
            auto *w = a100_team();
            assert(w && w->local_sense == 0);
            w->barrier();
        }));
    }
    struct Data {
        float logits[4]{1.f, 2.f, -2.f, 4.f};
        float score = 0;
        std::int32_t expert = -1;
        std::atomic<int> team_resolves{0};
    } data;
    void *args[] = {&data};
    std::uint64_t spans[8]{};
    LaunchContext context{&data, [](void *state, std::uint64_t offset) -> Byte * {
        if (offset == shared_pool_request) return nullptr;
        auto *value = static_cast<Data *>(state);
        if (a100_team()) ++value->team_resolves;
        return reinterpret_cast<Byte *>(value->logits);
    }, spans};
    const int launches = spert::launches;
    const FlagmegaLaunchContext launch_ctx{sizeof(FlagmegaLaunchContext), 0u, nullptr, nullptr, &context};
    const flagmega_dim_t two_tokens[] = {2};
    const flagmega_dim_t one_token[] = {1};
    assert(flagmega_launch(args, two_tokens, 1u, &launch_ctx) == 0 && context.ordinal == 4);
    assert(spert::launches == launches && data.score == 1.f && data.expert == 3 && data.team_resolves == 0);
    data.expert = -1;
    assert(flagmega_launch(args, one_token, 1u, &launch_ctx) == 0 && context.ordinal == 4 && data.expert == 3);
    assert(spans[0] && std::is_sorted(std::begin(spans), std::end(spans)));
    assert(data.team_resolves == a100_workers);
    setenv("FLAGMEGA_K3_A100_TEAM", "0", 1);
    assert(!run_in_a100_team(stream, [] { std::abort(); }));
}
""")
    subprocess.run([compiler, "-std=c++20", "-O2", "-pthread", "-DFTT_ARCH_SPACEMIT_K3",
                    "-DFTT_SPACEMIT_SPERT", "-I", str(tmp_path), "-I", str(FTT_INCLUDE_DIR),
                    str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=15)


def test_k3_q4_hp_quantizer_dense_matches_strided_scalar_bit_for_bit(tmp_path):
    import platform
    import shutil
    import subprocess

    from flagmega.compiler.core.codegen.cpp.build import FTT_INCLUDE_DIR

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    source, binary = tmp_path / "q4_hp.cc", tmp_path / "q4_hp"
    source.write_text(r"""
#include <cassert>
#include <cfenv>
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>
using namespace ftt::kernels::strided;

int main() {
    std::fesetround(FE_TONEAREST);
    constexpr Index rows = 9, width = 512;
    alignas(64) float dense[rows * width] = {}, strided[rows * width * 2] = {};
    for (Index i = 0; i < rows * width; ++i) {
        const Index g = i / 32, k = i % 32;
        const float scale = std::ldexp(float(g % 13 + 1), int(g % 7) - 4);
        // Include positive and negative ties, uneven group peaks and a zero super-block.
        const float value = g < 8 ? 0.f : (k == 0 ? 127.f : (k % 2 ? 1.f : -1.f) * (k + .5f)) * scale;
        dense[i] = strided[i * 2] = value;
    }
    const Tensor packed(reinterpret_cast<Byte *>(dense), Type::f32, {rows, width}, {width, 1});
    const Tensor reference(reinterpret_cast<Byte *>(strided), Type::f32, {rows, width}, {width * 2, 2});
    const auto scalar = quantize(reference, true, "q8_1_rne_hp");
    const std::vector<ActivationBlock> expected(scalar.begin(), scalar.end());
    const auto actual = quantize(packed, true, "q8_1_rne_hp");
    assert(actual.size() == expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i) {
        assert(std::bit_cast<std::uint32_t>(actual[i].scale) == std::bit_cast<std::uint32_t>(expected[i].scale));
        assert(actual[i].sum == expected[i].sum);
        assert(std::equal(std::begin(actual[i].qs), std::end(actual[i].qs), std::begin(expected[i].qs)));
    }
    assert(actual[0].sum == 0 && actual[8].qs[0] == 127 && actual[8].qs[1] == 2 && actual[8].qs[2] == -2);
    std::vector<ActivationBlock> hidden(expected.size());
    for (Index i = 0; i < rows * width / 256; ++i)
        routed_q4::quantize_rne_hp_block(dense + i * 256, hidden.data() + i * 8);
    for (std::size_t i = 0; i < hidden.size(); ++i) {
        assert(std::bit_cast<std::uint32_t>(hidden[i].scale) == std::bit_cast<std::uint32_t>(expected[i].scale));
        assert(hidden[i].sum == expected[i].sum);
        assert(std::equal(std::begin(hidden[i].qs), std::end(hidden[i].qs), std::begin(expected[i].qs)));
    }
}
""")
    command = [compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", "-DFTT_ARCH_SPACEMIT_K3"]
    if platform.machine().startswith("riscv"):
        command.append("-march=rv64gcv_zfh")
    subprocess.run([*command, "-I", str(FTT_INCLUDE_DIR), str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=15)


@pytest.fixture(params=[False, True], ids=["host", "a100"])
def k3_native_flags(request):
    import platform
    from pathlib import Path

    from flagmega.compiler.core.codegen.cpp.platforms.spacemit.k3.build import ISA

    if not request.param:
        return [], []
    model = Path("/proc/device-tree/model")
    if platform.machine() != "riscv64" or not model.is_file() or b"K3" not in model.read_bytes().upper():
        pytest.skip("requires a native SpacemiT K3 board")
    return [f"-march={ISA}", "-DFTT_SPACEMIT_IME2", "-DFTT_SPACEMIT_SPERT"], ["-lspert", "-ldl"]
