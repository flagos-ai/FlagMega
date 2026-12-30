# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0




from flagmega.compiler.core.codegen.cpp.tests.spacemit_support import _Graph, _compile, _silu


def test_k3_operator_spans_preserve_execution_ordinals(tmp_path):
    from flagmega.compiler.core.codegen.cpp.platforms.spacemit.k3.package import _function
    from flagmega.compiler.core.codegen.cpp.renderer import CPP_RENDERER_VERSION, render_cpp_package

    graph = _Graph()
    graph.tokens = 1
    _silu(graph)
    for call in graph.calls:
        for param in (*call["inputs"], *call["outputs"]):
            abi = param["buffers"][0]["abi"]
            abi["pool_byte_offset"] = abi["pool_byte_offset"] // (1 << 26) * 2048
    function = _function("main", {"main": graph.binding()}, {})
    source = render_cpp_package({
        "platform": "spacemit", "entry_template": "entrypoints/platforms/spacemit/k3/launch.cpp.jinja",
        "device_functions": [function], "entry_function": "main", "constant_recipes": [],
        "native_runtime_dimensions": [], "native_runner": {"arguments": [{"dtype": "uint8"}]},
    }, CPP_RENDERER_VERSION)
    _compile(tmp_path, source + r"""
#include <cassert>
int main() {
    alignas(64) float memory[2560]{};
    void *arguments[] = {memory};
    for (Index i = 0; i < 512; ++i) {
        memory[512 + i] = .5f;
        memory[1024 + i] = 2.f;
    }
    std::uint64_t spans[4]{};
    LaunchContext context{nullptr, nullptr, spans};
    const FlagmegaLaunchContext launch_ctx{sizeof(FlagmegaLaunchContext), 0u, nullptr, nullptr, &context};
    assert(flagmega_launch(arguments, nullptr, 0u, &launch_ctx) == 0 && context.ordinal == 2);
    assert(spans[0] && spans[0] <= spans[1] && spans[1] <= spans[2] && spans[2] <= spans[3]);
    const float expected = memory[2048];
    assert(expected > 0.f);
    memory[2048] = 0;
    context.spans = nullptr;
    assert(flagmega_launch(arguments, nullptr, 0u, &launch_ctx) == 0 && context.ordinal == 2);
    assert(memory[2048] == expected);
}
""")


def test_k3_launch_resolves_bindings_once_and_refreshes_reused_addresses(tmp_path):
    from flagmega.compiler.core.codegen.cpp.platforms.spacemit.k3.package import _function
    from flagmega.compiler.core.codegen.cpp.renderer import CPP_RENDERER_VERSION, render_cpp_package

    graph = _Graph()
    readonly = graph.tensor(1, 2)
    readonly["runtime_argument"] = "weights"
    readonly["abi"]["pool_byte_offset"] = 0
    bound = graph.tensor(1, 2)
    bound["runtime_argument"] = "bound"
    bound["abi"]["pool_byte_offset"] = 0
    out = graph.tensor(1, 2)
    out["abi"]["pool_byte_offset"] = 0
    for _ in range(2):
        graph.call("math.add", (readonly, bound), out, absorbed=False)
    binding = graph.binding()
    binding["pools"] = [{"name": "weights", "storage": "rdata"}]
    binding["arguments"] = [{"name": "bound"}]
    binding["signature"] = ["workspace", "bound"]
    function = _function("main", {"main": binding}, {})
    source = render_cpp_package({
        "platform": "spacemit", "entry_template": "entrypoints/platforms/spacemit/k3/launch.cpp.jinja",
        "device_functions": [function], "entry_function": "main", "constant_recipes": [],
        "native_runtime_dimensions": [],
        "native_runner": {"arguments": [{"dtype": "uint8"}, {"dtype": "uint8"}]},
    }, CPP_RENDERER_VERSION)
    _compile(tmp_path, source + r"""
#include <cassert>
int main() {
    struct Data {
        float first[2]{1.f, 2.f}, second[2]{5.f, 6.f}, bound[2]{3.f, 4.f}, output[2]{};
        float *current = first;
        int calls = 0;
    } data;
    void *arguments[] = {data.output, data.bound};
    LaunchContext context{&data, [](void *user, std::uint64_t offset) -> Byte * {
        auto &state = *static_cast<Data *>(user);
        ++state.calls;
        if (offset == shared_pool_request) return nullptr;
        assert(offset == 0);
        return reinterpret_cast<Byte *>(state.current);
    }, nullptr};
    const FlagmegaLaunchContext launch_ctx{sizeof(FlagmegaLaunchContext), 0u, nullptr, nullptr, &context};
    assert(flagmega_launch(arguments, nullptr, 0u, &launch_ctx) == 0 && context.ordinal == 2);
    assert(data.output[0] == 4.f && data.output[1] == 6.f && data.calls == 2);
    data.calls = 0;
    assert(flagmega_launch(arguments, nullptr, 0u, &launch_ctx) == 0 && context.ordinal == 2);
    assert(data.output[0] == 4.f && data.output[1] == 6.f && data.calls == 2);
    data.current = data.second;
    data.calls = 0;
    assert(flagmega_launch(arguments, nullptr, 0u, &launch_ctx) == 0 && context.ordinal == 2);
    assert(data.output[0] == 8.f && data.output[1] == 10.f && data.calls == 3);

    // Additional keys stay cached on a steady launch and rebind when base shifts.
    BindingCache cache;
    struct Rebinding {
        Byte first[16]{}, second[16]{}, bound[2]{};
        int calls = 0;
        bool readonly_changed = false;
    } state;
    const LaunchContext source{&state, [](void *user, std::uint64_t key) -> Byte * {
        auto &state = *static_cast<Rebinding *>(user);
        ++state.calls;
        return (state.readonly_changed ? state.second : state.first) + key;
    }, nullptr};
    std::array<BoundSlot, 16> slots;
    const auto resolve = [&] {
        const flagmega_dim_t dims[] = {1};
        if (!cache.validate_or_reset(source, state.bound, dims)) {
            for (std::uint64_t key = 0; key < 16; ++key) cache.bind_readonly(slots[key], key);
            cache.finish();
        }
        for (std::uint64_t key = 0; key < 16; ++key)
            assert(slots[key].data == (state.readonly_changed ? state.second : state.first) + key);
        return std::exchange(state.calls, 0);
    };
    assert(resolve() == 16);
    assert(resolve() == 1);
    state.readonly_changed = true;
    assert(resolve() == 17);
    assert(resolve() == 1);
}
""")


def test_flat_slots_distinguish_repeated_nested_frames(tmp_path):
    from flagmega.compiler.core.codegen.cpp.platforms.spacemit.k3.package import _function
    from flagmega.compiler.core.codegen.cpp.renderer import CPP_RENDERER_VERSION, render_cpp_package

    graph = _Graph()
    data, out = graph.tensor(1, 2), graph.tensor(1, 2)
    data["runtime_argument"] = "data"
    out["runtime_argument"] = "out"
    for edge in (data, out):
        edge["abi"]["pool_byte_offset"] = 0
    graph.call("math.add", (data, data), out, absorbed=False)
    child = graph.binding()
    child.update(signature=["data", "out"], arguments=[
        {"name": "data", "buffer": data["actual"]}, {"name": "out", "buffer": out["actual"]},
    ])
    parent = _Graph().binding()
    parent.update(signature=["output"], pools=[{"name": "weights", "storage": "rdata"}])

    def event(index):
        def edge(tensor, argument, storage):
            abi = dict(tensor["abi"], storage=storage, pool_byte_offset=index * 8,
                       physical_buffer=f"{storage}_{index}")
            return {"formal": tensor["actual"], "actual": f"{storage}_{index}",
                    "actual_runtime_argument": argument, "actual_abi": abi}
        return {"call": f"child{index}", "kind": "function_call", "callee": "child",
                "arguments": [edge(data, "weights", "rdata")], "results": [edge(out, "output", "parameter")],
                "memory_pools": []}

    parent["call_abi"]["events"] = [event(0), event(1)]
    bindings = {"child": child, "main": parent}
    names = ("child", "main")
    source = render_cpp_package({
        "platform": "spacemit", "entry_template": "entrypoints/platforms/spacemit/k3/launch.cpp.jinja",
        "device_functions": [_function(name, bindings, {}) for name in names], "entry_function": "main",
        "constant_recipes": [], "native_runtime_dimensions": [], "native_runner": {"arguments": [{"dtype": "uint8"}]},
    }, CPP_RENDERER_VERSION)
    _compile(tmp_path, source + r"""
#include <cassert>
int main() {
    struct Data {
        float first[4]{1.f, 2.f, 5.f, 6.f}, second[4]{8.f, 9.f, 11.f, 12.f};
        float *current = first;
        int calls = 0;
    } data;
    float output[4]{};
    void *arguments[] = {output};
    LaunchContext context{&data, [](void *user, std::uint64_t key) -> Byte * {
        auto &state = *static_cast<Data *>(user);
        ++state.calls;
        if (key == shared_pool_request) return nullptr;
        return reinterpret_cast<Byte *>(state.current) + key;
    }, nullptr};
    const auto launch = [&] {
        const FlagmegaLaunchContext launch_ctx{sizeof(FlagmegaLaunchContext), 0u, nullptr, nullptr, &context};
        assert(flagmega_launch(arguments, nullptr, 0u, &launch_ctx) == 0 && context.ordinal == 2);
        for (int i = 0; i < 4; ++i) assert(output[i] == 2.f * data.current[i]);
        return std::exchange(data.calls, 0);
    };
    assert(launch() == 3);
    assert(launch() == 2);
    data.current = data.second;
    assert(launch() == 4);
    assert(launch() == 2);
}
""")


def test_flat_slots_refresh_scalar_dependent_readonly_views(tmp_path):
    from flagmega.compiler.core.codegen.cpp.platforms.spacemit.k3.package import _function
    from flagmega.compiler.core.codegen.cpp.renderer import CPP_RENDERER_VERSION, render_cpp_package

    graph = _Graph()
    weight, out = graph.tensor(1, 2), graph.tensor(1, 2)
    weight["runtime_argument"] = "weights"
    weight["abi"].update(pool_byte_offset=0, view_byte_offset_expression="(offset).to(tl.int64)")
    out["abi"]["pool_byte_offset"] = 0
    graph.call("math.add", (weight, weight), out, absorbed=False)
    binding = graph.binding()
    binding.update(signature=["workspace", "offset"], pools=[{"name": "weights", "storage": "rdata"}],
                   arguments=[{"name": "offset", "scalar_dtype": "int64"}])
    function = _function("main", {"main": binding}, {})
    assert function["dynamic_bindings"]
    assert len(function["binding_slots"]) == 1
    source = render_cpp_package({
        "platform": "spacemit", "entry_template": "entrypoints/platforms/spacemit/k3/launch.cpp.jinja",
        "device_functions": [function], "entry_function": "main", "constant_recipes": [],
        "native_runtime_dimensions": [], "native_runner": {
            "arguments": [{"dtype": "float32"}, {"dtype": "int64", "runtime_value_kind": "scalar"}],
        },
    }, CPP_RENDERER_VERSION)
    _compile(tmp_path, source + r"""
#include <cassert>
int main() {
    float weights[] = {1.f, 2.f, 5.f, 6.f}, out[2]{};
    std::int64_t offset = 0;
    void *arguments[] = {out, &offset};
    LaunchContext context{weights, [](void *user, std::uint64_t key) -> Byte * {
        if (key == shared_pool_request) return nullptr;
        return static_cast<Byte *>(user) + key;
    }, nullptr};
    const FlagmegaLaunchContext launch_ctx{sizeof(FlagmegaLaunchContext), 0u, nullptr, nullptr, &context};
    for (std::int64_t next : {0, 8, 8, 0}) {
        offset = next;
        assert(flagmega_launch(arguments, nullptr, 0u, &launch_ctx) == 0 && context.ordinal == 1);
        assert(out[0] == 2.f * weights[offset / 4] && out[1] == 2.f * weights[offset / 4 + 1]);
    }
}
""")
