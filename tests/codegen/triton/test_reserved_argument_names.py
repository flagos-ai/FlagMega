# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""A runtime argument never takes a name the generated functions already bind.

Every entry and call function starts with the shared mesh-coordinate prologue
(shard_coord<N>, shard_x, shard_y, shard_index, block_index) and generated
Triton modules import tl, tle, triton, libdevice, ... . Runtime arguments are
named after editable IR values and become the functions' parameters, so an IR
value spelled like one of those names must get another parameter name.
"""

import ast
import re
from pathlib import Path

import pytest

from flagmega import ir as fm
from flagmega.artifacts import write_artifact
from flagmega.compiler import Compiler
from flagmega.options import CompileOptions

N, K = 256, 1024
RESERVED = ("shard_x", "shard_y", "shard_index", "shard_coord0", "shard_coord1", "block_index", "tl", "tle",
            "triton", "libdevice", "gpu", "sme", "ftt_source")
NAMES = ("value", *RESERVED)


def _add_all_reserved():

    class Graph(fm.Module):

        def forward(self):
            inputs = tuple(self.input(name, fm.tensor_type("float32", (K, )), id=name) for name in NAMES)
            acc = inputs[0]
            for item in inputs[1:]:
                acc = fm.F.math.add(acc, item)
            self.function("main", inputs, (acc, ))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


def _add(name):

    class Graph(fm.Module):

        def forward(self):
            value = self.input(name, fm.tensor_type("float32", (K, )), id=name)
            self.function("main", (value, ), (fm.F.math.add(value, value), ))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


def _fp8_projection(name):

    class Graph(fm.Module):

        def forward(self):
            value = self.input(name, fm.tensor_type("bfloat16", (1, K)), id=name)
            weight = self.input("weight", fm.tensor_type("float8_e4m3fn", (N, K)), id="weight")
            scale = self.input("weight_scale", fm.tensor_type("float32", (N // 128, K // 128)), id="weight_scale")
            output = fm.F.math.block_scaled_matmul(value, weight, scale, weight_block_n=128, weight_block_k=128,
                                                   name="projection")
            self.function("main", (value, weight, scale), (output, ))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


def _artifact(tmp_path, module, target):
    lowered = Compiler(CompileOptions(target=target)).compile(module).module
    return lowered, write_artifact(lowered, tmp_path / "artifact", target=target, emit_executable=True)


def _rebound_parameters(source):
    """Parameters a function body assigns, other than AMD's ``p = pin(p)`` uniform pinning."""
    rebound = {}
    for function in ast.walk(ast.parse(source)):
        if not isinstance(function, ast.FunctionDef):
            continue
        parameters = {argument.arg for argument in function.args.args}
        names = set()
        for node in ast.walk(function):
            if isinstance(node, ast.Assign):
                pinned = (isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
                          and node.value.func.id == "_flagmega_amd_uniform_parameter")
                names |= {target.id for target in node.targets if isinstance(target, ast.Name) and not pinned}
            elif isinstance(node, (ast.For, ast.AugAssign, ast.AnnAssign)) and isinstance(node.target, ast.Name):
                names.add(node.target.id)
        if names & parameters:
            rebound[function.name] = sorted(names & parameters)
    return rebound


def _parameters(source):
    return {argument.arg for function in ast.walk(ast.parse(source)) if isinstance(function, ast.FunctionDef)
            for argument in function.args.args}


FP8_RESERVED_CASES = [
    (target, name)
    for idx, name in enumerate(NAMES)
    for target in (("nvidia-sm90", "nvidia-sm120", "amd-gfx1201")[idx % 3],)
]


@pytest.mark.parametrize("target", ["nvidia-sm90", "nvidia-sm120", "amd-gfx1201", "amd-gfx1100"])
def test_runtime_arguments_avoid_the_names_generated_code_binds(tmp_path, target):
    _, path = _artifact(tmp_path, _add_all_reserved(), target)
    source = (path / "generated_kernels.py").read_text()
    assert not _rebound_parameters(source)
    assert not set(RESERVED) & _parameters(source)


@pytest.mark.parametrize(("target", "name"), FP8_RESERVED_CASES)
def test_fp8_runtime_arguments_avoid_the_names_generated_code_binds(tmp_path, target, name):
    _, path = _artifact(tmp_path, _fp8_projection(name), target)
    source = (path / "generated_kernels.py").read_text()
    assert not _rebound_parameters(source)
    assert not set(RESERVED) & _parameters(source)


def test_an_unreserved_name_keeps_its_spelling(tmp_path):
    # Only reserved spellings move; ordinary names stay readable and stable.
    for name in ("value", "shard", "shard_coord", "block_indices", "tl_value"):
        _, path = _artifact(tmp_path / name, _add(name), "nvidia-sm90")
        assert name in _parameters((path / "generated_kernels.py").read_text())


@pytest.mark.parametrize("name", ["shard_x", "block_index", "ftt_source", "float", "new", "this"])
def test_cpp_runtime_arguments_avoid_the_names_generated_code_binds(tmp_path, name):
    import re

    from flagmega.codegen.cpp.renderer import render_cpp_source_package

    lowered = Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="cpp")).compile(_add(name)).module
    render_cpp_source_package(lowered, tmp_path)
    source = (tmp_path / "generated_kernels.cpp").read_text()
    # A parameter is "<type> *<name>" in a function signature; the prologue and
    # templates declare their own locals with these names.
    parameters = set(re.findall(r"\*\s*(\w+)\s*[,)]", source))
    assert name not in parameters and f"argument_{name}" in parameters


def _macro(path, name):
    source = path.read_text()
    start = source.index(f"{{% macro {name}(")
    return source[start:source.index("{%- endmacro %}", start)]


def _sample(template_name):
    # shard_coord{{ axis }} -> shard_coord0
    return re.sub(r"\{\{[^}]*\}\}", "0", template_name)


def test_every_prologue_local_is_reserved():
    from flagmega.abi.package.runtime_binding import _reserved_argument_name

    codegen = Path(__file__).parents[3] / "src" / "flagmega" / "codegen"
    triton_prologue = _macro(codegen / "triton" / "entrypoints" / "_common.py.jinja", "mesh_coordinates")
    cpp_prologue = _macro(codegen / "cpp" / "templates" / "entrypoints" / "_common.cpp.jinja", "mesh_coordinates")
    names = {_sample(name) for name in re.findall(r"^\s+([A-Za-z_][\w{}\s]*?)\s*=[^=]", triton_prologue, re.M)}
    names |= {_sample(name) for name in re.findall(r"const ftt::dim_t ([\w{}\s]+?)\s*=", cpp_prologue)}
    assert {"shard_coord0", "shard_x", "shard_y", "shard_index", "block_index"} <= names
    # Argument names are lowercase and never start with an underscore.
    unreserved = {name for name in names
                  if not name.startswith("_") and name == name.lower() and not _reserved_argument_name(name)}
    assert not unreserved, f"prologue locals a runtime argument may still take: {sorted(unreserved)}"


def test_every_imported_module_name_is_reserved():
    from flagmega.abi.package.runtime_binding import _reserved_argument_name

    root = Path(__file__).parents[3] / "src" / "flagmega" / "codegen" / "triton"
    names = set()
    for template in root.rglob("*.jinja"):
        source = re.sub(r"\{\{[^}]*\}\}", "_template_value", template.read_text())
        imports = re.findall(r"^[ \t]*((?:from [\w.]+ )?import (?:\([^)]*\)|[^\n]+))", source, re.M)
        for statement in imports:
            node = ast.parse(statement).body[0]
            names.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
    assert {"tl", "tle", "triton", "libdevice"} <= names
    unreserved = {name for name in names
                  if not name.startswith("_") and name == name.lower() and not _reserved_argument_name(name)}
    assert not unreserved, f"module names a runtime argument may still take: {sorted(unreserved)}"


@pytest.mark.gpu
@pytest.mark.nvidia
@pytest.mark.parametrize("name", ["shard_x", "shard_index", "block_index", "tl"])
def test_fp8_projection_with_a_reserved_activation_name_compiles_offline_for_sm120(tmp_path, monkeypatch, name):
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    flagtree_backend = pytest.importorskip("triton._flagtree_backend")
    from tests.codegen.triton.test_kernel_programs import import_source

    # The explicit offline CUDA target has no active GPU to autodetect.
    monkeypatch.setattr(flagtree_backend, "FLAGTREE_BACKEND", "nvidia")
    _, path = _artifact(tmp_path, _fp8_projection(name), "nvidia-sm120")
    kernel = import_source(path / "generated_kernels.py").flagmega_main
    types = {f"argument_{name}": "*bf16", "weight_scale": "*fp32"}
    signature = {argument: types.get(argument, "*fp8e4nv" if argument.startswith("weight") else "*bf16")
                 for argument in kernel.arg_names}
    assert f"argument_{name}" in signature
    binary = triton.compile(ASTSource(kernel, signature), target=GPUTarget("cuda", 120, 32),
                            options={"num_warps": 4})
    assert binary.metadata.num_warps == 4


def _executable_target(torch):
    """The FlagMega target of GPU 0, or None."""
    if not torch.cuda.is_available():
        return None
    if torch.version.hip:
        arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
        return {"gfx1201": "amd-gfx1201", "gfx1100": "amd-gfx1100"}.get(arch)
    return {(9, 0): "nvidia-sm90", (12, 0): "nvidia-sm120"}.get(tuple(torch.cuda.get_device_capability(0)))


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["shard_x", "shard_index", "block_index", "tl"])
def test_a_reserved_input_name_runs_and_matches_the_evaluator(tmp_path, name):
    torch = pytest.importorskip("torch")
    from flagmega.evaluator import DictWeightResolver, TorchEvaluator
    from flagmega.runtime import load
    from flagmega.runtime.core.module import GeneratedTirCallGraphModule

    target = _executable_target(torch)
    if target is None:
        pytest.skip("requires an NVIDIA SM90/SM120 or AMD gfx1201/gfx1100 GPU")
    module = _add(name)
    values = {name: torch.randn(K, generator=torch.Generator().manual_seed(5))}
    expected = TorchEvaluator(DictWeightResolver({})).run(module, values)[0]
    _, path = _artifact(tmp_path, module, target)
    runtime = load(path, device="cuda:0")
    output = torch.full((K, ), float("nan"), device="cuda")
    device_values = {key: value.cuda() for key, value in values.items()}
    arguments = tuple(output if spec["role"] == "result" else device_values[spec["value"]]
                      for spec in runtime.external_arguments)
    GeneratedTirCallGraphModule.prepare(runtime, *arguments)
    GeneratedTirCallGraphModule.run_into(runtime, *arguments)
    torch.cuda.synchronize()
    torch.testing.assert_close(output.cpu(), expected)


def _two_functions_with_colliding_renames():
    """`tl` renames to `argument_tl`, which another function already spells that way, at another dtype."""

    class Graph(fm.Module):

        def forward(self):
            counts = fm.tensor_type("int32", (K, ))
            worker_in = self.input("argument_tl", counts, id="argument_tl")
            doubled = fm.F.math.add(worker_in, worker_in, name="doubled")
            self.function("worker", (worker_in, ), (doubled, ), attrs={"reusable": True, "noinline": True})
            value = self.input("tl", fm.tensor_type("float32", (K, )), id="tl")
            index = self.input("index", counts, id="index")
            called = fm.F.builtin.call(index, result_type=counts, callee="worker", name="called")
            self.function("main", (value, index), (fm.F.math.add(value, value), called))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


def test_cpp_argument_types_are_not_shared_by_a_renamed_and_a_real_name(tmp_path):
    from flagmega.codegen.cpp.renderer import render_cpp_source_package

    lowered = Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="cpp")).compile(
        _two_functions_with_colliding_renames()).module
    render_cpp_source_package(lowered, tmp_path)
    source = (tmp_path / "generated_kernels.cpp").read_text()
    pairs = {(name, kind) for kind, name in re.findall(r"\b(float|int|int32_t)\s*\*\s*(argument_tl\w*)\s*[,)]", source)}
    assert len({name for name, _ in pairs}) == 2, pairs


def _suffix_lands_on_another_functions_argument():
    """`tl` takes `argument_tl`, so the real `argument_tl` is suffixed to `argument_tl_1` -- another function's name."""

    class Graph(fm.Module):

        def forward(self):
            counts = fm.tensor_type("int32", (K, ))
            vector = fm.tensor_type("float32", (K, ))
            worker_in = self.input("argument_tl_1", counts, id="argument_tl_1")
            doubled = fm.F.math.add(worker_in, worker_in, name="doubled")
            self.function("worker", (worker_in, ), (doubled, ), attrs={"reusable": True, "noinline": True})
            tl = self.input("tl", vector, id="tl")
            real = self.input("argument_tl", vector, id="argument_tl")
            index = self.input("index", counts, id="index")
            called = fm.F.builtin.call(index, result_type=counts, callee="worker", name="called")
            self.function("main", (tl, real, index), (fm.F.math.add(tl, real), called))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


def _both_functions_suffix_to_the_same_name():
    """Each function independently reaches `argument_tl_1`: `main` to dodge `worker`'s name, `worker` to dedupe."""

    class Graph(fm.Module):

        def forward(self):
            counts = fm.tensor_type("int32", (K, ))
            first = self.input("argument_tl", counts, id="argument_tl")
            second = self.input("Argument_tl", counts, id="Argument_tl")
            summed = fm.F.math.add(first, second, name="summed")
            self.function("worker", (first, second), (summed, ), attrs={"reusable": True, "noinline": True})
            tl = self.input("tl", fm.tensor_type("float32", (K, )), id="tl")
            left = self.input("left", counts, id="left")
            right = self.input("right", counts, id="right")
            called = fm.F.builtin.call(left, right, result_type=counts, callee="worker", name="called")
            self.function("main", (tl, left, right), (fm.F.math.add(tl, tl), called))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


@pytest.mark.parametrize(
    "build",
    [_two_functions_with_colliding_renames, _suffix_lands_on_another_functions_argument,
     _both_functions_suffix_to_the_same_name],
    ids=["rename", "suffix", "shared_suffix"])
def test_cpp_argument_names_stay_distinct_across_functions_with_different_dtypes(tmp_path, build):
    from flagmega.codegen.cpp.renderer import render_cpp_source_package

    lowered = Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="cpp")).compile(build()).module
    render_cpp_source_package(lowered, tmp_path)
    source = (tmp_path / "generated_kernels.cpp").read_text()
    types = {}
    for kind, name in re.findall(r"\b(float|int|int32_t)\s*\*\s*(argument_tl\w*)\s*[,)]", source):
        assert types.setdefault(name, kind) == kind, f"{name} is declared as both {types[name]} and {kind}"
    assert {"float", "int"} <= {"int" if k in ("int", "int32_t") else k for k in types.values()}


def _pool_name_meets_an_external_name():
    """The implicit `workspace` pool of `main` must not take `workspace_1`, the formal of `worker`."""

    class Graph(fm.Module):

        def forward(self):
            vector = fm.tensor_type("float32", (K, ))
            formal = self.input("workspace_1", vector, id="workspace_1")
            scaled = fm.F.math.add(formal, formal, name="scaled")
            self.function("worker", (formal, ), (scaled, ), attrs={"reusable": True, "noinline": True})
            first = self.input("workspace", vector, id="workspace")
            second = self.input("Workspace", vector, id="Workspace")
            total = fm.F.math.add(first, second, name="total")
            once = fm.F.builtin.call(total, result_type=vector, callee="worker", name="once")
            twice = fm.F.builtin.call(once, result_type=vector, callee="worker", name="twice")
            self.function("main", (first, second), (twice, ))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


def test_cpp_pool_names_stay_distinct_from_external_argument_names(tmp_path):
    from flagmega.codegen.cpp.renderer import render_cpp_source_package

    lowered = Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="cpp")).compile(
        _pool_name_meets_an_external_name()).module
    render_cpp_source_package(lowered, tmp_path)
    source = (tmp_path / "generated_kernels.cpp").read_text()
    types = {}
    for kind, name in re.findall(r"\b(unsigned char|float|int)\s*\*\s*(\w+)\s*[,)]", source):
        assert types.setdefault(name, kind) == kind, f"{name} is declared as both {types[name]} and {kind}"
    assert "unsigned char" in types.values(), "the case no longer needs a workspace pool"


def _names_that_differ_only_in_case():
    """`x` and `X` lowercase to the same spelling; the two functions give it different dtypes."""

    class Graph(fm.Module):

        def forward(self):
            counts = fm.tensor_type("int32", (K, ))
            formal = self.input("X", counts, id="X")
            doubled = fm.F.math.add(formal, formal, name="doubled")
            self.function("worker", (formal, ), (doubled, ), attrs={"reusable": True, "noinline": True})
            value = self.input("x", fm.tensor_type("float32", (K, )), id="x")
            index = self.input("index", counts, id="index")
            called = fm.F.builtin.call(index, result_type=counts, callee="worker", name="called")
            self.function("main", (value, index), (fm.F.math.add(value, value), called))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


# Names that collide after sanitizing, with the reserved, generated and suffixed spellings of this module.
_ADVERSARIAL_NAMES = ("tl", "Tl", "tle", "argument_tl", "Argument_tl", "argument_tl_1", "argument_tl_2", "workspace",
                      "Workspace", "workspace_1", "workspace_2", "rdata", "Rdata", "device_dptr", "shard_x",
                      "argument_shard_x", "loop_iv", "x", "x_1", "X", "float", "argument_float", "new", "ftt_source",
                      "1abc", "a-b", "a_b")


def _random_names_graph(seed):
    import random

    rng = random.Random(seed)
    pool = list(_ADVERSARIAL_NAMES)
    rng.shuffle(pool)
    take = iter(pool)

    class Graph(fm.Module):

        def forward(self):
            workers = []
            for index in range(rng.randint(1, 2)):
                ty = fm.tensor_type(rng.choice(("float32", "int32")), (K, ))
                formals = [self.input(name, ty, id=name) for name in (next(take) for _ in range(rng.randint(1, 2)))]
                total = fm.F.math.add(formals[0], formals[-1], name=f"worker{index}_total")
                self.function(f"worker{index}", tuple(formals), (total, ), attrs={"reusable": True, "noinline": True})
                workers.append((f"worker{index}", ty, len(formals)))
            inputs, outputs = [], []
            for callee, ty, count in workers:
                arguments = []
                for position in range(count):
                    name = next(take, f"extra_{callee}_{position}")
                    arguments.append(self.input(name, ty, id=name))
                inputs.extend(arguments)
                current = arguments[0]
                for repeat in range(rng.randint(1, 2)):
                    current = fm.F.builtin.call(*(arguments if repeat == 0 else (current, ) * count), result_type=ty,
                                                callee=callee, name=f"{callee}_call{repeat}")
                outputs.append(current)
            self.function("main", tuple(inputs), tuple(outputs))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


def _assert_one_type_per_cpp_name(tmp_path, module):
    from flagmega.codegen.cpp.renderer import render_cpp_source_package

    lowered = Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="cpp")).compile(module).module
    render_cpp_source_package(lowered, tmp_path)
    types = {}
    for kind, name in re.findall(r"\b(unsigned char|float|int|int32_t)\s*\*\s*(\w+)\s*[,)]",
                                 (tmp_path / "generated_kernels.cpp").read_text()):
        kind = "int" if kind == "int32_t" else kind
        assert types.setdefault(name, kind) == kind, f"{name} is declared as both {types[name]} and {kind}"


def test_cpp_names_that_differ_only_in_case_are_not_shared_across_dtypes(tmp_path):
    _assert_one_type_per_cpp_name(tmp_path, _names_that_differ_only_in_case())


# The first five failed on earlier revisions of the allocator; the rest are ordinary draws.
@pytest.mark.parametrize("seed", [5135, 5046, 5171, 5186, 5063, 1, 2, 3])
def test_cpp_argument_names_keep_one_type_for_adversarial_names(tmp_path, seed):
    _assert_one_type_per_cpp_name(tmp_path, _random_names_graph(seed))


_NATIVE_NAMES = ("tl", "Tl", "tle", "argument_tl", "Argument_tl", "argument_tl_1", "workspace", "Workspace",
                 "workspace_1", "workspace_2", "rdata", "block_local_data", "device_dptr", "shard_x", "loop_iv", "x",
                 "X", "x_1", "float", "new", "ftt_source", "a-b", "a_b", "y", "Y", "d", "a_vectorized_compute")


def _random_native_program_graph(seed):
    """Reusable layers whose operators run on different execution meshes, so the C++ backend emits native programs.

    Formals, caller inputs and operator names are all drawn from `_NATIVE_NAMES`: an operator's name becomes a
    runtime argument of its program just like a formal does.
    """
    import random

    from flagmega.ir.ops.core import construction_scope

    rng = random.Random(seed)
    pool = list(_NATIVE_NAMES)
    rng.shuffle(pool)
    take = iter(pool)
    extra = iter(f"n{index}" for index in range(100))

    def name():
        return next(take, None) or next(extra)

    builder = fm.IRBuilder(dialect="high_level", stage="imported")
    meshes = ((8, 16), "*", (4, 16))
    layers = []
    for layer in range(rng.randint(1, 2)):
        ty = fm.tensor_type(rng.choice(("float32", "int32")), (4096, ))
        x, y = (builder.var(n, ty, id=n) for n in (name(), name()))
        with construction_scope(builder):
            current = x
            for step in range(rng.randint(2, 3)):
                current = fm.F.math.add(current, y, name=name(), metadata={"execution_mesh": meshes[step % 3]})
        builder.function(f"layer{layer}", (x, y), (current, ), attrs={"reusable": True})
        layers.append((f"layer{layer}", ty))
    inputs, outputs = [], []
    for callee, ty in layers:
        value, increment = (builder.var(n, ty, id=n) for n in (name(), name()))
        inputs += [value, increment]
        current = value
        for repeat in range(rng.randint(1, 2)):
            current = builder.call("builtin.call", (current, increment), ty, id=f"{callee}_call{repeat}",
                                   attrs={"callee": callee})
        outputs.append(current)
    builder.function("main", tuple(inputs), tuple(outputs))
    return builder.build(entry="main")


# 9003, 9004 and 9006 failed before the package-wide allocation; the rest are ordinary draws.
@pytest.mark.parametrize("seed", [9003, 9004, 9006, 0, 1, 2])
def test_cpp_native_program_argument_names_keep_one_type(tmp_path, seed, monkeypatch):
    from flagmega.codegen.cpp import programs

    native = []
    describe = programs.describe_cpp_programs
    monkeypatch.setattr(programs, "describe_cpp_programs", lambda *a, **k: native.append(1) or describe(*a, **k))
    _assert_one_type_per_cpp_name(tmp_path, _random_native_program_graph(seed))
    assert native, "the graph no longer reaches the native program path"


def _pool_names_by_function(lowered):
    from flagmega.abi.package.runtime_binding import describe_function_runtime_binding

    return {function: [(pool["name"], pool["storage"])
                       for pool in describe_function_runtime_binding(lowered, function_name=function)["pools"]]
            for function in lowered.function_map}


@pytest.mark.parametrize("target", ["nvidia-sm90", "nvidia-sm120", "amd-gfx1201"])
def test_a_runtime_pool_keeps_its_storage_name_when_an_argument_is_spelled_like_it(tmp_path, target):
    # Kernel templates, the paged-attention mesh validator and the IQ4 call-graph entry read the pool
    # as `workspace` / `rdata` literally, so it must not be moved to a suffix by a user's argument.
    lowered, path = _artifact(tmp_path, _pool_name_meets_an_external_name(), target)
    pools = [pool for function in _pool_names_by_function(lowered).values() for pool in function]
    assert ("workspace", "workspace") in pools
    assert all(name == storage for name, storage in pools), pools
    source = (path / "generated_kernels.py").read_text()
    assert "workspace" in _parameters(source)
    assert {"argument_workspace", "workspace_1"} <= _parameters(source)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5])
def test_pool_names_equal_storage_names_for_adversarial_names(seed):
    lowered = Compiler(CompileOptions(target="nvidia-sm90")).compile(_random_names_graph(seed)).module
    for function, pools in _pool_names_by_function(lowered).items():
        assert all(name == storage for name, storage in pools), (function, pools)


@pytest.mark.gpu
def test_a_workspace_pool_beside_arguments_spelled_like_it_runs_and_matches_the_evaluator(tmp_path):
    torch = pytest.importorskip("torch")
    from flagmega.evaluator import DictWeightResolver, TorchEvaluator
    from flagmega.runtime import load
    from flagmega.runtime.core.module import GeneratedTirCallGraphModule

    target = _executable_target(torch)
    if target is None:
        pytest.skip("requires an NVIDIA SM90/SM120 or AMD gfx1201/gfx1100 GPU")
    module = _pool_name_meets_an_external_name()
    generator = torch.Generator().manual_seed(11)
    values = {"workspace": torch.randn(K, generator=generator), "Workspace": torch.randn(K, generator=generator)}
    expected = TorchEvaluator(DictWeightResolver({})).run(module, values)[0]
    torch.testing.assert_close(expected, 4 * (values["workspace"] + values["Workspace"]))
    _, path = _artifact(tmp_path, module, target)
    runtime = load(path, device="cuda:0")
    output = torch.full((K, ), float("nan"), device="cuda")
    device_values = {key: value.cuda() for key, value in values.items()}
    arguments = tuple(output if spec["role"] == "result" else device_values[spec["value"]]
                      for spec in runtime.external_arguments)
    GeneratedTirCallGraphModule.prepare(runtime, *arguments)
    GeneratedTirCallGraphModule.run_into(runtime, *arguments)
    torch.cuda.synchronize()
    torch.testing.assert_close(output.cpu(), expected)


@pytest.fixture
def renamed_pools(monkeypatch):
    """Give every runtime pool a name other than its storage's, to find code that reads the literal spelling."""
    from flagmega.abi.package import runtime_binding

    allocate = runtime_binding._package_argument_names

    def renamed(*args, **kwargs):
        names, pools = allocate(*args, **kwargs)
        return names, {storage: f"{storage}_pool" for storage in pools}

    monkeypatch.setattr(runtime_binding, "_package_argument_names", renamed)


@pytest.mark.parametrize("target", ["nvidia-sm90", "nvidia-sm120", "amd-gfx1201"])
def test_generated_triton_follows_the_pool_name_runtime_binding_assigned(tmp_path, target, renamed_pools):
    lowered, path = _artifact(tmp_path, _pool_name_meets_an_external_name(), target)
    pools = [pool for function in _pool_names_by_function(lowered).values() for pool in function]
    assert ("workspace_pool", "workspace") in pools
    parameters = _parameters((path / "generated_kernels.py").read_text())
    assert {"workspace_pool", "argument_workspace"} <= parameters


@pytest.mark.parametrize("target", ["nvidia-sm90", "nvidia-sm120"])
def test_package_descriptor_names_each_pool_by_its_assigned_argument(target, renamed_pools):
    from flagmega.codegen.triton.tir_package import describe_tir_package

    lowered = Compiler(CompileOptions(target=target)).compile(_pool_name_meets_an_external_name()).module
    descriptor = describe_tir_package(lowered)
    assert descriptor["pool_arguments"] == {"workspace": "workspace_pool"}
    calls = [call for program in descriptor.get("programs", ()) for call in program["render_calls"]]
    calls += list(descriptor.get("render_calls", ()))
    assert calls and all(call["pool_arguments"].get("workspace", "workspace_pool") == "workspace_pool" for call in calls)
    assert any(call["pool_arguments"] for call in calls)


@pytest.mark.parametrize("argument", ["workspace", "workspace_pool", "scratch_7"])
def test_paged_attention_mesh_identifies_the_workspace_pool_by_storage_not_by_spelling(argument):
    from flagmega.codegen.triton.renderers.attention.paged_attention_mesh import _workspace_view

    binding = {"runtime_argument": argument,
               "abi": {"memory_sharing_scope": "chip", "storage": "workspace", "pool_byte_offset": 64,
                       "scalar_dtype": "float32", "scalar_itemsize": 4, "scalar_lane_count": 1,
                       "alignment_bytes": 16}}
    assert _workspace_view(binding, "float32", 1, 8) == (64, 64 + 8 * 4)
    other_storage = {**binding, "abi": {**binding["abi"], "storage": "rdata"}}
    with pytest.raises(Exception, match="CHIP workspace view"):
        _workspace_view(other_storage, "float32", 1, 8)
    unnamed = {**binding, "runtime_argument": None}
    with pytest.raises(Exception):
        _workspace_view(unnamed, "float32", 1, 8)


@pytest.mark.gpu
def test_a_renamed_workspace_pool_runs_and_matches_the_evaluator(tmp_path, renamed_pools):
    test_a_workspace_pool_beside_arguments_spelled_like_it_runs_and_matches_the_evaluator(tmp_path)


def _loop_with_colliding_argument(
    capture_name="loop_iv", *, formal_iv="iv", loop_name="loop", stop=3, step=1,
):
    """A ``control.for`` named ``loop`` whose caller passes a tensor parameter named ``loop_iv``."""
    from flagmega.ir.ops.core import construction_scope

    builder = fm.IRBuilder(dialect="high_level", stage="imported")
    tensor = fm.tensor_type("float32", (4,))
    index_type = fm.tensor_type("int64", ())
    iv = builder.var(formal_iv, index_type, id=formal_iv)
    carried = builder.var("carried", tensor, id="carried")
    capture = builder.var("capture", tensor, id="capture")
    with construction_scope(builder):
        next_value = fm.F.math.add(carried, capture, name="body_add")
    region = builder.region("body", (iv, carried, capture), (next_value,), iter_count=1)
    value = builder.var("value", tensor, id="value")
    captured = builder.var(capture_name, tensor, id=capture_name)
    with construction_scope(builder):
        lower = fm.F.builtin.scalar_const(index_type, 0, name="lower")
        upper = fm.F.builtin.scalar_const(index_type, stop, name="upper")
        stride = fm.F.builtin.scalar_const(index_type, step, name="stride")
        result = fm.F.control.for_loop(
            lower, upper, stride, value, body=region, captures=(captured,), name=loop_name,
        )
        output = fm.F.tensors.get_item(result, 0, name="output")
    builder.function("main", (value, captured), (output,))
    return builder.build(entry="main")


def _two_loops_sharing_one_region():
    """Two ``control.for`` nodes sharing one body ``Region`` (tests call-site-specific IV binding)."""
    from flagmega.ir.ops.core import construction_scope

    builder = fm.IRBuilder(dialect="high_level", stage="imported")
    tensor = fm.tensor_type("float32", (4,))
    index_type = fm.tensor_type("int64", ())
    iv = builder.var("iv", index_type, id="iv")
    carried = builder.var("carried", tensor, id="carried")
    capture = builder.var("capture", tensor, id="capture")
    with construction_scope(builder):
        next_value = fm.F.math.add(carried, capture, name="body_add")
    region = builder.region("body", (iv, carried, capture), (next_value,), iter_count=1)
    value = builder.var("value", tensor, id="value")
    captured = builder.var("loop_iv", tensor, id="loop_iv")
    with construction_scope(builder):
        lower = fm.F.builtin.scalar_const(index_type, 0, name="lower")
        upper = fm.F.builtin.scalar_const(index_type, 2, name="upper")
        stride = fm.F.builtin.scalar_const(index_type, 1, name="stride")
        first = fm.F.control.for_loop(
            lower, upper, stride, value, body=region, captures=(captured,), name="first_loop",
        )
        mid = fm.F.tensors.get_item(first, 0, name="mid")
        second = fm.F.control.for_loop(
            lower, upper, stride, mid, body=region, captures=(captured,), name="second_loop",
        )
        output = fm.F.tensors.get_item(second, 0, name="output")
    builder.function("main", (value, captured), (output,))
    return builder.build(entry="main")


def _loop_with_scalar_colliding_argument(capture_name="loop_iv"):
    """A ``control.for`` named ``loop`` whose caller captures a scalar argument named ``loop_iv``."""
    from flagmega.ir.ops.core import construction_scope

    builder = fm.IRBuilder(dialect="high_level", stage="imported")
    tensor = fm.tensor_type("float32", (4,))
    index_type = fm.tensor_type("int64", ())
    scalar_f32 = fm.tensor_type("float32", ())
    iv = builder.var("iv", index_type, id="iv")
    carried = builder.var("carried", tensor, id="carried")
    capture = builder.var("capture", scalar_f32, id="capture")
    with construction_scope(builder):
        broadcast = fm.F.tensors.broadcast_to(capture, shape=(4,), name="broadcast")
        next_value = fm.F.math.add(carried, broadcast, name="body_add")
    region = builder.region("body", (iv, carried, capture), (next_value,), iter_count=1)
    value = builder.var("value", tensor, id="value")
    captured = builder.var(capture_name, scalar_f32, id=capture_name)
    with construction_scope(builder):
        lower = fm.F.builtin.scalar_const(index_type, 0, name="lower")
        upper = fm.F.builtin.scalar_const(index_type, 3, name="upper")
        stride = fm.F.builtin.scalar_const(index_type, 1, name="stride")
        result = fm.F.control.for_loop(
            lower, upper, stride, value, body=region, captures=(captured,), name="loop",
        )
        output = fm.F.tensors.get_item(result, 0, name="output")
    builder.function("main", (value, captured), (output,))
    return builder.build(entry="main")


@pytest.mark.parametrize("target", ["nvidia-sm90", "nvidia-sm120", "amd-gfx1201"])
def test_triton_loop_induction_local_does_not_shadow_loop_iv_argument(tmp_path, target):
    import json

    _, path = _artifact(tmp_path, _loop_with_colliding_argument("loop_iv"), target)
    source = (path / "generated_kernels.py").read_text()
    assert not _rebound_parameters(source)
    tree = ast.parse(source)
    entry = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "flagmega_main"
    )
    entry_params = [arg.arg for arg in entry.args.args]
    assert "loop_iv" in entry_params
    loops = [node for node in ast.walk(entry) if isinstance(node, ast.For) and isinstance(node.target, ast.Name)]
    iv_loops = [node for node in loops if node.target.id.endswith("_iv")]
    assert len(iv_loops) == 1
    iv_local = iv_loops[0].target.id
    assert iv_local == "_fm_iv_loop_iv"
    calls = [
        node for node in ast.walk(iv_loops[0])
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id == "_flagmega_function_body__consumer"
    ]
    assert len(calls) == 1
    call_args = [ast.unparse(arg) for arg in calls[0].args]
    assert iv_local in call_args[0] and "loop_iv" not in call_args[0].replace(iv_local, "")
    assert "loop_iv" in call_args[1:]

    # Serialized ABI keeps the stable logical induction-variable identifier.
    package_abi = json.loads((path / "package_abi.json").read_text())
    loop_events = [
        event for event in package_abi["runtime_bindings"]["main"]["call_abi"]["events"]
        if event["kind"] == "function_call" and event["call"] == "loop"
    ]
    assert len(loop_events) == 1
    iv_edge = next(edge for edge in loop_events[0]["arguments"] if edge["actual_runtime_value_kind"] == "immediate")
    assert iv_edge["actual_runtime_argument"] == "loop_iv"


def test_pre_change_loop_artifact_passes_verifier_and_refresh(tmp_path):
    """Artifacts emitted before this PR (logical `loop_iv` in ABI and source) remain verifiable."""
    import hashlib
    import json
    import shutil

    from flagmega.abi.package.package_descriptor import describe_execution_package
    from flagmega.abi.programs.validation import verify_runtime_binding
    from flagmega.artifacts import refresh_artifact_codegen, verify_artifact
    from flagmega.codegen.cpp.renderer import render_cpp_source_package
    from flagmega.errors import ArtifactError

    module = _loop_with_colliding_argument("increment")
    compiled_triton = Compiler(CompileOptions(target="nvidia-sm90")).compile(module).module
    fresh = write_artifact(compiled_triton, tmp_path / "fresh_triton", target="nvidia-sm90", emit_executable=True)
    verify_artifact(fresh)

    # Confirm serialized package_abi.json keeps the pre-change logical binding `loop_iv`.
    abi_text = (fresh / "package_abi.json").read_text()
    abi_data = json.loads(abi_text)
    loop_event = next(
        event for event in abi_data["runtime_bindings"]["main"]["call_abi"]["events"]
        if event["kind"] == "function_call" and event["call"] == "loop"
    )
    iv_edge = next(edge for edge in loop_event["arguments"] if edge["actual_runtime_value_kind"] == "immediate")
    assert iv_edge["actual_runtime_argument"] == "loop_iv"
    assert "_fm_iv_" not in abi_text

    # Simulate an exact pre-PR (84cd47fd) artifact whose source and entry_events still use `loop_iv`.
    legacy = tmp_path / "legacy_triton"
    shutil.copytree(fresh, legacy)
    manifest_path = legacy / "artifact.json"
    manifest = json.loads(manifest_path.read_text())
    legacy_source = (legacy / "generated_kernels.py").read_text().replace("_fm_iv_loop_iv", "loop_iv")
    assert "for loop_iv in tl.range(0, 3, 1):" in legacy_source
    assert "tl.full((), loop_iv, tl.int64)" in legacy_source
    source_bytes = legacy_source.encode("utf-8")
    source_sha = hashlib.sha256(source_bytes).hexdigest()
    manifest["codegen"]["source_sha256"] = source_sha
    for event in manifest["codegen"].get("entry_events", ()):
        if event.get("kind") == "loop" and event.get("loop_var") == "_fm_iv_loop_iv":
            event["loop_var"] = "loop_iv"
            event.pop("call", None)
    for record in manifest["codegen"].get("program_sources", ()):
        record["source_sha256"] = source_sha
    for section in manifest["sections"]:
        if section["name"] == "codegen.source" or section["name"].startswith("codegen.program."):
            (legacy / section["path"]).write_bytes(source_bytes)
            section["sha256"] = source_sha
            section["nbytes"] = len(source_bytes)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    # Upgrade path: pre-change artifact passes verification unchanged and refreshes cleanly.
    verify_artifact(legacy)
    refresh_artifact_codegen(legacy)
    verify_artifact(legacy)
    refreshed_manifest = json.loads((legacy / "artifact.json").read_text())
    refreshed_source = (legacy / refreshed_manifest["codegen"]["source"]).read_text()
    assert "for _fm_iv_loop_iv in tl.range(0, 3, 1):" in refreshed_source
    assert (legacy / "package_abi.json").read_text() == abi_text

    # Negative check: mutating package_abi.json to `_fm_iv_loop_iv` must fail ABI verification.
    tampered = tmp_path / "tampered_triton"
    shutil.copytree(fresh, tampered)
    tampered_abi = abi_text.replace('"actual_runtime_argument": "loop_iv"', '"actual_runtime_argument": "_fm_iv_loop_iv"')
    assert tampered_abi != abi_text
    tampered_bytes = tampered_abi.encode("utf-8")
    (tampered / "package_abi.json").write_bytes(tampered_bytes)
    tampered_sha = hashlib.sha256(tampered_bytes).hexdigest()
    tampered_manifest = json.loads((tampered / "artifact.json").read_text())
    for section in tampered_manifest["sections"]:
        if section["name"] == "abi.package":
            section["sha256"] = tampered_sha
            section["nbytes"] = len(tampered_bytes)
    (tampered / "artifact.json").write_text(json.dumps(tampered_manifest, indent=2) + "\n")
    with pytest.raises(ArtifactError, match="Execution package ABI differs from the artifact IR launch contract"):
        verify_artifact(tampered)

    # C++ package ABI also preserves logical `loop_iv` while rendered C++ source uses `_fm_iv_loop_iv`.
    compiled_cpp = Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="cpp")).compile(module).module
    cpp_abi = describe_execution_package(compiled_cpp, pool_function_arguments=False).to_data()
    cpp_loop_event = next(
        event for event in cpp_abi["runtime_bindings"]["main"]["call_abi"]["events"]
        if event["kind"] == "function_call" and event["call"] == "loop"
    )
    cpp_iv_edge = next(
        edge for edge in cpp_loop_event["arguments"] if edge["actual_runtime_value_kind"] == "immediate"
    )
    assert cpp_iv_edge["actual_runtime_argument"] == "loop_iv"
    assert "_fm_iv_" not in json.dumps(cpp_abi)
    cpp_pkg = render_cpp_source_package(compiled_cpp, tmp_path / "fresh_cpp")
    verify_runtime_binding(cpp_pkg["runtime_binding"], cpp_abi["runtime_bindings"]["main"])
    cpp_source = (tmp_path / "fresh_cpp" / "generated_kernels.cpp").read_text()
    assert "for (long long _fm_iv_loop_iv = 0LL; _fm_iv_loop_iv < 3LL; _fm_iv_loop_iv += 1LL)" in cpp_source


def test_scalar_loop_iv_capture_stays_disjoint_in_triton_and_cpp(tmp_path):
    from flagmega.codegen.cpp.renderer import render_cpp_source_package

    # Scalar capture named `loop_iv` must stay `loop_iv` while the loop local uses `_fm_iv_loop_iv`.
    scalar_mod = _loop_with_scalar_colliding_argument("loop_iv")
    _, scalar_triton = _artifact(tmp_path / "scalar_triton", scalar_mod, "nvidia-sm90")
    scalar_src = (scalar_triton / "generated_kernels.py").read_text()
    assert not _rebound_parameters(scalar_src)
    assert "for _fm_iv_loop_iv in tl.range(0, 3, 1):" in scalar_src
    assert "tl.full((), _fm_iv_loop_iv, tl.int64)" in scalar_src
    assert re.search(r"_flagmega_function_body__consumer\(tl\.full\(\(\), _fm_iv_loop_iv, tl\.int64\), loop_iv,", scalar_src)

    # C++ scalar capture named `loop_iv` alongside `control.for(..., name="loop")`.
    from flagmega.ir.ops.core import construction_scope

    cpp_builder = fm.IRBuilder(dialect="high_level", stage="imported")
    tensor = fm.tensor_type("float32", (4,))
    index_type = fm.tensor_type("int64", ())
    scalar_i64 = fm.tensor_type("int64", ())
    c_iv = cpp_builder.var("iv", index_type, id="iv")
    c_carried = cpp_builder.var("carried", tensor, id="carried")
    c_scalar = cpp_builder.var("scalar_cap", scalar_i64, id="scalar_cap")
    with construction_scope(cpp_builder):
        c_next = fm.F.math.add(c_carried, c_carried, name="body_add")
    c_region = cpp_builder.region("body", (c_iv, c_carried, c_scalar), (c_next,), iter_count=1)
    c_value = cpp_builder.var("value", tensor, id="value")
    c_cap = cpp_builder.var("loop_iv", scalar_i64, id="loop_iv")
    with construction_scope(cpp_builder):
        c_lo = fm.F.builtin.scalar_const(index_type, 0, name="lower")
        c_hi = fm.F.builtin.scalar_const(index_type, 3, name="upper")
        c_st = fm.F.builtin.scalar_const(index_type, 1, name="stride")
        c_res = fm.F.control.for_loop(c_lo, c_hi, c_st, c_value, body=c_region, captures=(c_cap,), name="loop")
        c_out = fm.F.tensors.get_item(c_res, 0, name="output")
    cpp_builder.function("main", (c_value, c_cap), (c_out,))
    scalar_cpp_mod = Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="cpp")).compile(
        cpp_builder.build(entry="main")
    ).module
    render_cpp_source_package(scalar_cpp_mod, tmp_path / "scalar_cpp")
    scalar_cpp_src = (tmp_path / "scalar_cpp" / "generated_kernels.cpp").read_text()
    assert re.search(r"FTT_GLOBAL void flagmega_main\([^)]*long long loop_iv\b", scalar_cpp_src)
    assert "for (long long _fm_iv_loop_iv = 0LL; _fm_iv_loop_iv < 3LL; _fm_iv_loop_iv += 1LL)" in scalar_cpp_src
    assert re.search(r"_flagmega_function_body\(_fm_iv_loop_iv,\s*[^,]+,\s*loop_iv,", scalar_cpp_src)


@pytest.mark.parametrize(("capture_name", "stop", "step"), [
    ("loop_iv", 3, 1),
    ("_fm_loop_iv", 3, 1),
    ("_fm_iv_loop_iv", 0, 1),
    ("loop_iv", 4, 2),
])
def test_cpp_loop_induction_local_does_not_shadow_loop_iv_argument(tmp_path, capture_name, stop, step):
    from flagmega.codegen.cpp.renderer import render_cpp_source_package

    lowered = Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="cpp")).compile(
        _loop_with_colliding_argument(capture_name, stop=stop, step=step)
    ).module
    render_cpp_source_package(lowered, tmp_path)
    source = (tmp_path / "generated_kernels.cpp").read_text()
    expected_arg = capture_name.lstrip("_")
    assert re.search(rf"FTT_GLOBAL void flagmega_main\([^)]*float \*{re.escape(expected_arg)}\b", source)
    assert re.search(
        rf"for \(long long _fm_iv_loop_iv = 0LL; _fm_iv_loop_iv < {stop}LL; _fm_iv_loop_iv \+= {step}LL\)",
        source,
    )
    assert re.search(rf"_flagmega_function_body\(_fm_iv_loop_iv,\s*[^,]+,\s*{re.escape(expected_arg)},", source)


def test_two_loops_sharing_one_body_region_bind_distinct_ivs_in_triton_and_cpp(tmp_path):
    from flagmega.codegen.cpp.renderer import render_cpp_source_package

    module = _two_loops_sharing_one_region()
    _, triton_path = _artifact(tmp_path / "triton", module, "nvidia-sm90")
    triton_source = (triton_path / "generated_kernels.py").read_text()
    assert not _rebound_parameters(triton_source)
    assert "for _fm_iv_first_loop_iv in tl.range(0, 2, 1):" in triton_source
    assert "for _fm_iv_second_loop_iv in tl.range(0, 2, 1):" in triton_source
    assert "tl.full((), _fm_iv_first_loop_iv, tl.int64)" in triton_source
    assert "tl.full((), _fm_iv_second_loop_iv, tl.int64)" in triton_source

    lowered_cpp = Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="cpp")).compile(module).module
    render_cpp_source_package(lowered_cpp, tmp_path / "cpp")
    cpp_source = (tmp_path / "cpp" / "generated_kernels.cpp").read_text()
    assert "for (long long _fm_iv_first_loop_iv = 0LL; _fm_iv_first_loop_iv < 2LL; _fm_iv_first_loop_iv += 1LL)" in cpp_source
    assert "for (long long _fm_iv_second_loop_iv = 0LL; _fm_iv_second_loop_iv < 2LL; _fm_iv_second_loop_iv += 1LL)" in cpp_source
    assert re.search(r"_flagmega_function_body\(_fm_iv_first_loop_iv,\s*[^,]+,\s*loop_iv,", cpp_source)
    assert re.search(r"_flagmega_function_body\(_fm_iv_second_loop_iv,\s*[^,]+,\s*loop_iv,", cpp_source)


def test_loop_with_reserved_body_iv_formal_and_dim_expr_stays_disjoint(tmp_path):
    from flagmega.abi.package.runtime_binding import describe_function_runtime_binding
    from flagmega.codegen.cpp.renderer import render_cpp_source_package
    from flagmega.codegen.triton.programs.loop_iv import _source_dimension_symbols, resolve_source_view_abi
    from flagmega.ir import verify_buffer_plan
    from flagmega.ir.types.dim_expr import DimVar

    module = _loop_with_colliding_argument("x_iv", formal_iv="tl")
    compiled_triton, triton_path = _artifact(tmp_path / "triton", module, "nvidia-sm90")
    triton_source = (triton_path / "generated_kernels.py").read_text()
    assert not _rebound_parameters(triton_source)
    assert "x_iv" in _parameters(triton_source)
    assert "argument_tl" in _parameters(triton_source)

    # Verify source-time dimension symbol resolution maps renamed body formal to `argument_tl`
    # and keeps other-loop induction variables bound to their `_fm_iv_*` source locals.
    body_binding = describe_function_runtime_binding(compiled_triton, function_name="body")
    inside = _source_dimension_symbols(compiled_triton, DimVar("loop_iv"), body_binding, "body_add")
    assert inside == {"loop_iv": "argument_tl"}
    outside = _source_dimension_symbols(
        compiled_triton, DimVar("loop_iv"), None, "output", active_loop_vars={"loop_iv": "_fm_iv_loop_iv"},
    )
    assert outside == {"loop_iv": "_fm_iv_loop_iv"}

    two_loops = Compiler(CompileOptions(target="nvidia-sm90")).compile(_two_loops_sharing_one_region()).module
    other = _source_dimension_symbols(compiled_triton, DimVar("first_loop_iv"), None, "output")
    assert other == {"first_loop_iv": "first_loop_iv"}
    shared_outside = _source_dimension_symbols(two_loops, DimVar("first_loop_iv") + DimVar("second_loop_iv"), None, "output")
    assert shared_outside == {
        "first_loop_iv": "_fm_iv_first_loop_iv",
        "second_loop_iv": "_fm_iv_second_loop_iv",
    }
    # When call_id is absent (e.g. loop_copy / nested view offset), active_loop_vars disambiguates
    # shared-region loops instead of always picking the first loop.
    from flagmega.codegen.triton.programs.loop_iv import resolve_source_immediate

    two_loops_main = describe_function_runtime_binding(two_loops, function_name="main")
    second_iv_buf = next(
        edge["actual"]
        for event in two_loops_main["call_abi"]["events"]
        if event["kind"] == "function_call" and event["call"] == "second_loop"
        for edge in event["arguments"]
        if edge["actual_runtime_value_kind"] == "immediate"
    )
    assert resolve_source_immediate(
        two_loops,
        two_loops_main,
        second_iv_buf,
        "first_loop_iv",
        active_loop_vars={"second_loop_iv": "_fm_iv_second_loop_iv"},
    ) == "_fm_iv_second_loop_iv"

    # Verify resolve_source_view_abi rewrites immediate loop IV offset bindings while leaving
    # a colliding scalar parameter named `loop_iv` untouched, without mutating the input ABI.
    scalar_compiled = Compiler(CompileOptions(target="nvidia-sm90")).compile(
        _loop_with_scalar_colliding_argument("loop_iv")
    ).module
    scalar_plan = verify_buffer_plan(scalar_compiled)
    main_binding = describe_function_runtime_binding(scalar_compiled, function_name="main")
    param_buf = next(arg["buffer"] for arg in main_binding["arguments"] if arg["name"] == "loop_iv")
    iv_buf = next(
        edge["actual"]
        for event in main_binding["call_abi"]["events"]
        if event["kind"] == "function_call" and event["call"] == "loop"
        for edge in event["arguments"]
        if edge["actual_runtime_value_kind"] == "immediate"
    )
    assert param_buf in scalar_plan.buffer_map and iv_buf in scalar_plan.buffer_map
    mixed_expr = (DimVar("p") * 4 + DimVar("i") * 16).to_data()
    raw_abi = {
        "view_byte_offset": mixed_expr,
        "offset_bindings": {"p": param_buf, "i": iv_buf},
        "view_byte_offset_expression": "((loop_iv).to(tl.int64) * 4 + tl.full((), loop_iv, tl.int64) * 16)",
    }
    resolved_abi = resolve_source_view_abi(
        scalar_compiled, main_binding, raw_abi, call_id="loop", active_loop_vars={"loop_iv": "_fm_iv_loop_iv"},
    )
    assert resolved_abi is not raw_abi
    assert "loop_iv" in raw_abi["view_byte_offset_expression"] and "_fm_iv_" not in raw_abi["view_byte_offset_expression"]
    assert "(loop_iv).to(tl.int64)" in resolved_abi["view_byte_offset_expression"]
    assert "tl.full((), _fm_iv_loop_iv, tl.int64)" in resolved_abi["view_byte_offset_expression"]

    lowered_cpp = Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="cpp")).compile(module).module
    render_cpp_source_package(lowered_cpp, tmp_path / "cpp")
    cpp_source = (tmp_path / "cpp" / "generated_kernels.cpp").read_text()
    assert re.search(r"static FTT_DEVICE void _flagmega_function_body\([^)]*long long argument_tl\b", cpp_source)
    assert re.search(r"FTT_GLOBAL void flagmega_main\([^)]*float \*x_iv\b", cpp_source)
    assert re.search(r"_flagmega_function_body\(_fm_iv_loop_iv,\s*[^,]+,\s*x_iv,", cpp_source)


def test_loop_variable_identifier_is_injective_and_disjoint_from_arguments_and_locals():
    from flagmega.abi.package.runtime_binding import _argument_stem
    from flagmega.codegen.triton.programs.loop_iv import loop_variable_identifier

    names = ("loop_iv", "_loop_iv", "a-b_iv", "a.b_iv", "a_b_iv", "a__b_iv", "loop_offsets", "task", "x_iv")
    template_locals = {
        "_fm_loop_offsets", "_fm_loop_start", "_fm_loop_mask", "_fm_loop_value",
        "_fm_task", "_fm_state_ptr", "_fm_previous",
    }
    outputs = [loop_variable_identifier(name) for name in names]
    assert len(set(outputs)) == len(names)
    for name, local in zip(names, outputs, strict=True):
        assert local.startswith("_fm_iv_")
        assert "__" not in local
        assert local not in template_locals
        assert not _argument_stem(local).startswith("_")
        assert local != _argument_stem(name)
