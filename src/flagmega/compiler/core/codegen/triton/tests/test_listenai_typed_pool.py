# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from flagmega import ir as fm
from flagmega.abi.memory.source_roots import annotate_source_binding, source_root_call_expression
from flagmega.abi.platforms.listenai.typed_pool_views import (
    collect_source_roots,
    materialize_source_roots,
)
from flagmega.artifacts import load_artifact, write_artifact
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_storage_pointer
from flagmega.compiler.targets.listenai.nebula import ListenAINebulaTarget
from flagmega.errors import CodegenError
from tests.compiler_host import compiler_for_target


def _pooled_abi(storage, dtype, itemsize, offset=0):
    return {
        "storage": storage,
        "pooled": True,
        "scalar_dtype": dtype,
        "scalar_itemsize": itemsize,
        "pool_byte_offset": offset,
    }


def _binding():
    return {
        "function": "main",
        "signature": ["rdata", "workspace"],
        "pools": [
            {"name": "rdata", "storage": "rdata", "nbytes": 64},
            {"name": "workspace", "storage": "workspace", "nbytes": 128},
        ],
        "call_abi": {
            "kernel_calls": [{
                "inputs": [{"buffers": [
                    {"abi": _pooled_abi("rdata", "bfloat16", 2, 8)},
                    {"abi": _pooled_abi("workspace", "bfloat16", 2, 4)},
                ]}],
                "outputs": [{"buffers": [
                    {"abi": _pooled_abi("workspace", "float32", 4, 16)},
                    {"abi": _pooled_abi("workspace", "int32", 4, 32)},
                ]}],
                "workspaces": [],
            }],
            "events": [],
        },
    }


def test_listenai_typed_pool_views_are_zero_copy_and_dtype_specific():
    binding = _binding()
    views = collect_source_roots({"main": binding})
    annotate_source_binding(binding, views)

    assert [(view["storage"], view["dtype"]) for view in views] == [
        ("rdata", "bfloat16"),
        ("workspace", "bfloat16"),
        ("workspace", "float32"),
        ("workspace", "int32"),
    ]
    assert binding["signature"] == ["rdata", "workspace"]
    assert binding["source_signature"] == [view["name"] for view in views]
    abi = binding["call_abi"]["kernel_calls"][0]["outputs"][0]["buffers"][0]["abi"]
    expression = emit_storage_pointer(abi, "workspace")
    assert expression == "(_flagmega_listenai_workspace_float32 + 4)"
    assert ".to(tl.pointer_type" not in expression

    pools = {"rdata": torch.empty(64, dtype=torch.uint8), "workspace": torch.empty(128, dtype=torch.uint8)}
    aliases = materialize_source_roots(torch, pools, views)
    assert [value.dtype for value in aliases] == [torch.bfloat16, torch.bfloat16, torch.float32, torch.int32]
    assert [value.data_ptr() for value in aliases] == [pools[view["storage"]].data_ptr() for view in views]
    aliases[2][1] = 3.5
    assert pools["workspace"].view(torch.float32)[1].item() == 3.5


def test_listenai_nested_typed_view_uses_element_offsets():
    binding = _binding()
    views = collect_source_roots({"main": binding})
    annotate_source_binding(binding, views)
    view = next(value for value in views if value["storage"] == "workspace" and value["dtype"] == "bfloat16")
    event = {
        "memory_pools": [{
            "memory_space": "workspace",
            "offset": 8,
            "offset_linear": {"symbol": "tokens", "stride_bytes": 16},
        }],
    }

    assert source_root_call_expression(binding, view, event) == (
        "(_flagmega_listenai_workspace_bfloat16 + 4 + tl.cast(dim_tokens, tl.int64) * 8)"
    )


def test_listenai_typed_pool_rejects_misaligned_nested_frame():
    binding = _binding()
    views = collect_source_roots({"main": binding})
    annotate_source_binding(binding, views)
    view = next(value for value in views if value["storage"] == "workspace" and value["dtype"] == "float32")

    with pytest.raises(CodegenError, match="not element aligned"):
        source_root_call_expression(binding, view, {"memory_pools": [{"memory_space": "workspace", "offset": 2}]})


def test_listenai_nested_function_projects_workspace_through_typed_root(tmp_path):
    value_type = fm.tensor_type("float32", (16,))

    class NestedChain(fm.Module):

        def forward(self):
            lhs = self.input("lhs", value_type, id="lhs")
            rhs = self.input("rhs", value_type, id="rhs")
            summed = fm.F.math.add(lhs, rhs, name="summed")
            output = fm.F.math.mul(summed, rhs, name="scaled")
            self.function(
                "worker", (lhs, rhs), (output,),
                attrs={"calling_convention": "device", "reusable": True},
            )
            entry_lhs = self.input("entry_lhs", value_type, id="entry_lhs")
            entry_rhs = self.input("entry_rhs", value_type, id="entry_rhs")
            result = fm.F.builtin.call(
                entry_lhs, entry_rhs, callee="worker", result_type=value_type, name="nested_chain",
            )
            self.function("main", (entry_lhs, entry_rhs), (result,))

    module = NestedChain(
        dialect="high_level",
        stage="imported",
        entry="main",
    ).build()
    compiler = compiler_for_target(ListenAINebulaTarget())
    compiled = compiler.compile(module).module
    artifact = write_artifact(compiled, tmp_path / "nested-listenai", target="listenai-nebula", emit_executable=True)
    manifest, loaded = load_artifact(artifact)

    assert loaded.semantic_hash == compiled.semantic_hash
    assert manifest["target"] == "listenai-nebula"
    source_paths = [artifact / record["source"] for record in manifest["codegen"]["program_sources"]]
    sources = "\n".join(path.read_text() for path in source_paths)
    assert "_flagmega_listenai_workspace_float32" in sources
    assert "_flagmega_worker_call_0_n0(lhs, rhs, workspace," not in sources


def test_source_package_services_own_adapter_selection():
    """A backend registers its collector; packaging never branches on platform."""
    from flagmega.compiler.core.codegen.source_package import _annotate_platform_source_bindings
    from flagmega.compiler.core.codegen.triton.programs.source_services import builtin_source_services

    services = builtin_source_services()
    assert services.collect_source_roots is not None

    binding = {
        "signature": ["workspace"],
        "pools": [{"name": "workspace", "storage": "workspace", "nbytes": 64}],
        "call_abi": {"buffers": [{"storage": "workspace", "scalar_dtype": "float32", "pooled": True}]},
    }
    bindings = {"main": binding}
    views = _annotate_platform_source_bindings(services, "listenai", bindings)
    assert [view["name"] for view in views] == ["_flagmega_listenai_workspace_float32"]
    assert bindings["main"]["source_root_views"] == list(views)

    # A platform with no registered collector produces no views, without a branch here.
    other = {"main": {"signature": [], "pools": [], "call_abi": {}}}
    assert _annotate_platform_source_bindings(services, "nvidia", other) == ()
    assert "source_root_views" not in other["main"]


def test_hal_declares_source_root_dtypes_and_runtime_uses_them():
    from flagmega.runtime.hal import builtin_device_hal

    listenai = builtin_device_hal("listenai-nebula")
    assert listenai.source_root_dtypes == {"bfloat16": 2, "float32": 4, "int32": 4}
    assert listenai.source_root_dtype_itemsize("float32") == 4
    assert listenai.source_root_dtype_itemsize("float16") is None

    # A HAL that declares nothing rejects every derived root.
    nvidia = builtin_device_hal("nvidia-sm90")
    assert nvidia.source_root_dtypes == {}


def test_listenai_outlined_function_programs_bind_and_verify_typed_roots(tmp_path):
    from dataclasses import replace

    from flagmega.abi.package.package_descriptor import describe_execution_package
    from flagmega.abi.programs.shared_validation import SharedProgramBindings
    from flagmega.artifacts import verify_artifact
    from flagmega.compiler.core.codegen.triton import render_triton_package
    from flagmega.compiler.core.passes.functions import outline_function_stages
    from flagmega.errors import ArtifactError
    from flagmega.compiler.core.passes.functions.tests.test_outline_stages import STAGES, reusable_graph

    compiler = compiler_for_target(ListenAINebulaTarget())
    source = outline_function_stages(reusable_graph(packed=False), "worker", STAGES)
    mid = compiler.compile(source, stop_after="fuse-regions").module
    dependencies = ((), (0,), (1,), (0,), (3,), (2, 4))
    programs = tuple({
        "symbol": f"program_{call}_{stage}",
        "calls": (f"call{call}.stage{stage}",),
        "num_warps": 1,
        "depends_on": (
            tuple(f"program_{call}_{parent}" for parent in parents)
            or ((f"program_{call - 1}_5",) if call else ())
        ),
    } for call in range(2) for stage, parents in enumerate(dependencies))
    compiled = compiler.compile(
        replace(mid, metadata={**mid.metadata, "kernel_program_partition": programs})
    ).module
    package = render_triton_package(compiled, tmp_path / "source")
    assert package["kernel_program_schema"] == "flagmega.kernel-programs/v4-functions"
    assert len(package["kernels"]) == 12
    assert len(package["device_functions"]) == 6

    signature_args = package["signature_arguments"]
    assert "workspace" not in signature_args
    typed_indices = {i for i, name in enumerate(signature_args) if name.startswith("_flagmega_listenai_")}
    assert typed_indices

    pointer_sources = [
        binding["source"]
        for kernel in package["kernels"]
        for binding in kernel["argument_bindings"]
        if binding.get("kind") == "pointer"
    ]
    assert pointer_sources
    assert any(source in typed_indices for source in pointer_sources)
    assert all(
        0 <= source < len(signature_args) and signature_args[source] not in {"workspace", "rdata"}
        for source in pointer_sources
    )

    import ast

    entry_formals = {}
    for py_path in (tmp_path / "source").rglob("*.py"):
        tree = ast.parse(py_path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                entry_formals[node.name] = [arg.arg for arg in node.args.args]

    # Verify SharedProgramBindings matches every emitted function-program spec
    # against the actual rendered Triton function signature without mutating the
    # ABI descriptor in place, and rejects forged typed-root bindings specifically.
    abi = describe_execution_package(compiled)
    before_abi = abi.to_data()
    shared = SharedProgramBindings(compiled, abi, package)
    assert abi.to_data() == before_abi
    for spec in package["kernels"]:
        formals = entry_formals[spec["entry_symbol"]]
        shared.verify(spec, formals)

    # Specifically tamper ONLY a typed-root pointer binding (leaving external
    # non-pooled pointers intact) on both byte_offset and source index.
    typed_kernel = next(
        spec for spec in package["kernels"]
        if any(b.get("kind") == "pointer" and b["source"] in typed_indices for b in spec["argument_bindings"])
    )
    tampered_offset = {
        **typed_kernel,
        "argument_bindings": [
            {**b, "byte_offset": b["byte_offset"] + 4}
            if b.get("kind") == "pointer" and b["source"] in typed_indices else b
            for b in typed_kernel["argument_bindings"]
        ],
    }
    with pytest.raises(ArtifactError, match="typed physical call ABI"):
        shared.verify(tampered_offset, entry_formals[tampered_offset["entry_symbol"]])

    other_source = next(i for i in range(len(signature_args)) if i not in typed_indices)
    tampered_source = {
        **typed_kernel,
        "argument_bindings": [
            {**b, "source": other_source}
            if b.get("kind") == "pointer" and b["source"] in typed_indices else b
            for b in typed_kernel["argument_bindings"]
        ],
    }
    with pytest.raises(ArtifactError, match="typed physical call ABI"):
        shared.verify(tampered_source, entry_formals[tampered_source["entry_symbol"]])

    # Full executable artifact verification on disk (exercises package_abi.json,
    # verify_triton_programs, verify_triton_source, and SharedProgramBindings).
    artifact = write_artifact(compiled, tmp_path / "artifact", target="listenai-nebula", emit_executable=True)
    verify_artifact(artifact)

    # Runtime byte-addressed projection onto materialized typed source-root views
    # (verifies nonzero byte_offset and linear_stride_bytes address exact bytes,
    # not offset * itemsize).
    from flagmega.runtime.backends.triton.program_arguments import project_arguments

    views = package["source_root_views"]
    ws_view = next(v for v in views if v["storage"] == "workspace")
    ws_bytes = max(int(ws_view["nbytes"]), 128)
    pool_buf = torch.arange(ws_bytes, dtype=torch.uint8)
    materialized = materialize_source_roots(torch, {ws_view["pool_name"]: pool_buf}, [ws_view])[0]
    projected_static = project_arguments(
        [{"kind": "pointer", "source": 0, "dtype": ws_view["dtype"], "byte_offset": 16, "scope_stride_bytes": 0}],
        (materialized,),
    )[0]
    assert projected_static.data_ptr() == pool_buf.data_ptr() + 16
    projected_linear = project_arguments(
        [{
            "kind": "pointer",
            "source": 0,
            "dtype": ws_view["dtype"],
            "byte_offset": 8,
            "scope_stride_bytes": 0,
            "linear_source": 1,
            "linear_stride_bytes": 16,
        }],
        (materialized, 3),
    )[0]
    assert projected_linear.data_ptr() == pool_buf.data_ptr() + 8 + 3 * 16


def test_typed_call_bindings_and_shared_validation_edge_cases(monkeypatch):
    from flagmega.abi.memory.function_pool_abi import typed_call_bindings
    from flagmega.abi.package.package_descriptor import describe_execution_package
    from flagmega.abi.programs.shared_validation import SharedProgramBindings
    from flagmega.compiler.core.codegen.triton import render_triton_package
    from flagmega.ir.ops.core import construction_scope

    callee = {"arguments": [{"name": "x", "buffer": "b0"}], "pools": []}
    ws_root = {
        "pools": [{"name": "workspace", "storage": "workspace", "nbytes": 128}],
        "source_root_views": [{
            "name": "_flagmega_listenai_workspace_float32",
            "storage": "workspace",
            "pool_name": "workspace",
            "dtype": "float32",
            "itemsize": 4,
            "nbytes": 128,
        }],
    }

    def _physical(**abi_overrides):
        abi = {
            "storage": "workspace",
            "pooled": True,
            "scalar_dtype": "float32",
            "scalar_itemsize": 4,
            "pool_byte_offset": 8,
            **abi_overrides,
        }
        return {
            "arguments": [{
                "formal": "b0",
                "actual": "a0",
                "actual_runtime_value_kind": "pointer",
                "actual_runtime_argument": "workspace",
                "actual_abi": abi,
                "formal_abi": {"scalar_dtype": abi["scalar_dtype"]},
            }],
            "results": [],
            "memory_pools": [],
        }

    # Lookup from root["source_root_views"] without explicit source_root_argument.
    bound = typed_call_bindings(None, ws_root, ["x"], callee, _physical(), None)
    assert bound["x"]["source"] == "_flagmega_listenai_workspace_float32"
    assert bound["x"]["byte_offset"] == 8

    # Missing (storage, dtype) on a typed storage raises CodegenError (not KeyError).
    with pytest.raises(CodegenError, match="no source root"):
        typed_call_bindings(
            None, ws_root, ["x"], callee,
            _physical(scalar_dtype="bfloat16", scalar_itemsize=2), None,
        )

    # Empty/non-identifier or conflicting explicit source_root_argument raises CodegenError.
    for bad_root in ("", "123bad", "_flagmega_listenai_workspace_bfloat16"):
        with pytest.raises(CodegenError):
            typed_call_bindings(
                None, ws_root, ["x"], callee,
                _physical(source_root_argument=bad_root), None,
            )

    # Misaligned or negative byte_offset, scope_stride, linear_stride, or itemsize <= 0.
    for bad_abi in (
        {"pool_byte_offset": 2},
        {"pool_byte_offset": -4},
        {"pool_scope_stride_bytes": 6},
        {"pool_scope_stride_bytes": -4},
        {"pool_byte_offset_linear": {"symbol": "t", "stride_bytes": 6}},
        {"pool_byte_offset_linear": {"symbol": "t", "stride_bytes": -4}},
        {"scalar_itemsize": 0},
    ):
        with pytest.raises(CodegenError, match="not element aligned"):
            typed_call_bindings(None, ws_root, ["x"], callee, _physical(**bad_abi), None)

    # Verify SharedProgramBindings honors pool_function_arguments_for_module == False
    # on a ListenAI module with >= 3 call-varying pooled arguments in a reusable callee.
    from dataclasses import replace
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from flagmega.abi.memory.function_pool_abi import bank_row_strides, plan_function_pool_abis
    from flagmega.compiler.core.codegen.triton.programs.function_programs import project_function_programs
    from flagmega.ir import verify_buffer_plan

    builder = fm.IRBuilder(dialect="high_level", stage="imported")
    ty = fm.tensor_type("float32", (1, 16))
    a_p = builder.var("a_p", ty, id="a_p")
    b_p = builder.var("b_p", ty, id="b_p")
    c_p = builder.var("c_p", ty, id="c_p")
    with construction_scope(builder):
        ab = fm.F.math.add(a_p, b_p, name="ab")
        abc = fm.F.math.add(ab, c_p, name="abc")
    builder.function(
        "combine", (a_p, b_p, c_p), (abc,),
        attrs={"calling_convention": "device", "reusable": True},
    )

    x = builder.var("x", ty, id="x")
    y = builder.var("y", ty, id="y")
    with construction_scope(builder):
        t0 = fm.F.math.add(x, y, name="t0")
        t1 = fm.F.math.add(t0, x, name="t1")
        t2 = fm.F.math.add(t1, y, name="t2")
        t3 = fm.F.math.add(t2, x, name="t3")
        t4 = fm.F.math.add(t3, y, name="t4")
        t5 = fm.F.math.add(t4, x, name="t5")
        r0 = fm.F.builtin.call(t0, t1, t2, callee="combine", result_type=ty, name="c0")
        r1 = fm.F.builtin.call(t3, t4, t5, callee="combine", result_type=ty, name="c1")
        keep = fm.F.math.add(r0, t0, name="keep")
        out = fm.F.math.add(keep, r1, name="out")
    builder.function("main", (x, y), (out,))
    mod = builder.build(entry="main")

    compiler = compiler_for_target(ListenAINebulaTarget())
    mid = compiler.compile(mod, stop_after="fuse-regions").module
    programs = (
        {"symbol": "p_pre", "calls": ("t0", "t1", "t2", "t3", "t4", "t5"), "num_warps": 1, "depends_on": ()},
        {"symbol": "p_c0", "calls": ("c0",), "num_warps": 1, "depends_on": ("p_pre",)},
        {"symbol": "p_c1", "calls": ("c1",), "num_warps": 1, "depends_on": ("p_c0",)},
        {"symbol": "p_out", "calls": ("keep", "out"), "num_warps": 1, "depends_on": ("p_c1",)},
    )
    compiled = compiler.compile(
        replace(mid, metadata={**mid.metadata, "kernel_program_partition": programs})
    ).module
    with TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        pkg = render_triton_package(compiled, tmp / "src")
        assert pkg["kernel_program_schema"] == "flagmega.kernel-programs/v4-functions"
        assert pkg["function_offset_tables"] == []
        abi = describe_execution_package(compiled)
        # Confirm unconditional pooling would have generated non-empty tables here.
        _, pooled_tables = plan_function_pool_abis(
            abi.source_data()["runtime_bindings"],
            bank_row_strides(compiled, verify_buffer_plan(compiled)),
            entry=compiled.entry,
        )
        assert pooled_tables
        shared = SharedProgramBindings(compiled, abi, pkg)
        assert shared.plans == {}
        art = write_artifact(compiled, tmp / "art", target="listenai-nebula", emit_executable=True)
        from flagmega.artifacts import verify_artifact
        verify_artifact(art)

    # Verify project_function_programs resolves typed-root linear_source and
    # marks the binding dynamic when linear_source is in dynamic_argument_indices.
    import flagmega.compiler.core.codegen.triton.programs.function_programs as fp

    monkeypatch.setattr(
        fp, "describe_function_runtime_binding",
        lambda _m, function_name: {**callee, "runtime_dimensions": []},
    )
    lin_descriptor = {
        "signature_arguments": ["_flagmega_listenai_workspace_float32", "dim_tokens"],
        "dynamic_argument_indices": [1],
        "source_root_views": ws_root["source_root_views"],
        "device_context_abi": "runtime-handles/v2",
        "runtime_binding": {
            "function": "main",
            "pools": ws_root["pools"],
            "source_root_views": ws_root["source_root_views"],
            "runtime_dimensions": [{"symbol": "tokens", "argument": "dim_tokens"}],
            "call_abi": {
                "events": [{
                    "kind": "function_call",
                    "call": "c0",
                    "callee": "worker",
                    **_physical(pool_byte_offset_linear={"symbol": "tokens", "stride_bytes": 16}),
                }],
            },
        },
    }
    lin_program = {
        "symbol": "p0",
        "entry_function": "worker",
        "device_functions": [{
            "function": "worker",
            "signature_arguments": ["x"],
            "function_pool_abi": None,
        }],
        "entry_events": [{
            "kind": "function_call",
            "call": "c0",
            "callee": "worker",
            "descriptor_argument_bindings": {},
        }],
    }
    lin_launch = {
        "symbol": "p0",
        "entry_function": "worker",
        "calls": ["c0"],
        "num_warps": 1,
        "grid": [1],
    }
    assert project_function_programs(None, lin_descriptor, [lin_program], [lin_launch]) is True
    assert lin_launch["argument_bindings"] == [{
        "kind": "pointer",
        "source": 0,
        "dtype": "float32",
        "byte_offset": 8,
        "scope_stride_bytes": 0,
        "linear_source": 1,
        "linear_stride_bytes": 16,
    }]
    assert lin_launch["dynamic_argument_indices"] == [0]
