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
