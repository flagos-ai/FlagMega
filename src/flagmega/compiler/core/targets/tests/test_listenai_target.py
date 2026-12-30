# SPDX-License-Identifier: Apache-2.0

from flagmega import ir as fm
from flagmega.ir.bufferization import MemorySharingScope
from flagmega.compiler.targets import get_target


def test_listenai_nebula_target_is_registered():
    target = get_target("listenai-nebula")

    assert target.name == "listenai-nebula"
    assert target.codegen_platform == "listenai"
    assert target.codegen_architecture == "nebula"
    assert target.backend_name == "pyftt"


def test_listenai_catalog_only_uses_capability_supported_implementations():
    target = get_target("listenai-nebula")

    assert target.triton_implementation_model is not None
    assert target.triton_implementation_model.name == "listenai-nebula/v1"
    assert all(target.machine.capability.supports(item.requires)
               for item in target.triton_implementation_model.implementations)


def test_listenai_catalog_has_greedy_sampling_candidate():
    target = get_target("listenai-nebula")

    assert any(
        item.id == "tir.greedy_sample.listenai_argmax"
        and item.family == "greedy_sample"
        and item.variant == "distributed_argmax"
        and item.contract.get("tie_break") == "lowest_index"
        for item in target.triton_implementation_model.implementations
    )


def test_listenai_catalog_owns_renderer_parameters():
    model = get_target("listenai-nebula").triton_implementation_model

    assert model.implementation("tir.dense_matmul.scalar_gemv").parameters["scalar_access_mode"] == "scalar"
    assert model.implementation("tir.dense_matmul.gemv").parameters["scalar_access_mode"] == "scalar"
    assert model.implementation("tir.embedding.decode").parameters["output_dtype_source"] == "result_abi"


def test_listenai_workspace_is_visible_across_sequential_native_programs():
    target = get_target("listenai-nebula")
    options = target.machine.bufferization_options()
    workspace = options.memory_space_map[options.workspace]

    assert workspace.sharing_scope is MemorySharingScope.CHIP
    assert options.block_local is None


def test_listenai_machine_attaches_workspace_abi_for_greedy_sampling():
    target = get_target("listenai-nebula")
    logits = fm.Node("logits", "builtin.var", (), fm.tensor_type("float32", (1, 151936)))
    sample = fm.Node("sample", "nn.greedy_sample", (logits.id,), fm.tensor_type("int32", (1,)))
    module = fm.IRModule("semantic_tir", "target_proposed", (logits, sample), (), "main")
    candidate = fm.Candidate(
        "tir.greedy_sample.listenai_argmax",
        {"family": "greedy_sample", "variant": "distributed_argmax", "vocab_tile": 1024},
        {},
    )

    annotated, = target.machine.annotate_workspaces(sample, (candidate,), module, mesh_hierarchy=(1,))

    assert tuple(value["name"] for value in annotated.parameters["workspaces"]) == (
        "partial_max",
        "partial_index",
    )
