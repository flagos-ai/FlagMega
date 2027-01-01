# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from types import SimpleNamespace

from flagmega import ir as fm
from flagmega.compiler.core.codegen.triton.implementation import (
    TritonImplementation,
    TritonImplementationModel,
)
from flagmega.compiler.targets import NvidiaSm90Target
from flagmega.compiler.targets.nvidia.package import sm90_codegen_package_plan
from flagmega.compiler import Compiler
from flagmega.errors import CodegenError, IRVerificationError

import pytest


def _dense_module(*, rows=1, width=128, reduction=128, dtype="bfloat16", distributed=False):
    builder = fm.IRBuilder(dialect="high_level", stage="distribute")
    activation = fm.tensor_type(dtype, (rows, reduction))
    weight = fm.tensor_type(dtype, (width, reduction))
    output_type = fm.tensor_type(dtype, (rows, width))
    if distributed:
        placement = fm.Placement((2,), "x", "b")
        replicas = fm.SBP.broadcast()
        shard = fm.SBP.split_contiguous((0,))
        activation = fm.DistributedType(activation, (replicas, replicas), placement)
        weight = fm.DistributedType(weight, (shard, replicas), placement)
        output_type = fm.DistributedType(output_type, (replicas, shard), placement)
    lhs = builder.var("lhs", activation, id="lhs")
    rhs = builder.var("rhs", weight, id="rhs")
    output = builder.call("math.matmul", (lhs, rhs), output_type, id="output",
                          attrs={"transpose_a": False, "transpose_b": True})
    builder.function("main", (lhs, rhs), (output,))
    return builder.build(entry="main")


def test_target_injected_model_owns_variant_availability_geometry_and_default():
    model = TritonImplementationModel(
        implementations=(TritonImplementation(
            "tir.dense_matmul.custom_gemv",
            "dense_matmul",
            "gemv",
            {"tile_n": 7, "block_k": 32},
            contract={"input_kind": "logical", "epilogue": "none",
                      "vectorization_kind": "scalar", "distribution_kind": "canonical"},

        ), ),
        name="unit-machine",
    )
    target = NvidiaSm90Target(triton_implementation_model=model)

    proposed = target.tir_selection_policy.propose(_dense_module(), target)
    point = next(value for value in proposed.selection_points if value.id == "tir.output")

    assert tuple(value.id for value in point.candidates) == ("tir.dense_matmul.custom_gemv", )
    assert point.default_candidate == "tir.dense_matmul.custom_gemv"
    assert point.candidates[0].parameters["tile_n"] == 7


@pytest.mark.parametrize(("rows", "dtype", "distributed", "cooperative_gemv"), (
    (1, "bfloat16", True, True),
    (1, "bfloat16", False, False),
    (1, "float32", True, False),
    (2, "bfloat16", True, False),
))
def test_sm90_dense_gemv_tiles_bf16_cooperative_decode(rows, dtype, distributed, cooperative_gemv):
    target = NvidiaSm90Target()
    module = _dense_module(rows=rows, dtype=dtype, distributed=distributed)
    proposed = target.tir_selection_policy.propose(module, target)
    point = next(value for value in proposed.selection_points if value.id == "tir.output")
    candidate_id = "tir.dense_matmul.sm90_cooperative_gemv"

    assert (candidate_id in {candidate.id for candidate in point.candidates}) == cooperative_gemv
    if cooperative_gemv:
        selected = next(candidate for candidate in point.candidates if candidate.id == point.default_candidate)
        assert selected.id == candidate_id
        assert selected.parameters["tile_n"] == 8
        assert selected.parameters["block_k"] == 128
        assert selected.parameters["reduction_pipeline_stages"] == 2


def test_sm90_wide_cooperative_gemv_preserves_a_partial_output_tile(tmp_path):
    from flagmega.compiler.core.codegen.triton import render_triton_package

    target = NvidiaSm90Target()
    module = _dense_module(width=2374, reduction=2048, distributed=True)
    placement = module.node_map["output"].type.placement
    module = replace(module, metadata={"auto_distribution": {"placement": placement.to_data()}})
    proposed = target.tir_selection_policy.propose(module, target)
    point = next(value for value in proposed.selection_points if value.id == "tir.output")
    selected = next(candidate for candidate in point.candidates if candidate.id == point.default_candidate)

    assert selected.id == "tir.dense_matmul.sm90_cooperative_wide_gemv"
    assert selected.parameters["tile_n"] == 32
    assert selected.parameters["block_k"] == 128
    assert selected.parameters["reduction_pipeline_stages"] == 2
    assert selected.parameters["reduction_values_per_lane"] == 4
    assert selected.parameters["reduction_lanes_per_warp"] == 32

    compiled = Compiler().compile(module, stop_after="schedule-sync").module
    render_triton_package(compiled, tmp_path)
    generated = (tmp_path / "program_sources" / "flagmega_main.py").read_text()
    assert 'flagmega-kernel: dense_matmul/wide_gemv' in generated
    assert "0, 1187, 32" in generated
    assert "_offsets < 1187" in generated


def test_sm90_cooperative_bf16_gemv_uses_mma_for_medium_output_tiles():
    target = NvidiaSm90Target()
    module = _dense_module(width=96, reduction=2048, distributed=True)
    proposed = target.tir_selection_policy.propose(module, target)
    point = next(value for value in proposed.selection_points if value.id == "tir.output")
    selected = next(candidate for candidate in point.candidates if candidate.id == point.default_candidate)

    assert selected.id == "tir.dense_matmul.sm90_cooperative_mma_gemv"
    assert selected.parameters["tile_n"] == 32
    assert selected.parameters["block_k"] == 128


def test_selected_tir_records_and_revalidates_the_concrete_implementation_model():
    selected = Compiler().compile(_dense_module(), stop_after="lower-tir").module
    default = NvidiaSm90Target().triton_implementation_model
    snapshot = selected.metadata["target_implementation_model"]

    assert snapshot == default.snapshot()
    changed = TritonImplementationModel(
        implementations=default.implementations,
        name="same-machine-new-implementation-table",
    )
    with pytest.raises(IRVerificationError, match="implementation-model snapshot differs"):
        NvidiaSm90Target(triton_implementation_model=changed).verify_ir(selected)


def test_selected_tir_records_and_revalidates_target_owned_package_plan():
    selected = Compiler().compile(
        _dense_module(), stop_after="schedule-kernels", expose_candidates=False,
    ).module
    package_plan = dict(selected.metadata["codegen_package_plan"])

    assert package_plan["schema"] == "flagmega.triton-package-plan/v1"
    assert package_plan["kind"] == "tir_call_graph"
    assert package_plan["profile"] == "nvidia_sm90"
    assert package_plan["calls"][0]["call"] == "output"
    assert package_plan["calls"][0]["family"] == "dense_matmul"
    assert package_plan["kernel_templates"] == ({
        "kernel": "dense_matmul",
        "variant": "gemv",
    }, )
    assert package_plan["launch"]["num_warps"] == 4
    tampered = replace(
        selected,
        metadata={
            **dict(selected.metadata),
            "codegen_package_plan": {**package_plan, "profile": "edited"},
        },
    )
    with pytest.raises(IRVerificationError, match="package plan differs"):
        NvidiaSm90Target().verify_ir(tampered)


def test_sm90_package_grid_excludes_chip_and_node_axes():
    module = SimpleNamespace(
        stage="unit",
        metadata={
            "launch_contract": {
                "cooperative_grid": True,
                "grid_mesh": {
                    "hierarchy": [4, 8, 16],
                    "hierarchy_levels": "cbb",
                },
                "num_warps": 8,
            },
        },
    )
    kernel = SimpleNamespace(
        id="call",
        attrs={
            "semantic_op": "math.add",
            "parameters": {"family": "elementwise", "variant": "simt"},
            "facts": {},
            "candidate": "tir.elementwise.simt",
        },
    )

    package = sm90_codegen_package_plan(
        module,
        (kernel, ),
        NvidiaSm90Target().machine.capability,
        None,
    )

    assert package["launch"]["grid"] == (8 * 16, 1, 1)
    assert package["launch"]["mesh_hierarchy"] == (4, 8, 16)


def test_generic_provider_enumerates_target_contract_without_knowing_candidate_id():
    builder = fm.IRBuilder(dialect="high_level", stage="distribute")
    lhs = builder.var("lhs", fm.tensor_type("bfloat16", (1, 128)), id="lhs")
    rhs = builder.weight(
        "rhs",
        fm.tensor_type("bfloat16", (64, 128)),
        source="weights",
        key="rhs",
        id="rhs",
    )
    output = builder.call(
        "math.matmul",
        (lhs, rhs),
        fm.tensor_type("bfloat16", (1, 64)),
        id="output",
        attrs={"transpose_a": False, "transpose_b": True},
    )
    builder.function("main", (lhs, ), (output, ))
    module = builder.build(entry="main")
    model = TritonImplementationModel(
        implementations=(TritonImplementation(
            "machine.linear.alpha",
            "dense_matmul",
            "custom_kernel",
            {"block_k": 37, "tile_n": 1},
            contract={
                "input_kind": "logical",
                "epilogue": "none",
                "vectorization_kind": "scalar",
                "distribution_kind": "canonical",
            },
        ), ),
        name="unit-renamed-catalog",
    )

    target = NvidiaSm90Target(triton_implementation_model=model)
    proposed = target.tir_selection_policy.propose(module, target)
    point = next(value for value in proposed.selection_points if value.id == "tir.output")

    assert tuple(candidate.id for candidate in point.candidates) == ("machine.linear.alpha", )
    assert point.candidates[0].parameters == {
        "family": "dense_matmul",
        "variant": "custom_kernel",
        "block_k": 37,
        "tile_n": 1,
        "distribution_schedule": {"kind": "canonical"},
        "vector_schedule": {
            "contract": {
                "kind": "scalar",
                "axes": (),
                "lanes": (),
                "lane_count": 1,
            },
            "lowering": "output_tile",
            "physical": {"tile_n": 1},
        },
    }


def test_model_rejects_duplicate_candidate_ids():
    implementation = TritonImplementation(
        "machine.add",
        "elementwise",
        "add",
        contract={"semantic_op": "math.add"},
    )

    with pytest.raises(CodegenError, match="must be unique"):
        TritonImplementationModel(
            implementations=(implementation, implementation),
            name="invalid",
        )


def test_catalog_resource_claims_have_first_class_contracts():
    model = NvidiaSm90Target().triton_implementation_model

    for implementation in model.implementations:
        tokens = set(implementation.variant.split("_"))
        if "smem" in tokens or "shared" in tokens:
            assert implementation.shared_workspaces, implementation.id
        if "pipeline" in tokens:
            assert implementation.transfer_pipeline is not None, implementation.id
        if "async_copy" in implementation.requires:
            assert implementation.transfer_pipeline is not None, implementation.id
