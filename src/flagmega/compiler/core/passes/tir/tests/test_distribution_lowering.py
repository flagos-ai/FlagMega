# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega import ir as fm
from flagmega.compiler import Compiler
from flagmega.compiler.core.passes.distributed.tests.helpers import matmul_module


def test_lower_tir_preserves_mesh_kernel_types_and_reshard_program():
    result = Compiler().compile(matmul_module()).module
    launch = result.metadata["launch_contract"]
    distribution = result.metadata["tir_distribution"]
    kernel = result.node_map["output"]
    dispatch = fm.kernel_dispatch_for_call(result, kernel)
    kernel_distribution = dispatch.parameters["distribution"]

    assert tuple(launch["grid_mesh"]["hierarchy"]) == (8, 16)
    assert launch["grid_mesh"]["name"] == "yx"
    assert launch["grid_mesh"]["hierarchy_levels"] == "bb"
    assert distribution["schema"] == "flagmega.tir-distribution/v1"
    assert distribution["adapters"]
    assert any(value["op"] == "distributed.sharded_view" for value in distribution["adapters"])
    assert kernel_distribution["placement"] == launch["grid_mesh"]
    assert kernel_distribution["input_types"]
    assert kernel_distribution["output_type"] is not None
    assert any("DistributedType" in type(value).__name__ for value in kernel_distribution["input_types"])


def test_distribution_lowering_round_trips_as_editable_python_ir(tmp_path):
    result = Compiler().compile(matmul_module()).module
    checkpoint = fm.emit_module(result, tmp_path / "bufferized.py")

    loaded = fm.load_module(checkpoint)
    assert loaded.semantic_hash == result.semantic_hash
    assert fm.kernel_dispatch_for_call(
        loaded, loaded.node_map["output"]).parameters["distribution"] == (fm.kernel_dispatch_for_call(
            result, result.node_map["output"]).parameters["distribution"])
