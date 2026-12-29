# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from flagmega import ir as fm
from flagmega.compiler.core.codegen.triton.implementation import TritonImplementationModel
from flagmega.errors import IRSchemaError, IRVerificationError
from flagmega.compiler.core.passes.tir.bufferize.analysis.alignment import (
    storage_alignment_requirements,
    transfer_source_alignment_requirements,
)
from tests.codegen.triton.microkernels.helpers import StubTarget


def _target(*, prefer_strict=True, supported=("async_matrix", )):
    target = StubTarget(supported=supported)
    implementations = []
    for implementation, alignment in zip(target.triton_implementation_model.implementations, (16, 128), strict=True):
        workspace = fm.T.shared_workspace_descriptor("rhs_stage", fm.tensor_type("bfloat16", (2, 64, 16)), 16)
        pipeline = fm.T.transfer_pipeline_contract(
            (fm.T.transfer_pipeline_channel("rhs", source_argument_indices=(1, ), shared_workspace_indices=(0, ),
                                            source_alignment_bytes=alignment), ))
        implementations.append(replace(implementation, shared_workspaces=(workspace, ), transfer_pipeline=pipeline))
    order = tuple(implementation.id for implementation in implementations)
    target.triton_implementation_model = TritonImplementationModel(
        tuple(implementations), {"qkv_parallel_linear": order[::-1] if prefer_strict else order}, "alignment-test")
    return target


def _with_weight_alignment(module, alignment):
    return replace(
        module, prim_functions=tuple(
            replace(
                function, parameters=tuple(
                    replace(parameter, alignment_bytes=alignment) if parameter.name == "fused_weight" else parameter
                    for parameter in function.parameters))
            for function in module.prim_functions))


@pytest.mark.parametrize("alignment", [0, -16, 3, True])
def test_parameter_alignment_is_a_typed_power_of_two(alignment):
    with pytest.raises(IRSchemaError, match="alignment_bytes"):
        fm.T.prim_parameter("x", fm.tensor_type("float32", (8, )), alignment_bytes=alignment)
