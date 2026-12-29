# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Consumer-owned full-row staging for the ordinary single-result GEMV."""

from tests.compiler_host import compiler_for_target

import ast
from copy import deepcopy
from dataclasses import replace

import pytest

from flagmega import ir as fm
from flagmega.compiler import Compiler
from flagmega.compiler.core.codegen.triton import describe_tir_package, render_tir_package
from flagmega.compiler.ops.matmul.codegen.triton.bindings.matmul import _dense_matmul_call
from flagmega.abi.package.runtime_binding import describe_function_runtime_binding
from flagmega.errors import CodegenError
from flagmega.compiler.core.selection import override_plan
from flagmega.compiler.targets import NvidiaSm90Target

BASE = "tir.dense_matmul.packed_tensor_descriptor_smem_pipeline_gemv"
STAGED = BASE + "_lhs8192_async"
REGISTERED = BASE + "_lhs8192_async"


def test_plain_async_candidate_is_registered_without_changing_default():
    model = NvidiaSm90Target().triton_implementation_model
    assert REGISTERED in {value.id for value in model.implementations}
    base = model.implementation(BASE)
    candidate = model.implementation(REGISTERED)
    assert candidate.variant == base.variant
    assert candidate.parameters == {
        **base.parameters, "lhs_stage_extent": 8192, "lhs_copy_tile": 1024, "lhs_copy_kind": "async"
    }
    assert candidate.contract == {
        **base.contract, "required_input_dtype": "bfloat16", "required_output_dtype": "bfloat16"
    }
    assert candidate.requires == (*base.requires, "async_copy")
    from flagmega.ir.tir import TIRSharedWorkspaceDescriptor

    workspace = TIRSharedWorkspaceDescriptor("lhs_stage", fm.tensor_type("bfloat16", (1, 8192)),
                                                 1024, matrix_compatible=True)
    assert candidate.shared_workspaces == (*base.shared_workspaces, workspace)
    assert candidate.transfer_pipeline == replace(base.transfer_pipeline, consumer_shared_workspace_indices=(1, ))
    assert candidate.priority == 0 and candidate.facts.get("explicit_only") is True
