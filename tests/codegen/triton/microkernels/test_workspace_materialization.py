# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from flagmega import ir as fm
from flagmega.codegen.triton.implementation import (
    TritonImplementation,
    TritonImplementationModel,
)
from flagmega.codegen.triton.families.microkernel import (
    TritonMicroKernelSelectionPolicy,
    default_triton_microkernel_registry,
)
from flagmega.errors import IRVerificationError
from flagmega.ir import kernel_dispatch_of

from .helpers import StubTarget


def _implementation(*, source_index=1):
    workspaces = (
        fm.T.shared_workspace_descriptor("rhs_stage", fm.tensor_type("bfloat16", (2, 64, 16)), 16),
        fm.T.shared_workspace_descriptor("accumulator", fm.tensor_type("float32", (64, )), 16),
    )
    pipeline = fm.T.transfer_pipeline_contract(
        (fm.T.transfer_pipeline_channel(
            "rhs",
            source_argument_indices=(source_index, ),
            shared_workspace_indices=(0, ),
            source_alignment_bytes=16,
        ), ),
        consumer_shared_workspace_indices=(1, ),
    )
    return TritonImplementation(
        "test.qkv.workspace_pipeline",
        "qkv_parallel_linear",
        "workspace_pipeline",
        {"block_n": 64, "block_k": 128, "stages": 2},
        {"input_kind": "fused_rhs", "rhs_layout": "k_major"},
        requires=("async_matrix", ),
        shared_workspaces=workspaces,
        transfer_pipeline=pipeline,
    )


def _target(*, source_index=1):
    target = StubTarget()
    implementation = _implementation(source_index=source_index)
    target.triton_implementation_model = TritonImplementationModel(
        (implementation, ),
        {"qkv_parallel_linear": (implementation.id, )},
        "test-workspace-machine/v1",
    )
    return target


def _policy():
    return TritonMicroKernelSelectionPolicy(default_triton_microkernel_registry())


def test_implementation_snapshot_includes_typed_workspace_contract():
    target = _target()
    first = dict(target.triton_implementation_model.snapshot())
    modified = replace(
        _implementation(),
        shared_workspaces=(fm.T.shared_workspace_descriptor("rhs_stage", fm.tensor_type("bfloat16", (2, 128, 16)),
                                                            16), ),
        transfer_pipeline=fm.T.transfer_pipeline_contract(
            (fm.T.transfer_pipeline_channel("rhs", source_argument_indices=(1, ), shared_workspace_indices=(0, )), )),
    )
    second = dict(
        TritonImplementationModel(
            (modified, ),
            {"qkv_parallel_linear": (modified.id, )},
            "test-workspace-machine/v1",
        ).snapshot())

    assert first["schema"] == "flagmega.triton-implementation-model/v3"
    assert first["sha256"] != second["sha256"]
