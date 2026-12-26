# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit consumer-owned LHS transport for the ordinary BF16 GEMV."""

from dataclasses import replace

from flagmega.contracts.shared_workspace import NVMMA_SHARED_ALIGNMENT_BYTES
from flagmega.ir import tensor_type
from flagmega.ir.tir import TIRSharedWorkspaceDescriptor


def dense_lhs_staging_implementations(plain_gemv):
    """Reuse ordinary arithmetic with a consumer-owned typed row workspace."""
    lhs_workspace = TIRSharedWorkspaceDescriptor(
        "lhs_stage", tensor_type("bfloat16", (1, 8192)), NVMMA_SHARED_ALIGNMENT_BYTES, matrix_compatible=True,
    )
    return (replace(
        plain_gemv,
        id=plain_gemv.id + "_lhs8192_async",
        parameters={**plain_gemv.parameters, "lhs_stage_extent": 8192,
                    "lhs_copy_tile": 1024, "lhs_copy_kind": "async"},
        contract={**plain_gemv.contract, "required_input_dtype": "bfloat16",
                  "required_output_dtype": "bfloat16"},
        requires=(*plain_gemv.requires, "async_copy"),
        facts={**plain_gemv.facts, "stages_local_lhs": True},
        shared_workspaces=(*plain_gemv.shared_workspaces, lhs_workspace),
        transfer_pipeline=replace(
            plain_gemv.transfer_pipeline, consumer_shared_workspace_indices=(1,)),
    ),)
