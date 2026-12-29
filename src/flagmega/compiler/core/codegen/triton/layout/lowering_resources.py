# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton lowering resources."""

from __future__ import annotations

from dataclasses import replace

from flagmega.compiler.core.codegen.triton.families.microkernel.materialization import (
    materialize_shared_workspace_buffers,
    validate_transfer_pipeline,
)
from flagmega.compiler.core.codegen.triton.implementation import implementation_catalog_for
from flagmega.errors import IRVerificationError
from flagmega.ir import IRModule, TIRMicroKernelSelection, kernel_dispatch_of
from flagmega.ir.tir.kernels.kernel_definition import replace_kernel_callables, replace_kernel_dispatch


def _materialize_direct_implementation_resources(module: IRModule, target) -> IRModule:
    """Attach catalog-owned resources to legacy direct implementation choices.

    Most semantic TIR families select their physical microkernel in the later
    ``select-microkernels`` stage.  Existing dense-matmul families still expose
    the concrete implementation in the earlier TIR selection point.  The
    selected candidate already carries a verified catalog identity, but the
    compatibility constructor cannot serialize typed Shared workspaces or a
    transfer pipeline through ``Candidate``.  Materialize those target-owned
    resources here rather than weakening verification or reconstructing them
    in codegen.
    """

    functions = []
    changed = False
    model = implementation_catalog_for(target)
    for function in module.kernel_callable_map.values():
        dispatch = kernel_dispatch_of(function)
        selection = None if dispatch is None else dispatch.microkernel
        implementation = (
            None
            if selection is None
            else model.implementation(selection.implementation)
        )
        if (
            dispatch is None
            or selection is None
            or implementation is None
            or (
                not implementation.shared_workspaces
                and implementation.transfer_pipeline is None
            )
        ):
            functions.append(function)
            continue
        if selection.shared_workspaces or selection.transfer_pipeline is not None:
            if (
                selection.shared_workspaces != implementation.shared_workspaces
                or selection.transfer_pipeline != implementation.transfer_pipeline
            ):
                raise IRVerificationError(
                    f"PrimFunction @{function.name} direct microkernel resources "
                    "differ from the active implementation catalog.",
                    stage=module.stage,
                )
            validate_transfer_pipeline(function, dispatch, selection, stage=module.stage)
            functions.append(function)
            continue
        materialized = TIRMicroKernelSelection(
            implementation=selection.implementation,
            family=selection.family,
            variant=selection.variant,
            parameters=selection.parameters,
            facts=selection.facts,
            requires=selection.requires,
            shared_workspaces=implementation.shared_workspaces,
            transfer_pipeline=implementation.transfer_pipeline,
        )
        validate_transfer_pipeline(
            function,
            dispatch,
            materialized,
            stage=module.stage,
        )
        rewritten = replace(
            dispatch,
            microkernel=materialized,
            shared_workspace_buffers=materialize_shared_workspace_buffers(
                function, materialized
            ),
        )
        functions.append(replace_kernel_dispatch(function, rewritten))
        changed = True
    return module if not changed else replace_kernel_callables(module, functions)
