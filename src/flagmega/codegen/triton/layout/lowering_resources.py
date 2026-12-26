# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton lowering resources."""

from __future__ import annotations

from dataclasses import replace

from flagmega.codegen.triton.implementation import implementation_catalog_for
from flagmega.codegen.triton.microkernels.materialization import (
    materialize_shared_workspace_buffers,
    validate_transfer_pipeline,
)
from flagmega.dialects.ftt.ops.packed_projection_argmax import PackedProjectionArgmax
from flagmega.errors import IRVerificationError
from flagmega.ir import IRModule, TIRMicroKernelSelection, TupleType, kernel_dispatch_of
from flagmega.ir.tir.kernels.kernel_definition import replace_kernel_callables, replace_kernel_dispatch


def _lower_projection_argmax_boundaries(module):
    """Bind both graph results to the selected projection dispatch."""
    replacements = {}
    omitted = set()
    owners = {}
    occupied = set(module.node_map)
    for point in module.selection_points:
        if point.kind != "tir" or point.id not in module.selection_map:
            continue
        selected = module.selection_map[point.id].candidate_id
        candidate = next(candidate for candidate in point.candidates if candidate.id == selected)
        parameters = candidate.parameters
        if parameters.get("epilogue") != "cast_logits_argmax":
            continue

        producer = module.node_map[point.owner]
        logits = module.node_map[parameters["logits_output"]]
        sampler = module.node_map[parameters["sampler"]]
        cast = parameters["logits_cast"]
        lhs, rhs, absent, _ = producer.inputs
        scale = bias = stats = absent
        norm_attrs = {}
        norm_id = parameters["lhs_norm"]
        if norm_id is not None:
            norm = module.node_map[norm_id]
            omitted.update((norm_id, *parameters["lhs_norm_views"]))
            if norm.op == "nn.rms_norm":
                lhs, scale = norm.inputs
                norm_attrs = {"kind": "direct", "epsilon": norm.attrs["epsilon"],
                              "weight_bias": norm.attrs.get("weight_bias", 1.0), "round_before_scale": True}
            else:
                stats, lhs, scale, affine_bias = norm.inputs
                if norm.attrs["has_bias"]:
                    bias = affine_bias
                norm_attrs = {
                    "kind": "partial",
                    "epsilon": norm.attrs["epsilon"],
                    "round_before_scale": norm.attrs["round_before_scale"],
                    "has_bias": norm.attrs["has_bias"],
                }

        # Retain the original projection value for zero-copy views of a
        # folded cast. An explicit cast gets its FP32 result directly.
        fused_id = producer.id
        if cast is None:
            fused_id += ".argmax"
            while fused_id in occupied:
                fused_id += "_"
            occupied.add(fused_id)
            owners[fused_id] = producer.id
        result_type = TupleType((producer.type if cast is None else logits.type, sampler.type))
        fused = replace(
            producer, id=fused_id, op=PackedProjectionArgmax.op_name,
            inputs=(lhs, rhs, scale, bias, stats), type=result_type,
            attrs={"result_type": result_type, "norm": norm_attrs, "round_logits": cast is not None},
        )

        def field(original, index, fused_id=fused_id):
            return replace(original, op="builtin.get_item", inputs=(fused_id,), attrs={"index": index})

        replacements[sampler.id] = (field(sampler, 1),)
        if cast is None:
            replacements[producer.id] = (fused, field(producer, 0))
        else:
            replacements[producer.id] = (fused,)
            replacements[logits.id] = (field(logits, 0),)
            omitted.update({cast, *parameters["projection_adapters"]} - {logits.id})

    if not replacements:
        return module, owners
    points = tuple(point for point in module.selection_points if point.owner not in omitted)
    point_ids = {point.id for point in points}
    return replace(
        module,
        nodes=tuple(value for node in module.nodes if node.id not in omitted
                    for value in replacements.get(node.id, (node,))),
        selection_points=points,
        selections=tuple(selection for selection in module.selections if selection.point_id in point_ids),
    ), owners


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
