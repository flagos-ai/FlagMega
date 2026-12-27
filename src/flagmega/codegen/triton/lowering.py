# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Selected high-level IR to Triton-oriented first-class TIR realization."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from flagmega.abi.package.distribution import requires_distributed_grid
from flagmega.abi.package.vectorization import require_vector_schedule
from flagmega.abi.programs.kernel_dispatch import selected_kernel_nodes
from flagmega.abi.programs.kernel_materialization import materialize_kernel_definitions
from flagmega.codegen.triton.implementation import implementation_catalog_for
from flagmega.codegen.triton.layout.lowering_launch import _apply_launch_geometry as _apply_launch_geometry
from flagmega.codegen.triton.layout.lowering_launch import _apply_task_mapping_contract as _apply_task_mapping_contract
from flagmega.codegen.triton.layout.lowering_resources import (
    _materialize_direct_implementation_resources as _materialize_direct_implementation_resources,
)
from flagmega.codegen.triton.layout.lowering_views import _is_zero_copy_reshape as _is_zero_copy_reshape
from flagmega.codegen.triton.layout.lowering_views import _lower_structural_node as _lower_structural_node
from flagmega.codegen.triton.layout.single_owner import COREX_ELEMENTWISE_IR_OPS
from flagmega.codegen.triton.programs.verify_projections import fuse_projections
from flagmega.errors import IRVerificationError
from flagmega.ir import IRModule, Node, Placement, kernel_dispatch_of
from flagmega.ir.schemas.entry_abi import redirect_entry_abi
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh, placement_for_execution_mesh
from flagmega.ir.types.distributed_type import placement_from_data

_VECTORIZABLE_SEMANTIC_OPS = frozenset({
    'math.add',
    'math.matmul',
    'math.mul',
    'math.div',
    'math.sigmoid',
    'math.signed_root_sigmoid',
    'math.scale',
    'math.silu',
    'math.vectorized_binary',
    'math.vectorized_unary',
    'nn.rms_norm',
    'tensors.cast',
})


def _apply_fused_region_task_launch(module, node, parameters, launch_metadata):
    """Promote single-owner fused regions using an ordinary task mapping to a dynamic mesh."""
    task_mapping = parameters.get("task_mapping")
    if (
        node.op != "builtin.fused_region"
        or not isinstance(task_mapping, Mapping)
        or task_mapping.get("program_kind") != "ordinary"
        or launch_metadata
    ):
        return
    mesh = effective_execution_mesh(module, node)
    if (
        node.metadata.get("kernel_program_kind") not in (None, "ordinary")
        or (mesh is not None and mesh not in (ExecutionMesh.fixed((1,)), ExecutionMesh.dynamic()))
    ):
        return
    launch_metadata.update(
        execution_mesh=ExecutionMesh.dynamic().to_data(),
        kernel_program_kind="ordinary",
    )


def _apply_corex_task_launch(module, node, target, placement_data, parameters, launch_metadata):
    corex_owner = (
        getattr(target, "single_cta_diagnostic", False)
        and placement_data is not None
        and placement_from_data(placement_data) == Placement((1,), "x", "b")
    )
    corex_projection = (
        getattr(target, "single_cta_diagnostic", False)
        and (node.op, parameters.get("variant")) in {
            ("math.matmul", "gemv"),
        }
        and "task_mapping" in parameters
    )
    corex_hc = node.op == "math.reduce_sum" and parameters.get("corex_hc_tiles") is True
    corex_gdn = (node.op == "nn.gdn_convolution"
                 and parameters.get("corex_gdn_tiles") is True)
    corex_tensor = (node.op in ("tensors.broadcast_to", "tensors.concat", "tensors.slice")
                    and parameters.get("corex_tensor_tiles") is True)
    corex_elementwise = (node.op in COREX_ELEMENTWISE_IR_OPS
                         and parameters.get("corex_elementwise_tiles") is True)
    if not (
        corex_projection or corex_hc
        or corex_gdn or corex_tensor or corex_elementwise
    ):
        return
    mesh = effective_execution_mesh(module, node)
    if (
        not corex_owner or "task_mapping" not in parameters
        or node.metadata.get("kernel_program_kind") not in (None, "ordinary")
        or (mesh is not None and mesh not in (ExecutionMesh.fixed((1,)), ExecutionMesh.dynamic()))
        or launch_metadata
    ):
        raise IRVerificationError("CoreX output tiles require an ordinary task launch.", node_id=node.id)
    launch_metadata.update(execution_mesh=ExecutionMesh.dynamic().to_data(), kernel_program_kind="ordinary")


class TritonTirLoweringPolicy:
    def lower(self, module: IRModule, target) -> IRModule:
        selection_points = {point.id: point for point in module.selection_points}
        selections = module.selection_map
        nodes: list[Node] = []
        aliases: dict[str, str] = {}
        physical_operand_types = {}
        distribution_metadata = module.metadata.get("auto_distribution")
        placement_data = (
            dict(distribution_metadata["placement"])
            if isinstance(distribution_metadata, Mapping) and "placement" in distribution_metadata
            else None
        )
        distribution_adapters: list[dict[str, object]] = []

        def resolve(node_id: str) -> str:
            while node_id in aliases:
                node_id = aliases[node_id]
            return node_id

        for node in module.nodes:
            from flagmega.codegen.triton.layout.fusion import require_fusion
            require_fusion(node, tuple(module.node_map[value] for value in node.inputs))
            inputs = tuple(resolve(input_id) for input_id in node.inputs)
            if _lower_structural_node(node, nodes, inputs, module, distribution_adapters):
                if node.op == "tensors.quantize":
                    physical_operand_types[node.id] = nodes[-1].type
                continue
            semantic_op = node.op
            semantic_inputs = inputs
            semantic_attrs = (
                dict(node.attrs["schedule_hint"])
                if semantic_op == "builtin.fused_region" and isinstance(node.attrs.get("schedule_hint"), Mapping)
                else dict(node.attrs)
            )
            selection_owner = node.id
            point_id = f"tir.{selection_owner}"
            parameters: dict[str, object]
            facts: dict[str, object]
            semantic_tir_candidate = False
            if point_id in selection_points:
                try:
                    candidate_id = selections[point_id].candidate_id
                except KeyError as error:
                    raise IRVerificationError(
                        f"TIR selection point {point_id!r} has no applied selection.",
                        stage=module.stage,
                        node_id=node.id,
                    ) from error
                candidate = next(
                    candidate for candidate in selection_points[point_id].candidates if candidate.id == candidate_id)
                parameters = dict(candidate.parameters)
                facts = dict(candidate.facts)
                semantic_tir_candidate = (
                    selection_points[point_id].kind == "semantic_tir"
                )
            else:
                raise IRVerificationError(
                    f"No reviewed Triton TIR candidate was proposed for op {semantic_op!r}; "
                    "generic kernel fabrication is not permitted.",
                    stage=module.stage,
                    node_id=node.id,
                )
            if semantic_op in _VECTORIZABLE_SEMANTIC_OPS:
                require_vector_schedule(parameters, node.id)
            if placement_data is not None:
                node_placement = placement_for_execution_mesh(
                    placement_from_data(placement_data), effective_execution_mesh(module, node))
                parameters["distribution"] = {
                    "placement": node_placement.to_data(),
                    "input_types": tuple(
                        physical_operand_types.get(input_id, module.node_map[input_id].type)
                        for input_id in node.inputs
                    ),
                    "output_type": node.type,
                }
            launch_metadata: dict[str, object] = {}
            launch_point_id = f"launch.{selection_owner}"
            if launch_point_id in selection_points:
                launch_metadata = _apply_launch_geometry(
                    module,
                    node,
                    selection_points[launch_point_id],
                    selections,
                    candidate_id,
                    parameters,
                )
            _apply_fused_region_task_launch(module, node, parameters, launch_metadata)
            _apply_corex_task_launch(module, node, target, placement_data, parameters, launch_metadata)
            dispatch_attrs = {
                "semantic_op": semantic_op,
                "semantic_attrs": semantic_attrs,
            }
            if semantic_tir_candidate:
                dispatch_attrs.update({
                    "semantic_candidate": candidate_id,
                    "semantic_parameters": parameters,
                    "semantic_facts": facts,
                })
            else:
                dispatch_attrs.update({
                    "candidate": candidate_id,
                    "parameters": parameters,
                    "facts": facts,
                })
            nodes.append(replace(
                node,
                op="tir.kernel",
                inputs=semantic_inputs,
                attrs=dispatch_attrs,
                metadata={
                    **dict(node.metadata),
                    "lowered_from": semantic_op,
                    **launch_metadata,
                },
            ))
        # Logical broadcast does not imply one CTA: an implementation can
        # partition a complete chip tensor internally and publish chip writes.
        # Keep that selected execution requirement separate from SBP ownership.
        distributed_grid = requires_distributed_grid(module)
        cooperative_grid = distributed_grid or any(
            "cooperative_grid" in node.attrs.get("facts", node.attrs.get("semantic_facts", {})).get("requires", ())
            for node in nodes if node.op == "tir.kernel"
        )
        launch_parameters = target.plan_launch(
            module, tuple(node for node in nodes if node.op == "tir.kernel")
        )
        metadata = {
            **dict(module.metadata),
            "target": target.name,
            "target_backend": getattr(target, "backend_name", target.name),
            "target_machine": getattr(target, "machine_name", target.name),
            "target_machine_policy": getattr(
                target, "machine_policy_version", target.policy_version
            ),
            "target_policy": target.policy_version,
            "target_capability": (
                target.capability.to_snapshot() if hasattr(target.capability, "to_snapshot")
                else target.capability.to_data()
            ),
            "target_options": target.options.to_data(),
            "target_implementation_model": dict(
                implementation_catalog_for(target).snapshot()
            ),
            **getattr(target, "execution_metadata", lambda: {})(),
            "codegen_template_target": {
                "platform": target.codegen_platform,
                "architecture": target.codegen_architecture,
            },
            "launch_contract": {
                "kind":
                "single_prepared_entry",
                "entry":
                f"flagmega_{module.entry}",
                "ordinary_launch_allowed":
                False,
                "cooperative_grid":
                cooperative_grid,
                # A local implementation with grid barriers still needs a
                # physical launch mesh. Its undistributed data has one owner.
                "grid_mesh": (Placement((1, ), "x", "b").to_data() if cooperative_grid and not distributed_grid
                              and placement_data is None else placement_data),
                **launch_parameters,
            },
            "tir_distribution": {
                "schema": "flagmega.tir-distribution/v1",
                "placement": placement_data,
                "adapters": distribution_adapters,
            },
        }
        functions = tuple(
            replace(function, outputs=tuple(resolve(output_id) for output_id in function.outputs))
            for function in module.functions
        )
        # Alias resolution renames entry outputs, so a published entry ABI must
        # follow them.  The check turns a missed redirect into a codegen-time
        # failure rather than an artifact that only fails at runtime load.
        entry = next(function for function in functions if function.name == module.entry)
        metadata = dict(redirect_entry_abi(
            metadata,
            {output_id: resolve(output_id)
             for function in module.functions if function.name == module.entry
             for output_id in function.outputs if resolve(output_id) != output_id},
            known_values={*(str(value) for value in entry.parameters), *(str(value) for value in entry.outputs)},
            stage=module.stage,
        ))
        lowered = tuple(nodes)
        selected = _fuse_sm120_projections(
            replace(module, nodes=lowered, functions=functions, metadata=metadata), target,
        )
        rewrite_lowered = getattr(target, "rewrite_lowered_tir", None)
        if rewrite_lowered is not None:
            selected = rewrite_lowered(selected)
        selected = materialize_kernel_definitions(selected)
        selected = _materialize_direct_implementation_resources(selected, target)
        dispatches = tuple(
            dispatch
            for function in selected.kernel_callable_map.values()
            if (dispatch := kernel_dispatch_of(function)) is not None
        )
        if not all(dispatch.microkernel is not None for dispatch in dispatches):
            return selected
        package_plan = target.plan_codegen_package(selected, selected_kernel_nodes(selected))
        return replace(
            selected,
            metadata={
                **dict(selected.metadata),
                "codegen_package_plan": package_plan,
            },
        )


def _fuse_sm120_projections(module, target):
    from flagmega.ir.schemas.states.speculative_verify import is_transactional_verify

    if target.name != "nvidia-sm120":
        return module
    nodes, functions = fuse_projections(
        module.nodes, module.functions, module.entry, verify=is_transactional_verify(module.metadata),
        hc8_tensor_cores=True,
    )
    remaining = {node.id: node.op for node in nodes}
    retired = {node.id for node in module.nodes if remaining.get(node.id) != node.op}
    points = tuple(point for point in module.selection_points if point.owner not in retired)
    point_ids = {point.id for point in points}
    return replace(module, nodes=nodes, functions=functions, selection_points=points,
                   selections=tuple(record for record in module.selections if record.point_id in point_ids))


__all__ = ["TritonTirLoweringPolicy"]
