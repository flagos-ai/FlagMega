# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from flagmega.compiler.core.codegen.triton.families.selection.core import (
    TritonCandidateContext,
    TritonCandidateProposal,
    _proposal,
    register_triton_candidate_provider,
)
from flagmega.ir import Node
from flagmega.ir.types.distributed_inference import tensor_of


@register_triton_candidate_provider
class GreedySampleCandidateProvider:
    op_names = frozenset({"nn.greedy_sample"})

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        from flagmega.compiler.ops.sampling.codegen.triton.bindings.platforms.nvidia.sm120 import (
            greedy_sample as greedy_sample_sm120,
        )
        from flagmega.contracts.schedule_solver import ScheduleProblem
        from flagmega.contracts.schedule_tuning import lookup_schedule_rule
        from flagmega.ir import DistributedType
        from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh

        mesh = effective_execution_mesh(context.module, node)
        logits_type = context.module.node_map[node.inputs[0]].type
        single_block_logits = (
            not isinstance(logits_type, DistributedType)
            or logits_type.placement.physical_level_size("b") == 1
        )
        local = (
            (mesh is not None and mesh.fixed_size == 1 and mesh.mapping == "row_major")
            or (mesh in (None, ExecutionMesh.dynamic()) and single_block_logits)
        )
        implementations = context.implementations("greedy_sample", tie_break="lowest_index")
        single_owner = tuple(impl for impl in implementations if impl.contract.get("single_owner"))
        implementations = single_owner if local and single_owner else tuple(
            impl for impl in implementations if not impl.contract.get("single_owner")
        )
        logits = tensor_of(context.module.node_map[node.inputs[0]].type)
        hardware = getattr(context.target, "hardware", None)
        vocab = max(1, logits.shape[-1].fixed_value or 1)
        eligible = [
            impl for impl in implementations
            if impl.variant != greedy_sample_sm120.VARIANT or greedy_sample_sm120.applicable(node, context)
        ]
        if not eligible:
            return None
        rule = (
            lookup_schedule_rule(
                hardware,
                ScheduleProblem("sampling", m=1, n=vocab),
                allowed_variants=tuple(impl.variant for impl in eligible),
            )
            if hardware is not None
            else None
        )
        candidates = []
        rule_default = None
        for implementation in eligible:
            parameters: dict[str, object] = {"tie_break": "lowest_index"}
            if rule is not None and rule.variant == implementation.variant:
                if "vocab_tile" not in implementation.parameters:
                    parameters["vocab_tile"] = rule.candidate.tile_n
                if "num_warps" not in implementation.parameters:
                    parameters["num_warps"] = rule.candidate.num_warps
                rule_default = implementation.id
            if implementation.contract.get("ascend_two_phase"):
                machine = context.target.machine
                cores = getattr(machine.capability, "vector_core_num", None) or machine.topology.sm_count
                if (not all(dim.is_fixed and dim.fixed_value > 0 for dim in logits.shape)
                        or logits.shape[-1].fixed_value <= implementation.parameters["vocab_tile"]
                        or cores <= 1):
                    continue
                parameters["ascend_greedy_cores"] = cores
            candidates.append(context.configure_implementation(implementation, semantic_parameters=parameters))
        if not candidates:
            return None
        options = tuple(candidates)
        default = (
            rule_default
            if rule_default is not None and any(c.id == rule_default for c in options)
            else context.choose_default("greedy_sample", options, node=node)
        )
        return _proposal(options, default)


from flagmega.compiler.core.codegen.triton.families.selection.workspaces import (  # noqa: E402
    register_workspace_calculator,
)


@register_workspace_calculator("greedy_sample")
def _reserve_greedy_sample_workspaces(*, variant, module, node, mesh_size, candidate, workspace, **_):
    if variant not in ("distributed_argmax", "sm120_two_pass"):
        return
    from flagmega.ir import DistributedType, DType, local_tensor_type
    from flagmega.ir.ops.nn.sampling.greedy_sample import GreedySample

    logits = module.node_map[GreedySample.logits.read(node.inputs)].type
    local = local_tensor_type(logits) if isinstance(logits, DistributedType) else logits
    owners = mesh_size
    if variant == "sm120_two_pass":
        tile = candidate.parameters["vocab_tile"]
        owners = (local.shape[1].fixed_value + tile - 1) // tile
    elif "ascend_greedy_cores" in candidate.parameters:
        from flagmega.compiler.core.codegen.triton.programs.kernel_programs import greedy_sample_strided_workers

        owners = greedy_sample_strided_workers(
            local.shape[1].fixed_value, candidate.parameters["vocab_tile"],
            candidate.parameters["ascend_greedy_cores"],
        )
    workspace("partial_max", DType.FLOAT32, (local.shape[0], owners), 128)
    workspace("partial_index", DType.INT32, (local.shape[0], owners), 128)
