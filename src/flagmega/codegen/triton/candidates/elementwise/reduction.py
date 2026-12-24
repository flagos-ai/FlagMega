# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Owner-local reductions with explicit semantic axes and tiled storage access."""

from flagmega.codegen.triton.candidates.core import TritonCandidateProposal, _proposal
from flagmega.codegen.triton.layout.single_owner import corex_g32_diagnostic
from flagmega.codegen.triton.renderers.elementwise.reduce_sum import corex_hc_recipe
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh


class ReductionCandidateProvider:
    op_names = frozenset({"nn.softmax", "math.reduce_sum", "tensors.top_k", "nn.l2_normalization"})

    def propose(self, node, context):
        family = node.op.split(".", 1)[1]
        if (
            family == "reduce_sum"
            and corex_g32_diagnostic(context)
            and node.metadata.get("kernel_program_kind") in (None, "ordinary")
            and effective_execution_mesh(context.module, node) in (None, ExecutionMesh.fixed((1,)))
        ):
            source = context.module.node_map[node.inputs[0]].type
            recipe = corex_hc_recipe(source, node.type, node.attrs)
            if recipe is not None:
                impl = context.implementation_model.implementation("tir.reduce_sum.local")
                return _proposal((context.configure_implementation(
                    impl, semantic_parameters={"corex_hc_tiles": True, "task_mapping": recipe.to_data()},
                ),))
        candidates = tuple(
            context.configure_implementation(implementation)
            for implementation in context.implementations(family, indexing="local"))
        if not candidates:
            return None
        return TritonCandidateProposal(
            candidates, context.choose_default(family, candidates, node=node, portable_fallback=f"tir.{family}.local"))
