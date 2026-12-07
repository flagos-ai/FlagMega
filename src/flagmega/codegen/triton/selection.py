# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Registry-driven Triton TIR candidate selection."""

from __future__ import annotations

from collections.abc import Callable

from flagmega.codegen.triton.candidates import (
    TritonCandidateContext,
    TritonCandidateProposal,
    TritonCandidateProviderRegistry,
    default_triton_candidate_registry,
)
from flagmega.codegen.triton.distribution import requires_distributed_grid
from flagmega.ir import Candidate, IRModule, SelectionPoint
from flagmega.errors import CodegenError
from flagmega.ir.ops._compute_profile import compute_profile_supports_target
from flagmega.passes.tir import (
    find_norm_consumer_matches,
    find_projection_logits_argmax_matches,
    find_projection_residual_norm_matches,
)
from flagmega.passes.functions import reusable_function_node_ids

WorkspaceAnnotator = Callable[..., tuple[Candidate, ...]]


def _admitted_implementation_model(target):
    """The target's implementation model, admitted against the live template resolver.

    FP8 MMA variants are offered only where a Triton template renders them.
    The check runs here, when candidates are proposed, with the same
    replaceable resolver packaging uses, so a template an extension installs
    after the target was built stays selectable. The check applies to every
    codegen backend: the C++ backend has no FP8 MMA template of its own.
    """
    model = target.triton_implementation_model
    platform = getattr(target, "codegen_platform", None)
    architecture = getattr(target, "codegen_architecture", None)
    if platform is None or architecture is None:
        return model
    from flagmega.targets.portable_triton_implementations import without_untemplated_fp8_mma

    return without_untemplated_fp8_mma(model, platform, architecture)


class TritonTirSelectionPolicy:
    """Orchestrate independent candidate-family providers.

    Providers own semantic-op recognition and candidate construction. This
    policy owns only graph analyses, workspace annotation, selection-point
    construction, and target capability filtering.
    """

    def __init__(
        self,
        workspace_annotator: WorkspaceAnnotator,
        registry: TritonCandidateProviderRegistry | None = None,
    ) -> None:
        self.workspace_annotator = workspace_annotator
        self.registry = registry or default_triton_candidate_registry()

    @property
    def op_names(self) -> frozenset[str]:
        return self.registry.op_names

    def propose(self, module: IRModule, target) -> IRModule:
        existing = {point.id for point in module.selection_points}
        context = TritonCandidateContext(
            module=module,
            target=target,
            projection_norm_matches=find_projection_residual_norm_matches(module),
            projection_logits_matches=find_projection_logits_argmax_matches(module),
            norm_consumer_matches=find_norm_consumer_matches(module),
            reusable_node_ids=reusable_function_node_ids(module),
            cooperative_grid=requires_distributed_grid(module),
            implementation_model=_admitted_implementation_model(target),
            codegen_backend=getattr(target, "codegen_backend", None),
        )
        mesh_hierarchy = target.distributed_placements(module)[0].hierarchy
        points: list[SelectionPoint] = []
        for node in module.nodes:
            if not compute_profile_supports_target(node.attrs, getattr(target, "codegen_platform", None),
                                                    getattr(target, "codegen_architecture", None)):
                raise CodegenError(f"{node.op} has a native compute profile unsupported by this target.")
            from flagmega.codegen.triton.fusion import require_fusion
            require_fusion(node, tuple(module.node_map[value] for value in node.inputs))
            point_id = f"tir.{node.id}"
            if point_id in existing:
                continue
            provider = self.registry.provider_for(node.op)
            if provider is None:
                continue
            proposal = provider.propose(node, context)
            if proposal is None:
                continue
            for candidate in proposal.candidates:
                require_fusion(node, tuple(module.node_map[value] for value in node.inputs),
                               family=candidate.parameters.get("family"))
            candidates = self.workspace_annotator(
                node,
                proposal.candidates,
                module,
                mesh_hierarchy=mesh_hierarchy,
            )
            # Validate callbacks at the policy boundary. A target may annotate
            # facts, but may not silently remove the provider's default.
            proposal = TritonCandidateProposal(
                candidates,
                proposal.default_candidate,
                proposal.selection_kind,
            )
            points.append(SelectionPoint(
                point_id,
                proposal.selection_kind,
                proposal.candidates,
                proposal.default_candidate,
                owner=node.id,
            ))
        return target.add_default_selections(
            module,
            tuple(points),
            (
                "Prefer resource-feasible Triton kernel variants supported "
                "by the active target."
            ),
            policy_version=target.policy_version,
        )


__all__ = ["TritonTirSelectionPolicy", "WorkspaceAnnotator"]
