# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""BF16 partitioned row projections with chip-owned output tiles."""


from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.contracts.shared_workspace import align_shared_workspaces
from flagmega.ir import tensor_type
from flagmega.ir.tir.memory.shared_workspace_descriptor import TIRSharedWorkspaceDescriptor


def partitioned_linear_implementations():
    return (
        TritonImplementation(
            "tir.partitioned_linear.mma", "partitioned_linear", "mma",
            {"tile_n": 64, "block_k": 32, "compute_num_warps": 4},
            requires=("cooperative_grid",),
            facts={"portable_triton": False, "source_memory_scope": "chip", "result_memory_scope": "chip"},
        ),
        TritonImplementation(
            "tir.partitioned_linear.wgmma_local", "partitioned_linear", "wgmma_local",
            {"tile_n": 64, "block_k": 512, "num_stages": 2, "compute_num_warps": 8},
            requires=("cooperative_grid", "mma_v3", "tma"),
            facts={"portable_triton": False, "source_memory_scope": "chip", "result_memory_scope": "chip",
                   "host_tensor_descriptor": True},
            shared_workspaces=align_shared_workspaces((
                TIRSharedWorkspaceDescriptor("weight_tiles", tensor_type("bfloat16", (2, 64, 512)), 128,
                                             matrix_compatible=True),
                TIRSharedWorkspaceDescriptor("activation_tiles", tensor_type("bfloat16", (2, 8, 512)), 128,
                                             matrix_compatible=True),
            )),
        ),
        TritonImplementation(
        'tir.partitioned_linear.simt', 'partitioned_linear', 'simt',
        {'tile_n': 8, 'block_k': 512, 'compute_num_warps': 4},
        facts={'portable_triton': False, 'source_memory_scope': 'chip', 'result_memory_scope': 'chip'},
    ),)


class PartitionedLinearCandidateProvider:
    op_names = frozenset({"nn.partitioned_linear"})

    def propose(self, node, context):
        from flagmega.codegen.triton.candidates.core import TritonCandidateProposal
        from flagmega.errors import CodegenError
        from flagmega.ir import DistributedType, SBPSplit, local_tensor_type
        from flagmega.ir.schemas.execution_mesh import ExecutionMeshKind, effective_execution_mesh
        from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

        if (getattr(context.target, "codegen_platform", None) != "nvidia"
                or getattr(context.target, "codegen_architecture", None) != "sm90"):
            raise CodegenError("PartitionedLinear currently requires NVIDIA SM90.")
        weight = context.module.node_map[node.inputs[1]].type
        local = local_tensor_type(weight) if isinstance(weight, DistributedType) else weight
        parts = (
            1
            if isinstance(weight, DistributedType) and isinstance(weight.axis_policies[1], SBPSplit)
            else node.attrs["partitions"]
        )
        span = local.shape[1].fixed_value // parts // node.attrs.get("accumulation_splits", 1)
        mesh = effective_execution_mesh(context.module, node)
        dynamic = mesh is not None and mesh.kind is ExecutionMeshKind.DYNAMIC
        def mapping(value):
            return {
                "task_mapping": TaskLaunchRecipe(
                    local.shape[0].fixed_value,
                    value.parameters["tile_n"],
                    node.metadata.get(
                        "kernel_program_kind", context.module.metadata.get("kernel_program_kind", "ordinary")
                    ),
                    node.metadata.get("kernel_max_ctas"),
                    node.metadata.get("kernel_ctas_per_sm", 1),
                ).to_data()
            }

        candidates = tuple(
            context.configure_implementation(value, semantic_parameters=mapping(value) if dynamic else {})
            for value in context.implementations("partitioned_linear")
            if (not dynamic or value.variant == "simt") and (value.variant != "wgmma_local" or span % 512 == 0)
        )
        if not candidates:
            return None
        preferred = context.choose_default(
            "partitioned_linear", candidates, node=node, portable_fallback=candidates[0].id
        )
        return TritonCandidateProposal(candidates, preferred)


__all__ = ["PartitionedLinearCandidateProvider", "partitioned_linear_implementations"]
