# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Launch selection for single-token paged attention tasks."""

from dataclasses import replace

from flagmega.compiler.core.codegen.triton.families.selection.core import TritonCandidateProposal, propose_ragged
from flagmega.ir import DType, RefType, VectorType, get_definition
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh, with_execution_mesh
from flagmega.ir.schemas.states.paged_attention import is_ragged_paged_type, paged_attention_state_config_from_type
from flagmega.ir.schemas.states.speculative_verify import is_transactional_verify
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.distributed_type import placement_from_data

_COOPERATIVE_FAMILIES = {
    "nn.rotary_embedding": "rotary_positions",
    "nn.update_paged_attention_kv_cache": "ragged_kv_update",
    "nn.paged_attention": "ragged_paged_attention",
}


def prepare_cooperative_decode(module, catalog):
    """Reserve the target's persistent grid before ordinary task domains are assigned."""
    if module.metadata.get("kernel_program_kind") is not None or is_transactional_verify(module.metadata):
        return module
    families = {
        op for op, family in _COOPERATIVE_FAMILIES.items()
        if catalog.find(family, cooperative_single_token=True)
    }
    nodes = tuple(
        with_execution_mesh(
            replace(node, metadata={**node.metadata, "cooperative_single_token": True}),
            ExecutionMesh.dynamic(),
        )
        if (
            node.op in families
            and not (node.op == "nn.rotary_embedding" and module.metadata.get("single_gpu_ordinary_decode") is True)
            and node.metadata.get("kernel_program_kind") is None
            and effective_execution_mesh(module, node) is None
            and _is_single_token_task(node, module)
        )
        else node
        for node in module.nodes
    )
    return replace(module, nodes=nodes) if nodes != module.nodes else module


def _is_single_token_task(node, module):
    if not get_definition(node.op).supports_standalone_task_domain(node, module):
        return False
    state = module.node_map[node.inputs[1]].type
    if node.op == "nn.rotary_embedding":
        return not isinstance(state, RefType) and tensor_of(state).shape[0].value == 1
    if not is_ragged_paged_type(state):
        return False
    if node.op == "nn.update_paged_attention_kv_cache":
        return dict(state.fields)["slot_mapping"].shape[0].value == 1
    query = tensor_of(module.node_map[node.inputs[0]].type)
    return query.shape[node.attrs["layout"].index("seq")].value == 1


def _has_uniform_entry_grid(context):
    module = context.module
    placement = module.metadata.get("auto_distribution", {}).get("placement")
    if not context.cooperative_grid or placement is None or placement_from_data(placement).physical_level_size("b") < 2:
        return False
    return all(
        node.metadata.get("cooperative_single_token") is True or effective_execution_mesh(module, node) is None
        for node in module.nodes
    )


def normalized_value_parts(node, context, query, seq_axis, candidates):
    """Select disjoint value tiles for ordinary normalized singleton decode."""
    parts = int(candidates[0].parameters.get("max_normalized_value_parts", 1)) if candidates else 1
    if (
        parts not in (2, 4) or query.shape[seq_axis].value != 1 or len(node.inputs) != 3
        or node.metadata.get("kernel_program_kind") != "ordinary"
        or node.metadata.get("cooperative_single_token") is True
        or node.attrs.get("probability_rounding") == "online_bf16"
    ):
        return 1
    q_dtype = query.dtype.elem_type if isinstance(query.dtype, VectorType) else query.dtype
    state = paged_attention_state_config_from_type(context.module.node_map[node.inputs[1]].type)
    if (
        q_dtype is DType.BFLOAT16 and state.is_singleton_ragged
        and state.cache_dtype is DType.BFLOAT16 and state.head_dim == 64
    ):
        return parts
    return 1


def propose_decode_tasks(node, context, family, tokens, *, heads=1, implementations=None, parameters=None):
    """Keep eligible single-token tasks in the target's main decode grid."""

    if (
        tokens.is_fixed and tokens.fixed_value == 1
        and node.metadata.get("cooperative_single_token") is True
        and _has_uniform_entry_grid(context)
        and (cooperative := context.implementations(family, node=node, cooperative_single_token=True))
    ):
        selected = context.configure_implementation(
            cooperative[0],
            semantic_parameters={**(parameters or {}), "cooperative_single_token": True},
            facts={"requires": ("cooperative_grid", "grid_sync"), "uses_entry_grid": True},
        )
        return TritonCandidateProposal((selected,), selected.id)
    if (
        family == "rotary_positions"
        and tokens.is_fixed and tokens.fixed_value == 1
        and context.module.metadata.get("single_gpu_ordinary_decode") is True
        and ((mesh := effective_execution_mesh(context.module, node)) is None or mesh.fixed_size == 1)
    ):
        from flagmega.compiler.core.codegen.triton.families.selection.core import _proposal

        candidates = implementations or context.implementations(family, node=node)
        if candidates:
            selected = context.configure_implementation(candidates[0], semantic_parameters=parameters or {})
            return _proposal((selected,))
    return propose_ragged(
        node, context, family, tokens * heads,
        implementations=implementations, semantic_parameters=parameters,
    )
