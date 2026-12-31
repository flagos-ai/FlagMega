# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Workspace reservation calculators for normalization Triton kernels."""

from __future__ import annotations

from math import prod

from flagmega.compiler.core.codegen.triton.families.selection.workspaces import register_workspace_calculator
from flagmega.ir import DistributedType, DType, TupleType, local_tensor_type
from flagmega.ir.types.distributed_inference import tensor_of


@register_workspace_calculator("gather_reduce_add_norm_stats")
def _reserve_norm_stats_workspaces(*, module, node, mesh_size, workspace, **_):
    if not isinstance(node.type, TupleType) or len(node.type.fields) != 2:
        return
    value = tensor_of(node.type.fields[0])
    workspace("collective", value.dtype, value.shape)
    partial_type = module.node_map[node.inputs[0]].type
    local_partial = (
        local_tensor_type(partial_type) if isinstance(partial_type, DistributedType) else partial_type
    )
    local_rows = prod(dim.maximum for dim in local_partial.shape[:-1])
    partials_shape = (mesh_size,) if local_rows == 1 else (mesh_size, local_rows)
    workspace("norm_stats_partials", DType.FLOAT32, partials_shape, 128)


@register_workspace_calculator("gather_reduce_add_norm_apply")
def _reserve_norm_apply_workspaces(*, module, node, mesh_size, candidate, workspace, **_):
    components = 2 if bool(node.attrs.get("use_mean", False)) else 1
    collective_owner_count = int(candidate.parameters.get("owner_count", mesh_size))
    value_type = node.type.fields[0] if isinstance(node.type, TupleType) else node.type
    partial_type = module.node_map[node.inputs[0]].type
    local_value = local_tensor_type(value_type) if isinstance(value_type, DistributedType) else value_type
    local_partial = local_tensor_type(partial_type) if isinstance(partial_type, DistributedType) else partial_type
    partial_capacity = prod((dim.fixed_value for dim in local_partial.shape), start=1)
    value_capacity = prod((dim.fixed_value for dim in local_value.shape), start=1)
    domain_local = local_partial if partial_capacity <= value_capacity else local_value
    axis = int(node.attrs.get("axis", 0))
    axis = axis + len(domain_local.shape) if axis < 0 else axis
    local_rows = prod((dim.fixed_value for dim in domain_local.shape[:axis]), start=1)
    partials_shape = (
        (components, collective_owner_count)
        if local_rows == 1
        else (local_rows, components, collective_owner_count)
    )
    workspace("norm_stats_partials", DType.FLOAT32, partials_shape, 128)
