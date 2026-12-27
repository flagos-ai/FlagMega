# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared mesh annotations and structural helpers for independent task domains."""

from dataclasses import replace

from flagmega.ir import TensorType, logical_type
from flagmega.ir.fusion.contracts import ELEMENTWISE_OP_NAMES
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, with_execution_mesh

_ROW_TRANSFORM_OPS = frozenset({
    "tensors.slice",
    "tensors.slice_to_shape",
    "tensors.pad",
    "tensors.concat",
    "tensors.broadcast_to",
    "math.reduce_sum",
})
_SYMBOLIC_ROW_TASK_OPS = frozenset({
    "tensors.slice",
    "tensors.slice_to_shape",
    "tensors.concat",
    "tensors.broadcast_to",
})
_FIXED_ROW_TASK_OPS = _SYMBOLIC_ROW_TASK_OPS | ELEMENTWISE_OP_NAMES | {"tensors.pad"}
_ONE_OWNER = ExecutionMesh.fixed((1,))
_DYNAMIC = ExecutionMesh.dynamic()


def _ordinary(node, *, dynamic: bool = False, axes=None):
    mesh = _DYNAMIC if dynamic else ExecutionMesh.fixed((1,), axes=axes) if axes else _ONE_OWNER
    node = with_execution_mesh(node, mesh)
    return replace(node, metadata={**node.metadata, "kernel_program_kind": "ordinary"})


def _matrix_extents(value_type, *, known_rows=None):
    tensor = logical_type(value_type)
    if not isinstance(tensor, TensorType) or tensor.rank != 2 or not tensor.shape[1].is_fixed:
        return None
    rows, width = tensor.shape
    count = rows.fixed_value if rows.is_fixed else known_rows
    return (count, width.fixed_value) if type(count) is int else None


def _is_isolated_between_non_persistent(node, fixed_non_persistent_ids, consumers, exposed):
    activation = node.inputs[0]
    users = consumers[node.id]
    return (
        node.id not in exposed
        and activation in fixed_non_persistent_ids
        and bool(users)
        and all(user.id in fixed_non_persistent_ids for user in users)
    )
