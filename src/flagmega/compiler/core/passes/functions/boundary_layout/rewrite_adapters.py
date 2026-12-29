# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Rewrite adapters."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from flagmega.compiler.core.passes.distributed.materialize.realization import (
    DistributedReshardRealization,
    DistributedReshardSourceKind,
    DistributedReshardUsageKind,
)
from flagmega.compiler.core.passes.functions.boundary_layout.verify import _classify_types as _classify_types
from flagmega.compiler.core.passes.functions.boundary_layout.verify import _FunctionLayout as _FunctionLayout
from flagmega.compiler.core.passes.functions.boundary_layout.verify import _OutputLayout as _OutputLayout
from flagmega.compiler.core.passes.functions.boundary_layout.verify import _realization_op as _realization_op
from flagmega.errors import IRVerificationError
from flagmega.ir import (
    PURE,
    DistributedType,
    IRModule,
    IRType,
    Node,
    TensorLayout,
    TupleType,
    VectorType,
    is_local_shard_subview,
    sharded_view_error,
)


def _narrow_snapshot_owner_demand(
    restore: Node,
    source_type: DistributedType,
    raw_users: frozenset[str],
    node_map: Mapping[str, Node],
    users: Mapping[str, tuple[Node, ...]],
    owned: set[str],
    function_outputs: set[str],
) -> tuple[Node, Node, Node] | None:
    """Retain a private snapshot, restricted to a unique byte-view demand.

    A bitcast followed by a narrowing view does not consume every broadcast
    replica. Move its ownership demand before the copy without changing the
    element representation or replacing that copy with a source alias.
    """
    if restore.op != "distributed.boxing" or len(raw_users) != 1:
        return None
    cast = node_map[next(iter(raw_users))]
    if (cast.op != "tensors.bitcast" or cast.effect != PURE
            or len(cast.inputs) != 1 or cast.id in function_outputs):
        return None
    consumers = users.get(cast.id, ())
    if len(consumers) != 1:
        return None
    view = consumers[0]
    if (view.op != "distributed.sharded_view" or view.effect != PURE
            or view.id not in owned or view.id in function_outputs
            or any(user.id not in owned for user in users.get(view.id, ()))):
        return None
    types = (source_type, restore.type, cast.type, view.type)
    if (not all(isinstance(value, DistributedType) for value in types)
            or any(value.partial is not None or value.exclusive is not None for value in types)
            or any(value.placement != source_type.placement for value in types)
            or any(value.tensor.layout != TensorLayout() for value in types)):
        return None
    before, after = restore.type.tensor, cast.type.tensor
    if (not isinstance(before.dtype, VectorType) or not isinstance(after.dtype, VectorType)
            or before.dtype.elem_type != after.dtype.elem_type
            or before.dtype.itemsize != after.dtype.itemsize or before.shape != after.shape
            or cast.type.tensor != view.type.tensor
            or cast.type.axis_policies != restore.type.axis_policies):
        return None
    target = replace(restore.type, axis_policies=view.type.axis_policies)
    if (target == restore.type or target == source_type
            or sharded_view_error(restore.type, target) is not None
            or sharded_view_error(source_type, target) is not None
            or not is_local_shard_subview(restore.type, target)
            or not is_local_shard_subview(source_type, target)):
        return None
    # An identity Boxing may be removed downstream; its snapshot lifetime has
    # not been proved here, so retain the original restore for that case.
    # Deliberately retain Boxing: the ordinary realization policy can select
    # ShardedView for this owner subset, which would discard snapshot lifetime.
    narrowed_restore = replace(
        restore,
        type=target,
        attrs={"new_type": target},
        metadata={**dict(restore.metadata), "owner_demand": view.id},
    )
    narrowed_cast = replace(cast, type=view.type)
    return narrowed_restore, narrowed_cast, view


def _make_compatibility_view(
    original: Node,
    raw_id: str,
    output: _OutputLayout,
    realization_policy,
) -> Node:
    if not output.restore_at_caller:
        raise IRVerificationError(
            f"Irreversible output {original.id!r} unexpectedly requires a "
            "caller compatibility view.",
            node_id=original.id,
        )
    return _make_adapter_node(
        original.id,
        raw_id,
        output.abi_type,
        output.logical_type,
        DistributedReshardSourceKind.INTERNAL,
        DistributedReshardUsageKind.INTERNAL,
        realization_policy,
        metadata={
            **dict(original.metadata),
            "introduced_by": (
                "PropagatePostAutoDistributedFunctionBoundaryLayouts"
            ),
            "boundary_layout": "logical_view",
        },
    )


def _make_adapter_node(
    node_id: str,
    input_id: str,
    source_type: IRType,
    target_type: IRType,
    source_kind: DistributedReshardSourceKind,
    usage_kind: DistributedReshardUsageKind,
    realization_policy,
    *,
    metadata: Mapping[str, object],
) -> Node:
    realization = _classify_types(
        source_type,
        target_type,
        source_kind,
        usage_kind,
        realization_policy,
    )
    if realization is DistributedReshardRealization.UNSUPPORTED:
        raise IRVerificationError(
            f"Cannot realize distributed boundary {source_type!r} -> "
            f"{target_type!r} for {usage_kind.value}.",
            node_id=node_id,
        )
    return Node(
        node_id,
        _realization_op(realization),
        (input_id,),
        target_type,
        PURE,
        {"new_type": target_type},
        dict(metadata),
    )


def _result_type_after_layout(module: IRModule, layout: _FunctionLayout) -> IRType:
    fields = tuple(
        layout.outputs[index].abi_type
        if index in layout.outputs else module.node_map[output].type
        for index, output in enumerate(layout.function.outputs)
    )
    return fields[0] if len(fields) == 1 else TupleType(fields)


def _resolve(value: str | None, substitutions: dict[str, str]) -> str | None:
    while value in substitutions:
        replacement = substitutions[value]
        if replacement == value:
            break
        value = replacement
    return value


def _fresh_id(stem: str, occupied: set[str]) -> str:
    if stem not in occupied:
        return stem
    index = 1
    while f"{stem}.{index}" in occupied:
        index += 1
    return f"{stem}.{index}"
