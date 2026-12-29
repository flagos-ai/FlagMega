# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Candidate nodes."""

from __future__ import annotations

from dataclasses import replace
from itertools import product

from flagmega.compiler.core.passes.distributed.cost.operation_cost import DistributedOperationCostModel
from flagmega.compiler.core.passes.distributed.cost.reshard_cost import DistributedReshardCostModel
from flagmega.compiler.core.passes.distributed.materialize.realization import DistributedReshardSourceKind
from flagmega.compiler.core.passes.distributed.search.candidate_identity import distributed_candidate_id
from flagmega.compiler.core.passes.distributed.search.candidates import (
    DistributedCandidate,
    DistributedCandidateContext,
    DistributedCandidateProvider,
)
from flagmega.errors import IRVerificationError
from flagmega.ir import DistributedType, IRType, ParameterKind, TupleType
from flagmega.ir.types.chip_sharding import chip_sharding_signature
from flagmega.ir.types.distributed_inference import broadcast_ir_type


def _interface_type(value, placement):
    """Keep declared ownership; give logical tensor leaves the broadcast default."""
    if isinstance(value, DistributedType):
        if value.placement != placement:
            raise IRVerificationError("An explicit distributed interface must use the active placement.")
        return value
    if isinstance(value, TupleType):
        return TupleType(tuple(_interface_type(field, placement) for field in value.fields))
    return broadcast_ir_type(value, placement)


def _broadcast_bank_ref(value, placement):
    """Broadcast the tensors a parameter-bank handle carries.

    Only this reference is destructured: `control.bank_get` reads its element
    tuple and a `get_item` per field turns each weight into its own call
    argument, so those leaves need the same distributed contract as any other
    argument.  Every other reference crosses a boundary whole and meets a
    reference parameter, so its leaves stay logical.
    """

    from flagmega.ir.core.model import RefType

    if not isinstance(value, RefType) or value.name != "parameter_bank":
        return value
    return RefType(value.name, tuple(
        (name, _interface_type(field, placement)) for name, field in value.fields
    ))


def _lock_constant_candidates(module, buckets, locks):
    constants = {node.id for node in module.nodes if node.op == "builtin.const_asset"}
    if constants != locks.keys():
        raise IRVerificationError(
            f"Locked constant chip SBPs require identical constant assets "
            f"(missing={sorted(constants - locks.keys())}, unexpected={sorted(locks.keys() - constants)}).",
            stage=module.stage,
        )
    result = []
    for bucket in buckets:
        if bucket.node_id in locks:
            candidates = tuple(candidate for candidate in bucket.candidates
                               if chip_sharding_signature(candidate.return_type) == locks[bucket.node_id])
            if not candidates:
                raise IRVerificationError(
                    f"No constant candidate for {bucket.node_id!r} matches its locked chip SBP.",
                    stage=module.stage, node_id=bucket.node_id,
                )
            bucket = replace(bucket, candidates=candidates)
        result.append(bucket)
    return result


def _node_distribution_candidates(
    node,
    module,
    placement,
    available,
    registry,
    input_candidates,
    function_parameter_kinds,
    node_placement,
    reshard_cost_model,
    operation_cost_model,
    type_inference_memo,
):
    if node.op == "control.for":
        from flagmega.compiler.core.passes.distributed.search.loops import loop_candidates
        candidates = loop_candidates(module, node, placement, available, registry.split_candidate_provider)
        executable = False
    elif node.op == "builtin.tuple":
        values: list[DistributedCandidate] = []
        for input_types in product(*input_candidates):
            return_type = TupleType(tuple(input_types))
            if any(
                candidate.return_type == return_type
                and candidate.input_types == tuple(input_types)
                for candidate in values
            ):
                continue
            values.append(DistributedCandidate(
                distributed_candidate_id(
                    node.id,
                    "tuple-structural-construction",
                    return_type,
                    tuple(input_types),
                ),
                return_type,
                tuple(input_types),
                0,
                "tuple-structural-construction",
                objective_kind="analytic",
                objective_model="flagmega.structural-zero/v1",
                objective_evidence=("structural-tuple",),
            ))
        candidates = tuple(values)
        executable = False
    elif node.op == "builtin.get_item":
        index = int(node.attrs["index"])
        values: list[DistributedCandidate] = []
        for source in available[node.inputs[0]]:
            if not isinstance(source.return_type, TupleType):
                continue
            return_type = source.return_type.fields[index]
            if not any(
                candidate.return_type == return_type and candidate.input_types == (source.return_type,)
                for candidate in values
            ):
                values.append(DistributedCandidate(
                    distributed_candidate_id(
                        node.id,
                        f"tuple-field-{index}",
                        return_type,
                        (source.return_type,),
                    ),
                    return_type,
                    (source.return_type,),
                    0,
                    f"tuple-field-{index}",
                ))
        candidates = tuple(values)
        executable = False
    else:
        provider = registry.try_get(node.op)
        if provider is None:
            is_originator = not node.inputs
            is_structural_call = node.op in {"builtin.call", "control.bank_get"}
            if not is_originator and not is_structural_call:
                raise IRVerificationError(
                    f"AutoDistributed has no reviewed candidate provider for "
                    f"compute op {node.op!r} at {node.id!r}.",
                    stage=module.stage,
                    node_id=node.id,
                )
            return_type = node.type if is_originator else _interface_type(
                node.type, placement
            )
            if is_originator:
                # A parameter bank is the one originator whose reference
                # gets destructured downstream, so its element tuple has
                # to carry the same broadcast contract the rows will be
                # read at.  Otherwise the row is distributed while its
                # handle stays logical, and that pairing cannot survive
                # a write-out/read-back of the IR.
                return_type = _broadcast_bank_ref(return_type, placement)
            if node.op == "control.bank_get":
                # A row's broadcast return type must stay derivable from
                # the bank handle, because `BankGet.infer_type` rebuilds
                # it from the handle's element whenever the IR is written
                # out and read back.  Broadcasting the result while
                # leaving the handle logical makes the row distributed in
                # memory and logical after a round trip, so the call's
                # arguments silently stop matching the callee's ABI.
                input_types = tuple(
                    _broadcast_bank_ref(module.node_map[value].type, placement)
                    for value in node.inputs
                )
            elif is_structural_call:
                callee = str(node.attrs["callee"])
                parameter_kinds = function_parameter_kinds[callee]
                input_types = tuple(
                    module.node_map[value].type
                    if parameter_kind == ParameterKind.ATTRIBUTE
                    else _interface_type(module.node_map[value].type, placement)
                    for value, parameter_kind in zip(
                        node.inputs, parameter_kinds, strict=True
                    )
                )
            else:
                input_types = ()
            candidates = (DistributedCandidate(
                f"distribution.{node.id}.{'originator' if is_originator else 'broadcast'}",
                return_type,
                input_types,
                0,
                "logical-originator" if is_originator else "function-call-abi-propagation",
                objective_model="flagmega.structural-distribution/v1",
            ),)
            executable = False
        else:
            context = DistributedCandidateContext(
                module,
                node,
                node_placement,
                input_candidates,
                registry.split_candidate_provider,
                reshard_cost_model or DistributedReshardCostModel(),
                operation_cost_model or DistributedOperationCostModel(),
                type_inference_memo=type_inference_memo,
            )
            candidates = _provider_candidates(provider, context, node.type)
            if not candidates and not provider.is_exhaustive:
                candidates = (DistributedCandidate(
                    f"distribution.{node.id}.logical",
                    node.type,
                    tuple(module.node_map[value].type for value in node.inputs),
                    0,
                    "non-exhaustive-provider-fallback",
                    node.op,
                ),)
            executable = True
    return candidates, executable


def _provider_candidates(
    provider: DistributedCandidateProvider,
    context: DistributedCandidateContext,
    default_type: IRType,
    demanded_types=(),
) -> tuple[DistributedCandidate, ...]:
    values: list[DistributedCandidate] = []
    from flagmega.ir.schemas.execution_mesh import effective_execution_mesh
    constrained = effective_execution_mesh(context.module, context.source_call) is not None

    def matches_placement(value):
        if isinstance(value, DistributedType):
            return value.placement == context.placement
        if isinstance(value, TupleType):
            return all(matches_placement(field) for field in value.fields)
        return True

    for return_type in provider.get_return_candidate_types(context, (default_type, *demanded_types)):
        if constrained and not matches_placement(return_type):
            continue
        for input_tuple in provider.try_get_input_type_tuples(context, return_type) or ():
            # Explicit execution domains also constrain operands when the result
            # is layout-free, for example an in-place cache update's reference.
            if constrained and not all(map(matches_placement, input_tuple.input_types)):
                continue
            if not provider.allows_partial_inputs and any(
                _contains_partial(value) for value in input_tuple.input_types
            ):
                continue
            values.append(provider.create_candidate(context, return_type, input_tuple))
    return tuple(values)


def _contains_partial(value: IRType) -> bool:
    if isinstance(value, DistributedType):
        return value.partial is not None
    if isinstance(value, TupleType):
        return any(_contains_partial(field) for field in value.fields)
    return False


def source_kind_for_node(node) -> DistributedReshardSourceKind:
    if node.op in {"builtin.weight", "builtin.const_asset"}:
        return DistributedReshardSourceKind.CONSTANT
    if node.op == "builtin.var":
        return DistributedReshardSourceKind.FUNCTION_PARAMETER
    return DistributedReshardSourceKind.INTERNAL
