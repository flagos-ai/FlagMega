# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Kernel parameter contracts."""

from __future__ import annotations

import hashlib
import json

from flagmega.errors import IRVerificationError
from flagmega.ir.core.memory_effect import MemoryAccessMode, MemoryEffect, implementation_memory_effect
from flagmega.ir.core.model import IRModule, Node, RefType, TensorType, TupleType, logical_type
from flagmega.ir.ops.core import ParameterInfo
from flagmega.ir.tir import (
    InplaceAliasCandidate,
    PrimFunction,
    PrimParameterRole,
    WorkspaceRequirement,
    kernel_dispatch_of,
)


def _parameter_role(effect: MemoryEffect, value_type) -> PrimParameterRole:
    if effect.physical_mode & MemoryAccessMode.WRITE:
        return PrimParameterRole.INOUT
    if effect.physical_mode & MemoryAccessMode.READ:
        return PrimParameterRole.INPUT
    logical = logical_type(value_type)
    # Rank-zero tensor operands are immediate scalar values in the current
    # TIR ABI.  They do not access memory according to ParameterInfo, but the
    # renderer still consumes their value (for example a layer id or boolean
    # control).  Non-scalar NONE-effect operands carry only static type/shape.
    if isinstance(logical, TensorType) and not logical.shape:
        return PrimParameterRole.INPUT
    return PrimParameterRole.METADATA


def _result_fields(result_type) -> tuple[tuple[str, object], ...]:
    """Expose every top-level tuple field as a distinct kernel ABI result.

    Graph ``tir.call`` retains its aggregate :class:`TupleType`; the
    PrimFunction ABI names the physical results independently so kernel
    dispatch, bufferization, dumps, and code generation can reason about each
    value without an out-of-band workspace convention.
    """

    if isinstance(result_type, TupleType):
        if not result_type.fields:
            raise IRVerificationError("Selected kernel tuple result cannot be empty.")
        return tuple(
            (f"result_{index}", value_type)
            for index, value_type in enumerate(result_type.fields)
        )
    return (("result", result_type),)


def _existing_kernel_identity(function: PrimFunction) -> str | None:
    from flagmega.abi.programs.kernel_materialization import _LEGACY_MODULE_KIND

    dispatch = kernel_dispatch_of(function)
    if dispatch is None:
        return None
    payload = {
        "dispatch": dispatch.to_data(),
        "input_types": [value.type.to_data() for value in function.runtime_parameters],
        "result_type": function.runtime_return_type.to_data(),
        "effect": {
            "kind": dispatch.effect_kind,
            "resource": dispatch.effect_resource,
        },
    }
    if function.module_kind != _LEGACY_MODULE_KIND:
        payload["module_kind"] = function.module_kind
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def _workspace_requirement(value) -> WorkspaceRequirement:
    if isinstance(value, WorkspaceRequirement):
        return value
    if not hasattr(value, "get"):
        raise IRVerificationError("Kernel workspace requirements must be mappings.")
    return WorkspaceRequirement(
        name=str(value.get("name", "")),
        type=value.get("type"),
        memory_space=str(value.get("memory_space", "workspace")),
        alignment=int(value.get("alignment", 256)),
        lifetime=str(value.get("lifetime", "invocation")),
    )


def _parameter_info(parameters: tuple[ParameterInfo, ...], index: int) -> ParameterInfo:
    for parameter in parameters:
        assert parameter.input_index is not None
        if parameter.variadic and index >= parameter.input_index:
            return parameter
        if parameter.input_index == index:
            return parameter
    raise IRVerificationError(f"Selected kernel operand {index} has no ParameterInfo.")


def _implementation_memory_effect(
    effect: MemoryEffect, node: Node, module: IRModule, *, is_result: bool = False,
    parameter_name: str | None = None, input_names: tuple[str, ...] | None = None,
) -> MemoryEffect:
    """Expose implementation participation before storage and hazard planning."""

    facts = node.attrs.get("facts", node.attrs.get("semantic_facts", {}))
    return implementation_memory_effect(
        effect, facts, is_result=is_result, stage=module.stage, node_id=node.id,
        parameter_name=parameter_name, input_names=input_names,
    )


def _result_memory_effect(value_type) -> MemoryEffect:
    """Describe physical writes performed through an implicit result.

    A Ref result is only the SSA identity returned for an input-owned resource;
    the corresponding inout operand already declares the actual access.  It is
    not a second whole-resource write.  Tensor results own output storage and
    therefore retain the ordinary write contract.
    """

    return (
        MemoryEffect.NONE
        if isinstance(logical_type(value_type), RefType)
        else MemoryEffect.WRITE
    )


def _unique_parameter_names(parameters: tuple[ParameterInfo, ...]) -> tuple[str, ...]:
    totals: dict[str, int] = {}
    result = []
    for parameter in parameters:
        ordinal = totals.get(parameter.name, 0)
        totals[parameter.name] = ordinal + 1
        result.append(parameter.name if ordinal == 0 else f"{parameter.name}_{ordinal}")
    return tuple(result)


def _inplace_alias_candidates(
    definition,
    parameter_infos: tuple[ParameterInfo, ...],
    parameter_names: tuple[str, ...],
    result_type,
    result_names: tuple[str, ...],
    fused_input_types: tuple | None = None,
) -> tuple[InplaceAliasCandidate, ...]:
    """Freeze definition-level ParameterInfo aliases into the named TIR ABI."""

    candidates: list[InplaceAliasCandidate] = []

    def add(output_name: str, parameter: ParameterInfo) -> None:
        for index, (actual, name) in enumerate(zip(parameter_infos, parameter_names, strict=True)):
            if actual is parameter:
                if fused_input_types is not None:
                    output_type = dict(_result_fields(result_type))[output_name]
                    if fused_input_types[index] != output_type:
                        # Base-op aliases prove equal-coordinate read-before-
                        # write, not byte overlap after a boundary repacking.
                        continue
                candidates.append(
                    InplaceAliasCandidate(output=output_name, input=name)
                )

    if isinstance(result_type, TupleType):
        for index, parameter in enumerate(definition.inplace_output_parameters):
            if parameter is not None and index < len(result_names):
                add(result_names[index], parameter)
    elif result_names:
        for parameter in definition.inplace_input_parameters:
            add(result_names[0], parameter)
    return tuple(dict.fromkeys(candidates))
