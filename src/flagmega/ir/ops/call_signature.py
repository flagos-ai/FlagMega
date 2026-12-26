# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Prepared calls, Python emission records, and local operator verification."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from flagmega.errors import IRSchemaError, IRVerificationError
from flagmega.ir.core.model import (
    Effect,
    IRModule,
    IRType,
    Node,
    canonical_attributes,
    contains_distributed,
    logical_type,
)
from flagmega.ir.ops.verification import context_independent_verifier


@dataclass(frozen=True)
class NodeRef:
    id: str


@dataclass(frozen=True)
class PythonCall:
    function: str
    positional: tuple[object, ...]
    keywords: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class PreparedCall:
    inputs: tuple[Node, ...]
    result_type: IRType
    effect: Effect
    attrs: Mapping[str, Any]


class OpCallVerification:
    @classmethod
    @context_independent_verifier
    def verify(cls, node: Node, module: IRModule) -> None:
        cls.verify_arity(node)
        inputs = tuple(module.node_map[value] for value in node.inputs)
        try:
            attrs = cls.normalize_attrs(node.attrs)
            distributed_semantic = (
                not node.op.startswith("distributed.")
                and (contains_distributed(node.type) or any(contains_distributed(value.type) for value in inputs))
            )
            distributed_inferred = False
            if distributed_semantic:
                actual_error: Exception | None = None
                try:
                    from flagmega.ir.fusion.op_fusion import semantic_inputs
                    cls.verify_parameter_types(semantic_inputs(cls, inputs, attrs))
                    distributed_type = cls.infer_call_type(inputs, attrs)
                    distributed_effect = cls.infer_effect(inputs, attrs)
                except (IRSchemaError, KeyError, TypeError, ValueError, AssertionError) as error:
                    actual_error = error
                    distributed_type = None
                    distributed_effect = None
                if distributed_type == node.type:
                    inferred_type = distributed_type
                    inferred_effect = distributed_effect
                    distributed_semantic = False
                    distributed_inferred = True
                elif "distributed_candidate" in node.metadata:
                    detail = "type inference disagreed with the stored candidate"
                    if actual_error is not None:
                        detail = str(actual_error)
                    raise IRSchemaError(
                        f"{node.op} distributed candidate {node.metadata['distributed_candidate']!r} is illegal: "
                        f"{detail}."
                    )
            if distributed_semantic:
                logical_inputs = tuple(
                    Node(
                        id=value.id,
                        op=value.op,
                        inputs=value.inputs,
                        type=logical_type(value.type),
                        effect=value.effect,
                        attrs=value.attrs,
                        metadata=value.metadata,
                    )
                    for value in inputs
                )
                from flagmega.ir.fusion.op_fusion import semantic_inputs
                cls.verify_parameter_types(semantic_inputs(cls, logical_inputs, attrs))
                inferred_type = cls.infer_type(logical_inputs, attrs)
                inferred_effect = cls.infer_effect(logical_inputs, attrs)
            elif not distributed_inferred:
                from flagmega.ir.fusion.op_fusion import semantic_inputs
                cls.verify_parameter_types(semantic_inputs(cls, inputs, attrs))
                inferred_type = cls.infer_type(inputs, attrs)
                inferred_effect = cls.infer_effect(inputs, attrs)
        except (IRSchemaError, KeyError, TypeError, ValueError) as error:
            raise IRVerificationError(str(error), stage=module.stage, node_id=node.id) from error
        if node.attrs != canonical_attributes(cls.ir_attrs(attrs)):
            raise IRVerificationError(
                f"{node.op} stored attributes are not in canonical op form.",
                stage=module.stage,
                node_id=node.id,
            )
        stored_type = logical_type(node.type) if distributed_semantic else node.type
        if stored_type != inferred_type:
            raise IRVerificationError(
                f"{node.op} stored type does not match its inferred type.",
                stage=module.stage,
                node_id=node.id,
            )
        if node.effect != inferred_effect:
            raise IRVerificationError(
                f"{node.op} stored effect does not match its inferred effect.",
                stage=module.stage,
                node_id=node.id,
            )

    @classmethod
    def verify_arity(cls, node: Node) -> None:
        fixed = sum(not parameter.variadic for parameter in cls.input_parameters)
        variadic = any(parameter.variadic for parameter in cls.input_parameters)
        if len(node.inputs) < fixed or (not variadic and len(node.inputs) != fixed):
            expectation = f"at least {fixed}" if variadic else str(fixed)
            raise IRVerificationError(
                f"Op {node.op!r} expects {expectation} inputs, got {len(node.inputs)}.",
                node_id=node.id,
            )

    @classmethod
    def verify_parameter_types(cls, inputs: Sequence[Node]) -> None:
        """Apply every operand contract declared by ``ParameterInfo``."""

        for parameter in cls.input_parameters:
            parameter.type_of(inputs)
