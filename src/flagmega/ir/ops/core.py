# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Descriptor-driven FlagMega op definitions.

This mirrors nncase's useful ``ParameterInfo`` contract in native Python. Each
op declares named input/attribute parameters in its own class body;
``@op_definition`` derives the schema, arity checking, visitor dispatch and
Python emission metadata. Public ``F`` APIs are ordinary handwritten source.
There is deliberately no source generator, IoC container or assembly scan.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from itertools import product
from typing import Any

from flagmega.errors import EvaluationError, IRSchemaError, NumpyMaterializationUnsupported
from flagmega.ir.core.memory_effect import MemoryEffect as MemoryEffect
from flagmega.ir.core.model import PURE, Effect, IRType, Node, contains_distributed, logical_type
from flagmega.ir.ops.call_signature import NodeRef as NodeRef
from flagmega.ir.ops.call_signature import OpCallVerification
from flagmega.ir.ops.call_signature import PreparedCall as PreparedCall
from flagmega.ir.ops.call_signature import PythonCall as PythonCall
from flagmega.ir.ops.cost import CostKind as CostKind
from flagmega.ir.ops.cost import OpCost as OpCost
from flagmega.ir.ops.cost import OpCostFactors as OpCostFactors
from flagmega.ir.ops.cost import _local_cost_type as _local_cost_type
from flagmega.ir.ops.cost import tensor_elements as tensor_elements
from flagmega.ir.ops.cost import tensor_nbytes as tensor_nbytes
from flagmega.ir.ops.parameters import _MISSING
from flagmega.ir.ops.parameters import ParameterInfo as ParameterInfo
from flagmega.ir.ops.parameters import ParameterKind as ParameterKind
from flagmega.ir.ops.parameters import attribute_parameter as attribute_parameter
from flagmega.ir.ops.parameters import input_parameter as input_parameter
from flagmega.ir.ops.parameters import variadic_input_parameter as variadic_input_parameter
from flagmega.ir.ops.registry import _ACTIVE_BUILDER
from flagmega.ir.ops.registry import construction_scope as construction_scope
from flagmega.ir.ops.registry import definitions as definitions
from flagmega.ir.ops.registry import ensure_dialect_ops as ensure_dialect_ops
from flagmega.ir.ops.registry import functional_definition as functional_definition
from flagmega.ir.ops.registry import get_cost as get_cost
from flagmega.ir.ops.registry import get_definition as get_definition
from flagmega.ir.ops.registry import get_evaluate_dispatcher as get_evaluate_dispatcher
from flagmega.ir.ops.registry import get_evaluation_helper as get_evaluation_helper
from flagmega.ir.ops.registry import op_definition as op_definition
from flagmega.ir.ops.registry import register_dialect_ops_bootstrapper as register_dialect_ops_bootstrapper
from flagmega.ir.ops.registry import register_evaluation_helper as register_evaluation_helper
from flagmega.ir.ops.registry import register_evaluator_loader as register_evaluator_loader
from flagmega.ir.ops.registry import register_op_listener as register_op_listener
from flagmega.ir.ops.registry import set_evaluate_dispatcher as set_evaluate_dispatcher
from flagmega.ir.ops.registry import visit_node as visit_node
from flagmega.ir.ops.verification import context_independent_verifier as context_independent_verifier


class OpDefinition(OpCallVerification):
    op_name = ""
    namespace: str | None = None
    functional_name: str | None = None
    display_name = ""
    parameters: tuple[ParameterInfo, ...] = ()
    input_parameters: tuple[ParameterInfo, ...] = ()
    attribute_parameters: tuple[ParameterInfo, ...] = ()
    # Named operands whose storage may be reused for a tensor result after
    # their last use.  Definitions refer to ParameterInfo objects instead of
    # positional integers, so refactors cannot silently change alias meaning.
    inplace_input_parameters: tuple[ParameterInfo, ...] = ()
    # Tuple-producing ops may independently reuse an operand for each top-level
    # result.  Entries are ParameterInfo objects (or None), aligned with tuple
    # result fields; this keeps alias contracts stable when operand order moves.
    inplace_output_parameters: tuple[ParameterInfo | None, ...] = ()
    # Optional physical effect per top-level tensor/tuple/Ref result. An empty tuple
    # uses the ordinary tensor-write / Ref-identity rule. Collective intrinsics
    # can require chip-visible materialization before memory placement runs.
    result_memory_effects: tuple[MemoryEffect, ...] = ()
    # Compile-time evaluation is an explicit per-op contract.  Purity alone is
    # insufficient (a pure op may still be non-deterministic or target-only).
    constant_source = False
    const_evaluable = False
    numpy_materializable = False
    # A single-result op may declare the named operand whose physical byte
    # sequence is preserved exactly. Constant materialization uses this typed
    # contract to trace a frozen storage view back to checkpoint bytes without
    # restating op names or executing an identity recipe.
    byte_preserving_input_parameters: tuple[ParameterInfo, ...] = ()
    # A pure Ref constructor may declare the operands whose allocations its
    # non-owning views reference. Constructing the view does not access data;
    # function outlining can place it at the caller's storage boundary.
    reference_view_input_parameters: tuple[ParameterInfo, ...] = ()
    functional_signature = None
    functional_optional_operand: str | None = None
    pattern_type_parameter: str | None = None
    pattern_effect_parameter = False
    deterministic = True
    # Ordinary tensor operations can be evaluated independently on an
    # all-broadcast placement. Representation-changing distributed operators
    # override this because their result intentionally leaves the distributed
    # type domain.
    supports_broadcast_lifting = True
    # Operators whose kernels launch independent dynamic CTA task grids without
    # static block-level topology partitioning override this contract.
    standalone_task_domain = False
    # Zero-barrier local implementation family checked by ordinary-domain admission.
    ordinary_local_family: str | None = None
    # Recurrent/stateful ops that disqualify dense single-token ordinary-domain packing.
    blocks_ordinary_dense_decode = False
    # Declarative distributed SBP candidate strategy: "type_inference", "broadcast", or None.
    distribution_strategy: str | None = None
    # Whether the operator supports semantic vectorization in TIR lowering.
    vectorizable_semantic = False
    # Declarative heterogeneous execution contracts (read by verifier & schedulers).
    cross_device_domain = False
    execution_queue_kind = "compute"

    @classmethod
    def supports_standalone_task_domain(cls, node: Node, module) -> bool:
        del node, module
        return cls.standalone_task_domain

    @classmethod
    def construct_functional(cls, *operands, **attributes) -> Node:
        optional = cls.functional_optional_operand
        if optional is not None and len(operands) == len(cls.input_parameters) and operands[-1] is None:
            operands = operands[:-1]
        return cls.construct(*operands, **attributes)

    @classmethod
    def pattern_condition(cls, attrs, condition):
        return condition

    @classmethod
    def pattern_attributes(cls, attrs):
        return attrs

    @classmethod
    def normalize_pattern_attr(cls, name: str, value: Any) -> Any:
        return value

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        """Evaluate an offline constant recipe using raw NumPy storage.

        Definitions opt in with ``numpy_materializable``. The default remains
        deliberately unavailable so numeric operations never silently acquire
        storage-bit rather than semantic arithmetic.
        """

        raise NumpyMaterializationUnsupported(
            f"{cls.op_name} has no NumPy materializer."
        )

    @classmethod
    def construct(
        cls,
        *arguments: object,
        name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        **attributes: object,
    ) -> Node:
        prepared = cls.prepare(arguments, attributes)
        builder = _ACTIVE_BUILDER.get()
        if builder is None:
            raise IRSchemaError("F.* constructors must run inside fm.Module.forward().")
        return builder.call(
            cls.op_name,
            prepared.inputs,
            prepared.result_type,
            id=name,
            effect=prepared.effect,
            attrs=prepared.attrs,
            metadata=metadata,
        )

    @classmethod
    def prepare(cls, arguments: Sequence[object], attributes: Mapping[str, object]) -> PreparedCall:
        inputs, values = cls.split_arguments(arguments, attributes)
        attrs = cls.normalize_attrs(values)
        return PreparedCall(
            inputs,
            cls.infer_call_type(inputs, attrs),
            cls.infer_effect(inputs, attrs),
            cls.ir_attrs(attrs),
        )

    @classmethod
    def infer_call_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        """Infer a call type, including nncase-style broadcast lifting.

        Most op definitions only need to describe their logical tensor
        semantics.  When all distributed input leaves are broadcast on one
        placement, the same operation is valid locally and its tensor result
        leaves are broadcast on that placement as well.  Specialized
        split/partial inference remains owned by the concrete op definition.
        """

        cls.check_device_domains(inputs)
        direct_error: Exception | None = None
        try:
            result = cls.infer_type(inputs, attrs)
        except (IRSchemaError, KeyError, TypeError, ValueError, AssertionError, AttributeError) as error:
            direct_error = error
            result = None

        from flagmega.ir.types.distributed_inference import broadcast_ir_type, broadcast_placement_of

        placement = (
            broadcast_placement_of(*(value.type for value in inputs)) if cls.supports_broadcast_lifting else None
        )
        if placement is not None and (result is None or not contains_distributed(result)):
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
            logical_result = cls.infer_type(logical_inputs, attrs)
            return cls.propagate_device_domain(inputs, broadcast_ir_type(logical_result, placement))
        if direct_error is not None:
            raise direct_error
        assert result is not None
        return cls.propagate_device_domain(inputs, result)

    @classmethod
    def split_arguments(
        cls,
        arguments: Sequence[object],
        attributes: Mapping[str, object],
    ) -> tuple[tuple[Node, ...], dict[str, object]]:
        remaining = list(arguments)
        values = dict(attributes)
        inputs: list[Node] = []
        variadic_seen = False
        for parameter in cls.input_parameters:
            if parameter.variadic:
                variadic_seen = True
                reserved = sum(
                    item.positional and item.name not in values
                    for item in cls.attribute_parameters
                )
                take = len(remaining) - reserved
                if take < 0:
                    take = 0
                candidates, remaining = remaining[:take], remaining[take:]
                if parameter.name == cls.functional_optional_operand and parameter.name in values:
                    if candidates:
                        raise IRSchemaError(f"Input {parameter.name!r} was provided twice.")
                    optional = values.pop(parameter.name)
                    if optional is not None:
                        candidates.append(optional)
                if any(not isinstance(value, Node) for value in candidates):
                    raise IRSchemaError(f"F.{cls.namespace}.{cls.functional_name} variadic inputs must be IR nodes.")
                for candidate in candidates:
                    parameter.require_type(candidate.type)
                inputs.extend(candidates)  # type: ignore[arg-type]
                continue
            if remaining and parameter.name in values:
                raise IRSchemaError(f"Input {parameter.name!r} was provided both positionally and by name.")
            candidate = remaining.pop(0) if remaining else values.pop(parameter.name, _MISSING)
            if candidate is _MISSING:
                raise IRSchemaError(f"F.{cls.namespace}.{cls.functional_name} is missing input {parameter.name!r}.")
            if not isinstance(candidate, Node):
                raise IRSchemaError(f"Input {parameter.name!r} must be an IR node.")
            pre = attributes.get("pre_ops", {})
            body = pre.get(parameter, pre.get(parameter.name)) if isinstance(pre, Mapping) else None
            parameter.require_type(candidate.type if body is None else body.infer_type(candidate.type))
            inputs.append(candidate)
        if variadic_seen and any(parameter.variadic for parameter in cls.input_parameters[:-1]):
            raise RuntimeError(f"Variadic input for {cls.op_name!r} must be the last input parameter.")
        for parameter in cls.attribute_parameters:
            if not parameter.positional or not remaining:
                continue
            if parameter.name in values:
                raise IRSchemaError(f"Attribute {parameter.name!r} was provided twice.")
            values[parameter.name] = remaining.pop(0)
        if remaining:
            raise IRSchemaError(
                f"F.{cls.namespace}.{cls.functional_name} received {len(remaining)} extra positional arguments.")
        return tuple(inputs), values

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        remaining = dict(attributes)
        result: dict[str, object] = {}
        for parameter in cls.attribute_parameters:
            if parameter.name in remaining:
                result[parameter.name] = remaining.pop(parameter.name)
            elif parameter.required:
                raise IRSchemaError(f"{cls.op_name} requires attribute {parameter.name!r}.")
            else:
                result[parameter.name] = parameter.default
        if remaining:
            raise IRSchemaError(f"{cls.op_name} does not accept attributes {sorted(remaining)}.")
        return result

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        raise IRSchemaError(f"{cls.op_name} does not implement type inference.")

    @classmethod
    def distributed_input_type_tuples(
        cls, choices: Sequence[Sequence[IRType]], attrs: Mapping[str, object]
    ) -> Iterator[tuple[IRType, ...]]:
        """Enumerate input relations from the provider's available contracts.

        Coupled operations may join equivalent ownership keys instead of
        constructing a Cartesian product. Overrides must preserve every
        inferable relation within ``choices``, introduce no new contracts,
        and leave final legality to ``infer_type``. This is not selection or
        a target-specific distribution policy.
        """
        del attrs
        return product(*choices)

    @classmethod
    def distributed_output_type_candidates(
        cls, choices: Sequence[Sequence[IRType]], output_type: IRType, attrs: Mapping[str, object]
    ) -> tuple[IRType, ...]:
        """Lift known input contracts to possible outputs; inference verifies them."""
        return ()

    @classmethod
    def infer_distributed_input_types(
        cls, output_type: IRType, logical_input_types: Sequence[IRType], attrs: Mapping[str, object]
    ) -> tuple[tuple[IRType, ...], ...] | None:
        """Invert a requested output contract. None means no inverse is declared.

        An empty tuple rejects this output. Returned input tuples may require
        explicit reshard edges; forward inference must reproduce output_type.
        """
        return None

    @classmethod
    def input_memory_effect(cls, parameter: ParameterInfo, value_type: IRType) -> MemoryEffect:
        """Describe physical accesses for this specific operand type."""
        return parameter.memory_effect

    @classmethod
    def infer_effect(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> Effect:
        return PURE

    @classmethod
    def ir_attrs(cls, attrs: Mapping[str, object]) -> Mapping[str, object]:
        return attrs




    @classmethod
    def evaluate(cls, node: Node, arguments: Sequence[Any], context: Any) -> Any:
        dispatcher = get_evaluate_dispatcher()
        if dispatcher is not None and dispatcher.supports_op(cls.op_name):
            return dispatcher.evaluate_op(cls.op_name, node, arguments, context)
        raise EvaluationError(f"Torch evaluator does not support op {cls.op_name!r}.", node_id=node.id)

    @classmethod
    def visit(cls, node: Node, visitor: object) -> object:
        method = getattr(visitor, f"visit_{cls.op_name.replace('.', '_')}", None)
        if method is None:
            method = getattr(visitor, "visit_node", None)
        if method is None and callable(visitor):
            method = visitor
        if method is None:
            raise TypeError(f"Visitor {type(visitor).__name__} cannot visit {cls.op_name!r}.")
        return method(node)

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        return OpCost(notes=("not-modeled",))

    @classmethod
    def zero_copy_input_index(
        cls, inputs: Sequence[Node], attrs: Mapping[str, object], return_type: IRType,
    ) -> int | None:
        """Prove a read-only byte alias for a verified typed operation.

        Unlike byte preservation alone, this contract excludes permutations,
        materialization and arithmetic. Consumers may reuse the input's
        publication provenance; owner changes still require explicit reshards.
        Inputs, attributes and result must already satisfy type inference.
        This physical-layout query does not repeat semantic type validation.
        """
        return None

    @classmethod
    def cost_factors(
        cls,
        inputs: Sequence[Node],
        attrs: Mapping[str, object],
        return_type: IRType,
    ) -> OpCostFactors | None:
        """Return target-aggregatable factors for a typed candidate call.

        Definitions with operand-dependent behavior override this method.
        The default adapts a complete-enough local ``cost`` record so simple
        elementwise, storage-transform and zero-copy ops do not duplicate a
        second evaluator merely to participate in AutoDistribution.
        """

        if cls.zero_copy_input_index(inputs, attrs, return_type) is not None:
            return OpCostFactors()
        local_return = _local_cost_type(return_type)
        synthetic = Node(
            "<candidate-cost>",
            cls.op_name,
            (),
            local_return,
            attrs=attrs,
        )
        metric = cls.cost(synthetic)
        if all(
            value is None
            for value in (
                metric.flops,
                metric.bytes_read,
                metric.bytes_written,
                metric.communication_bytes,
                metric.synchronizations,
            )
        ):
            return None
        return OpCostFactors(
            elementwise_operations=metric.flops or 0,
            chip_global_memory_load_bytes=metric.bytes_read or 0,
            chip_global_memory_store_bytes=metric.bytes_written or 0,
            grid_synchronizations=metric.synchronizations or 0,
            inter_chip_load_bytes=metric.communication_bytes or 0,
        )

    @classmethod
    def python_call(cls, node: Node) -> PythonCall:
        keywords: dict[str, object] = {}
        for parameter in cls.attribute_parameters:
            if parameter.name in node.attrs:
                keywords[parameter.name] = node.attrs[parameter.name]
        known = set(keywords)
        keywords.update((key, value) for key, value in node.attrs.items() if key not in known)
        keywords["name"] = node.id
        if node.metadata:
            keywords["metadata"] = node.metadata
        return PythonCall(
            f"F.{cls.namespace}.{cls.functional_name}",
            tuple(NodeRef(value) for value in node.inputs),
            keywords,
        )


__all__ = [
    "CostKind",
    "MemoryEffect",
    "NodeRef",
    "OpCost",
    "OpCostFactors",
    "OpDefinition",
    "ParameterInfo",
    "ParameterKind",
    "PreparedCall",
    "PythonCall",
    "attribute_parameter",
    "construction_scope",
    "definitions",
    "functional_definition",
    "get_cost",
    "get_definition",
    "input_parameter",
    "op_definition",
    "tensor_elements",
    "tensor_nbytes",
    "variadic_input_parameter",
    "visit_node",
]
