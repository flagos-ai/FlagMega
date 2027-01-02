# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Registry for operator definitions and evaluator dispatch."""

from __future__ import annotations

import keyword
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from threading import RLock
from typing import TYPE_CHECKING, Any

from flagmega.errors import EvaluationError
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import Node
from flagmega.ir.ops.parameters import ParameterInfo, ParameterKind

if TYPE_CHECKING:
    from flagmega.contracts.evaluator import EvaluateDispatcher
    from flagmega.ir.ops.core import OpDefinition
    from flagmega.ir.ops.cost import OpCost


_ACTIVE_BUILDER: ContextVar[Any | None] = ContextVar("flagmega_active_ir_builder", default=None)
_DEFINITIONS: dict[str, type[OpDefinition]] = {}
_FUNCTIONALS: dict[tuple[str, str], type[OpDefinition]] = {}
_EVALUATE_DISPATCHER: EvaluateDispatcher | None = None
_EVALUATOR_LOADER: Callable[[], None] | None = None
_EVALUATION_HELPERS: dict[str, Callable[..., Any]] = {}
_REGISTRATION_LISTENERS: list[Callable[[type[OpDefinition]], None]] = []
_DIALECT_OPS_BOOTSTRAPPERS: list[Callable[[], None]] = []
_DIALECT_OPS_LOCK = RLock()
_DIALECT_OPS_BOOTSTRAPPED = False
_DIALECT_OPS_BOOTSTRAPPING = False


def set_evaluate_dispatcher(dispatcher: EvaluateDispatcher) -> None:
    global _EVALUATE_DISPATCHER
    _EVALUATE_DISPATCHER = dispatcher


def register_evaluator_loader(loader: Callable[[], None]) -> None:
    global _EVALUATOR_LOADER
    _EVALUATOR_LOADER = loader


def get_evaluate_dispatcher() -> EvaluateDispatcher | None:
    if _EVALUATE_DISPATCHER is None and _EVALUATOR_LOADER is not None:
        _EVALUATOR_LOADER()
    return _EVALUATE_DISPATCHER


def register_evaluation_helper(name: str, helper: Callable[..., Any]) -> None:
    _EVALUATION_HELPERS[name] = helper


def get_evaluation_helper(name: str) -> Callable[..., Any]:
    if name not in _EVALUATION_HELPERS:
        ensure_dialect_ops()
    if name not in _EVALUATION_HELPERS:
        dispatcher = get_evaluate_dispatcher()
        if name not in _EVALUATION_HELPERS and dispatcher is not None:
            ensure_loaded = getattr(dispatcher, "ensure_loaded", None)
            if callable(ensure_loaded):
                ensure_loaded()
    if name not in _EVALUATION_HELPERS:
        raise EvaluationError(f"No reference implementation is registered for {name!r}.")
    return _EVALUATION_HELPERS[name]


def register_op_listener(listener: Callable[[type[OpDefinition]], None]) -> None:
    if listener not in _REGISTRATION_LISTENERS:
        _REGISTRATION_LISTENERS.append(listener)


def register_dialect_ops_bootstrapper(loader: Callable[[], None]) -> None:
    global _DIALECT_OPS_BOOTSTRAPPED
    with _DIALECT_OPS_LOCK:
        if loader not in _DIALECT_OPS_BOOTSTRAPPERS:
            _DIALECT_OPS_BOOTSTRAPPERS.append(loader)
            _DIALECT_OPS_BOOTSTRAPPED = False


@contextmanager
def construction_scope(builder: Any) -> Iterator[None]:
    token = _ACTIVE_BUILDER.set(builder)
    try:
        yield
    finally:
        _ACTIVE_BUILDER.reset(token)


def op_definition(
    op_name: str,
    *,
    namespace: str | None = None,
    functional_name: str | None = None,
    display_name: str | None = None,
) -> Callable[[type[OpDefinition]], type[OpDefinition]]:
    """Register one explicitly imported definition and bind its parameters."""

    def decorate(definition: type[OpDefinition]) -> type[OpDefinition]:
        if op_name in _DEFINITIONS:
            raise ValueError(f"Op definition {op_name!r} is already registered.")
        bind_operator_signature(definition, op_name, namespace=namespace,
                                functional_name=functional_name, display_name=display_name)
        from flagmega.ir.fusion.op_fusion import install_op_fusion
        install_op_fusion(definition)
        _DEFINITIONS[op_name] = definition
        if namespace is not None and functional_name is not None:
            key = (namespace, functional_name)
            if key in _FUNCTIONALS:
                raise ValueError(f"Functional constructor F.{namespace}.{functional_name} is already registered.")
            _FUNCTIONALS[key] = definition
        for listener in tuple(_REGISTRATION_LISTENERS):
            listener(definition)
        return definition

    return decorate


def bind_operator_signature(definition, op_name, *, namespace=None, functional_name=None, display_name=None):
    """Bind typed operands and physical effects to a semantic or native operation signature."""

    if (namespace is None) != (functional_name is None):
        raise ValueError("Functional namespace and name must be provided together.")
    declared_parameters = tuple(
        (name, value)
        for name, value in definition.__dict__.items()
        if isinstance(value, ParameterInfo)
    )
    reserved_names = {
        "pre_ops",
        "post_ops",
        "parameters",
        "input_parameters",
        "attribute_parameters",
        "inplace_input_parameters",
        "inplace_output_parameters",
        "result_memory_effects",
        "byte_preserving_input_parameters",
        "reference_view_input_parameters",
        "op_name",
        "namespace",
        "functional_name",
        "display_name",
    }
    conflicting = sorted(name for name, _ in declared_parameters if name in reserved_names)
    if conflicting:
        raise TypeError(
            f"Op {op_name!r} declares reserved ParameterInfo fields {conflicting}; "
            "use a different Python field name and pass the IR name explicitly.")
    parameters = tuple(value for _, value in declared_parameters)
    input_parameters = tuple(value for value in parameters if value.kind == ParameterKind.INPUT)
    attribute_parameters = tuple(value for value in parameters if value.kind == ParameterKind.ATTRIBUTE)
    if sum(parameter.variadic for parameter in input_parameters) > 1:
        raise TypeError(f"Op {op_name!r} can declare at most one variadic input.")
    if any(parameter.variadic for parameter in input_parameters[:-1]):
        raise TypeError(f"Op {op_name!r} variadic input must be the last input parameter.")
    names = [parameter.name for parameter in parameters]
    if len(names) != len(set(names)):
        raise TypeError(f"Op {op_name!r} parameter names must be unique.")
    invalid_names = sorted(name for name in names if not name.isidentifier() or keyword.iskeyword(name))
    if invalid_names:
        raise TypeError(f"Op {op_name!r} parameter names are not valid Python identifiers: {invalid_names}.")
    if namespace is not None and {"name", "metadata"}.intersection(names):
        raise TypeError(f"Functional op {op_name!r} cannot use reserved name/metadata parameter names.")
    input_index = 0
    for index, parameter in enumerate(parameters):
        parameter.bind(
            definition,
            index=index,
            input_index=input_index if parameter.kind == ParameterKind.INPUT else None,
        )
        if parameter.kind == ParameterKind.INPUT and not parameter.variadic:
            input_index += 1
    (
        inplace_input_parameters,
        inplace_output_parameters,
        byte_preserving_input_parameters,
        reference_view_input_parameters,
        result_memory_effects,
    ) = _verify_parameter_storage_contracts(definition, input_parameters, op_name)
    definition.op_name = op_name
    definition.namespace = namespace
    definition.functional_name = functional_name
    definition.display_name = display_name or op_name
    definition.parameters = parameters
    definition.input_parameters = input_parameters
    definition.attribute_parameters = attribute_parameters
    definition.inplace_input_parameters = inplace_input_parameters
    definition.inplace_output_parameters = inplace_output_parameters
    definition.result_memory_effects = result_memory_effects
    definition.byte_preserving_input_parameters = byte_preserving_input_parameters
    definition.reference_view_input_parameters = reference_view_input_parameters


def _verify_parameter_storage_contracts(definition, input_parameters, op_name):
    inplace_input_parameters = tuple(
        definition.__dict__.get("inplace_input_parameters", ())
    )
    if any(
        parameter not in input_parameters or parameter.variadic
        for parameter in inplace_input_parameters
    ):
        raise TypeError(
            f"Op {op_name!r} inplace_input_parameters must contain its own "
            "non-variadic input ParameterInfo fields."
        )
    inplace_output_parameters = tuple(
        definition.__dict__.get("inplace_output_parameters", ())
    )
    if any(
        parameter is not None
        and (parameter not in input_parameters or parameter.variadic)
        for parameter in inplace_output_parameters
    ):
        raise TypeError(
            f"Op {op_name!r} inplace_output_parameters must contain None or "
            "its own non-variadic input ParameterInfo fields."
        )
    byte_preserving_input_parameters = tuple(
        definition.__dict__.get("byte_preserving_input_parameters", ())
    )
    reference_view_input_parameters = tuple(
        definition.__dict__.get("reference_view_input_parameters", ())
    )
    if (len(set(reference_view_input_parameters)) != len(reference_view_input_parameters) or any(
            parameter not in input_parameters or parameter.variadic or parameter.memory_effect != MemoryEffect.NONE
            for parameter in reference_view_input_parameters)):
        raise TypeError(f"Op {op_name!r} reference_view_input_parameters must contain unique own "
                        "non-variadic input ParameterInfo fields without data access.")
    result_memory_effects = tuple(definition.result_memory_effects)
    if any(not isinstance(effect, MemoryEffect) for effect in result_memory_effects):
        raise TypeError(f"Op {op_name!r} result_memory_effects must be typed MemoryEffects.")
    if len(byte_preserving_input_parameters) > 1 or any(
        parameter not in input_parameters or parameter.variadic
        for parameter in byte_preserving_input_parameters
    ):
        raise TypeError(
            f"Op {op_name!r} byte_preserving_input_parameters must contain "
            "at most one of its own non-variadic input ParameterInfo fields."
        )
    return (
        inplace_input_parameters,
        inplace_output_parameters,
        byte_preserving_input_parameters,
        reference_view_input_parameters,
        result_memory_effects,
    )


def get_definition(op_name: str) -> type[OpDefinition]:
    ensure_dialect_ops()
    try:
        return _DEFINITIONS[op_name]
    except KeyError as error:
        raise KeyError(f"No FlagMega op definition is registered for {op_name!r}.") from error


def definitions(*, load_dialects: bool = True) -> tuple[type[OpDefinition], ...]:
    if load_dialects:
        ensure_dialect_ops()
    return tuple(_DEFINITIONS.values())


def functional_definition(namespace: str, name: str) -> type[OpDefinition]:
    ensure_dialect_ops()
    try:
        return _FUNCTIONALS[(namespace, name)]
    except KeyError as error:
        raise AttributeError(f"No FlagMega functional constructor F.{namespace}.{name}.") from error


def visit_node(node: Node, visitor: object) -> object:
    return get_definition(node.op).visit(node, visitor)


def get_cost(node: Node) -> OpCost:
    return get_definition(node.op).cost(node)


def ensure_dialect_ops() -> None:
    from flagmega.ir.ops import ensure_registered

    ensure_registered()
    global _DIALECT_OPS_BOOTSTRAPPED, _DIALECT_OPS_BOOTSTRAPPING
    with _DIALECT_OPS_LOCK:
        if _DIALECT_OPS_BOOTSTRAPPED or _DIALECT_OPS_BOOTSTRAPPING or not _DIALECT_OPS_BOOTSTRAPPERS:
            return
        _DIALECT_OPS_BOOTSTRAPPING = True
        try:
            for loader in tuple(_DIALECT_OPS_BOOTSTRAPPERS):
                loader()
            _DIALECT_OPS_BOOTSTRAPPED = True
        finally:
            _DIALECT_OPS_BOOTSTRAPPING = False
