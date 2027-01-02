# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PyTorch reference evaluator for Qwen3.8 layer semantics."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Any, Protocol

from flagmega.compiler.core.evaluator.backends.torch_values import (
    _torch as _torch,
)
from flagmega.compiler.core.evaluator.backends.torch_values import (
    physical_shape as physical_shape,
)
from flagmega.compiler.core.evaluator.backends.torch_values import (
    shape_product as shape_product,
)
from flagmega.compiler.core.evaluator.backends.torch_values import (
    torch_dtype as torch_dtype,
)
from flagmega.compiler.core.evaluator.backends.torch_values import (
    validate_value_type as validate_value_type,
)
from flagmega.compiler.core.evaluator.core.context import EvaluationContext
from flagmega.compiler.core.evaluator.core.dump import EvaluatorDumpWriter
from flagmega.compiler.core.evaluator.core.recipe_scope import recipe_output_scope
from flagmega.compiler.core.evaluator.core.result import EvaluationResult
from flagmega.compiler.core.evaluator.core.support import inspect_evaluation_support
from flagmega.errors import EvaluationError
from flagmega.ir import (
    IRModule,
    Node,
    verify_module,
)
from flagmega.ir.ops.core import get_definition

if TYPE_CHECKING:
    from flagmega.io.checkpoint_storage import CheckpointStorage


class WeightResolver(Protocol):
    def resolve(self, node: Node): ...


class CheckpointWeightResolver:
    def __init__(
        self,
        checkpoint: CheckpointStorage,
        *,
        device: str = "cpu",
        cache: bool = True,
    ) -> None:
        self.checkpoint = checkpoint
        self.device = device
        self.cache = bool(cache)
        self._cache: dict[str, Any] = {}

    def resolve(self, node: Node):
        key = str(node.attrs["key"])
        load = self.checkpoint.load_tensor
        packed_loader = getattr(self.checkpoint, "load_packed_tensor", None)
        if packed_loader is not None and self.checkpoint.tensor_info(key).quant_type is not None:
            load = packed_loader
        if not self.cache:
            return load(key, device=self.device)
        if key not in self._cache:
            self._cache[key] = load(key, device=self.device)
        return self._cache[key]


class DictWeightResolver:
    def __init__(self, values: Mapping[str, Any]) -> None:
        self.values = dict(values)

    def resolve(self, node: Node):
        key = str(node.attrs["key"])
        try:
            return self.values[key]
        except KeyError as error:
            raise EvaluationError(f"No reference tensor was provided for weight {key!r}.", node_id=node.id) from error


class TorchEvaluator:
    def __init__(self, weights: WeightResolver) -> None:
        self.weights = weights

    def run(self, module: IRModule, inputs: Mapping[str, Any], *, function: str | None = None) -> tuple[Any, ...]:
        return self.run_result(module, inputs, retain_trace=False, function=function).outputs

    def run_with_trace(self, module: IRModule, inputs: Mapping[str, Any], *,
                       function: str | None = None) -> tuple[tuple[Any, ...], Mapping[str, Any]]:
        """Evaluate and retain named intermediate values for semantic diagnostics."""
        result = self.run_result(module, inputs, function=function)
        return result.outputs, result.trace

    def run_result(self, module: IRModule, inputs: Mapping[str, Any], *, retain_trace: bool = True,
                   function: str | None = None) -> EvaluationResult:
        """Evaluate a verified module and return outputs with an immutable trace."""

        verify_module(module)
        entry = module.function_map.get(module.entry if function is None else function)
        if entry is None:
            raise EvaluationError(f"Unknown FlagMega function {function!r}.")
        inspect_evaluation_support(module).require_complete(stage=module.stage)
        constant_assets: dict[str, Any] = {}
        context = EvaluationContext(
            module,
            torch=_torch(),
            inputs=inputs,
            weights=self.weights,
            constant_assets=constant_assets,
            retain_values=retain_trace,
        )
        dump_writer = EvaluatorDumpWriter(module)
        _evaluate_constant_recipes(module, context, constant_assets, dump_writer)
        node_map = module.node_map
        active_calls: list[str] = []

        def evaluate_function(function_name: str, arguments: tuple[Any, ...]) -> tuple[Any, ...]:
            if function_name in active_calls:
                cycle = " -> ".join((*active_calls, function_name))
                raise EvaluationError(f"Recursive FlagMega evaluation is unsupported: {cycle}.")
            function = module.function_map[function_name]
            if len(arguments) != len(function.parameters):
                raise EvaluationError(
                    f"Function @{function_name} expects {len(function.parameters)} arguments, "
                    f"got {len(arguments)}."
                )
            local = dict(zip(function.parameters, arguments, strict=True))
            remaining = Counter()
            if not retain_trace:
                scoped = set(function.parameters)
                def include(identity):
                    if identity in scoped:
                        return
                    scoped.add(identity)
                    for dependency in node_map[identity].inputs:
                        remaining[dependency] += 1
                        include(dependency)
                for identity in function.outputs:
                    remaining[identity] += 1
                    include(identity)
            for parameter_id, value in local.items():
                context.validate_value(node_map[parameter_id], value)
                context.record_value(node_map[parameter_id], value)
            active_calls.append(function_name)
            try:
                def evaluate_node(node_id: str):
                    if node_id in local:
                        return local[node_id]
                    node = node_map[node_id]
                    node_arguments = tuple(evaluate_node(value) for value in node.inputs)
                    dump_token = dump_writer.before(function_name, node, node_arguments)
                    with context.call_scope(node, node_arguments, evaluate_node):
                        if node.op == "control.for":
                            value = _evaluate_loop(node_arguments, node, module, context, evaluate_function)
                        elif node.op == "builtin.call":
                            callee_outputs = evaluate_function(
                                str(node.attrs["callee"]), node_arguments
                            )
                            value = (
                                callee_outputs[0]
                                if len(callee_outputs) == 1
                                else callee_outputs
                            )
                        else:
                            value = get_definition(node.op).evaluate(
                                node, node_arguments, context
                            )
                    context.validate_value(node, value)
                    dump_writer.after(dump_token, function_name, node, value)
                    local[node_id] = value
                    context.record_value(node, value)
                    if not retain_trace:
                        for dependency in node.inputs:
                            remaining[dependency] -= 1
                            if remaining[dependency] == 0:
                                local.pop(dependency, None)
                    return value

                return tuple(evaluate_node(output) for output in function.outputs)
            finally:
                active_calls.pop()
                # The recursive visitor closes over itself and its memo.
                # Break that cycle at the call boundary instead of retaining
                # a layer's tensors until an unrelated cyclic-GC collection.
                evaluate_node = None
                local.clear()

        entry_arguments = tuple(
            context.input_value(node_map[parameter]) for parameter in entry.parameters
        )
        try:
            outputs = evaluate_function(entry.name, entry_arguments)
            trace = {
                node.id: context.values[node.id]
                for node in module.nodes
                if node.id in context.values
            }
            return EvaluationResult(outputs, trace)
        finally:
            # This visitor is recursive too. Releasing its closure drops the
            # run context even when evaluation raises; a returned trace owns
            # its independent mapping and intentionally retains its values.
            evaluate_function = None


def _evaluate_loop(node_arguments, node, module, context, evaluate_function):
    lower, upper, step = (int(value) for value in node_arguments[:3])
    count = int(node.attrs["iter_count"])
    value = tuple(node_arguments[3:3 + count])
    captures = node_arguments[3 + count:]
    region = module.function_map[str(node.attrs["callee"])]
    # Dimension-valued uses of the induction variable
    # (a layer id, for example) are symbolised from the
    # loop node, which need not match the region's
    # positional parameter name, so bind both.
    iv_symbols = {
        str(region.parameters[0]),
        f"{node.id}_iv",
    }
    previous = {
        symbol: context.dimension_bindings.get(symbol)
        for symbol in iv_symbols
    }
    try:
        for index in range(lower, upper, step):
            # Values derived from the induction
            # variable as a dimension (a layer id, for
            # example) resolve through the dimension
            # bindings, so the trip has to publish it
            # there as well as pass it positionally.
            for symbol in iv_symbols:
                context.dimension_bindings[symbol] = index
            iv = context.torch.tensor(
                index, dtype=context.torch.int64,
                device=getattr(
                    next((v for v in value
                          if hasattr(v, "device")), None),
                    "device", None),
            )
            value = evaluate_function(
                str(node.attrs["callee"]), (iv, *value, *captures)
            )
    finally:
        for symbol, old_value in previous.items():
            if old_value is None:
                context.dimension_bindings.pop(symbol, None)
            else:
                context.dimension_bindings[symbol] = old_value
    return value


def materialize_constant_assets(module: IRModule, weights: WeightResolver) -> Mapping[str, Any]:
    """Evaluate frozen recipes without evaluating the runtime graph."""

    verify_module(module)
    values: dict[str, Any] = {}
    context = EvaluationContext(
        module,
        torch=_torch(),
        inputs={},
        weights=weights,
        constant_assets=values,
    )
    _evaluate_constant_recipes(module, context, values, EvaluatorDumpWriter(module))
    return values


def materialize_constant_recipe(module: IRModule, recipe, weights: WeightResolver, *, outputs=None) -> tuple[Any, ...]:
    """Evaluate requested outputs of one verified recipe for the semantic backend."""

    verify_module(module)
    if recipe not in module.constant_recipes:
        raise EvaluationError(f"Constant recipe {recipe.id!r} does not belong to the module.")
    context = EvaluationContext(
        module,
        torch=_torch(),
        inputs={},
        weights=weights,
        constant_assets={},
        type_nodes=recipe.nodes,
    )
    return _evaluate_constant_recipe(recipe, context, EvaluatorDumpWriter(module), outputs=outputs)


def iter_materialized_constant_assets(
    module: IRModule,
    weights: WeightResolver,
    *,
    outputs: Iterable[str] | None = None,
) -> Iterator[tuple[str, Any]]:
    """Evaluate frozen assets one recipe at a time with bounded live storage.

    This is the artifact writer's streaming interface.  The ordinary mapping
    API intentionally retains every output for graph evaluation; doing that
    while packing a multi-gigabyte model duplicates the complete readonly
    image in host memory.  A fresh context per recipe releases intermediates
    and resolver values before the next recipe is evaluated.
    """

    verify_module(module)
    requested = None if outputs is None else frozenset(str(value) for value in outputs)
    available = {
        output
        for recipe in module.constant_recipes
        for output in recipe.outputs
    }
    if requested is not None and not requested <= available:
        missing = ", ".join(sorted(requested - available))
        raise EvaluationError(f"Unknown constant recipe outputs: {missing}.")
    dump_writer = EvaluatorDumpWriter(module)
    for recipe in module.constant_recipes:
        selected = (
            recipe.outputs
            if requested is None
            else tuple(output for output in recipe.outputs if output in requested)
        )
        if not selected:
            continue
        context = EvaluationContext(
            module,
            torch=_torch(),
            inputs={},
            weights=weights,
            constant_assets={},
            type_nodes=recipe.nodes,
        )
        materialized = _evaluate_constant_recipe(recipe, context, dump_writer, outputs=selected)
        values = dict(zip(selected, materialized, strict=True))
        for output in selected:
            yield output, values[output]


def _evaluate_constant_recipes(
    module: IRModule,
    context: EvaluationContext,
    outputs: dict[str, Any],
    dump_writer: EvaluatorDumpWriter,
) -> None:
    fingerprint_cache: dict[str, tuple[Any, ...]] = {}
    for recipe in module.constant_recipes:
        cached = fingerprint_cache.get(recipe.fingerprint)
        if cached is not None and len(cached) == len(recipe.outputs):
            outputs.update(zip(recipe.outputs, cached, strict=True))
            continue
        materialized = _evaluate_constant_recipe(recipe, context, dump_writer)
        fingerprint_cache[recipe.fingerprint] = materialized
        outputs.update(zip(recipe.outputs, materialized, strict=True))


def _evaluate_constant_recipe(
    recipe,
    context: EvaluationContext,
    dump_writer: EvaluatorDumpWriter,
    *,
    outputs=None,
) -> tuple[Any, ...]:
    """Evaluate one frozen recipe without retaining another recipe's values."""

    selected, nodes = recipe_output_scope(recipe, outputs)
    local: dict[str, Any] = {}
    with context.type_scope(nodes):
        for node in nodes:
            arguments = tuple(local[value] for value in node.inputs)
            dump_token = dump_writer.before(f"@constant:{recipe.id}", node, arguments)
            with context.call_scope(node, arguments, lambda node_id: local[node_id]):
                value = get_definition(node.op).evaluate(node, arguments, context)
            context.validate_value(node, value)
            dump_writer.after(dump_token, f"@constant:{recipe.id}", node, value)
            local[node.id] = value
            context.record_value(node, value)
    return tuple(local[value] for value in selected)
