# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation dispatch with lazy, order-independent provider discovery."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from threading import RLock

from flagmega.compiler.core.evaluator.providers.fusion import evaluate_fused_op, evaluate_fusion
from flagmega.compiler.core.evaluator.providers.registry import (
    register_evaluator as register_evaluator,
)
from flagmega.compiler.core.evaluator.providers.registry import (
    register_evaluator_helper as register_evaluator_helper,
)
from flagmega.compiler.core.evaluator.providers.registry import (
    registered_evaluator_helpers,
    registered_evaluators,
    set_evaluator_bootstrap_loader,
)
from flagmega.contracts.evaluator import EvaluateProvider
from flagmega.errors import EvaluationError
from flagmega.ir.ops.core import OpDefinition, get_definition, register_evaluation_helper


class EvaluateProviderRegistry:
    def __init__(self, *, loader: Callable[[], None] | None = None):
        self._providers: dict[str, EvaluateProvider] = {}
        self._loader = loader

    def _ensure_loaded(self) -> None:
        if self._loader is not None:
            self._loader()

    def ensure_loaded(self) -> None:
        """Ensure lazy built-in evaluator providers and helpers are loaded."""
        self._ensure_loaded()

    def register(self, provider: EvaluateProvider) -> None:
        duplicate = provider.op_names.intersection(self._providers)
        if duplicate:
            raise ValueError(f"Evaluation providers already registered for {sorted(duplicate)}.")
        self._providers.update(dict.fromkeys(provider.op_names, provider))

    def _inherited_provider(self, op_name: str) -> tuple[_FunctionProvider | None, type[OpDefinition] | None]:
        try:
            definition = get_definition(op_name)
        except KeyError:
            return None, None
        for base in definition.__mro__[1:]:
            provider = self._providers.get(getattr(base, "op_name", None))
            if isinstance(provider, _FunctionProvider):
                return provider, definition
        return None, None

    def supports_op(self, op_name: str) -> bool:
        self._ensure_loaded()
        return op_name in self._providers or self._inherited_provider(op_name)[0] is not None

    def evaluate_op(self, op_name, node, arguments, context):
        self._ensure_loaded()
        provider = self._providers.get(op_name)
        if provider is not None:
            return provider.evaluate(node, arguments, context)
        inherited, definition = self._inherited_provider(op_name)
        if inherited is None:
            raise EvaluationError(f"No evaluation provider for {op_name!r}.", node_id=node.id)
        return inherited.handler(definition, node, arguments, context)

    def evaluate_bound(self, definition, node, arguments, context):
        self._ensure_loaded()
        provider = self._providers.get(definition.op_name)
        if isinstance(provider, _FunctionProvider):
            return provider.handler(definition, node, arguments, context)
        return self.evaluate_op(definition.op_name, node, arguments, context)

    evaluate_fusion = staticmethod(evaluate_fusion)
    evaluate_fused_op = staticmethod(evaluate_fused_op)


@dataclass(frozen=True)
class _FunctionProvider:
    op_name: str
    handler: Callable

    @property
    def op_names(self) -> frozenset[str]:
        return frozenset({self.op_name})

    def evaluate(self, node, arguments, context):
        return self.handler(get_definition(self.op_name), node, arguments, context)


_BUILTIN_LOCK = RLock()
_BUILTIN_MODULES_IMPORTED = False
_BUILTIN_IMPORTING = False


def _sync_registered_evaluators(registry: EvaluateProviderRegistry) -> None:
    for op_name, handler in registered_evaluators(bootstrap=False).items():
        if op_name not in registry._providers:
            registry.register(_FunctionProvider(op_name, handler))
    for helper in registered_evaluator_helpers(bootstrap=False):
        register_evaluation_helper(helper.__name__, helper)


def register_builtin_providers(registry: EvaluateProviderRegistry) -> None:
    from flagmega.compiler.core.evaluator.providers import (
        builtin,
        distributed,
        math,
        shapes,
        tensor_helpers,
        tensors,
        tir,
    )
    from flagmega.compiler.ops import iter_evaluator_modules

    for module in (builtin, distributed, math, shapes, tensors, tir, *iter_evaluator_modules()):
        for op_name, handler in getattr(module, "HANDLERS", {}).items():
            if op_name not in registry._providers:
                registry.register(_FunctionProvider(op_name, handler))
        for helper in getattr(module, "EVALUATION_HELPERS", ()):
            register_evaluation_helper(helper.__name__, helper)
    _sync_registered_evaluators(registry)
    for helper in (
        tensor_helpers.reference_torch,
        tensor_helpers.ue8m0_quantize,
        tensor_helpers.dequantize_e2m1,
        tensor_helpers.norm_stats_value,
        tensor_helpers.scaled_projection,
    ):
        register_evaluation_helper(helper.__name__, helper)


def ensure_builtin_evaluators_loaded() -> None:
    """Import all built-in evaluator modules once and sync decorated handlers lazily."""
    global _BUILTIN_MODULES_IMPORTED, _BUILTIN_IMPORTING
    with _BUILTIN_LOCK:
        if _BUILTIN_IMPORTING:
            return
        if not _BUILTIN_MODULES_IMPORTED:
            _BUILTIN_IMPORTING = True
            try:
                register_builtin_providers(default_evaluate_registry)
                _BUILTIN_MODULES_IMPORTED = True
            finally:
                _BUILTIN_IMPORTING = False
        else:
            _sync_registered_evaluators(default_evaluate_registry)


set_evaluator_bootstrap_loader(ensure_builtin_evaluators_loaded)
default_evaluate_registry = EvaluateProviderRegistry(loader=ensure_builtin_evaluators_loaded)
