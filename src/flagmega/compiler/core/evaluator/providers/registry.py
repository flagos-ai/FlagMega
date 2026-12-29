# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Declarative decorator registry for reference op evaluators, helpers, and weight transforms."""

from __future__ import annotations

from collections.abc import Callable

from flagmega.ir.ops.core import register_evaluation_helper

_REGISTERED_EVALUATORS: dict[str, Callable] = {}
_REGISTERED_HELPERS: dict[str, Callable] = {}
_WEIGHT_TRANSFORMS: dict[str, Callable] = {}
_BOOTSTRAP_LOADER: Callable[[], None] | None = None


def set_evaluator_bootstrap_loader(loader: Callable[[], None]) -> None:
    """Register the lazy one-time loader that populates built-in evaluator modules."""
    global _BOOTSTRAP_LOADER
    _BOOTSTRAP_LOADER = loader


def register_weight_transform(name: str) -> Callable[[Callable], Callable]:
    """Register a weight-storage transform handler for ``tensors.repack`` recipes."""
    if not isinstance(name, str) or not name:
        raise ValueError("register_weight_transform requires a nonempty transform name.")

    def _decorator(handler: Callable) -> Callable:
        existing = _WEIGHT_TRANSFORMS.get(name)
        if existing is not None and existing is not handler:
            raise ValueError(f"Weight transform {name!r} is already registered.")
        _WEIGHT_TRANSFORMS[name] = handler
        return handler

    return _decorator


def weight_transform(name: str) -> Callable:
    """Resolve a registered weight-storage transform handler by name."""
    if name not in _WEIGHT_TRANSFORMS and _BOOTSTRAP_LOADER is not None:
        _BOOTSTRAP_LOADER()
    return _WEIGHT_TRANSFORMS[name]


def register_evaluator(*op_names: str) -> Callable[[Callable], Callable]:
    """Register a reference evaluator function for one or more IR op names."""
    if not op_names or any(not isinstance(name, str) or not name for name in op_names):
        raise ValueError("register_evaluator requires at least one nonempty op name.")

    def _decorator(handler: Callable) -> Callable:
        for op_name in op_names:
            existing = _REGISTERED_EVALUATORS.get(op_name)
            if existing is not None and existing is not handler:
                raise ValueError(f"Evaluation provider already registered for {op_name!r}.")
            _REGISTERED_EVALUATORS[op_name] = handler
        return handler

    return _decorator


def register_evaluator_helper(helper: Callable) -> Callable:
    """Register a shared reference evaluation helper function by name."""
    name = getattr(helper, "__name__", None)
    if not isinstance(name, str) or not name:
        raise ValueError("register_evaluator_helper requires a named callable.")
    _REGISTERED_HELPERS[name] = helper
    register_evaluation_helper(name, helper)
    return helper


def registered_evaluators(*, bootstrap: bool = True) -> dict[str, Callable]:
    """Return a snapshot of all evaluator handlers registered via ``@register_evaluator``."""
    if bootstrap and _BOOTSTRAP_LOADER is not None:
        _BOOTSTRAP_LOADER()
    return dict(_REGISTERED_EVALUATORS)


def registered_evaluator_helpers(*, bootstrap: bool = True) -> tuple[Callable, ...]:
    """Return all evaluation helpers registered via ``@register_evaluator_helper``."""
    if bootstrap and _BOOTSTRAP_LOADER is not None:
        _BOOTSTRAP_LOADER()
    return tuple(_REGISTERED_HELPERS.values())


__all__ = [
    "register_evaluator",
    "register_evaluator_helper",
    "register_weight_transform",
    "registered_evaluator_helpers",
    "registered_evaluators",
    "set_evaluator_bootstrap_loader",
    "weight_transform",
]
