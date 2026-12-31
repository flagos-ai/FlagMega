# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Declarative decorator registry for high-level IR fusion matchers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class FusionMatcherSpec:
    """Declarative metadata for one structured / E-graph fusion matcher."""

    name: str
    pattern: str
    matcher: Callable
    root_op: str | None = None
    egraph: bool = True
    multi_output: bool = False
    order: int = 100


_MATCHERS: dict[str, FusionMatcherSpec] = {}


def register_fusion_matcher(
    *,
    name: str,
    pattern: str,
    root_op: str | None = None,
    egraph: bool = True,
    multi_output: bool = False,
    order: int = 100,
) -> Callable[[Callable], Callable]:
    """Register a fusion matcher for automatic structured and E-graph fusion discovery."""

    def _decorator(fn: Callable) -> Callable:
        existing = _MATCHERS.get(name)
        if existing is not None and existing.matcher is not fn:
            raise ValueError(f"Fusion matcher {name!r} is already registered.")
        _MATCHERS[name] = FusionMatcherSpec(
            name=name,
            pattern=pattern,
            matcher=fn,
            root_op=root_op,
            egraph=egraph,
            multi_output=multi_output,
            order=order,
        )
        return fn

    return _decorator


def registered_fusion_matchers(
    *, multi_output: bool | None = None, egraph_only: bool = False,
) -> tuple[FusionMatcherSpec, ...]:
    """Return registered fusion matchers ordered deterministically by ``(order, name)``."""
    items = [
        spec for spec in _MATCHERS.values()
        if (multi_output is None or spec.multi_output == multi_output)
        and (not egraph_only or (spec.egraph and spec.root_op is not None and not spec.multi_output))
    ]
    items.sort(key=lambda spec: (spec.order, spec.name))
    return tuple(items)


__all__ = [
    "FusionMatcherSpec",
    "register_fusion_matcher",
    "registered_fusion_matchers",
]
