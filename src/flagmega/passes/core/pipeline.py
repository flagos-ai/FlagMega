# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ordered extension registries for the compiler's macro-stages."""

from collections.abc import Callable

from flagmega.contracts.target import TargetPlugin
from flagmega.errors import StageError
from flagmega.ir import IRModule


class RewriteRegistry:
    """Ordered module transforms contributed by a target to one phase."""

    def __init__(self):
        self._rewrites: dict[str, Callable[[IRModule], IRModule]] = {}

    def add(self, name: str, rewrite: Callable[[IRModule], IRModule]) -> None:
        if name in self._rewrites:
            raise ValueError(f"Rewrite {name!r} is already registered.")
        self._rewrites[name] = rewrite

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._rewrites)

    def run(self, module: IRModule) -> IRModule:
        for rewrite in self._rewrites.values():
            module = rewrite(module)
        return module


class TargetHooks:
    """Session-local extensions derived from the three plugin registration methods."""

    def __init__(self, target: TargetPlugin):
        self._entries = {}
        target.register_graph_rewrites(self)
        target.register_fusion_policies(self)
        target.register_schedule_rules(self)

    def add(self, name, value):
        if name in self._entries:
            raise ValueError(f"Target extension {name!r} is already registered.")
        self._entries[name] = value

    def add_rewrites(self, phase, register):
        registry = RewriteRegistry()
        register(registry)
        self.add(phase, registry.run)
        return registry.names

    def get(self, name, default=None):
        return self._entries.get(name, default)

    def require(self, name):
        if name not in self._entries:
            raise StageError(f"The target plugin has not registered {name!r}.")
        return self._entries[name]

    def run(self, name, module, **options):
        rewrite = self.get(name)
        return module if rewrite is None else rewrite(module, **options)
