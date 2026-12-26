# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Registration interfaces for compiler extensions."""

from collections.abc import Callable
from typing import Any, Protocol

from flagmega.ir.core.model import IRModule


class GraphRewriteRegistry(Protocol):
    def add(self, name: str, rewrite: Callable[[IRModule], IRModule]) -> None: ...


class TargetExtensionRegistry(Protocol):
    def add(self, name: str, value: object) -> None: ...
    def add_rewrites(
        self, phase: str, register: Callable[[GraphRewriteRegistry], None],
    ) -> tuple[str, ...]: ...


class StageRegistryProtocol(Protocol):
    def register(self, stage: Any) -> None: ...
    def get(self, name: str) -> Any: ...
    def names(self) -> tuple[str, ...]: ...
