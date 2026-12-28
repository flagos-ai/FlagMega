# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Structured trace records emitted by the diagnostic dumper."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from flagmega.ir import (
    IRModule,
)


@dataclass(frozen=True)
class DumpRecord:
    category: str
    function: str
    relative_path: str
    companion_path: str
    dialect: str
    stage: str
    semantic_hash: str
    module_semantic_hash: str

    def to_data(self) -> dict[str, str]:
        return {
            "category": self.category,
            "function": self.function,
            "relative_path": self.relative_path,
            "companion_path": self.companion_path,
            "dialect": self.dialect,
            "stage": self.stage,
            "semantic_hash": self.semantic_hash,
            "module_semantic_hash": self.module_semantic_hash,
        }


@dataclass(frozen=True)
class ArtifactRecord:
    """Indexed non-IR diagnostic output (dot/cost/value/schedule/codegen)."""

    category: str
    kind: str
    producer: str
    relative_path: str
    size: int
    sha256: str
    source_semantic_hash: str | None = None

    def to_data(self) -> dict[str, object]:
        return {
            "category": self.category,
            "kind": self.kind,
            "producer": self.producer,
            "relative_path": self.relative_path,
            "size": self.size,
            "sha256": self.sha256,
            "source_semantic_hash": self.source_semantic_hash,
        }


@dataclass(frozen=True)
class FunctionDump:
    function: str
    checkpoint: Path
    text_dump: Path
    semantic_hash: str

    def to_data(self) -> dict[str, str]:
        return {
            "function": self.function,
            "checkpoint": str(self.checkpoint),
            "text_dump": str(self.text_dump),
            "semantic_hash": self.semantic_hash,
        }


@dataclass(frozen=True)
class ModuleDump:
    directory: Path
    functions: tuple[FunctionDump, ...]

    def function(self, name: str) -> FunctionDump:
        try:
            return next(item for item in self.functions if item.function == name)
        except StopIteration as error:
            raise KeyError(name) from error


@dataclass(frozen=True)
class _RenderedFunctionDump:
    owner: IRModule
    source: str
    companion: str
    suffix: str
    semantic_hash: str
