# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Data types and manifest-scope helpers for executable artifact analysis."""

from __future__ import annotations

import ast
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flagmega.analyze.core.model import jsonable
from flagmega.artifacts import ARTIFACT_SCHEMA_V3
from flagmega.errors import ArtifactError

PROGRAM_INVOCATIONS = "FLAGMEGA_KERNEL_PROGRAMS"
PROGRAM_EXECUTION = "FLAGMEGA_PROGRAM_EXECUTION"


@dataclass(frozen=True)
class CallFact:
    """One kernel call inside a generated program."""

    name: str
    semantic_op: str | None = None
    semantic_candidate: str | None = None
    kernel: str | None = None
    lowered_from: str | None = None

    @property
    def resolved(self) -> bool:
        return self.semantic_op is not None

    def to_data(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "semantic_op": self.semantic_op,
            "semantic_candidate": self.semantic_candidate,
            "kernel": self.kernel,
            "lowered_from": self.lowered_from,
        }


@dataclass(frozen=True)
class KernelFact:
    """One generated program: a kernel in the artifact's launch graph."""

    entry_symbol: str
    program_kind: str
    invocation_kind: str
    grid: tuple[int, ...]
    num_warps: int | None
    maxnreg: int | None
    requires_grid_wide_sync: bool
    launches: int
    calls: tuple[CallFact, ...]
    functions: tuple[str, ...]

    @property
    def resolved_calls(self) -> tuple[CallFact, ...]:
        return tuple(call for call in self.calls if call.resolved)

    @property
    def semantic_ops(self) -> tuple[str, ...]:
        return tuple(sorted({call.semantic_op for call in self.resolved_calls if call.semantic_op is not None}))

    def to_data(self) -> dict[str, Any]:
        return {
            "entry_symbol": self.entry_symbol,
            "program_kind": self.program_kind,
            "invocation_kind": self.invocation_kind,
            "grid": list(self.grid),
            "num_warps": self.num_warps,
            "maxnreg": self.maxnreg,
            "requires_grid_wide_sync": self.requires_grid_wide_sync,
            "launches": self.launches,
            "functions": list(self.functions),
            "calls": [call.to_data() for call in self.calls],
        }


@dataclass(frozen=True)
class ArtifactFacts:
    """Everything the analysis rules may know about an artifact."""

    artifact: str
    target: str
    entry: str
    semantic_hash: str
    manifest_sha256: str
    codegen_backend: str
    functions: tuple[str, ...]
    kernels: tuple[KernelFact, ...]
    launches: int
    semantic_ops: Mapping[str, int]
    program_execution_schema: str | None
    source_paths: tuple[str, ...] = ()
    ir_path: str | None = None

    def to_data(self) -> dict[str, Any]:
        return {
            "artifact": self.artifact,
            "target": self.target,
            "entry": self.entry,
            "semantic_hash": self.semantic_hash,
            "manifest_sha256": self.manifest_sha256,
            "codegen_backend": self.codegen_backend,
            "functions": list(self.functions),
            "launches": self.launches,
            "semantic_ops": jsonable(dict(sorted(self.semantic_ops.items()))),
            "program_execution_schema": self.program_execution_schema,
            "kernels": [kernel.to_data() for kernel in self.kernels],
        }


def literal_assignment(path: Path, name: str) -> Any:
    """Read a literal module-level assignment without executing the module."""

    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return None
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(target, ast.Name) and target.id == name for target in node.targets):
            continue
        try:
            return ast.literal_eval(node.value)
        except (ValueError, SyntaxError, TypeError):
            return None
    return None


def manifest_analysis_scope(manifest: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the manifest scope (anchor bucket for v3, manifest itself for v2)."""

    if manifest.get("schema") != ARTIFACT_SCHEMA_V3:
        return manifest
    anchor_id = manifest.get("anchor_bucket_id")
    buckets = manifest.get("buckets")
    if isinstance(buckets, (list, tuple)):
        for bucket in buckets:
            if isinstance(bucket, Mapping) and bucket.get("id") == anchor_id:
                return bucket
    raise ArtifactError(f"Multi-bucket artifact is missing anchor bucket {anchor_id!r}.")


def index_manifest_kernels(
    artifact_dir: Path,
) -> tuple[dict[tuple[str | None, str], list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """Map ``(bucket_id, entry_symbol)`` and ``entry_symbol`` to ordered invocation metadata."""

    manifest_path = artifact_dir / "artifact.json"
    if not manifest_path.is_file():
        return {}, {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_bucket: dict[tuple[str | None, str], list[dict[str, Any]]] = {}
    by_symbol: dict[str, list[dict[str, Any]]] = {}
    buckets = manifest.get("buckets")
    if isinstance(buckets, list):
        bucket_specs = [(b.get("id"), b.get("codegen", {}), b.get("sections", ())) for b in buckets]
    else:
        bucket_specs = [(None, manifest.get("codegen", {}), manifest.get("sections", ()))]
    for bucket_id, codegen, sections in bucket_specs:
        section_paths = {
            sec["name"]: sec["path"]
            for sec in sections
            if isinstance(sec, Mapping) and "name" in sec and "path" in sec
        }
        for spec in codegen.get("kernels", ()):
            entry_symbol = spec.get("entry_symbol") or spec.get("symbol")
            if not entry_symbol:
                continue
            item = {
                "bucket_id": bucket_id,
                "invocation_symbol": spec.get("symbol"),
                "calls": tuple(spec.get("calls", ())),
                "call_path": tuple(spec.get("call_path", ())),
                "program_source": section_paths.get(f"codegen.program.{entry_symbol}"),
            }
            by_bucket.setdefault((bucket_id, entry_symbol), []).append(item)
            by_symbol.setdefault(entry_symbol, []).append(item)
    return by_bucket, by_symbol


__all__ = [
    "PROGRAM_EXECUTION",
    "PROGRAM_INVOCATIONS",
    "ArtifactFacts",
    "CallFact",
    "KernelFact",
    "index_manifest_kernels",
    "literal_assignment",
    "manifest_analysis_scope",
]
