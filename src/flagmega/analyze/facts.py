# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Structural facts about every kernel of an executable artifact.

The analysis subject is the artifact itself, not a graph IR checkpoint: the
launch graph's operators are its kernels.  Facts are collected from three
artifact-owned sources -- the manifest, the final IR, and the generated
program sources -- without executing generated code.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from flagmega.analyze.model import jsonable
from flagmega.artifacts import load_artifact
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


def _literal_assignment(path: Path, name: str) -> Any:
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


def _program_declarations(
    artifact: Path,
    records: Any,
) -> tuple[dict[str, Mapping[str, Any]], Mapping[str, Any] | None]:
    invocations: dict[str, Mapping[str, Any]] = {}
    execution: Mapping[str, Any] | None = None
    for record in records if isinstance(records, (list, tuple)) else ():
        if not isinstance(record, Mapping) or not isinstance(record.get("source"), str):
            continue
        source = artifact / record["source"]
        declared = _literal_assignment(source, PROGRAM_INVOCATIONS)
        for entry in declared if isinstance(declared, (list, tuple)) else ():
            if isinstance(entry, Mapping) and isinstance(entry.get("entry_symbol"), str):
                invocations[entry["entry_symbol"]] = entry
        if execution is None:
            declared_execution = _literal_assignment(source, PROGRAM_EXECUTION)
            if isinstance(declared_execution, Mapping):
                execution = declared_execution
    return invocations, execution


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _function_index(execution: Mapping[str, Any] | None) -> tuple[tuple[str, ...], dict[str, list[str]]]:
    if not isinstance(execution, Mapping):
        return (), {}
    functions: list[str] = []
    by_entry: dict[str, list[str]] = {}
    for function in execution.get("functions", ()):
        if not isinstance(function, Mapping) or not isinstance(function.get("function"), str):
            continue
        name = function["function"]
        functions.append(name)
        for step in function.get("steps", ()):
            if (
                isinstance(step, Mapping)
                and step.get("kind") == "program"
                and isinstance(step.get("symbol"), str)
            ):
                by_entry.setdefault(step["symbol"], []).append(name)
    return tuple(functions), by_entry


def collect_artifact_facts(
    path: str | Path,
    *,
    verify_rdata_payload: bool = True,
) -> ArtifactFacts:
    """Load and verify an executable artifact and describe its kernels."""

    artifact = Path(path).resolve()
    manifest, module = load_artifact(artifact, verify_rdata_payload=verify_rdata_payload)
    if manifest.get("status") != "executable":
        raise ArtifactError("Analysis requires an executable artifact, not compiler IR.")
    codegen = manifest.get("codegen")
    if not isinstance(codegen, Mapping):
        raise ArtifactError("Executable artifact records no codegen descriptor to analyze.")
    records = codegen.get("kernels")
    if not isinstance(records, (list, tuple)) or not records:
        raise ArtifactError("Executable artifact records no kernels to analyze.")

    dispatches: dict[str, tuple[str | None, str | None]] = {}
    for definition in module.kernel_definitions:
        dispatch = definition.dispatch
        dispatches[definition.name] = (
            getattr(dispatch, "semantic_op", None),
            getattr(dispatch, "semantic_candidate", None),
        )

    calls_by_node: dict[str, tuple[str | None, str | None]] = {}
    for node in module.nodes:
        if node.op != "tir.call":
            continue
        callee = node.attrs.get("callee")
        lowered_from = node.metadata.get("lowered_from")
        calls_by_node[node.id] = (
            None if callee is None else str(callee),
            None if lowered_from is None else str(lowered_from),
        )

    invocations, execution = _program_declarations(artifact, codegen.get("program_sources"))
    declared_execution = codegen.get("program_execution")
    if isinstance(declared_execution, Mapping):
        execution = declared_execution
    functions, functions_by_entry = _function_index(execution)

    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        if not isinstance(record, Mapping):
            continue
        symbol = record.get("entry_symbol") or record.get("symbol")
        if isinstance(symbol, str) and symbol:
            grouped.setdefault(symbol, []).append(record)

    kernels: list[KernelFact] = []
    semantic_ops: dict[str, int] = {}
    for symbol in sorted(grouped):
        launches = grouped[symbol]
        declaration = invocations.get(symbol, launches[0])
        raw_calls = declaration.get("calls") or launches[0].get("calls") or ()
        calls: list[CallFact] = []
        for name in raw_calls:
            callee, lowered_from = calls_by_node.get(str(name), (None, None))
            if callee is None and "." in str(name):
                # Variant-qualified call sites (for example a split recurrent
                # kernel's ``core`` program) share their base call node.
                callee, lowered_from = calls_by_node.get(str(name).rsplit(".", 1)[0], (None, None))
            semantic_op, semantic_candidate = dispatches.get(callee, (None, None)) if callee else (None, None)
            calls.append(
                CallFact(
                    name=str(name),
                    semantic_op=semantic_op,
                    semantic_candidate=semantic_candidate,
                    kernel=callee,
                    lowered_from=lowered_from,
                )
            )
        kernel = KernelFact(
            entry_symbol=symbol,
            program_kind=str(declaration.get("program_kind") or launches[0].get("program_kind") or "unknown"),
            invocation_kind=str(
                declaration.get("invocation_kind") or launches[0].get("invocation_kind") or "program"
            ),
            grid=tuple(int(value) for value in (declaration.get("grid") or launches[0].get("grid") or ())),
            num_warps=_optional_int(declaration.get("num_warps", launches[0].get("num_warps"))),
            maxnreg=_optional_int(declaration.get("maxnreg", launches[0].get("maxnreg"))),
            requires_grid_wide_sync=bool(
                declaration.get("requires_grid_wide_sync", launches[0].get("requires_grid_wide_sync", False))
            ),
            launches=len(launches),
            calls=tuple(calls),
            functions=tuple(functions_by_entry.get(symbol, ())),
        )
        for semantic_op in kernel.semantic_ops:
            semantic_ops[semantic_op] = semantic_ops.get(semantic_op, 0) + 1
        kernels.append(kernel)

    return ArtifactFacts(
        artifact=str(artifact),
        target=str(manifest.get("target", "")),
        entry=str(manifest.get("entry", "")),
        semantic_hash=str(manifest.get("semantic_hash", "")),
        manifest_sha256=sha256((artifact / "artifact.json").read_bytes()).hexdigest(),
        codegen_backend=str(manifest.get("codegen_backend", "triton")),
        functions=functions,
        kernels=tuple(kernels),
        launches=sum(kernel.launches for kernel in kernels),
        semantic_ops=dict(sorted(semantic_ops.items())),
        program_execution_schema=(
            None if not isinstance(execution, Mapping) else str(execution.get("schema", ""))
        ),
    )
