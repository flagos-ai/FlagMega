# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Collect structural facts about every kernel of an executable artifact."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any

from flagmega.analyze.artifact.schema import (
    PROGRAM_EXECUTION,
    PROGRAM_INVOCATIONS,
    ArtifactFacts,
    CallFact,
    KernelFact,
    literal_assignment,
    manifest_analysis_scope,
)
from flagmega.analyze.artifact.sources import ir_literals, published_manifest, static_manifest
from flagmega.artifacts import load_artifact
from flagmega.errors import ArtifactError
from flagmega.io.artifact_paths import resolve_artifact_path


def _program_declarations(
    artifact: Path,
    records: Any,
    *,
    single_program: bool = False,
) -> tuple[dict[str, Mapping[str, Any]], Mapping[str, Any] | None]:
    invocations: dict[str, Mapping[str, Any]] = {}
    execution: Mapping[str, Any] | None = None
    for record in records if isinstance(records, (list, tuple)) else ():
        if not isinstance(record, Mapping) or not isinstance(record.get("source"), str):
            continue
        source = artifact / record["source"]
        declared = literal_assignment(source, PROGRAM_INVOCATIONS)
        for entry in declared if isinstance(declared, (list, tuple)) else ():
            if not isinstance(entry, Mapping):
                continue
            symbol = entry.get("entry_symbol", entry.get("symbol") if single_program else None)
            if isinstance(symbol, str):
                invocations[symbol] = entry
        if execution is None:
            declared_execution = literal_assignment(source, PROGRAM_EXECUTION)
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


def _single_program_events(codegen: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    """Walk the generated schedule of an entry and its device callees."""

    definitions = codegen.get("device_functions")
    schedules = {
        record["function"]: record["schedule"]
        for record in definitions if isinstance(record, Mapping)
        and isinstance(record.get("function"), str) and isinstance(record.get("schedule"), Mapping)
    } if isinstance(definitions, (list, tuple)) else {}
    events: list[Mapping[str, Any]] = []

    def visit(local_events: Any) -> None:
        for event in local_events if isinstance(local_events, (list, tuple)) else ():
            if not isinstance(event, Mapping):
                continue
            events.append(event)
            if event.get("kind") == "loop":
                visit(event.get("events"))
            elif event.get("kind") == "function_call" and isinstance(event.get("callee"), str):
                schedule = schedules.pop(event["callee"], None)
                if schedule is not None:
                    visit_schedule(schedule)

    def visit_schedule(schedule: Mapping[str, Any]) -> None:
        for key in ("consumer_events", "producer_events", "auxiliary_events"):
            visit(schedule.get(key, ()))

    visit(codegen.get("entry_events", ()))
    if isinstance(pipeline := codegen.get("pipeline_schedule"), Mapping):
        # The entry events already contain the pipeline's consumer events.
        for key in ("producer_events", "auxiliary_events"):
            visit(pipeline.get(key, ()))
    return tuple(events)


def _call_identities(module: Any) -> dict[str, tuple[str | None, str | None]]:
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
    return calls_by_node


def _single_program_records(
    scope: Mapping[str, Any],
    manifest: Mapping[str, Any],
    codegen: Mapping[str, Any],
    functions: tuple[str, ...],
    functions_by_entry: dict[str, list[str]],
) -> tuple[tuple[Mapping[str, Any], ...], tuple[str, ...]]:
    symbol = codegen.get("symbol")
    sources = codegen.get("program_sources", ())
    aliases = codegen.get("program_entry_aliases", {})
    if (
        not isinstance(symbol, str)
        or not symbol
        or not codegen.get("grid")
        or (sources and symbol not in aliases and not any(symbol in source["symbols"] for source in sources))
    ):
        raise ArtifactError("Executable artifact records no kernels to analyze.")
    events = _single_program_events(codegen)
    record = dict(codegen, entry_symbol=symbol)
    record.setdefault("calls", tuple(dict.fromkeys(
        event["call"] for event in events
        if event.get("kind") in {"tir.kernel_call", "pipeline_kernel_call"} and isinstance(event.get("call"), str)
    )))
    record.setdefault("requires_grid_wide_sync", any(
        (event.get("kind") == "barrier" and event.get("scope") in {"grid", "device"})
        or (event.get("barrier_before") and event.get("barrier_scope") in {"grid", "device"})
        for event in events
    ))
    if not functions:
        entry = str(scope.get("entry") or manifest.get("default_entry") or manifest.get("entry") or "")
        functions = (entry,) if entry else ()
        functions_by_entry[symbol] = list(functions)
    return (record,), functions


def _resolve_calls(
    raw_calls: Any,
    *,
    single_program: bool,
    calls_by_node: Mapping[str, tuple[str | None, str | None]],
    dispatches: Mapping[str, tuple[str | None, str | None]],
) -> tuple[CallFact, ...]:
    calls: list[CallFact] = []
    for name in raw_calls:
        node_id = str(name)
        callee, lowered_from = calls_by_node.get(node_id, (None, None))
        if callee is None and single_program and "::" in node_id:
            node_id = node_id.rsplit("::", 1)[-1]
            callee, lowered_from = calls_by_node.get(node_id, (None, None))
        if callee is None and "." in node_id:
            callee, lowered_from = calls_by_node.get(node_id.rsplit(".", 1)[0], (None, None))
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
    return tuple(calls)


def _assemble_facts(
    artifact: Path,
    manifest: Mapping[str, Any],
    dispatches: Mapping[str, tuple[str | None, str | None]],
    calls_by_node: Mapping[str, tuple[str | None, str | None]],
    manifest_sha256: str,
) -> ArtifactFacts:
    if manifest.get("status") != "executable":
        raise ArtifactError("Analysis requires an executable artifact, not compiler IR.")
    scope = manifest_analysis_scope(manifest)
    codegen = scope.get("codegen")
    if not isinstance(codegen, Mapping):
        raise ArtifactError("Executable artifact records no codegen descriptor to analyze.")
    records = codegen.get("kernels")
    if records is not None and not isinstance(records, (list, tuple)):
        raise ArtifactError("Executable artifact records no kernels to analyze.")
    single_program = not records

    invocations, execution = _program_declarations(
        artifact, codegen.get("program_sources"), single_program=single_program)
    declared_execution = codegen.get("program_execution")
    if isinstance(declared_execution, Mapping):
        execution = declared_execution
    functions, functions_by_entry = _function_index(execution)

    if single_program:
        records, functions = _single_program_records(
            scope, manifest, codegen, functions, functions_by_entry,
        )

    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        if not isinstance(record, Mapping):
            continue
        symbol = record.get("entry_symbol") or record.get("symbol")
        if isinstance(symbol, str) and symbol:
            grouped.setdefault(symbol, []).append(record)
    if not grouped:
        raise ArtifactError("Executable artifact records no kernels to analyze.")

    kernels: list[KernelFact] = []
    semantic_ops: dict[str, int] = {}
    for symbol in sorted(grouped):
        launches = grouped[symbol]
        declaration = invocations.get(symbol, launches[0])
        raw_calls = declaration.get("calls") or launches[0].get("calls") or ()
        calls = _resolve_calls(
            raw_calls,
            single_program=single_program,
            calls_by_node=calls_by_node,
            dispatches=dispatches,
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
            calls=calls,
            functions=tuple(functions_by_entry.get(symbol, ())),
        )
        for semantic_op in kernel.semantic_ops:
            semantic_ops[semantic_op] = semantic_ops.get(semantic_op, 0) + 1
        kernels.append(kernel)

    return ArtifactFacts(
        artifact=str(artifact),
        target=str(manifest.get("target", "")),
        entry=str(scope.get("entry") or manifest.get("default_entry") or manifest.get("entry") or ""),
        semantic_hash=str(scope.get("semantic_hash") or manifest.get("semantic_hash") or ""),
        manifest_sha256=manifest_sha256,
        codegen_backend=str(manifest.get("codegen_backend")),
        functions=functions,
        kernels=tuple(kernels),
        launches=sum(kernel.launches for kernel in kernels),
        semantic_ops=dict(sorted(semantic_ops.items())),
        program_execution_schema=(
            None if not isinstance(execution, Mapping) else str(execution.get("schema", ""))
        ),
    )


def collect_artifact_facts(
    path: str | Path, *, verify_rdata_payload: bool = True, static_only: bool = False,
) -> ArtifactFacts:
    """Describe artifact kernels. Static queries validate source bytes and parse literals only."""

    artifact = Path(path).resolve()
    if static_only:
        load = static_manifest if (artifact / "artifact.json").is_file() else published_manifest
        manifest, sources, ir, manifest_sha = load(artifact)
        dispatches, calls = ir_literals(resolve_artifact_path(artifact, ir) if ir else None)
        facts = _assemble_facts(artifact, manifest, dispatches, calls, manifest_sha)
        return replace(facts, source_paths=sources, ir_path=ir)
    manifest, module = load_artifact(artifact, verify_rdata_payload=verify_rdata_payload)
    dispatches = {
        definition.name: (
            getattr(definition.dispatch, "semantic_op", None),
            getattr(definition.dispatch, "semantic_candidate", None),
        )
        for definition in module.kernel_definitions
    }
    manifest_sha = sha256((artifact / "artifact.json").read_bytes()).hexdigest()
    return _assemble_facts(artifact, manifest, dispatches, _call_identities(module), manifest_sha)


__all__ = ["collect_artifact_facts"]
