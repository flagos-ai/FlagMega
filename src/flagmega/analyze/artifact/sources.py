# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Read and verify artifact manifests and static IR declarations."""

from __future__ import annotations

import ast
import json
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path

from flagmega.abi.programs.contracts import PROGRAM_SOURCE_KIND
from flagmega.analyze.artifact.schema import (
    PROGRAM_EXECUTION,
    PROGRAM_INVOCATIONS,
    literal_assignment,
    manifest_analysis_scope,
)
from flagmega.artifacts import ARTIFACT_SCHEMA, ARTIFACT_SCHEMA_V3
from flagmega.artifacts.core.manifest import parse_sections, verify_sections
from flagmega.artifacts.package.reader import read_artifact_manifest
from flagmega.errors import ArtifactError
from flagmega.io.artifact_paths import resolve_artifact_path


def ir_literals(path: Path | None) -> tuple[dict, dict]:
    """Index dispatches and calls from the generated builder syntax."""

    dispatches, calls = {}, {}
    if path is None:
        return dispatches, calls
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        keywords = {item.arg: item.value for item in node.keywords}
        name = _string_literal(keywords.get("name")) or _string_literal(keywords.get("id"))
        if not name:
            continue
        if node.func.attr == "kernel_definition" and isinstance(dispatch := keywords.get("dispatch"), ast.Call):
            attributes = {item.arg: _string_literal(item.value) for item in dispatch.keywords}
            dispatches[name] = (attributes.get("semantic_op"), attributes.get("semantic_candidate"))
        elif node.func.attr == "call" and (callee := _string_literal(keywords.get("callee"))):
            metadata = keywords.get("metadata")
            lowered = None
            if isinstance(metadata, ast.Dict):
                lowered = next((
                    _string_literal(value) for key, value in zip(metadata.keys, metadata.values, strict=True)
                    if _string_literal(key) == "lowered_from"
                ), None)
            calls[name] = (callee, lowered)
    return dispatches, calls


def _string_literal(node: ast.AST | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def static_manifest(artifact: Path) -> tuple[dict, tuple[str, ...], str | None, str]:
    manifest = read_artifact_manifest(artifact)
    if manifest.get("schema") not in {ARTIFACT_SCHEMA, ARTIFACT_SCHEMA_V3}:
        raise ArtifactError(f"Expected an artifact with schema {ARTIFACT_SCHEMA} or {ARTIFACT_SCHEMA_V3}.")
    scope = manifest_analysis_scope(manifest)
    sections = parse_sections(scope.get("sections"))
    sources = tuple(section.path for kind in ("codegen.triton-python/v1", PROGRAM_SOURCE_KIND)
                    for section in sections if section.kind == kind)
    ir = next((section.path for section in sections if section.name == "ir.python"), None)
    if ir and not resolve_artifact_path(artifact, ir).is_file():
        ir = None
    verify_sections(artifact, tuple(section for section in sections if section.path == ir or section.path in sources))
    codegen = scope.get("codegen")
    if isinstance(codegen, Mapping):
        records = codegen.get("program_sources", ())
        if isinstance(records, (list, tuple)) and any(
            not isinstance(record, Mapping) or record.get("source") not in sources for record in records
        ):
            raise ArtifactError("Program source is missing from the artifact sections.")
    return manifest, sources, ir, sha256((artifact / "artifact.json").read_bytes()).hexdigest()


def published_manifest(artifact: Path) -> tuple[dict, tuple[str, ...], str | None, str]:
    for root in (artifact, *artifact.parents):
        published = root / "published.json"
        if not published.is_file():
            continue
        document = json.loads(published.read_text(encoding="utf-8"))
        if not isinstance(document, dict) or document.get("schema") != "flagmega.optimize.published-artifacts/v1":
            raise ArtifactError(f"Invalid published artifact manifest: {published}")
        entries = document.get("entries", {})
        entry = entries.get(artifact.relative_to(root).as_posix()) if isinstance(entries, dict) else None
        if isinstance(entry, dict):
            return _published_entry(root, artifact, entry)
    raise ArtifactError(f"No artifact.json or matching published artifact entry at {artifact}.")


def _published_entry(root: Path, artifact: Path, entry: Mapping) -> tuple[dict, tuple[str, ...], str | None, str]:
    files = entry.get("files")
    manifest_sha = entry.get("artifact_sha256")
    if not isinstance(files, Mapping) or not isinstance(manifest_sha, str) or len(manifest_sha) != 64:
        raise ArtifactError("Invalid published artifact entry.")
    source, ir = None, None
    for name, expected in sorted(files.items()):
        filename = Path(name).name
        if filename != "generated_kernels.py" and not name.endswith("bufferized_tir/final.py"):
            continue
        path = resolve_artifact_path(root, name)
        try:
            relative = path.relative_to(artifact).as_posix()
        except ValueError as error:
            raise ArtifactError(f"Published artifact entry references a file outside {artifact}.") from error
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ArtifactError(f"Published artifact file does not match its digest: {path}")
        if filename == "generated_kernels.py":
            source = relative
        else:
            ir = relative
    if source is None:
        raise ArtifactError("Published artifact has no pinned generated_kernels.py.")
    invocations = literal_assignment(artifact / source, PROGRAM_INVOCATIONS)
    execution = literal_assignment(artifact / source, PROGRAM_EXECUTION)
    codegen = {
        "kernels": invocations,
        "program_execution": execution,
        "program_sources": [{"source": source}],
    }
    manifest = {
        "status": "executable",
        "target": entry.get("target"),
        "codegen_backend": "triton",
        "codegen": codegen,
        "entry": execution.get("entry", "") if isinstance(execution, Mapping) else "",
    }
    return manifest, (source,), ir, manifest_sha


__all__ = [
    "ir_literals",
    "published_manifest",
    "static_manifest",
]
