# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Resolve and verify sources and checkpoints for publication."""

from __future__ import annotations

import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import flagmega as fm
from flagmega.compiler.core.codegen.registry import default_codegen_backends
from flagmega.compiler.core.diagnostics.paths import encode_file_component
from flagmega.errors import ArtifactError
from flagmega.io.artifact_paths import resolve_artifact_path
from flagmega.optimize.core.errors import TaskError


def _parse_stage_checkpoints(items: Sequence[str]) -> list[tuple[str, Path]]:
    parsed: list[tuple[str, Path]] = []
    for raw in items:
        stage, sep, path_text = str(raw).partition("=")
        stage = stage.strip()
        path_text = path_text.strip()
        if not sep or not stage or not path_text:
            raise TaskError(
                f"invalid --stage-checkpoint {raw!r}; expected STAGE=PATH (for example "
                "unused_functions_removed=/path/to/final.py)"
            )
        path = Path(path_text).expanduser().resolve()
        if not path.is_file():
            raise TaskError(f"--stage-checkpoint {stage}: {path} does not exist")
        parsed.append((stage, path))
    return parsed


def _clean_scope(scope: Path, keep_files: set[Path], *, preserve_subdirs: set[str] | None = None) -> None:
    if not scope.is_dir():
        return
    keep_resolved = {path.resolve() for path in keep_files}
    preserve = preserve_subdirs or set()
    for root_text, dirs, files in os.walk(scope, topdown=True):
        current = Path(root_text)
        if current == scope and preserve:
            dirs[:] = [d for d in dirs if d not in preserve]
        for directory in list(dirs):
            if directory == "__pycache__":
                shutil.rmtree(current / directory, ignore_errors=True)
                dirs.remove(directory)
        for filename in files:
            candidate = current / filename
            if candidate.resolve() not in keep_resolved:
                candidate.unlink(missing_ok=True)
    for root_text, _dirs, _files in os.walk(scope, topdown=False):
        current = Path(root_text)
        if current == scope:
            continue
        if preserve and current.parent == scope and current.name in preserve:
            continue
        if not any(current.iterdir()):
            current.rmdir()


def _verify_superseded_kernels(
    entry: Any, digest: str, bundle_root: Path, kernels_path: Path, kernels_sha256: str,
) -> None:
    from flagmega.optimize.publishing.artifacts.schema import _sha256_file

    if not isinstance(entry, Mapping) or digest not in (
        entry.get("artifact_sha256"), entry.get("supersedes_artifact_sha256"),
    ):
        raise TaskError(f"--supersedes-artifact-sha256 {digest} must match the prior publication digest for this entry")

    files = entry.get("files")
    relative_path = kernels_path.relative_to(bundle_root).as_posix()
    if (
        not isinstance(files, Mapping)
        or files.get(relative_path) != kernels_sha256
        or not kernels_path.is_file()
        or _sha256_file(kernels_path) != kernels_sha256
        or (
            entry.get("artifact_sha256") != digest
            and entry.get("supersedes_kernels_sha256") != kernels_sha256
        )
    ):
        raise TaskError(
            f"--supersedes-artifact-sha256 {digest} requires verified, identical kernel source "
            f"in the prior publication at {kernels_path}"
        )


def _verified_cpp_source(artifact_dir, manifest, anchor_bucket=None):
    from flagmega.optimize.publishing.artifacts.schema import _sha256_bytes

    try:
        backend = default_codegen_backends().get(manifest["codegen_backend"])
        verified, _ = fm.load_artifact(artifact_dir, backend=backend)
        if verified != manifest or verified["status"] != "executable":
            raise ArtifactError("Expected the verified executable manifest read for publication.")
        sections = verified["sections"]
        if anchor_bucket is not None:
            bucket = next(
                (entry for entry in verified.get("buckets", ()) if entry.get("id") == anchor_bucket.get("id")),
                None,
            )
            if bucket is None:
                raise ArtifactError(f"Anchor bucket {anchor_bucket.get('id')!r} missing after verification.")
            sections = bucket.get("sections", ())
        source = next((section for section in sections if section["name"] == "codegen.source"), None)
        if source is None:
            raise ArtifactError("Verified C++ artifact does not declare a codegen.source section.")
        kernels = resolve_artifact_path(artifact_dir, source["path"]).read_bytes()
        if _sha256_bytes(kernels) != source["sha256"]:
            raise ArtifactError("C++ codegen source changed after artifact verification.")
        return kernels
    except (ArtifactError, OSError) as error:
        raise TaskError(f"{artifact_dir}: cannot publish verified C++ source: {error}") from error


def _publication_source(artifact_dir, manifest, relative_kernels, anchor_bucket=None):
    if manifest.get("codegen_backend") == "cpp":
        return _verified_cpp_source(artifact_dir, manifest, anchor_bucket=anchor_bucket)
    return _read_triton_publication_source(artifact_dir, manifest, anchor_bucket, relative_kernels)


def _read_triton_publication_source(
    artifact_dir: Path,
    manifest: Mapping[str, Any],
    anchor_bucket: Mapping[str, Any] | None,
    relative_kernels: Path,
) -> bytes:
    for candidate in (artifact_dir / relative_kernels.name, artifact_dir / relative_kernels):
        if candidate.is_file():
            return candidate.read_bytes()
    scope = anchor_bucket if anchor_bucket is not None else manifest
    codegen = scope.get("codegen") if isinstance(scope, Mapping) else None
    if isinstance(codegen, Mapping):
        resolved = _resolve_artifact_file(artifact_dir, codegen.get("source"))
        if resolved is not None:
            return resolved.read_bytes()
        records = codegen.get("program_sources")
        if isinstance(records, (list, tuple)) and records:
            chunks: list[bytes] = []
            for record in records:
                if not isinstance(record, Mapping):
                    continue
                path = _resolve_artifact_file(artifact_dir, record.get("source"))
                if path is None:
                    raise TaskError(f"{artifact_dir}: missing program source {record.get('source')!r}")
                chunks.append(path.read_bytes())
            if len(chunks) == 1:
                return chunks[0]
            if chunks:
                footer: list[bytes] = []
                if isinstance(codegen.get("kernels"), list):
                    footer.append(f"FLAGMEGA_KERNEL_PROGRAMS = {codegen['kernels']!r}\n".encode())
                if isinstance(codegen.get("program_execution"), Mapping):
                    footer.append(
                        f"FLAGMEGA_PROGRAM_EXECUTION = {dict(codegen['program_execution'])!r}\n".encode()
                    )
                if isinstance(codegen.get("function_offset_tables"), list):
                    footer.append(
                        f"FLAGMEGA_FUNCTION_OFFSET_TABLES = {codegen['function_offset_tables']!r}\n".encode()
                    )
                return b"\n".join([*chunks, *footer])
    raise TaskError(f"{artifact_dir}: missing {relative_kernels.name} or program_sources")


def _v3_anchor_bucket(manifest: Mapping[str, Any]) -> Mapping[str, Any] | None:
    if manifest.get("schema") != "flagmega.artifact/v3":
        return None
    anchor_id = manifest.get("anchor_bucket_id")
    buckets = manifest.get("buckets")
    if isinstance(buckets, (list, tuple)):
        for bucket in buckets:
            if isinstance(bucket, Mapping) and bucket.get("id") == anchor_id:
                return bucket
    return None


def _resolve_artifact_file(artifact_dir: Path, relative: Any) -> Path | None:
    if not isinstance(relative, str) or not relative:
        return None
    candidate = (artifact_dir / relative).resolve()
    return candidate if candidate.is_relative_to(artifact_dir) and candidate.is_file() else None


def _write_bufferized_scripts(
    artifact_dir: Path,
    manifest: Mapping[str, Any],
    anchor_bucket: Mapping[str, Any] | None,
    scope: Path,
    written: list[Path],
) -> None:
    from flagmega.optimize.publishing.artifacts.schema import _atomic_write_bytes

    script_src = next(
        (
            path
            for path in (
                artifact_dir / "ir" / "final.script",
                artifact_dir / "ir" / "bufferized_tir" / "final.script",
            )
            if path.is_file()
        ),
        None,
    )
    if script_src is None and anchor_bucket is not None:
        script_src = _resolve_artifact_file(artifact_dir, anchor_bucket.get("final_text"))
    if script_src is not None:
        script_dst = scope / "ir" / "bufferized_tir" / "final.script"
        _atomic_write_bytes(script_dst, script_src.read_bytes())
        written.append(script_dst)
    if anchor_bucket is None:
        return
    for bucket in manifest.get("buckets") or ():
        if not isinstance(bucket, Mapping):
            continue
        bucket_id = str(bucket.get("id") or "")
        candidate = _resolve_artifact_file(artifact_dir, bucket.get("final_text")) if bucket_id else None
        if candidate is None:
            continue
        bucket_dst = (
            scope / "ir" / "buckets" / encode_file_component(bucket_id) / "bufferized_tir" / "final.script"
        )
        _atomic_write_bytes(bucket_dst, candidate.read_bytes())
        written.append(bucket_dst)
