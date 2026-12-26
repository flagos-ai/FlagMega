# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stage and verify exported GGML provider bundles."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from flagmega.artifacts.serve_package import ServeExportResult
from flagmega.errors import ArtifactError
from flagmega.io.file_integrity import hash_file, write_json_atomic


def normalize_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")


def _parse_positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise ArtifactError(f"Hexagon serve artifact {label} must be a positive integer, got {value!r}.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise ArtifactError(f"Hexagon serve artifact {label} must be a positive integer, got {value!r}.") from error
    if parsed <= 0:
        raise ArtifactError(f"Hexagon serve artifact {label} must be a positive integer, got {parsed}.")
    return parsed

def _parse_quantization_label(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise ArtifactError(f"Hexagon serve artifact {label} must be a non-empty string, got {value!r}.")
    cleaned = value.strip()
    if not cleaned:
        raise ArtifactError(f"Hexagon serve artifact {label} must be a non-empty string, got {value!r}.")
    if not normalize_token(cleaned):
        raise ArtifactError(
            f"Hexagon serve artifact {label} must contain an alphanumeric token, got {value!r}."
        )
    return cleaned

def _resolve_quantization(rel_meta: Mapping[str, Any], quantization: Any) -> str:
    raw_declared = rel_meta.get("quantization")
    declared_quant = (
        _parse_quantization_label(raw_declared, "release.json quantization")
        if raw_declared is not None
        else None
    )
    requested_quant = (
        _parse_quantization_label(quantization, "quantization")
        if quantization is not None
        else None
    )
    if (
        requested_quant is not None
        and declared_quant is not None
        and normalize_token(requested_quant) != normalize_token(declared_quant)
    ):
        raise ArtifactError(
            f"Requested quantization {requested_quant!r} disagrees with release.json quantization {declared_quant!r}."
        )
    if declared_quant is not None:
        return declared_quant
    if requested_quant is not None:
        return requested_quant
    return "q4_k_m"

def _copy_or_link(src: Path, dst: Path, *, hardlink: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if hardlink:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)

def _paths_overlap(first: Path, second: Path) -> bool:
    return first == second or first.is_relative_to(second) or second.is_relative_to(first)

def _collect_exported_files(
    dst: Path,
    resolved_gguf: Path | None,
    gguf_meta: Mapping[str, Any],
    gguf_sha256: str | None,
    *,
    verify: bool = True,
) -> dict[str, dict[str, Any]]:
    from flagmega.artifacts.serving.ggml_manifest import _IGNORED_EXPORT_FILES

    files: dict[str, dict[str, Any]] = {}
    for item in sorted(p for p in dst.rglob("*") if p.is_file()):
        rel = item.relative_to(dst).as_posix()
        if rel in _IGNORED_EXPORT_FILES:
            continue
        size = item.stat().st_size
        if resolved_gguf is not None and rel == gguf_meta.get("path"):
            expected_sha = (
                gguf_sha256.strip().lower()
                if gguf_sha256
                else (str(gguf_meta["sha256"]).strip().lower() if gguf_meta.get("sha256") else None)
            )
            if verify:
                actual_sha = hash_file(item).lower()
                if expected_sha and actual_sha != expected_sha:
                    raise ArtifactError(
                        f"SHA-256 digest mismatch for {rel!r}: expected {expected_sha}, got {actual_sha}."
                    )
                digest = actual_sha
            else:
                digest = expected_sha or hash_file(item).lower()
        else:
            digest = hash_file(item).lower()
        files[rel] = {"nbytes": size, "sha256": digest}
    return files

def _replace_directory_atomic(staging: Path, dst: Path) -> None:
    backup: Path | None = None
    if dst.exists():
        backup = dst.parent / f".{dst.name}.backup-{uuid.uuid4().hex[:12]}"
        dst.rename(backup)
    try:
        staging.rename(dst)
    except BaseException:
        if backup is not None and backup.exists() and not dst.exists():
            backup.rename(dst)
        raise
    if backup is not None and backup.exists():
        shutil.rmtree(backup, ignore_errors=True)

def _load_release_metadata(src: Path) -> dict[str, Any]:
    release_json = src / "release.json"
    if not release_json.is_file():
        raise ArtifactError(f"Expected release.json inside unpacked Hexagon runtime directory {src}.")
    try:
        rel_meta = json.loads(release_json.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise ArtifactError(f"Invalid JSON in {release_json}: {error}") from error
    if not isinstance(rel_meta, dict):
        raise ArtifactError(f"Expected a JSON object in {release_json}.")
    for required_key in ("library", "subparts"):
        if required_key not in rel_meta:
            raise ArtifactError(f"Missing required field {required_key!r} in {release_json}.")
    return rel_meta

def _stage_runtime_bundle(
    src: Path,
    staging: Path,
    rel_meta: Mapping[str, Any],
    resolved_gguf: Path | None,
    *,
    hardlink_gguf: bool,
) -> dict[str, Any]:
    assets_dir = staging / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    for folder in ("bin", "npu", "parts", "licenses"):
        src_folder = src / folder
        if src_folder.is_dir():
            shutil.copytree(src_folder, assets_dir / folder)
    for root_file in ("flagmega-test.cer", "enable-npu.ps1", "run.ps1"):
        candidate = src / root_file
        if candidate.is_file():
            shutil.copy2(candidate, assets_dir / root_file)

    gguf_meta = dict(rel_meta.get("gguf") or {})
    if resolved_gguf is not None:
        rel_gguf = f"assets/model/{resolved_gguf.name}"
        _copy_or_link(resolved_gguf, staging / rel_gguf, hardlink=hardlink_gguf)
        gguf_meta["path"] = rel_gguf
        gguf_meta["file"] = resolved_gguf.name
        gguf_meta["bytes"] = resolved_gguf.stat().st_size

    # Keep a standalone release.json alongside assets/run.ps1 so users without `flagmega` can still run it.
    if (assets_dir / "run.ps1").is_file():
        standalone_rel = dict(rel_meta)
        standalone_gguf = dict(gguf_meta)
        if resolved_gguf is not None:
            standalone_gguf["file"] = f"model/{resolved_gguf.name}"
        standalone_rel["gguf"] = standalone_gguf
        write_json_atomic(assets_dir / "release.json", standalone_rel)
    return gguf_meta

def export_hexagon_ggml_artifact(
    source_runtime_dir: str | Path,
    output_dir: str | Path,
    *,
    hardware: str,
    quantization: str | None = None,
    gguf_path: str | Path | None = None,
    gguf_sha256: str | None = None,
    target: str = "hexagon-v81",
    model_family: str | None = None,
    parameter_size: str | None = None,
    extra_args: Sequence[str] | None = None,
    hardlink_gguf: bool = True,
    verify: bool = True,
) -> ServeExportResult:
    """Assemble a verified ``flagmega.hexagon-ggml-serve/v1`` directory from an unpacked Hexagon runtime bundle."""
    from flagmega.artifacts.serving.ggml_manifest import (
        HEXAGON_GGML_BACKEND,
        HEXAGON_GGML_SERVE_SCHEMA,
        _canonical_files_digest,
        _resolve_parts_context,
        _verify_runtime_entries,
        verify_hexagon_ggml_artifact,
    )

    src = Path(source_runtime_dir).expanduser().resolve()
    dst = Path(output_dir).expanduser().resolve()
    if not src.is_dir():
        raise ArtifactError(f"Source Hexagon runtime directory does not exist: {src}")
    if _paths_overlap(src, dst):
        raise ArtifactError(f"Output directory {dst} must not overlap source Hexagon runtime directory {src}.")
    if dst.exists() and not dst.is_dir():
        raise ArtifactError(f"Output path {dst} exists and is not a directory.")

    rel_meta = _load_release_metadata(src)
    resolved_quant = _resolve_quantization(rel_meta, quantization)
    subparts = _parse_positive_int(rel_meta["subparts"], "release.json subparts")
    parts_context = _resolve_parts_context(src / "parts", subparts)
    if rel_meta.get("context") is not None:
        declared_context = _parse_positive_int(rel_meta["context"], "release.json context")
        if declared_context != parts_context:
            raise ArtifactError(
                f"release.json context ({declared_context}) disagrees with compiled part manifest capacity "
                f"({parts_context})."
            )
    rel_meta = {**rel_meta, "context": parts_context}
    resolved_gguf: Path | None = None
    if gguf_path is not None:
        resolved_gguf = Path(gguf_path).expanduser().resolve()
        if not resolved_gguf.is_file():
            raise ArtifactError(f"GGUF model file not found: {resolved_gguf}")
        if resolved_gguf.is_relative_to(dst):
            raise ArtifactError(f"Output directory {dst} must not contain source GGUF file {resolved_gguf}.")
    elif gguf_sha256:
        raise ArtifactError("--gguf-sha256 requires --gguf.")

    dst.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{dst.name}.staging-", dir=dst.parent))
    try:
        gguf_meta = _stage_runtime_bundle(src, staging, rel_meta, resolved_gguf, hardlink_gguf=hardlink_gguf)
        files = _collect_exported_files(staging, resolved_gguf, gguf_meta, gguf_sha256, verify=verify)
        if resolved_gguf is not None and gguf_meta.get("path") in files:
            gguf_meta["sha256"] = files[gguf_meta["path"]]["sha256"]

        cert_rel = "assets/flagmega-test.cer" if (staging / "assets" / "flagmega-test.cer").is_file() else None
        enable_rel = "assets/enable-npu.ps1" if (staging / "assets" / "enable-npu.ps1").is_file() else None
        library_name = str(rel_meta["library"])
        resolved_family = model_family or (
            str(rel_meta["model_family"]) if rel_meta.get("model_family") else None
        )
        resolved_params = parameter_size or (
            str(rel_meta["parameter_size"]) if rel_meta.get("parameter_size") else None
        )
        metadata: dict[str, Any] = {
            "hardware": hardware,
            "quantization": resolved_quant,
            "model": str(rel_meta.get("model") or ""),
            "versions": dict(rel_meta.get("versions") or {}),
        }
        if resolved_family:
            metadata["model_family"] = resolved_family
        if resolved_params:
            metadata["parameter_size"] = resolved_params
        manifest: dict[str, Any] = {
            "schema": HEXAGON_GGML_SERVE_SCHEMA,
            "status": "executable",
            "target": target,
            "codegen_backend": HEXAGON_GGML_BACKEND,
            "artifact_semantic_hash": _canonical_files_digest(files),
            "metadata": metadata,
            "runtime": {
                "server_binary": "assets/bin/llama-server.exe",
                "library": f"assets/npu/{library_name}",
                "catalog": "assets/npu/flagmega.cat",
                "certificate": cert_rel,
                "enable_script": enable_rel,
                "parts_dir": "assets/parts",
                "subparts": int(rel_meta["subparts"]),
                "context": int(rel_meta["context"]),
                "threads": 12,
                "batch_size": 1024,
                "ubatch_size": 1024,
                "cpu_tensors": list(rel_meta.get("cpu_tensors") or ()),
                "extra_args": list(extra_args) if extra_args is not None else ["-lzm", "on"],
                "gguf": gguf_meta,
            },
            "files": files,
        }
        write_json_atomic(staging / "artifact.json", manifest)
        if verify:
            verify_hexagon_ggml_artifact(staging, verify_payloads=True, trust_verified=False)
        else:
            _verify_runtime_entries(staging, manifest["runtime"], files, expected_target=target)
        _replace_directory_atomic(staging, dst)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise

    manifest_path = dst / "artifact.json"
    total_bytes = sum(int(entry["nbytes"]) for entry in files.values()) + manifest_path.stat().st_size
    rdata_bytes = int(gguf_meta.get("bytes") or 0)
    return ServeExportResult(
        source_dir=src,
        output_dir=dst,
        file_count=len(files) + 1,
        total_bytes=total_bytes,
        manifest_bytes=manifest_path.stat().st_size,
        rdata_bytes=rdata_bytes,
        artifact_schema=HEXAGON_GGML_SERVE_SCHEMA,
    )
