# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Publish and verify lightweight, reviewable compiler artifacts without binary weights.

Executable builds under ``.local/optimize/artifacts/`` carry multi-gigabyte
packed weight images (``assets/*.bin``) and full manifests that do not belong in
git.  ``flagmega opt artifact publish`` exports only the human- and CI-reviewable
compiler outputs — stage Python/text IR checkpoints, the bufferized TIR
``.script`` dump, and generated Python or C++ kernels — into ``<work_dir>/artifacts/``
(or an explicit ``--output`` / ``--subdir``), removes stale ``.gitkeep`` and
``__pycache__`` clutter, and pins every exported file by sha256 in
``published.json`` against the verified executable artifact's ``artifact.json``
digest.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections.abc import Mapping, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any

import flagmega as fm
from flagmega.diagnostics.paths import encode_file_component
from flagmega.ir import companion_suffix, emit_module
from flagmega.optimize import jobs, stage_ir
from flagmega.optimize import state as state_mod
from flagmega.optimize.errors import TaskError
from flagmega.optimize.publication.source import (
    _clean_scope,
    _parse_stage_checkpoints,
    _publication_source,
    _v3_anchor_bucket,
    _verify_superseded_kernels,
    _write_bufferized_scripts,
)
from flagmega.optimize.publication.verify import _read_existing_publication
from flagmega.optimize.publication.verify import verify_published as verify_published

PUBLISHED_SCHEMA = "flagmega.optimize.published-artifacts/v1"


PUBLISHED_FILENAME = "published.json"


_PUBLISHED_KERNELS = {backend: Path("generated") / f"generated_kernels.{suffix}"
                      for backend, suffix in (("triton", "py"), ("cpp", "cpp"))}


FORBIDDEN_SUFFIXES = frozenset({
    ".bin", ".gguf", ".pt", ".pth", ".safetensors", ".pyc", ".pyo", ".so", ".cubin", ".o", ".a", ".bflt",
})


FORBIDDEN_NAMES = frozenset({".gitkeep", ".DS_Store"})


_SHA256 = re.compile(r"[0-9a-f]{64}")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _protected_output(target: Path) -> bool:
    for candidate in (target.absolute(), target.resolve()):
        parts = candidate.parts
        pairs = set(pairwise(parts))
        if ("optimize", "state") in pairs or ("optimize", "jobs") in pairs:
            return True
        if (
            candidate.name in ("task.yaml", "task.frozen.yaml", "task.frozen.sha256")
            and candidate.parent.name == "optimize"
        ):
            return True
    return False


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        temp.write_bytes(payload)
        os.replace(temp, target)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def resolve_best_artifact(state: Mapping[str, Any]) -> tuple[Path, str]:
    """Return ``(path, sha256)`` for the run's verified best executable artifact."""

    best = (state.get("measurements") or {}).get("best")
    digest = best.get("artifact_sha256") if isinstance(best, Mapping) else None
    if not isinstance(digest, str) or not digest:
        raise TaskError(
            "the run has no verified best measurement bound to an artifact digest; "
            "pass `--artifact <dir>` explicitly"
        )
    loops = ((state.get("artifacts") or {}).get("loops") or {})
    for _, record in sorted(loops.items()):
        if not isinstance(record, Mapping) or not record.get("verified"):
            continue
        if record.get("artifact_sha256") == digest and record.get("path"):
            candidate = Path(str(record["path"])).expanduser().resolve()
            if (candidate / "artifact.json").is_file():
                return candidate, digest
    raise TaskError(
        f"no recorded artifact directory on disk matches best digest {digest[:12]}; "
        "pass `--artifact <dir>` explicitly"
    )


def publish(
    work_dir: str | Path,
    *,
    artifact: str | Path | None = None,
    output: str | Path | None = None,
    subdir: str | None = None,
    stage_checkpoints: Sequence[str] = (),
    clean: bool = True,
    supersedes_artifact_sha256: str | None = None,
) -> dict[str, Any]:
    """Export lightweight compiler checkpoints from ``artifact`` into ``output``."""

    if (
        (supersedes_artifact_sha256 is not None)
        and (not isinstance(supersedes_artifact_sha256, str) or not _SHA256.fullmatch(supersedes_artifact_sha256))
    ):
        raise TaskError("--supersedes-artifact-sha256 requires 64 lowercase hexadecimal characters")

    root = Path(work_dir).expanduser().resolve()
    state = state_mod.load_state(root)
    if artifact is not None:
        artifact_dir = Path(artifact).expanduser().resolve()
    elif state is not None:
        artifact_dir, _ = resolve_best_artifact(state)
    else:
        raise TaskError("no active run state; pass `--artifact <dir>` explicitly")

    manifest_path = artifact_dir / "artifact.json"
    if not manifest_path.is_file():
        raise TaskError(f"{artifact_dir}: missing artifact.json; pass an executable artifact directory")
    try:
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)
    except (OSError, ValueError) as error:
        raise TaskError(f"{manifest_path}: unreadable artifact manifest: {error}") from error
    digest = _sha256_bytes(manifest_bytes)
    target_info = manifest.get("target")
    target_id = target_info.get("id") if isinstance(target_info, Mapping) else str(target_info or "")

    bundle_root = Path(output).expanduser().resolve() if output is not None else (root / "artifacts")
    if _protected_output(bundle_root):
        raise TaskError(
            "the output would write the run state; publish artifacts outside optimize/state and optimize/jobs"
        )

    entry_key = "."
    scope = bundle_root
    if subdir is not None:
        cleaned_sub = subdir.strip().strip("/")
        if not cleaned_sub or ".." in Path(cleaned_sub).parts:
            raise TaskError(f"invalid --subdir {subdir!r}")
        entry_key = Path(cleaned_sub).as_posix()
        scope = bundle_root / entry_key

    manifest_file = bundle_root / PUBLISHED_FILENAME
    existing_entries = _read_existing_publication(manifest_file)

    written: list[Path] = []

    # 1. Generated kernel source (no binary weights).
    anchor_bucket = _v3_anchor_bucket(manifest)
    backend = manifest.get("codegen_backend", "triton")
    relative_kernels = _PUBLISHED_KERNELS.get(backend)
    if relative_kernels is None:
        raise TaskError(f"{artifact_dir}: unsupported publication codegen backend {backend!r}")
    kernels = _publication_source(artifact_dir, manifest, relative_kernels, anchor_bucket=anchor_bucket)
    kernels_dst = scope / relative_kernels
    provenance = {}
    if supersedes_artifact_sha256 is not None:
        kernels_sha256 = _sha256_bytes(kernels)
        _verify_superseded_kernels(
            existing_entries.get(entry_key), supersedes_artifact_sha256, bundle_root, kernels_dst, kernels_sha256,
        )
        provenance = {
            "supersedes_artifact_sha256": supersedes_artifact_sha256,
            "supersedes_kernels_sha256": kernels_sha256,
        }
    _atomic_write_bytes(kernels_dst, kernels)
    written.append(kernels_dst)

    # 2. Bufferized TIR script dump.
    _write_bufferized_scripts(artifact_dir, manifest, anchor_bucket, scope, written)

    # 3. Captured stage IR checkpoints from the job table, if any.
    jobs_dir = jobs.jobs_root(root)
    _archive_published_job_evidence(jobs_dir, digest, scope, written)

    # 4. Explicit stage checkpoints (verified and re-emitted cleanly with companion .il / .script).
    for stage_name, chk_path in _parse_stage_checkpoints(stage_checkpoints):
        module = fm.load_module(chk_path, expected_stage=stage_name)
        dst_chk = scope / "ir" / encode_file_component(stage_name) / "final.py"
        dst_chk.parent.mkdir(parents=True, exist_ok=True)
        emit_module(module, dst_chk)
        dst_comp = dst_chk.with_suffix(companion_suffix(module))
        written.append(dst_chk)
        if dst_comp.is_file():
            written.append(dst_comp)

    _prune_unpublished_paths(
        clean, entry_key, existing_entries, bundle_root, stage_checkpoints, subdir, written, manifest_file, scope
    )

    rel_files = {
        path.resolve().relative_to(bundle_root.resolve()).as_posix(): _sha256_file(path)
        for path in sorted({p.resolve() for p in written})
    }
    existing_entries[entry_key] = {
        "artifact_path": str(artifact_dir),
        "artifact_sha256": digest,
        "target": target_id,
        "files": rel_files,
        **provenance,
    }
    # Prune entries whose files were removed.
    existing_entries = {
        key: val
        for key, val in sorted(existing_entries.items())
        if isinstance(val, Mapping)
        and isinstance(val.get("files"), Mapping)
        and val["files"]
        and all((bundle_root / rel).is_file() for rel in val["files"])
    }
    published_doc = {
        "schema": PUBLISHED_SCHEMA,
        "entries": existing_entries,
    }
    _atomic_write_bytes(
        manifest_file,
        (json.dumps(published_doc, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )

    if state is not None and bundle_root == (root / "artifacts").resolve():
        state_mod.apply_event(
            root,
            {
                "type": "publish_artifact",
                "entry": entry_key,
                "output": str(bundle_root),
                "artifact_path": str(artifact_dir),
                "artifact_sha256": digest,
                "files": rel_files,
            },
        )

    return {
        "output": str(bundle_root),
        "entry": entry_key,
        "artifact_path": str(artifact_dir),
        "artifact_sha256": digest,
        "target": target_id,
        "manifest": str(manifest_file),
        "files": sorted(rel_files),
        **provenance,
    }


def _archive_published_job_evidence(jobs_dir, digest, scope, written):
    if jobs_dir.is_dir():
        stage_manifest = stage_ir.find_manifest(jobs_dir, digest)
        if stage_manifest is not None:
            stage_doc = json.loads(stage_manifest.read_text(encoding="utf-8"))
            base = stage_manifest.parent
            for item in stage_doc.get("stages") or []:
                stage_name = str(item.get("stage") or "")
                if not stage_name or stage_name == "bufferized_tir":
                    continue
                chk = base / str(item.get("checkpoint") or "")
                comp = base / str(item.get("companion") or "")
                if chk.is_file():
                    dst_chk = scope / "ir" / encode_file_component(stage_name) / "final.py"
                    _atomic_write_bytes(dst_chk, chk.read_bytes())
                    written.append(dst_chk)
                if comp.is_file():
                    dst_comp = scope / "ir" / encode_file_component(stage_name) / comp.name
                    _atomic_write_bytes(dst_comp, comp.read_bytes())
                    written.append(dst_comp)


def _prune_unpublished_paths(
    clean, entry_key, existing_entries, bundle_root, stage_checkpoints, subdir, written, manifest_file, scope
):
    if clean:
        if entry_key == ".":
            preserved = {k.split("/", 1)[0] for k in existing_entries if k != "." and (bundle_root / k).is_dir()}
            if not stage_checkpoints and subdir is None:
                # Full root clean removes stale top-level files while preserving explicitly published subdirs
                # only if their files still exist; wipe unreferenced clutter (.gitkeep, __pycache__).
                pass
            _clean_scope(bundle_root, {*written, manifest_file}, preserve_subdirs=preserved)
        else:
            _clean_scope(scope, set(written))
            for clutter in (bundle_root / ".gitkeep", bundle_root / "__pycache__"):
                if clutter.is_dir():
                    shutil.rmtree(clutter, ignore_errors=True)
                elif clutter.is_file():
                    clutter.unlink(missing_ok=True)
