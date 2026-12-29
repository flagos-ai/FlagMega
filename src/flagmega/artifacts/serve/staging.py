# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared staging, atomic replacement, and bucket-proxy helpers for serve bundles."""

from __future__ import annotations

import os
import secrets
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from flagmega.artifacts.core.files import link_or_copy, paths_overlap
from flagmega.artifacts.core.manifest import hash_file, resolve_artifact_path
from flagmega.artifacts.core.types import VerifiedBucket, VerifiedMultiBucketPackage
from flagmega.artifacts.serve.manifest import ServeIRModuleProxy
from flagmega.errors import ArtifactError
from flagmega.ir.schemas.shape_bucket import ShapeBucketSpec, shape_bucket_specs


def assert_disjoint_paths(dst_root: Path, sources: Sequence[Path]) -> None:
    """Reject equal or nested output/input paths before touching any files."""
    for src in sources:
        resolved = src.expanduser().resolve()
        if paths_overlap(dst_root, resolved):
            raise ArtifactError(
                f"Serve artifact output directory {dst_root} must not overlap input directory {resolved}."
            )


def replace_directory_atomically(stage_dir: Path, dst_root: Path) -> None:
    """Commit a verified staging directory into ``dst_root``, restoring any prior path on failure."""
    if not dst_root.exists() and not dst_root.is_symlink():
        os.replace(stage_dir, dst_root)
        return
    backup_dir = dst_root.parent / f".{dst_root.name}.backup-{os.getpid()}-{secrets.token_hex(4)}"
    os.replace(dst_root, backup_dir)
    try:
        os.replace(stage_dir, dst_root)
    except Exception:
        if (backup_dir.exists() or backup_dir.is_symlink()) and not dst_root.exists() and not dst_root.is_symlink():
            os.replace(backup_dir, dst_root)
        raise
    if backup_dir.is_dir() and not backup_dir.is_symlink():
        shutil.rmtree(backup_dir, ignore_errors=True)
    elif backup_dir.exists() or backup_dir.is_symlink():
        backup_dir.unlink(missing_ok=True)


def record_copied_asset(
    src_root: Path,
    dst_root: Path,
    files: dict[str, dict[str, Any]],
    rel_path: str,
    known_sha256: str | None = None,
) -> None:
    src = resolve_artifact_path(src_root, rel_path)
    if not src.is_file():
        raise ArtifactError(f"Missing required binary asset {rel_path!r} in {src_root}.")
    dst = resolve_artifact_path(dst_root, rel_path)
    link_or_copy(src, dst)
    nbytes = dst.stat().st_size
    sha = known_sha256 if isinstance(known_sha256, str) and len(known_sha256) == 64 else hash_file(dst)
    files[rel_path] = {"nbytes": nbytes, "sha256": sha}


def build_serve_buckets(
    manifest: Mapping[str, Any],
    covered_hashes: Mapping[str, Any] | None,
) -> tuple[ServeIRModuleProxy, VerifiedMultiBucketPackage]:
    specs_by_id: dict[str, ShapeBucketSpec] = {}
    if "shape_bucket" in manifest:
        for spec in shape_bucket_specs(manifest["shape_bucket"]):
            specs_by_id[spec.id] = spec
    verified_buckets = []
    anchor_module = None
    for b_data in manifest["buckets"]:
        bid = str(b_data["id"])
        b_hash = str(b_data["semantic_hash"])
        if covered_hashes is not None and b_hash not in covered_hashes:
            raise ArtifactError(f"Serve artifact cubin bundle does not cover bucket {bid!r}.")
        ir_proxy = ServeIRModuleProxy(b_data["serve_ir"], b_data["serve_plan"])
        spec = specs_by_id.get(bid)
        if spec is None:
            ranges = {str(k): (int(v[0]), int(v[1])) for k, v in b_data["ranges"].items()}
            spec = ShapeBucketSpec(
                id=bid,
                index=int(b_data["index"]),
                ranges=ranges,
                fix_var_map={str(k): int(v) for k, v in b_data.get("fix_var_map", {}).items()},
                execution_mode=b_data["execution_mode"],
                role=b_data.get("role"),
            )
        verified_buckets.append(VerifiedBucket(spec=spec, manifest=dict(b_data), module=ir_proxy, package=None))
        if bid == manifest.get("anchor_bucket_id"):
            anchor_module = ir_proxy
    if anchor_module is None or not verified_buckets:
        raise ArtifactError("Serve artifact has no valid anchor bucket.")
    return anchor_module, VerifiedMultiBucketPackage(abi=manifest["multi_bucket_abi"], buckets=tuple(verified_buckets))


__all__ = [
    "assert_disjoint_paths",
    "build_serve_buckets",
    "record_copied_asset",
    "replace_directory_atomically",
]
