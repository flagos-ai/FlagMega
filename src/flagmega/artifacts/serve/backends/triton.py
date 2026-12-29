# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton direct-launch cubin serve-bundle backend plugin."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from flagmega.artifacts.core.registry import ServeBackendPlugin, ServeBackendRegistry
from flagmega.artifacts.serve.manifest import ServeIRModuleProxy
from flagmega.artifacts.serve.staging import build_serve_buckets, record_copied_asset
from flagmega.errors import ArtifactError

_CUBIN_MANIFEST_REL = "assets/cubins/manifest.json"
_CUBIN_BLOB_REL = "assets/cubins/kernels.bin"


def _copy_triton_assets(
    src_root: Path,
    dst_root: Path,
    manifest: Mapping[str, Any],
    files: dict[str, dict[str, Any]],
    *,
    multi_bucket_package: Any | None = None,
    skip_primary_library: bool = False,
) -> dict[str, dict[str, Any]]:
    cubins_dir = src_root / "assets" / "cubins"
    cubin_manifest_path = cubins_dir / "manifest.json"
    cubin_blob_path = cubins_dir / "kernels.bin"
    if not cubin_manifest_path.is_file() or not cubin_blob_path.is_file():
        raise ArtifactError(
            "Minimal serve artifact requires precompiled cubins (assets/cubins/manifest.json and kernels.bin). "
            "Run `flagmega artifact precompile-cubins` first."
        )
    cubin_manifest = json.loads(cubin_manifest_path.read_text(encoding="utf-8"))
    if not cubin_manifest.get("direct_launch"):
        raise ArtifactError(
            "Precompiled cubin manifest does not have direct_launch=true; re-run `flagmega artifact precompile-cubins`."
        )
    record_copied_asset(src_root, dst_root, files, _CUBIN_MANIFEST_REL)
    record_copied_asset(src_root, dst_root, files, _CUBIN_BLOB_REL, cubin_manifest.get("blob_sha256"))
    return files


def _triton_always_hash(manifest: Mapping[str, Any]) -> frozenset[str]:
    return frozenset({_CUBIN_MANIFEST_REL})


def _triton_required_files(manifest: Mapping[str, Any]) -> tuple[str, ...]:
    return (_CUBIN_MANIFEST_REL, _CUBIN_BLOB_REL)


def _verify_triton_layout(
    root: Path,
    manifest: Mapping[str, Any],
    files: Mapping[str, Any],
) -> tuple[dict[str, Any], ServeIRModuleProxy, Any | None]:
    cubin_manifest = json.loads((root / _CUBIN_MANIFEST_REL).read_text(encoding="utf-8"))
    if not cubin_manifest.get("direct_launch"):
        raise ArtifactError("Serve artifact cubin bundle must enable direct_launch.")
    if str(cubin_manifest.get("artifact_semantic_hash") or "") != str(manifest.get("artifact_semantic_hash") or ""):
        raise ArtifactError("Serve artifact cubin manifest semantic hash does not match artifact.json.")
    if str(cubin_manifest.get("blob_sha256") or "") != str(files[_CUBIN_BLOB_REL]["sha256"]):
        raise ArtifactError("Serve artifact cubin blob SHA-256 differs between manifests.")
    cubin_buckets = cubin_manifest.get("buckets") or {}

    if "buckets" in manifest:
        anchor_module, package = build_serve_buckets(manifest, cubin_buckets)
        return dict(manifest), anchor_module, package

    b_hash = str(manifest.get("semantic_hash") or "")
    if b_hash not in cubin_buckets:
        raise ArtifactError("Serve artifact cubin bundle does not cover the single-bucket module.")
    return dict(manifest), ServeIRModuleProxy(manifest["serve_ir"], manifest["serve_plan"]), None


TRITON_SERVE_BACKEND_PLUGIN = ServeBackendPlugin(
    backend="triton",
    copy_binary_assets=_copy_triton_assets,
    always_hash_files=_triton_always_hash,
    required_files=_triton_required_files,
    verify_layout=_verify_triton_layout,
)


def register_triton_serve_backend(registry: ServeBackendRegistry) -> None:
    registry.register(TRITON_SERVE_BACKEND_PLUGIN)


__all__ = [
    "TRITON_SERVE_BACKEND_PLUGIN",
    "register_triton_serve_backend",
]
