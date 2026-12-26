# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify the serving manifest, payloads, and bucket descriptors."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from flagmega.artifacts.manifest import hash_file, resolve_artifact_path
from flagmega.artifacts.serve_manifest import SERVE_ARTIFACT_SCHEMA, ServeIRModuleProxy
from flagmega.artifacts.speculative import speculative_files
from flagmega.errors import ArtifactError
from flagmega.ir.schemas.shape_bucket import ShapeBucketSpec, shape_bucket_specs


def verify_serve_file_entries(
    root: Path,
    files: Mapping[str, Any],
    *,
    verify_payloads: bool,
    trust_verified: bool,
    always_hash: frozenset[str] = frozenset(),
    required_files: Sequence[str] = (),
) -> None:
    """Verify every file record in a serve artifact manifest against disk size and SHA-256."""
    for required in required_files:
        if required not in files:
            raise ArtifactError(f"Serve artifact is missing required file {required!r}.")
    for rel_path, desc in files.items():
        if not isinstance(rel_path, str) or not rel_path:
            raise ArtifactError(f"Invalid relative file path {rel_path!r} in serve artifact manifest.")
        if not isinstance(desc, Mapping) or "nbytes" not in desc or "sha256" not in desc:
            raise ArtifactError(f"Malformed file entry {rel_path!r} in serve artifact manifest.")
        target = resolve_artifact_path(root, rel_path)
        if not target.is_file():
            raise ArtifactError(f"Missing serve artifact file {rel_path!r}.")
        expected_nbytes = int(desc["nbytes"])
        actual_nbytes = target.stat().st_size
        if actual_nbytes != expected_nbytes:
            raise ArtifactError(
                f"Size mismatch for serve artifact file {rel_path!r}: "
                f"expected {expected_nbytes} bytes, got {actual_nbytes}."
            )
        must_hash = (
            verify_payloads
            or rel_path in always_hash
            or rel_path.endswith(".so")
            or rel_path == "assets/cubins/manifest.json"
        )
        if must_hash and not trust_verified:
            expected_sha = str(desc["sha256"]).strip().lower()
            actual_sha = hash_file(target).lower()
            if actual_sha != expected_sha:
                raise ArtifactError(
                    f"SHA-256 digest mismatch for serve artifact file {rel_path!r}: "
                    f"expected {expected_sha}, got {actual_sha}."
                )

def _build_serve_buckets(
    manifest: Mapping[str, Any],
    cubin_buckets: Mapping[str, Any] | None,
) -> tuple[ServeIRModuleProxy, Any]:
    from flagmega.artifacts.reader import VerifiedBucket, VerifiedMultiBucketPackage

    specs_by_id: dict[str, ShapeBucketSpec] = {}
    if "shape_bucket" in manifest:
        for spec in shape_bucket_specs(manifest["shape_bucket"]):
            specs_by_id[spec.id] = spec
    verified_buckets = []
    anchor_module = None
    for b_data in manifest["buckets"]:
        bid = str(b_data["id"])
        b_hash = str(b_data["semantic_hash"])
        if cubin_buckets is not None and b_hash not in cubin_buckets:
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

def verify_serve_artifact(
    artifact_dir: str | Path,
    *,
    verify_payloads: bool = True,
    trust_verified: bool = False,
) -> tuple[dict[str, Any], ServeIRModuleProxy, Any | None]:
    """Verify a flagmega.serve-artifact/v1 binary artifact and build lightweight runtime proxies."""
    from flagmega.artifacts.serving.verify_cpp import _cpp_always_hash_libraries, _verify_cpp_serve_layout

    root = Path(artifact_dir).expanduser().resolve()
    manifest_path = root / "artifact.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ArtifactError(f"Cannot read serve artifact manifest {manifest_path}: {error}") from error
    if not isinstance(manifest, Mapping) or manifest.get("schema") != SERVE_ARTIFACT_SCHEMA:
        raise ArtifactError(f"Unsupported serve artifact schema in {manifest_path}.")
    if manifest.get("status") != "executable":
        raise ArtifactError("Serve artifact must have status='executable'.")

    files = manifest.get("files")
    if not isinstance(files, Mapping) or not files:
        raise ArtifactError("Serve artifact manifest is missing its verified files table.")
    try:
        backend = str(manifest.get("codegen_backend") or "triton")
        always_hash = _cpp_always_hash_libraries(manifest) if backend == "cpp" else frozenset()
        required_files = (
            ("assets/cubins/manifest.json", "assets/cubins/kernels.bin") if backend != "cpp" else ()
        )
        verify_serve_file_entries(
            root,
            files,
            verify_payloads=verify_payloads,
            trust_verified=trust_verified,
            always_hash=always_hash,
            required_files=(*required_files, *speculative_files(manifest)),
        )

        if backend == "cpp":
            return _verify_cpp_serve_layout(root, manifest, files)

        cubin_manifest = json.loads((root / "assets" / "cubins" / "manifest.json").read_text(encoding="utf-8"))
        if not cubin_manifest.get("direct_launch"):
            raise ArtifactError("Serve artifact cubin bundle must enable direct_launch.")
        if str(cubin_manifest.get("artifact_semantic_hash") or "") != str(
            manifest.get("artifact_semantic_hash") or ""
        ):
            raise ArtifactError("Serve artifact cubin manifest semantic hash does not match artifact.json.")
        if str(cubin_manifest.get("blob_sha256") or "") != str(files["assets/cubins/kernels.bin"]["sha256"]):
            raise ArtifactError("Serve artifact cubin blob SHA-256 differs between manifests.")
        cubin_buckets = cubin_manifest.get("buckets") or {}

        if "buckets" in manifest:
            anchor_module, package = _build_serve_buckets(manifest, cubin_buckets)
            return dict(manifest), anchor_module, package

        b_hash = str(manifest.get("semantic_hash") or "")
        if b_hash not in cubin_buckets:
            raise ArtifactError("Serve artifact cubin bundle does not cover the single-bucket module.")
        return dict(manifest), ServeIRModuleProxy(manifest["serve_ir"], manifest["serve_plan"]), None
    except ArtifactError:
        raise
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
        raise ArtifactError(f"Malformed serve artifact in {root}: {error}") from error
