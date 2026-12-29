# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify serve-only artifacts via registered backend and asset plugins."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from flagmega.artifacts.core.files import verify_file_entries
from flagmega.artifacts.core.registry import (
    DEFAULT_SERVE_ASSETS,
    DEFAULT_SERVE_BACKENDS,
    ArtifactFormatRegistry,
    ServeAssetRegistry,
    ServeBackendRegistry,
)
from flagmega.artifacts.serve.manifest import SERVE_ARTIFACT_SCHEMA, ServeIRModuleProxy
from flagmega.errors import ArtifactError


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
    verify_file_entries(
        root,
        files,
        verify_payloads=verify_payloads,
        trust_verified=trust_verified,
        always_hash=always_hash,
        required_files=required_files,
    )


def verify_serve_artifact(
    artifact_dir: str | Path,
    *,
    verify_payloads: bool = True,
    trust_verified: bool = False,
    backends: ServeBackendRegistry | None = None,
    assets: ServeAssetRegistry | None = None,
) -> tuple[dict[str, Any], ServeIRModuleProxy, Any | None]:
    """Verify a flagmega.serve-artifact/v1 binary artifact and build lightweight runtime proxies."""
    backend_registry = backends if backends is not None else DEFAULT_SERVE_BACKENDS
    asset_registry = assets if assets is not None else DEFAULT_SERVE_ASSETS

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
        backend_name = str(manifest.get("codegen_backend") or "triton")
        plugin = backend_registry.get(backend_name)
        if plugin is None:
            raise ArtifactError(f"Unsupported serve artifact backend {backend_name!r}.")
        always_hash = plugin.always_hash_files(manifest)
        required_files = (*plugin.required_files(manifest), *asset_registry.collect_required_files(manifest))
        verify_serve_file_entries(
            root,
            files,
            verify_payloads=verify_payloads,
            trust_verified=trust_verified,
            always_hash=always_hash,
            required_files=required_files,
        )
        return plugin.verify_layout(root, manifest, files)
    except ArtifactError:
        raise
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
        raise ArtifactError(f"Malformed serve artifact in {root}: {error}") from error


def _load_serve_format(
    artifact: Path,
    manifest: Mapping[str, Any],
    verify_rdata_payload: bool,
    trust_verified: bool,
    expert_bank_pins: Mapping[str, object] | None,
) -> tuple[dict[str, object], Any, Any]:
    if expert_bank_pins is not None:
        raise ArtifactError("Serve-only binary artifacts do not support external expert_bank_pins.")
    return verify_serve_artifact(
        artifact,
        verify_payloads=verify_rdata_payload,
        trust_verified=trust_verified,
    )


def register_serve_format(registry: ArtifactFormatRegistry) -> None:
    registry.register(SERVE_ARTIFACT_SCHEMA, _load_serve_format)


__all__ = [
    "register_serve_format",
    "verify_serve_artifact",
    "verify_serve_file_entries",
]
