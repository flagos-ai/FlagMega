# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Resolve remote variants, verify files and stage model downloads."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flagmega.serving.registry.hub.ref import ArtifactVariant, DownloadedArtifact, ParsedModelRef

import json
import shutil
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from flagmega.artifacts.core.manifest import parse_sections, verify_sections
from flagmega.artifacts.package.reader import load_artifact, read_artifact_manifest
from flagmega.errors import ArtifactError
from flagmega.serving.core.providers import find_provider_for_manifest
from flagmega.serving.registry.hardware.resolve import (
    HardwareProfile,
    canonicalize_hardware_id,
    normalize_token,
    select_matching_variant,
)
from flagmega.serving.registry.hub.clients import _BaseHubClient
from flagmega.serving.registry.hub.http import ProgressCallback


def _discover_explicit_variant_branch(
    client: _BaseHubClient,
    ref: ParsedModelRef,
    revision: str,
    cause: Exception,
) -> tuple[list[ArtifactVariant], dict[str, Any]]:
    from flagmega.serving.registry.hub.http import HUB_INDEX_FILENAME
    from flagmega.serving.registry.hub.ref import ArtifactVariant

    assert ref.repo_id is not None
    try:
        raw_manifest = client.read_bytes(ref.repo_id, "artifact.json", revision=revision)
        manifest = json.loads(raw_manifest.decode("utf-8"))
    except (ArtifactError, UnicodeDecodeError, ValueError) as error:
        raise ArtifactError(
            f"Branch {revision!r} in {ref.repo_id!r} has neither {HUB_INDEX_FILENAME} nor root artifact.json."
        ) from (error or cause)
    metadata = manifest.get("metadata") if isinstance(manifest.get("metadata"), Mapping) else {}
    hw = metadata.get("hardware") or metadata.get("topology")
    hw_tuple = (str(hw),) if isinstance(hw, str) and hw.strip() else ()
    if not hw_tuple:
        raise ArtifactError(
            f"Root artifact.json on {ref.repo_id}@{revision} does not record metadata.hardware; "
            f"reference the repository's {HUB_INDEX_FILENAME} branch instead."
        )
    variant = ArtifactVariant(
        id=revision,
        revision=revision,
        hardware=hw_tuple,
        target=str(manifest.get("target") or "") or None,
        tokenizer_repo=str(metadata["tokenizer_repo"]) if isinstance(metadata.get("tokenizer_repo"), str) else None,
        quantization=str(metadata["quantization"]) if isinstance(metadata.get("quantization"), str) else None,
        backend=str(manifest.get("codegen_backend") or "") or None,
    )
    return [variant], {"schema": "branch/direct"}

def verify_artifact_directory(
    artifact_dir: Path,
    *,
    expected_profile: HardwareProfile | None = None,
    strict_full_verify: bool = True,
) -> dict[str, Any]:
    """Verify a FlagMega executable artifact directory before registering or running it."""
    manifest = read_artifact_manifest(artifact_dir)
    if manifest.get("status") != "executable":
        raise ArtifactError(
            f"Artifact at {artifact_dir} has status {manifest.get('status')!r}; "
            "serving requires an executable artifact."
        )
    artifact_target = str(manifest.get("target") or "")
    if (
        expected_profile is not None
        and expected_profile.target
        and expected_profile.target != "cpu"
        and artifact_target
        and normalize_token(artifact_target) != normalize_token(expected_profile.target)
    ):
        raise ArtifactError(
            f"Downloaded artifact targets {artifact_target!r}, which does not match "
            f"hardware card model {expected_profile.hardware!r} (target {expected_profile.target!r})."
        )
    metadata = manifest.get("metadata") if isinstance(manifest.get("metadata"), Mapping) else {}
    declared_hw = metadata.get("hardware") or metadata.get("topology")
    if (
        expected_profile is not None
        and expected_profile.hardware
        and expected_profile.hardware != "cpu"
        and isinstance(declared_hw, str)
        and declared_hw.strip()
    ):
        declared_canonical = canonicalize_hardware_id(declared_hw) or normalize_token(declared_hw)
        expected_canonical = canonicalize_hardware_id(expected_profile.hardware) or normalize_token(
            expected_profile.hardware
        )
        if declared_canonical != expected_canonical:
            raise ArtifactError(
                f"Downloaded artifact was built for hardware card {declared_hw!r}, which does not match "
                f"requested/detected card model {expected_profile.hardware!r}."
            )
    provider = find_provider_for_manifest(manifest)
    if provider is not None and provider.verify_artifact is not None:
        return provider.verify_artifact(artifact_dir, verify_payloads=strict_full_verify)
    if strict_full_verify:
        verified_manifest, _ = load_artifact(artifact_dir)
        return dict(verified_manifest)
    from flagmega.artifacts.serve import SERVE_ARTIFACT_SCHEMA, verify_serve_artifact

    if manifest.get("schema") == SERVE_ARTIFACT_SCHEMA:
        verified_manifest, _, _ = verify_serve_artifact(
            artifact_dir, verify_payloads=True, trust_verified=False,
        )
        return dict(verified_manifest)
    sections = parse_sections(
        manifest.get("sections", []),
        allow_shared_programs=manifest.get("flagmega_artifact_version") == 3,
    )
    verify_sections(artifact_dir, sections)
    return dict(manifest)

def _download_files(
    client: _BaseHubClient,
    repo_id: str,
    revision: str,
    files: Sequence[str],
    destination: Path,
    *,
    prefix: str = "",
    ignore_root_files: frozenset[str] = frozenset(),
    only_filenames: frozenset[str] | None = None,
    progress: ProgressCallback | None = None,
) -> int:
    from flagmega.serving.registry.hub.http import _DOWNLOAD_WORKERS

    clean_prefix = prefix.strip("/")
    tasks: list[tuple[str, Path]] = []
    for file_path in files:
        if clean_prefix:
            if not (file_path == clean_prefix or file_path.startswith(clean_prefix + "/")):
                continue
            if file_path.startswith(clean_prefix + "/"):
                rel = file_path[len(clean_prefix) + 1:]
            else:
                rel = Path(file_path).name
        else:
            rel = file_path
        if not rel or rel.startswith("..") or ("/" not in rel and rel in ignore_root_files):
            continue
        if only_filenames is not None and Path(rel).name not in only_filenames:
            continue
        tasks.append((file_path, destination / rel))

    if len(tasks) <= 1:
        for file_path, target in tasks:
            client.download_file(repo_id, file_path, target, revision=revision, progress=progress)
        return len(tasks)

    progress_lock = threading.Lock()

    def safe_progress(status: str, digest: str | None, total: int | None, completed: int | None) -> None:
        if progress is not None:
            with progress_lock:
                progress(status, digest, total, completed)

    with ThreadPoolExecutor(max_workers=min(_DOWNLOAD_WORKERS, len(tasks))) as pool:
        futures = [
            pool.submit(
                client.download_file,
                repo_id,
                file_path,
                target,
                revision=revision,
                progress=safe_progress if progress is not None else None,
            )
            for file_path, target in tasks
        ]
        for future in futures:
            future.result()
    return len(tasks)

def _has_tokenizer_files(directory: Path | None) -> bool:
    if directory is None or not directory.is_dir():
        return False
    return (
        (directory / "tokenizer.json").is_file()
        or (directory / "tokenizer_config.json").is_file()
        or (directory / "tokenizer.model").is_file()
        or (directory / "tokenizer-compat" / "tokenizer.json").is_file()
    )

def _resolve_remote_tokenizer(
    client: _BaseHubClient,
    ref: ParsedModelRef,
    variant: ArtifactVariant,
    index_revision: str,
    artifact_dest: Path,
    tokenizer_dest: Path,
    *,
    token: str | None = None,
    progress: ProgressCallback | None = None,
) -> Path | None:
    from flagmega.serving.registry.hub.http import _TOKENIZER_FILENAMES
    from flagmega.serving.registry.hub.ref import _client_for_ref, parse_model_ref

    if _has_tokenizer_files(artifact_dest):
        return artifact_dest
    if _has_tokenizer_files(artifact_dest / "tokenizer"):
        return artifact_dest / "tokenizer"
    if variant.tokenizer_path and ref.repo_id:
        index_files = client.list_files(ref.repo_id, revision=index_revision, subpath=variant.tokenizer_path)
        count = _download_files(
            client,
            ref.repo_id,
            index_revision,
            index_files,
            tokenizer_dest,
            prefix=variant.tokenizer_path,
            only_filenames=_TOKENIZER_FILENAMES,
            progress=progress,
        )
        if count > 0 and _has_tokenizer_files(tokenizer_dest):
            return tokenizer_dest
    if variant.tokenizer_repo:
        tok_ref = parse_model_ref(variant.tokenizer_repo, hub=ref.kind)
        if tok_ref.kind == "local" and tok_ref.local_path:
            local_dir = Path(tok_ref.local_path)
            return local_dir if _has_tokenizer_files(local_dir) else None
        if tok_ref.kind in {"huggingface", "modelscope"} and tok_ref.repo_id:
            tok_client = _client_for_ref(tok_ref, token=token)
            tok_rev = tok_ref.revision or ("master" if tok_ref.kind == "modelscope" else "main")
            tok_files = tok_client.list_files(tok_ref.repo_id, revision=tok_rev)
            count = _download_files(
                tok_client,
                tok_ref.repo_id,
                tok_rev,
                tok_files,
                tokenizer_dest,
                only_filenames=_TOKENIZER_FILENAMES,
                progress=progress,
            )
            if count > 0 and _has_tokenizer_files(tokenizer_dest):
                return tokenizer_dest
    return None

def download_hub_artifact(
    ref: ParsedModelRef,
    profile: HardwareProfile,
    dest_root: Path,
    *,
    token: str | None = None,
    client: _BaseHubClient | None = None,
    progress: ProgressCallback | None = None,
    strict_full_verify: bool = True,
) -> DownloadedArtifact:
    """Resolve the matching card-model branch from flagmega-hub.json and download its root artifact."""
    from flagmega.serving.registry.hub.http import _IGNORED_BRANCH_FILES
    from flagmega.serving.registry.hub.ref import DownloadedArtifact, _client_for_ref, discover_repo_variants

    if ref.kind not in {"huggingface", "modelscope"} or not ref.repo_id:
        raise ArtifactError(f"Cannot download from non-Hub reference {ref.raw!r}.")

    hub_client = client or _client_for_ref(ref, token=token)
    index_revision = ref.revision or ("master" if ref.kind == "modelscope" else "main")
    if progress is not None:
        progress(f"resolving variants for {profile.hardware}", None, None, None)
    variants, _ = discover_repo_variants(hub_client, ref)
    chosen_map = select_matching_variant(
        [item.to_mapping() for item in variants],
        profile,
        variant_hint=ref.variant,
    )
    chosen = next(item for item in variants if item.id == chosen_map["id"])

    artifact_dest = dest_root / "artifact"
    tokenizer_dest = dest_root / "tokenizer"
    if artifact_dest.exists():
        shutil.rmtree(artifact_dest)
    artifact_dest.mkdir(parents=True, exist_ok=True)
    used_snapshot = hub_client.download_snapshot(
        ref.repo_id,
        artifact_dest,
        revision=chosen.revision,
        ignore_patterns=sorted(_IGNORED_BRANCH_FILES),
        progress=progress,
    )
    if used_snapshot:
        if not (artifact_dest / "artifact.json").is_file():
            raise ArtifactError(
                f"Variant branch {ref.repo_id}@{chosen.revision} is missing root artifact.json."
            )
    else:
        if progress is not None:
            progress(f"listing branch {chosen.revision}", None, None, None)
        branch_files = hub_client.list_files(ref.repo_id, revision=chosen.revision)
        if "artifact.json" not in branch_files:
            raise ArtifactError(
                f"Variant branch {ref.repo_id}@{chosen.revision} is missing root artifact.json."
            )
        count = _download_files(
            hub_client,
            ref.repo_id,
            chosen.revision,
            branch_files,
            artifact_dest,
            ignore_root_files=_IGNORED_BRANCH_FILES,
            progress=progress,
        )
        if count == 0:
            raise ArtifactError(f"No files downloaded from branch {ref.repo_id}@{chosen.revision}.")

    tok_dir = _resolve_remote_tokenizer(
        hub_client, ref, chosen, index_revision, artifact_dest, tokenizer_dest, token=token, progress=progress,
    )
    if progress is not None:
        progress("verifying artifact", None, None, None)
    manifest = verify_artifact_directory(
        artifact_dest, expected_profile=profile, strict_full_verify=strict_full_verify,
    )
    record_download = getattr(hub_client, "record_download", None)
    if callable(record_download):
        record_download(ref.repo_id, revision=index_revision)
    if progress is not None:
        progress("success", None, None, None)
    return DownloadedArtifact(artifact_dest, tok_dir, chosen, ref, manifest)
