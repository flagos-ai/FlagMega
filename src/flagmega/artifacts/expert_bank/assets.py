# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Snapshot and verify external expert bank images."""

from __future__ import annotations

import hashlib
import tempfile
from collections.abc import Mapping
from pathlib import Path

from flagmega.abi.package.readonly_contract import (
    EXPERT_BANK_FILES,
    EXPERT_IMAGE_ROOTS,
    RANKED_EXPERT_PACK_SCHEMA,
)
from flagmega.artifacts.core.json_utils import canonical_json
from flagmega.artifacts.core.manifest import hash_file, record_section, resolve_artifact_path
from flagmega.artifacts.expert_bank.schema import _read_expert_pack, verify_expert_pack_pins
from flagmega.artifacts.expert_bank.validation import validate_expert_bank_tables
from flagmega.errors import ArtifactError
from flagmega.io.file_integrity import clone_file
from flagmega.ir.bufferization.memory_pool import EXPERT_BANK_SCHEMA, IQ3S_GRID_SHA256


def _bank_asset_records(bank, manifest):
    directory = f"assets/expert-bank/{bank.manifest_sha256}"
    records = {}
    for name, root in bank.roots.items():
        record = {**root.to_data(), "nbytes": root.nbytes}
        file = EXPERT_BANK_FILES.get(name)
        if file is not None:
            asset = (
                dict(bytes=root.nbytes, sha256=IQ3S_GRID_SHA256)
                if name == "iq3s_grid"
                else manifest["files"][file]
            )
            record.update(path=f"{directory}/{file}", file_nbytes=asset["bytes"], sha256=asset["sha256"])
        records[name] = record
    return dict(schema=EXPERT_BANK_SCHEMA, packing_manifest=f"{directory}/manifest.json", roots=records)


def _bank_sections(artifact, bank, descriptor, packing_schema):
    manifest = resolve_artifact_path(artifact, descriptor["packing_manifest"])
    sections = [
        record_section(
            artifact,
            manifest,
            name="expert_bank.manifest",
            kind=packing_schema,
            known_sha256=bank.manifest_sha256 if bank.nvfp4 is None else hash_file(manifest),
            known_nbytes=manifest.stat().st_size,
        )
    ]
    for name, root in descriptor["roots"].items():
        if "path" in root:
            sections.append(
                record_section(
                    artifact,
                    resolve_artifact_path(artifact, root["path"]),
                    name=f"expert_bank.{name}",
                    kind=f"expert_bank.{root['provenance']}/v1",
                    known_sha256=root["sha256"],
                    known_nbytes=root["file_nbytes"],
                )
            )
    return sections


def _verified_bank_tables(paths, descriptor, manifest):
    payloads = {}
    names = ("layer_desc", "expert_offsets")
    if "iq3s_grid" in paths:
        names += ("iq3s_grid",)
    for name in names:
        data = paths[name].read_bytes()
        record = descriptor["roots"][name]
        if len(data) != record["file_nbytes"] or hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise ArtifactError(f"C3_ASSET_HASH: expert bank {name!r} size or hash differs from its manifest.")
        payloads[name] = data
    validate_expert_bank_tables(manifest, payloads["layer_desc"], payloads["expert_offsets"])
    return payloads


def read_expert_bank_assets(artifact, descriptor, bank):
    """Resolve relocatable paths and read a verified, immutable table snapshot."""
    paths, payloads, _ = _read_bound_expert_bank(artifact, descriptor, bank)
    return paths, payloads


def _read_bound_expert_bank(artifact, descriptor, bank, *, pins=None):
    if not isinstance(descriptor, Mapping) or descriptor.get("schema") != EXPERT_BANK_SCHEMA:
        raise ArtifactError("Executable expert bank requires its artifact storage manifest.")
    manifest_path = resolve_artifact_path(artifact, str(descriptor.get("packing_manifest", "")))
    packed_bank, manifest = _read_expert_pack(manifest_path)
    if packed_bank != bank:
        raise ArtifactError("C3_ASSET_HASH: packing manifest differs from the compiled expert bank binding.")
    if pins is not None:
        verify_expert_pack_pins(manifest, bank.manifest_sha256, pins)
    if canonical_json(descriptor) != canonical_json(_bank_asset_records(bank, manifest)):
        raise ArtifactError("Expert bank artifact roots differ from the packed image and IR binding.")
    paths = {
        name: resolve_artifact_path(artifact, record["path"])
        for name, record in descriptor["roots"].items()
        if "path" in record
    }
    try:
        payloads = _verified_bank_tables(paths, descriptor, manifest)
    except OSError as error:
        raise ArtifactError(f"Cannot read expert bank tables: {error}") from error
    return paths, payloads, manifest["schema"]


def verify_expert_bank_assets(artifact, descriptor, bank, sections, *, verify_images, pins=None):
    paths, _, schema = _read_bound_expert_bank(artifact, descriptor, bank, pins=pins)
    expected_sections = {section.name: section for section in _bank_sections(artifact, bank, descriptor, schema)}
    if expected_sections != {name: section for name, section in sections.items() if name.startswith("expert_bank.")}:
        raise ArtifactError("Expert bank sections differ from the typed artifact roots.")
    if verify_images:
        _verify_bank_images(paths, descriptor)


def _verify_bank_images(paths, descriptor):
    for name in EXPERT_IMAGE_ROOTS:
        path = paths[name]
        root = descriptor["roots"][name]
        try:
            matches = path.stat().st_size == root["file_nbytes"] and hash_file(path) == root["sha256"]
        except OSError as error:
            raise ArtifactError(f"C3_ASSET_HASH: cannot read expert bank image {name!r}.") from error
        if not matches:
            raise ArtifactError(f"C3_ASSET_HASH: expert bank image {name!r} size or hash differs from its manifest.")


def snapshot_expert_bank(artifact, bank, manifest_path, grid_path, *, require_reflink, pins=None):
    """Publish the verified bank roots as one immutable, relative generation."""
    if manifest_path is None or grid_path is None:
        raise ArtifactError("Expert bank publication requires the D1a packing manifest and IQ3_S grid.")
    manifest_path = Path(manifest_path).resolve()
    packed_bank, manifest = _read_expert_pack(manifest_path)
    if packed_bank != bank:
        raise ArtifactError("C3_ASSET_HASH: packing manifest differs from the compiled placement binding.")
    schema = manifest["schema"]
    if schema == RANKED_EXPERT_PACK_SCHEMA:
        verify_expert_pack_pins(manifest, bank.manifest_sha256, pins)
    elif pins is not None:
        raise ArtifactError("C3_PLACEMENT_BINDING: ranked run pins require an explicit placement.")
    descriptor = _bank_asset_records(bank, manifest)
    directory = (Path(artifact) / descriptor["packing_manifest"]).parent
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".snapshot-", dir=directory.parent) as temporary:
        staging = Path(temporary) / "bank"
        staging.mkdir()
        paths = {}
        for name, file in EXPERT_BANK_FILES.items():
            source = Path(grid_path) if name == "iq3s_grid" else manifest_path.parent / file
            paths[name] = staging / file
            clone_file(source, paths[name], require_reflink=require_reflink and name in EXPERT_IMAGE_ROOTS)
        clone_file(manifest_path, staging / "manifest.json")
        if hash_file(staging / "manifest.json") != bank.manifest_sha256:
            raise ArtifactError("C3_ASSET_HASH: packing manifest changed during publication.")
        _verified_bank_tables(paths, descriptor, manifest)
        _verify_bank_images(paths, descriptor)
        paths["cold_mapped_base"].chmod(0o444)
        if schema == RANKED_EXPERT_PACK_SCHEMA:
            for path in staging.iterdir():
                path.chmod(0o444)
        try:
            staging.rename(directory)
        except OSError:
            if not directory.is_dir():
                raise
            existing_paths, _ = read_expert_bank_assets(artifact, descriptor, bank)
            _verify_bank_images(existing_paths, descriptor)
    return descriptor, _bank_sections(artifact, bank, descriptor, schema)


__all__ = [
    "_bank_asset_records",
    "_bank_sections",
    "_verify_bank_images",
    "read_expert_bank_assets",
    "snapshot_expert_bank",
    "verify_expert_bank_assets",
]
