# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pack NVFP4 expert tiers directly from checkpoint shards."""

from __future__ import annotations

import hashlib
import math
import struct
import tempfile
from contextlib import ExitStack
from pathlib import Path

from flagmega.abi.package.readonly_contract import EXPERT_BANK_FILES, EXPERT_IMAGE_ROOTS
from flagmega.artifacts.core.json_utils import canonical_json
from flagmega.artifacts.core.manifest import resolve_artifact_path
from flagmega.artifacts.expert_bank.assets import (
    _bank_asset_records,
    _bank_sections,
    _verify_bank_images,
    read_expert_bank_assets,
)
from flagmega.artifacts.expert_bank.schema import _read_expert_pack, nvfp4_bank_tables
from flagmega.errors import ArtifactError
from flagmega.io.file_integrity import file_identity
from flagmega.io.modelopt_ranges import expert_ranges
from flagmega.ir.bufferization.memory_pool import NVFP4_PACK_SCHEMA


def pack_modelopt_expert_bank(artifact, bank, checkpoint, prefix, *, source_artifact=None):
    """Normalize per-expert codes and scales into immutable ModelOpt-layout tiers."""
    directory = Path(artifact) / "assets" / "expert-bank" / bank.manifest_sha256
    directory.parent.mkdir(parents=True, exist_ok=True)
    layout = bank.nvfp4
    keys = frozenset(checkpoint.keys)
    reuse = directory.is_dir()
    with tempfile.TemporaryDirectory(prefix=".modelopt-", dir=directory.parent) as temporary:
        staging = Path(temporary) / "bank"
        staging.mkdir()
        checksums = [hashlib.sha256(), hashlib.sha256()]
        identities = {}
        with ExitStack() as stack:
            source_slot = (
                None if source_artifact is None else
                _open_packed_slots(stack, source_artifact, checkpoint, prefix, layout)
            )
            writers = [] if reuse else [
                stack.enter_context((staging / EXPERT_BANK_FILES[name]).open("wb"))
                for name in EXPERT_IMAGE_ROOTS
            ]
            readers = {}
            payload = bytearray(layout.slot_bytes)
            for layer in range(layout.num_layers):
                resident = frozenset(layout.resident_experts(layer))
                checkpoint_layer = layout.checkpoint_layer(layer)
                for expert in range(layout.num_experts):
                    tier = int(expert not in resident)
                    if source_slot is None:
                        ranges = expert_ranges(
                            checkpoint, prefix, checkpoint_layer, expert, layout.projection_shapes, keys,
                        )
                        _read_checkpoint_slot(stack, readers, identities, payload, layout, ranges)
                    else:
                        source_slot(layer, expert, payload)
                    if writers:
                        writers[tier].write(payload)
                    checksums[tier].update(payload)
        if any(file_identity(path) != identity for path, identity in identities.items()):
            raise ArtifactError("A ModelOpt expert source changed during packing.")
        files = {}
        for name, size, checksum in zip(
            EXPERT_IMAGE_ROOTS, (bank.resident_bytes, bank.cold_bytes), checksums, strict=True,
        ):
            file = EXPERT_BANK_FILES[name]
            files[file] = dict(bytes=size, sha256=checksum.hexdigest())
        for name, data in zip(("layer_desc", "expert_offsets"), nvfp4_bank_tables(layout), strict=True):
            file = EXPERT_BANK_FILES[name]
            (staging / file).write_bytes(data)
            files[file] = dict(
                bytes=len(data),
                sha256=hashlib.sha256(data).hexdigest(),
                shape=list(bank.roots[name].shape),
                dtype="<i8",
            )
        manifest = dict(schema=NVFP4_PACK_SCHEMA, layout=layout.to_data(), files=files)
        (staging / "manifest.json").write_bytes(canonical_json(manifest))
        descriptor = _bank_asset_records(bank, manifest)
        for path in staging.iterdir():
            path.chmod(0o444)
        if not reuse:
            try:
                staging.rename(directory)
            except OSError:
                if not directory.is_dir():
                    raise
                reuse = True
        if reuse:
            paths, _ = read_expert_bank_assets(artifact, descriptor, bank)
            _verify_bank_images(paths, descriptor)
    return descriptor, _bank_sections(artifact, bank, descriptor, NVFP4_PACK_SCHEMA)


def _read_checkpoint_slot(stack, readers, identities, payload, layout, ranges):
    for (offset, _, _, _), spans in zip(layout.components, ranges, strict=True):
        for span in spans:
            if span.path not in readers:
                identities[span.path] = file_identity(span.path)
                readers[span.path] = stack.enter_context(span.path.open("rb"))
            source = readers[span.path]
            source.seek(span.offset)
            if source.readinto(memoryview(payload)[offset:offset + span.nbytes]) != span.nbytes:
                raise ArtifactError(f"Short ModelOpt expert tensor read from {span.path}.")
            if span.invert_scale2:
                _invert_global_scale(payload, offset, span.path)
            offset += span.nbytes


def _open_packed_slots(stack, artifact, checkpoint, prefix, layout):
    from flagmega.artifacts.core.json_utils import strict_json_loads

    artifact = Path(artifact).resolve()
    manifest = strict_json_loads((artifact / "artifact.json").read_bytes())
    metadata = manifest.get("metadata")
    if metadata is None:
        metadata = next(bucket["metadata"] for bucket in manifest["buckets"]
                        if bucket["id"] == manifest["anchor_bucket_id"])
    root = getattr(checkpoint, "root", None)
    if (manifest.get("target") != "nvidia-sm120" or metadata.get("model_prefix") != prefix
            or root is None or Path(metadata.get("checkpoint_path") or ".").resolve() != Path(root).resolve()):
        raise ArtifactError("Reusable expert bank target, checkpoint and model prefix must match the new build.")
    descriptor = manifest["expert_bank"]
    bank, _ = _read_expert_pack(resolve_artifact_path(artifact, descriptor["packing_manifest"]))
    donor = bank.nvfp4
    if (donor is None or (donor.num_layers, donor.num_experts, donor.projection_shapes, donor.slot_bytes,
                         donor.source_layers)
            != (layout.num_layers, layout.num_experts, layout.projection_shapes, layout.slot_bytes,
                layout.source_layers)):
        raise ArtifactError("Reusable expert bank has an incompatible NVFP4 layout.")
    paths, tables = read_expert_bank_assets(artifact, descriptor, bank)
    identities = {name: file_identity(paths[name]) for name in EXPERT_IMAGE_ROOTS}
    _verify_bank_images(paths, descriptor)
    readers = [stack.enter_context(paths[name].open("rb")) for name in EXPERT_IMAGE_ROOTS]
    layers, experts = struct.Struct("<18q"), struct.Struct("<2q")

    def check_sources():
        if any(file_identity(paths[name]) != identity for name, identity in identities.items()):
            raise ArtifactError("A reusable expert bank image changed during packing.")

    def read_slot(layer, expert, payload):
        fields = layers.unpack_from(tables["layer_desc"], layer * layers.size)
        resident, cold = experts.unpack_from(tables["expert_offsets"],
                                             (layer * donor.num_experts + expert) * experts.size)
        reader, offset = (readers[0], fields[2] + resident) if resident >= 0 else (readers[1], fields[4] + cold)
        reader.seek(offset)
        if reader.readinto(payload) != len(payload):
            raise ArtifactError(f"Short reusable expert bank read for layer {layer}, expert {expert}.")

    stack.callback(check_sources)
    return read_slot


def _invert_global_scale(payload, offset, path):
    scale, = struct.unpack_from("<f", payload, offset)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ArtifactError(f"NVFP4 weight_global_scale in {path} must be finite and positive.")
    try:
        struct.pack_into("<f", payload, offset, 1.0 / scale)
    except OverflowError as error:
        raise ArtifactError(f"NVFP4 weight_global_scale reciprocal in {path} exceeds float32.") from error


__all__ = ["pack_modelopt_expert_bank"]
