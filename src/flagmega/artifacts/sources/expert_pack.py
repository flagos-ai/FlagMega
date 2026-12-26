# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build and verify the placement contract for expert bank images."""

from __future__ import annotations

import hashlib
import struct
import tempfile
from collections.abc import Mapping
from pathlib import Path

from flagmega.artifacts.sources.source_contract import (
    _RANKED_FILE_LAYOUT,
    _RANKED_PACK_FIELDS,
    EXPERT_BANK_FILES,
    EXPERT_IMAGE_ROOTS,
    EXPERT_PACK_SCHEMA,
    PLACEMENT_RESIDENT_COUNT,
    PLACEMENT_RULE,
    RANKED_EXPERT_PACK_SCHEMA,
    ROUTE_PROFILE_HASH_KEYS,
    ROUTE_PROFILE_SCHEMA,
)
from flagmega.artifacts.sources.source_index import (
    _valid_digest,
    _valid_shape,
    canonical_json,
    json_sha256,
    strict_json_loads,
)
from flagmega.artifacts.sources.source_verification import (
    file_identity,
)
from flagmega.errors import ArtifactError, IRVerificationError
from flagmega.ir.bufferization.contracts import expert_pack_layer_encodings as expert_pack_layer_encodings
from flagmega.ir.bufferization.memory_pool import (
    EXPERT_BANK_SCHEMA,
    NVFP4_PACK_SCHEMA,
    ExpertBank,
    NVFP4ExpertLayout,
    nvfp4_bank,
)


def select_ranked_experts(counts):
    """Reproduce the selection and the physical swap schedule from dense counts."""
    if not isinstance(counts, list) or len(counts) != 40:
        raise ValueError("Route counts must have 40 dense rows.")
    resident = PLACEMENT_RESIDENT_COUNT
    prefix = set(range(resident))
    ordered, swaps = [], []
    for layer, row in enumerate(counts):
        if not isinstance(row, list) or len(row) != 256 or any(type(n) is not int or n < 0 for n in row):
            raise ValueError(f"Layer {layer} requires 256 nonnegative integer counts.")
        rank = sorted(range(256), key=lambda expert: (-row[expert], expert >= resident, expert))[:resident]
        selected = set(rank)
        ordered.append(rank)
        swaps.append([[p, d] for p, d in zip(sorted(selected - prefix), sorted(prefix - selected), strict=True)])
    return dict(version=1, rule=PLACEMENT_RULE, resident_count=resident, cold_count=256 - resident,
                ordered_resident_ids=ordered, swap_pairs=swaps)

def expert_pack_identity(manifest):
    source = manifest["source"]
    return json_sha256(dict(schema=manifest["schema"], source_path=source["path"], source_sha256=source["sha256"],
                            placement=manifest["placement"], alignment_bytes=manifest["alignment_bytes"]))

def placement_binding_sha256(manifest):
    source = manifest["source"]
    return json_sha256(dict(domain="flagmega.expert-bank.placement-binding/v1", schema=manifest["schema"],
                            source=dict(bytes=source["bytes"], sha256=source["sha256"]),
                            image_order=manifest["image_order"], alignment_bytes=manifest["alignment_bytes"],
                            placement=manifest["placement"], files=manifest["files"]))

def expert_pack_pins(manifest, manifest_sha256):
    """Fields independently pinned in a ranked run receipt before export."""
    return dict(schema=manifest["schema"], source={key: manifest["source"][key] for key in ("bytes", "sha256")},
                profile_sha256=manifest["placement"]["profile_sha256"],
                selection_sha256=manifest["placement"]["selection_sha256"],
                placement_binding_sha256=manifest["placement_binding_sha256"],
                manifest_sha256=manifest_sha256, files=manifest["files"])

def verify_expert_pack_pins(manifest, manifest_sha256, pins):
    if manifest["schema"] != RANKED_EXPERT_PACK_SCHEMA:
        raise ArtifactError("C3_PLACEMENT_BINDING: ranked run pins require an explicit placement.")
    expected = expert_pack_pins(manifest, manifest_sha256)
    if not isinstance(pins, Mapping) or any(key not in pins for key in expected) or canonical_json(
            {key: pins[key] for key in expected}) != canonical_json(expected):
        raise ArtifactError("C3_PLACEMENT_BINDING: ranked expert bank differs from the independent run pins.")
    # These pins can be supplied explicitly as well as through the aggregate
    # binding digest. Older ranked run receipts supply only that digest.
    placement = manifest["placement"]
    for key in ("counts_sha256", "prefix"):
        if key in pins and canonical_json(pins[key]) != canonical_json(placement[key]):
            raise ArtifactError(f"C3_PLACEMENT_BINDING: ranked expert bank differs from the independent {key} pin.")

def _validate_ranked_files(files):
    if not isinstance(files, dict) or files.keys() != _RANKED_FILE_LAYOUT.keys():
        raise ArtifactError("C3_PLACEMENT_BINDING: expected exactly two images and two tables.")
    for name, (nbytes, shape) in _RANKED_FILE_LAYOUT.items():
        record = files[name]
        expected = dict(bytes=nbytes, sha256=record["sha256"])
        if shape is not None:
            expected.update(shape=shape, dtype="<i8")
        if not _valid_digest(record["sha256"]) or canonical_json(record) != canonical_json(expected):
            raise ArtifactError(f"C3_PLACEMENT_BINDING: invalid byte coverage or digest for {name}.")

def _validate_pack_placement(manifest):
    schema, placement = manifest["schema"], manifest["placement"]
    resident = placement["resident_count"]
    if schema == EXPERT_PACK_SCHEMA:
        if (type(resident) is not int or not 0 <= resident <= 256
                or canonical_json(placement) != canonical_json(dict(
                    rule="per_layer_prefix", id_intervals="half_open", resident_count=resident, cold_count=256-resident,
                    resident_ids=[0, resident], cold_ids=[resident, 256]))
                or "placement_binding_sha256" in manifest
                or manifest["image_order"] != ["layer", "expert_id", "component", "row", "block"]):
            raise ArtifactError("Expert bank manifest has invalid prefix tier placement.")
        return
    if schema != RANKED_EXPERT_PACK_SCHEMA:
        raise ArtifactError(f"Unsupported expert bank packing schema {schema!r}.")
    if manifest.keys() != _RANKED_PACK_FIELDS:
        raise ArtifactError("C3_PLACEMENT_BINDING: ranked packing manifest has unexpected or missing fields.")
    if (manifest["image_order"] != ["layer", "physical_slot", "component", "row", "block"]
            or manifest["placement_binding_sha256"] != placement_binding_sha256(manifest)):
        raise ArtifactError("C3_PLACEMENT_BINDING: ranked packing manifest digest or image order differs.")
    _validate_ranked_files(manifest["files"])
    profile, counts, prefix = (placement[key] for key in ("profile", "counts", "prefix"))
    if (set(profile) != {"schema", *ROUTE_PROFILE_HASH_KEYS}
            or profile["schema"] != ROUTE_PROFILE_SCHEMA
            or any(not _valid_digest(profile[key]) for key in ROUTE_PROFILE_HASH_KEYS)
            or profile["gguf_sha256"] != manifest["source"]["sha256"]
            or profile["counts_sha256"] != json_sha256(counts)):
        raise ArtifactError("C3_PLACEMENT_BINDING: frozen route profile or counts differ.")
    if (set(prefix) != {"schema", "manifest_sha256", "files"} or prefix["schema"] != EXPERT_PACK_SCHEMA
            or not _valid_digest(prefix["manifest_sha256"])):
        raise ArtifactError("C3_PLACEMENT_BINDING: invalid prefix control pin.")
    _validate_ranked_files(prefix["files"])
    try:
        selection = select_ranked_experts(counts)
    except ValueError as error:
        raise ArtifactError(f"C3_PLACEMENT_BINDING: {error}") from error
    layer_total = sum(counts[0])
    if layer_total == 0 or layer_total % 8 or any(sum(row) != layer_total for row in counts):
        raise ArtifactError("C3_PLACEMENT_BINDING: layer counts differ from the selected top-eight census.")
    expected = dict(**selection, profile=profile, profile_sha256=json_sha256(profile), counts=counts,
                    counts_sha256=profile["counts_sha256"], selection_sha256=json_sha256(selection), prefix=prefix)
    if canonical_json(placement) != canonical_json(expected):
        raise ArtifactError("C3_PLACEMENT_BINDING: selection differs from the frozen counts.")

def nvfp4_bank_tables(layout):
    descriptors, offsets = bytearray(), bytearray()
    resident_begin = cold_begin = 0
    fields = tuple(value for component in layout.components for value in component)
    for layer in range(layout.num_layers):
        resident = frozenset(layout.resident_experts(layer))
        resident_size = len(resident) * layout.slot_bytes
        cold_size = (layout.num_experts - len(resident)) * layout.slot_bytes
        descriptors.extend(struct.pack("<18q", 2, layout.expert_bytes, resident_begin, resident_size,
                                       cold_begin, cold_size, *fields))
        resident_begin += resident_size
        cold_begin += cold_size
        resident_offset = cold_offset = 0
        for expert in range(layout.num_experts):
            if expert in resident:
                offsets.extend(struct.pack("<2q", resident_offset, -1))
                resident_offset += layout.slot_bytes
            else:
                offsets.extend(struct.pack("<2q", -1, cold_offset))
                cold_offset += layout.slot_bytes
    return bytes(descriptors), bytes(offsets)

def pack_modelopt_expert_bank(artifact, bank, checkpoint, prefix):
    """Copy the per-expert code and scale ranges into immutable packed tiers."""
    from contextlib import ExitStack

    from flagmega.artifacts.sources.expert_pack_assets import (
        _bank_asset_records,
        _bank_sections,
        _verify_bank_images,
        read_expert_bank_assets,
    )
    from flagmega.io.modelopt_ranges import expert_ranges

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
            writers = [] if reuse else [stack.enter_context((staging / EXPERT_BANK_FILES[name]).open("wb"))
                                        for name in EXPERT_IMAGE_ROOTS]
            readers = {}
            payload = bytearray(layout.slot_bytes)
            for layer in range(layout.num_layers):
                resident = frozenset(layout.resident_experts(layer))
                for expert in range(layout.num_experts):
                    tier = int(expert not in resident)
                    ranges = expert_ranges(checkpoint, prefix, layer, expert, layout.projection_shapes, keys)
                    for (offset, _, _, _), spans in zip(layout.components, ranges, strict=True):
                        for span in spans:
                            if span.path not in readers:
                                identities[span.path] = file_identity(span.path)
                                readers[span.path] = stack.enter_context(span.path.open("rb"))
                            source = readers[span.path]
                            source.seek(span.offset)
                            if source.readinto(memoryview(payload)[offset:offset + span.nbytes]) != span.nbytes:
                                raise ArtifactError(f"Short ModelOpt expert tensor read from {span.path}.")
                            offset += span.nbytes
                    if writers:
                        writers[tier].write(payload)
                    checksums[tier].update(payload)
        if any(file_identity(path) != identity for path, identity in identities.items()):
            raise ArtifactError("A ModelOpt expert source changed during packing.")
        files = {}
        for name, size, checksum in zip(EXPERT_IMAGE_ROOTS, (bank.resident_bytes, bank.cold_bytes),
                                        checksums, strict=True):
            file = EXPERT_BANK_FILES[name]
            files[file] = dict(bytes=size, sha256=checksum.hexdigest())
        for name, data in zip(("layer_desc", "expert_offsets"), nvfp4_bank_tables(layout), strict=True):
            file = EXPERT_BANK_FILES[name]
            (staging / file).write_bytes(data)
            files[file] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                               shape=list(bank.roots[name].shape), dtype="<i8")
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
            # The hashes above are computed from this checkpoint's expert bytes.
            paths, _ = read_expert_bank_assets(artifact, descriptor, bank)
            _verify_bank_images(paths, descriptor)
    return descriptor, _bank_sections(artifact, bank, descriptor, NVFP4_PACK_SCHEMA)

def expert_bank_request(path):
    """Build the compiler metadata from the original D1a packing manifest."""
    bank, _ = _read_expert_pack(path)
    return bank.to_data()

def _read_expert_pack(path):
    try:
        raw = Path(path).read_bytes()
        manifest = strict_json_loads(raw)
        files = manifest["files"]
        if manifest["schema"] == NVFP4_PACK_SCHEMA:
            if set(manifest) != {"schema", "layout", "files"}:
                raise ArtifactError("Invalid ModelOpt expert bank manifest fields.")
            bank = nvfp4_bank(NVFP4ExpertLayout(**manifest["layout"]))
            for name, size in zip(EXPERT_IMAGE_ROOTS, (bank.resident_bytes, bank.cold_bytes), strict=True):
                record = files[EXPERT_BANK_FILES[name]]
                if set(record) != {"bytes", "sha256"} or type(record["bytes"]) is not int or record["bytes"] != size:
                    raise ArtifactError("ModelOpt expert bank image differs from its layout.")
        else:
            _validate_pack_placement(manifest)
            bank = ExpertBank.from_data({
                "schema": EXPERT_BANK_SCHEMA,
                "manifest_sha256": hashlib.sha256(raw).hexdigest(),
                "resident_bytes": files["resident.bin"]["bytes"],
                "cold_bytes": files["cold.bin"]["bytes"],
            })
        if set(files) != {EXPERT_BANK_FILES[name] for name in EXPERT_BANK_FILES if name != "iq3s_grid"}:
            raise ArtifactError("Expert bank pack must contain exactly two images and two tables.")
        for name in files:
            if not _valid_digest(files[name]["sha256"]):
                raise ArtifactError(f"Expert bank asset {name!r} requires a SHA-256.")
        for name in ("layer_desc", "expert_offsets"):
            row = files[EXPERT_BANK_FILES[name]]
            root = bank.roots[name]
            if (type(row["bytes"]) is not int or row["bytes"] != root.nbytes or row["dtype"] != "<i8"
                    or not _valid_shape(row["shape"]) or row["shape"] != list(root.shape)):
                raise ArtifactError(f"Expert bank table {name!r} has an invalid file type or extent.")
    except (OSError, ValueError, TypeError, KeyError, IndexError, IRVerificationError) as error:
        raise ArtifactError(f"Invalid expert bank packing manifest: {error}") from error
    return bank, manifest
