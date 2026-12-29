# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check expert slots and byte ranges against verified pack metadata."""

from __future__ import annotations

import hashlib
import struct

from flagmega.abi.package.readonly_contract import (
    EXPERT_BANK_FILES,
    EXPERT_IMAGE_ROOTS,
    RANKED_EXPERT_PACK_SCHEMA,
)
from flagmega.artifacts.core.json_utils import canonical_json
from flagmega.artifacts.expert_bank.schema import (
    _valid_digest,
    _validate_pack_placement,
    expert_pack_identity,
    expert_pack_layer_encodings,
    nvfp4_bank_tables,
)
from flagmega.errors import ArtifactError
from flagmega.ir.bufferization.memory_pool import (
    I64_MAX,
    NVFP4_PACK_SCHEMA,
    STAGE_SLOT_BYTES,
    NVFP4ExpertLayout,
)


def validate_expert_bank_tables(manifest, layer_desc, expert_offsets):
    """Verify every descriptor and offset against the packed placement."""
    if manifest["schema"] == NVFP4_PACK_SCHEMA:
        expected = nvfp4_bank_tables(NVFP4ExpertLayout(**manifest["layout"]))
        if (layer_desc, expert_offsets) != expected:
            raise ArtifactError("ModelOpt expert descriptors or tier offsets differ from the verified layout.")
        return
    encoding_ids = {"IQ3_S": 21, "IQ4_XS": 23, "Q6_K": 14}
    block_bytes = {"IQ3_S": 110, "IQ4_XS": 136, "Q6_K": 210}

    try:
        _validate_expert_bank_tables(
            manifest, layer_desc, expert_offsets, block_bytes, encoding_ids, STAGE_SLOT_BYTES,
        )
    except (KeyError, IndexError, TypeError, ValueError, struct.error) as error:
        raise ArtifactError(f"Malformed expert bank layout: {error}") from error


def _validate_expert_bank_tables(
    manifest, layer_desc, expert_offsets, block_bytes, encoding_ids, slot_bytes,
):
    if len(layer_desc) != 5760 or len(expert_offsets) != 163840:
        raise ArtifactError("Expert bank tables must have the exact C3 byte sizes.")
    if (
        manifest["layer_desc_fields"]
        != ["version", "expert_bytes", "resident_begin", "resident_bytes", "cold_begin", "cold_bytes"]
        or manifest["component_fields"]
        != ["component_offset", "component_bytes", "row_stride_bytes", "ggml_encoding_id"]
        or manifest["expert_offsets_fields"] != ["resident_offset", "cold_offset"]
        or manifest["component_order"] != ["gate", "up", "down"]
        or manifest["expert_image_transform"] != "identity"
        or manifest["tier_begins_relative_to"] != "image_root"
        or manifest["expert_offsets_relative_to"] != "layer_slab"
        or canonical_json(manifest["alignment_bytes"])
        != canonical_json(
            dict(layer_slabs=4096, expert_starts=128, component_starts=128, stage_slot_starts=128, descriptor_roots=8)
        )
        or canonical_json(manifest["stage"])
        != canonical_json(
            dict(slots=8, slot_bytes=slot_bytes, bytes=8 * slot_bytes, index="route_rank", stream="serialized")
        )
        or len(manifest["layers"]) != 40
    ):
        raise ArtifactError("Expert bank manifest differs from the C3 layout.")
    _validate_pack_placement(manifest)
    placement = manifest["placement"]
    resident = placement["resident_count"]
    ranked = manifest["schema"] == RANKED_EXPERT_PACK_SCHEMA
    prefix_pairs = None
    if ranked:
        for name, data in (("layer_desc.bin", layer_desc), ("expert_offsets.bin", expert_offsets)):
            if hashlib.sha256(data).hexdigest() != manifest["files"][name]["sha256"]:
                raise ArtifactError(f"C3_ASSET_HASH: {name} differs from its packing record.")
        prefix_files = placement["prefix"]["files"]
        if hashlib.sha256(layer_desc).hexdigest() != prefix_files["layer_desc.bin"]["sha256"]:
            raise ArtifactError("C3_FROZEN_TABLE: descriptor differs from the pinned prefix descriptor.")
        prefix_pairs = hashlib.sha256()
    by_key, sizes = _verify_expert_pack_sources(manifest)
    ends = [0, 0]
    pairs = struct.iter_unpack("<2q", expert_offsets)
    _verify_expert_bank_layers(
        layer_desc,
        block_bytes,
        encoding_ids,
        by_key,
        slot_bytes,
        resident,
        ends,
        sizes,
        manifest,
        ranked,
        prefix_pairs,
        placement,
        pairs,
    )
    if ends != sizes:
        raise ArtifactError("Expert bank layer slabs do not reach their declared arena extents.")
    if ranked and prefix_pairs is not None and prefix_pairs.hexdigest() != prefix_files["expert_offsets.bin"]["sha256"]:
        raise ArtifactError("C3_FROZEN_TABLE: reconstructed prefix offsets differ from the pinned prefix table.")


def _verify_expert_bank_layers(
    layer_desc, block_bytes, encoding_ids, by_key, slot_bytes, resident,
    ends, sizes, manifest, ranked, prefix_pairs, placement, pairs,
):
    for layer, row in enumerate(struct.iter_unpack("<18q", layer_desc)):
        version, size, *tiers = row[:6]
        gate, down = expert_pack_layer_encodings(layer)
        components = []
        keys = []
        extent = 0
        for index, (name, fmt, n, k) in enumerate(zip(
            ("gate", "up", "down"), (gate, gate, down), (512, 512, 2048), (2048, 2048, 512), strict=True,
        )):
            stride = k // 256 * block_bytes[fmt]
            component = [extent, n * stride, stride, encoding_ids[fmt]]
            if list(row[6 + index * 4:10 + index * 4]) != component or extent % 128:
                raise ArtifactError(f"Expert bank layer {layer} has an invalid {name} component.")
            key = f"model.layers.{layer}.mlp.experts.{name}_proj"
            record = by_key[key]
            if (
                record["bytes"] != 256 * n * stride
                or type(record["ggml_type_id"]) is not int
                or record["ggml_type_id"] != encoding_ids[fmt]
                or any(type(dim) is not int for dim in record["ggml_shape"])
                or record["ggml_shape"] != [k, n, 256]
                or record["transform"] != "identity"
                or record["byte_offset"] % 2
            ):
                raise ArtifactError(f"Expert bank source span {key!r} differs from its component.")
            keys.append(key)
            components.append(component)
            extent += n * stride
        if version != 1 or size != extent or size > slot_bytes:
            raise ArtifactError(f"Expert bank layer {layer} has invalid version or expert extent.")
        for tier, (begin, count, experts) in enumerate(zip(
            tiers[::2], tiers[1::2], (resident, 256 - resident), strict=True,
        )):
            if begin != ends[tier] or begin % 4096 or count != experts * size or count > sizes[tier] - begin:
                raise ArtifactError(f"Expert bank layer {layer} tier {tier} overlaps or exceeds its arena.")
            ends[tier] = begin + count
        expected_layer = dict(layer_id=layer, header=list(row[:6]), components=components, source_keys=keys)
        if canonical_json(manifest["layers"][layer]) != canonical_json(expected_layer):
            raise ArtifactError(f"Expert bank layer {layer} descriptor differs from its manifest.")
        expected = [
            (expert * size, -1) if expert < resident else (-1, (expert - resident) * size)
            for expert in range(256)
        ]
        if ranked:
            _verify_ranked_expert_offsets(expected, prefix_pairs, placement, layer, pairs, tiers, size, resident)
            continue
        for expert in range(256):
            first, second = next(pairs)
            if (first >= 0 and second != -1) or (second >= 0 and first != -1) or max(first, second) < 0:
                raise ArtifactError(f"Expert bank layer {layer} expert {expert} requires one offset and sentinel -1.")
            if first >= tiers[1] or second >= tiers[3]:
                raise ArtifactError(f"Expert bank layer {layer} expert {expert} offset is out of range.")
            if (first, second) != expected[expert]:
                raise ArtifactError(
                    f"Expert bank layer {layer} expert {expert} offsets differ from dense packed placement."
                )


def _verify_expert_pack_sources(manifest):
    source = manifest["source"]
    records = source["tensors"]
    if (
        not _valid_digest(source["sha256"])
        or source["format"] != "GGUF v3 little endian"
        or type(source["bytes"]) is not int
        or not 0 < source["bytes"] <= I64_MAX
        or type(source["data_start_offset"]) is not int
        or not 0 <= source["data_start_offset"] <= source["bytes"]
        or type(source["tensor_count"]) is not int
        or source["tensor_count"] != len(records)
        or not isinstance(source["path"], str)
    ):
        raise ArtifactError("Expert bank GGUF provenance has invalid size, digest or source inventory.")
    if manifest["identity"] != expert_pack_identity(manifest):
        raise ArtifactError("Expert bank placement identity differs from its packing provenance.")
    source_end = source["data_start_offset"]
    by_key = {}
    for record in sorted(records, key=lambda rec: rec["byte_offset"]):
        begin, size, key = record["byte_offset"], record["bytes"], record["logical_key"]
        if (
            type(begin) is not int
            or type(size) is not int
            or size <= 0
            or not source_end <= begin
            or size > source["bytes"] - begin
            or (key is not None and key in by_key)
        ):
            raise ArtifactError("Expert bank source spans overlap or exceed the GGUF image.")
        source_end = begin + size
        if key is not None:
            by_key[key] = record
    sizes = [manifest["files"][EXPERT_BANK_FILES[name]]["bytes"] for name in EXPERT_IMAGE_ROOTS]
    return by_key, sizes


def _verify_ranked_expert_offsets(expected, prefix_pairs, placement, layer, pairs, tiers, size, resident):
    for pair in expected:
        prefix_pairs.update(struct.pack("<2q", *pair))
    for promoted, demoted in placement["swap_pairs"][layer]:
        expected[promoted], expected[demoted] = expected[demoted], expected[promoted]
    owners: tuple[set[int], set[int]] = (set(), set())
    actual = [next(pairs) for _ in range(256)]
    for expert, (first, second) in enumerate(actual):
        tier = int(first == -1)
        offset, sentinel = (second, first) if tier else (first, second)
        if (
            sentinel != -1
            or not 0 <= offset <= tiers[2 * tier + 1] - size
            or offset % size
            or offset in owners[tier]
        ):
            raise ArtifactError(
                f"C3_SLOT_OWNERSHIP: invalid or duplicate slot in layer {layer}, expert {expert}."
            )
        owners[tier].add(offset)
    if (len(owners[0]), len(owners[1])) != (resident, 256 - resident):
        raise ArtifactError(f"C3_SLOT_OWNERSHIP: missing tier slots in layer {layer}.")
    for expert, (pair, frozen) in enumerate(zip(actual, expected, strict=True)):
        if pair != frozen:
            raise ArtifactError(
                f"C3_FROZEN_TABLE: layer {layer}, expert {expert} has {pair}, expected {frozen}."
            )


__all__ = [
    "_verify_ranked_expert_offsets",
    "validate_expert_bank_tables",
]
