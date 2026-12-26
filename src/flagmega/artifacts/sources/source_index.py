# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonical source index JSON and storage validation."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from math import prod
from pathlib import Path
from types import SimpleNamespace

from flagmega.artifacts.manifest import hash_file, resolve_artifact_path
from flagmega.artifacts.sources.source_contract import SOURCE_LAYOUT_DIGEST
from flagmega.artifacts.sources.source_programs import build_program
from flagmega.artifacts.sources.source_verification import (
    verified_source_digest,
)
from flagmega.errors import ArtifactError
from flagmega.ir import DistributedBufferStorageKind, VectorType
from flagmega.ir.bufferization.contracts import expert_pack_layer_encodings as expert_pack_layer_encodings
from flagmega.ir.types.distributed_type import BlockCyclicSplit, block_owner_axes, chip_owner_axes
from flagmega.ir.types.local_shard import local_shard_descriptor, unravel_placement_index


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")

def json_sha256(value):
    return hashlib.sha256(canonical_json(value)).hexdigest()

def strict_json_loads(raw):
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key {key!r}.")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError(f"Invalid JSON constant {value!r}.")

    return json.loads(raw, object_pairs_hook=unique_object, parse_constant=reject_constant)

def source_file(root, source):
    """Path of one rdata source. A source is a snapshot inside the artifact ("path", relative to its assets) or, for a
    checkpoint referenced in place (GGUFCheckpoint.references_sources), the checkpoint file itself ("external", an
    absolute path). Both record the file's SHA-256 and size; loading checks them, so a moved or changed file fails."""
    if not isinstance(source, Mapping):
        raise ArtifactError("Rdata source descriptor is invalid.")
    external = source.get("external")
    if external is not None:
        if "path" in source or not isinstance(external, str) or not os.path.isabs(external):
            raise ArtifactError("Rdata external source must name one absolute file and no snapshot.")
        path = Path(external)
        if not path.exists():
            # A build made on another host (x86 with the Hexagon tools) runs where the checkpoint has another
            # directory: FLAGMEGA_SOURCE_PATH lists where to look for a file of the same name and size. Its SHA-256
            # is checked as for the recorded path.
            for directory in os.environ.get("FLAGMEGA_SOURCE_PATH", "").split(os.pathsep):
                candidate = Path(directory) / path.name if directory else None
                if candidate is not None and candidate.is_file() and candidate.stat().st_size == source.get("nbytes"):
                    return candidate.resolve()
        return path.resolve()
    return resolve_artifact_path(root, str(source.get("path", "")))

def source_name(source):
    return source.get("external") or source.get("path")

def component_layouts(buffer, chip):
    """Yield dense byte-coordinate maps, in physical block-owner order."""
    if buffer.distributed_storage_kind is not DistributedBufferStorageKind.COMPACT_PER_CHIP:
        yield (
            buffer.offset,
            [
                *buffer.shape,
                *(buffer.dtype.lanes if isinstance(buffer.dtype, VectorType) else ()),
                (buffer.dtype.elem_type if isinstance(buffer.dtype, VectorType) else buffer.dtype).itemsize,
            ],
            [],
        )
        return
    distributed = buffer.distributed_type
    chip_axes = chip_owner_axes(distributed)
    chip_coords = unravel_placement_index(chip, tuple(distributed.placement.hierarchy[a] for a in chip_axes))
    coordinates = [0] * distributed.placement.rank
    for axis, value in zip(chip_axes, chip_coords, strict=True):
        coordinates[axis] = value
    block_axes = block_owner_axes(distributed)
    for owner, block in enumerate(product(*(range(distributed.placement.hierarchy[a]) for a in block_axes))):
        coords = list(coordinates)
        for axis, value in zip(block_axes, block, strict=True):
            coords[axis] = value
        descriptor = local_shard_descriptor(distributed, tuple(coords))
        maps = []
        for axis in descriptor.axes:
            stages = []
            for stage in reversed(axis.stages):
                distribution = stage.stage.distribution
                stages.append((int(stage.linear_shard_index.fixed_value),
                               distribution.block_size if isinstance(distribution, BlockCyclicSplit) else 0,
                               stage.shard_count, int(stage.local_capacity.fixed_value)))
            maps.append((int(axis.active_extent.fixed_value), tuple(stages)))
        dtype = buffer.dtype
        shape = [*buffer.component_shape, *(dtype.lanes if isinstance(dtype, VectorType) else ()),
                 (dtype.elem_type if isinstance(dtype, VectorType) else dtype).itemsize]
        yield buffer.offset + owner * buffer.component_stride_bytes, shape, maps

def program_ranges(buffer):
    return [(offset, prod(shape)) for offset, shape, _ in component_layouts(buffer, 0)]

def content_digest(index):
    table = {key: value for key, value in index.items() if key != "sha256"}
    table["domain"] = SOURCE_LAYOUT_DIGEST
    return hashlib.sha256(json.dumps(table, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def validate_source_layout(root, index, module, *, segment, verify_bytes, reuse_source_proofs=False):
    """Validate source/program geometry even when payload auditing is deferred."""
    if index.get("digest_kind") != SOURCE_LAYOUT_DIGEST or index.get("sha256") != content_digest(index):
        raise ArtifactError("Rdata source layout digest does not match its index.")
    count, size = int(index["chip_count"]), int(index["segment_nbytes"])
    if segment is not None and not 0 <= segment < count:
        raise ArtifactError("Rdata source layout chip segment is out of range.")
    sources, programs, chunks = index.get("sources"), index.get("programs"), index.get("segment_chunks")
    if (
        not isinstance(sources, list)
        or not isinstance(programs, list)
        or not isinstance(chunks, list)
        or len(chunks) != count
    ):
        raise ArtifactError("Rdata source layout tables are invalid.")
    paths = []
    for source in sources:
        if not isinstance(source, dict) or not _valid_digest(source.get("sha256")):
            raise ArtifactError("Rdata source digest is invalid.")
        path = source_file(root, source)
        if not path.is_file() or path.stat().st_size != source.get("nbytes") or path in paths:
            raise ArtifactError("Rdata source snapshot is missing, duplicated or has an invalid size.")
        paths.append(path)
    ranges = []
    seen = set()
    ranges = _verify_layout_programs(programs, seen, sources, size, ranges)
    _verify_segment_chunks(chunks, ranges, size)
    _verify_materialized_sources(index, module, programs, paths)
    if verify_bytes:
        def audit(item):
            path, source = item
            actual = (verified_source_digest(path, source["sha256"], hash_file)
                      if reuse_source_proofs else hash_file(path))
            if actual != source["sha256"]:
                raise ArtifactError(f"Rdata source hash mismatch: {source_name(source)}.")
        with ThreadPoolExecutor(max_workers=min(32, max(1, len(sources)))) as workers:
            list(workers.map(audit, zip(paths, sources, strict=True)))
        from flagmega.artifacts.rdata_reader import _verify_chunk_hashes
        _verify_chunk_hashes(Path(root) / index["image"], index, segment)

def _verify_layout_programs(programs, seen, sources, size, ranges):
    for program in programs:
        buffer_id = program.get("buffer")
        if buffer_id in seen:
            raise ArtifactError("Rdata source program buffer is duplicated.")
        seen.add(buffer_id)
        shape, concat_shape, axis = program.get("shape"), program.get("concat_shape"), program.get("axis")
        if (not _valid_shape(shape) or not _valid_shape(concat_shape) or type(axis) is not int
                or not 0 <= axis < len(concat_shape) or prod(shape) != prod(concat_shape)):
            raise ArtifactError("Rdata source program shape or axis is invalid.")
        transforms = program.get("transforms")
        if not isinstance(transforms, list):
            raise ArtifactError("Rdata source transforms must be a list.")
        for transform in transforms:
            dims, strides = transform.get("shape"), transform.get("source_strides")
            if (not _valid_shape(dims) or not isinstance(strides, list) or len(dims) != len(strides)
                    or any(type(stride) is not int or stride <= 0 for stride in strides)
                    or prod(dims) != prod(shape)):
                raise ArtifactError("Rdata source transform has invalid byte geometry.")
            cursor = 1
            for stride, extent in sorted(
                (stride, extent) for stride, extent in zip(strides, dims, strict=True) if extent != 1
            ):
                if stride != cursor:
                    raise ArtifactError("Rdata source transform is not a bijective byte layout.")
                cursor *= extent
        operands = program.get("operands")
        if not isinstance(operands, list) or not operands:
            raise ArtifactError("Rdata source program requires operands.")
        extent = 0
        for operand in operands:
            source, offset, nbytes, length = (operand.get(k) for k in ("source", "offset", "nbytes", "extent"))
            if (any(type(value) is not int for value in (source, offset, nbytes, length))
                    or not 0 <= source < len(sources) or offset < 0 or nbytes <= 0 or length <= 0
                    or offset + nbytes > sources[source]["nbytes"]
                    or nbytes * concat_shape[axis] != prod(concat_shape) * length):
                raise ArtifactError("Rdata source operand range is invalid.")
            extent += length
        if extent != concat_shape[axis]:
            raise ArtifactError("Rdata source concat operands do not cover its axis.")
        for offset, nbytes in program.get("ranges", []):
            if (
                type(offset) is not int
                or type(nbytes) is not int
                or offset < 0
                or nbytes <= 0
                or offset + nbytes > size
            ):
                raise ArtifactError("Rdata source destination range is invalid.")
            ranges.append((offset, offset + nbytes))
    return ranges

def _verify_segment_chunks(chunks, ranges, size):
    for table in chunks:
        coverage = list(ranges)
        for chunk in table:
            offset, nbytes = chunk.get("offset"), chunk.get("nbytes")
            if (type(offset) is not int or type(nbytes) is not int or offset < 0 or nbytes <= 0
                    or offset + nbytes > size or not _valid_digest(chunk.get("sha256"))):
                raise ArtifactError("Rdata source materialized chunk is invalid.")
            coverage.append((offset, offset + nbytes))
        cursor = 0
        for start, end in sorted(coverage):
            if start != cursor:
                raise ArtifactError("Rdata source layout coverage has an overlap or gap.")
            cursor = end
        if cursor != size:
            raise ArtifactError("Rdata source layout does not cover the complete chip segment.")

def _verify_materialized_sources(index, module, programs, paths):
    if "materialized_sources" in index:
        from flagmega.artifacts.materialized_source import validate_materialized_source_table
        validate_materialized_source_table(index, module)
    elif module is not None:
        from flagmega.ir import verify_buffer_plan
        buffers = verify_buffer_plan(module).buffer_map
        recipes = {output: recipe for recipe in module.constant_recipes for output in recipe.outputs}
        for program in programs:
            buffer = buffers.get(program["buffer"])
            if buffer is None or buffer.weight_key not in recipes:
                raise ArtifactError("Rdata source program does not name a constant recipe buffer.")
            bindings = {
                operand["key"]: SimpleNamespace(
                    path=paths[operand["source"]], offset=operand["offset"], nbytes=operand["nbytes"]
                )
                for operand in program["operands"]
            }
            expected = build_program(buffer, recipes[buffer.weight_key].node_map, buffer.weight_key, bindings.get)
            if expected is None:
                raise ArtifactError("Rdata source program defers a numeric constant operation.")
            for operand in expected["operands"]:
                operand["source"] = paths.index(Path(operand.pop("path")))
            expected["ranges"] = [list(pair) for pair in program_ranges(buffer)]
            if expected != program:
                raise ArtifactError("Rdata source program differs from its constant recipe or buffer layout.")

def _valid_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)

def _valid_shape(value):
    return isinstance(value, list) and value and all(type(v) is int and v > 0 for v in value)
