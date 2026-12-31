# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pack deterministic readonly data images from a verified memory plan."""

from __future__ import annotations

import os
from contextlib import suppress
from pathlib import Path

from flagmega.abi.package.readonly_contract import (
    RDATA_CHUNK_DIGEST_KIND,
    RDATA_INDEX_SCHEMA,
    RDATA_INDEX_SCHEMA_V3,
    SOURCE_LAYOUT_DIGEST,
    SOURCE_LAYOUT_SCHEMA,
)
from flagmega.artifacts.readonly.cache import _pack_rdata_cached, _rdata_cache_key, _rdata_cache_key_data
from flagmega.artifacts.readonly.digests import _chunk_segment_digest, _segment_content_digest, _segment_digests
from flagmega.artifacts.readonly.index_helpers import write_json_atomic
from flagmega.artifacts.readonly.materialized_lineage import prove_output_reuse
from flagmega.artifacts.readonly.materialized_recipe import require
from flagmega.artifacts.readonly.relocate import _pack_in_offset_order, _pack_with_post_hash
from flagmega.artifacts.readonly.segments import _direct_buffer_ranges, _pack_chip_segments
from flagmega.artifacts.readonly.source_index import content_digest, program_ranges
from flagmega.artifacts.readonly.source_programs import prepare_programs
from flagmega.errors import ArtifactError
from flagmega.io.checkpoint_storage import CheckpointStorage
from flagmega.ir import DistributedBufferStorageKind, IRModule, verify_buffer_plan, verify_module
from flagmega.ir.schemas.pinned_readonly import is_readonly_view as _aliases_rdata_owner
from flagmega.ir.types.distributed_type import launch_chip_count
from flagmega.weight_quantization import int8_weight_buffers


def pack_rdata(
    module: IRModule,
    checkpoint: CheckpointStorage,
    output_dir: str | Path,
    *,
    cache_dir: str | Path | None = None,
    readonly_source=None,
    require_reflink: bool = False,
    source_layout: bool = True,
) -> dict[str, object]:
    """Pack readonly data, optionally reusing a trusted local build cache."""
    if type(require_reflink) is not bool:
        raise TypeError("require_reflink must be a bool")
    verify_module(module)
    if readonly_source is not None:
        prove_output_reuse(module, readonly_source)
        key_data = _rdata_cache_key_data(module, checkpoint)
        require(
            key_data is not None and key_data["checkpoint"] == readonly_source.checkpoint_identity,
            "writer checkpoint identity differs",
        )
    if cache_dir is not None:
        cache_key = _rdata_cache_key(module, checkpoint, source_layout=source_layout)
        if cache_key is not None:
            return _pack_rdata_cached(
                module,
                checkpoint,
                output_dir,
                Path(cache_dir),
                cache_key,
                pack_uncached=_pack_rdata_uncached,
                readonly_source=readonly_source,
                require_reflink=require_reflink,
                source_layout=source_layout,
            )
    return _pack_rdata_uncached(
        module, checkpoint, output_dir, source_layout=source_layout,
        readonly_source=readonly_source, require_reflink=require_reflink,
    )


def _pack_rdata_uncached(
    module: IRModule,
    checkpoint: CheckpointStorage,
    output_dir: str | Path,
    *,
    readonly_source=None,
    require_reflink: bool = False,
    source_layout: bool = True,
    source_snapshot_dir=None,
) -> dict[str, object]:
    plan = verify_buffer_plan(module)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    buffers = [
        buffer for buffer in plan.buffers
        if buffer.storage == "rdata" and not _aliases_rdata_owner(buffer)
    ]
    by_key = {}
    seen_keys: set[str] = set()
    for buffer in buffers:
        if not buffer.weight_key:
            raise ArtifactError(f"Rdata buffer {buffer.id!r} does not name a checkpoint tensor.")
        if buffer.weight_key in seen_keys:
            raise ArtifactError(f"Checkpoint tensor {buffer.weight_key!r} appears more than once in the rdata plan.")
        seen_keys.add(buffer.weight_key)
        by_key[buffer.weight_key] = buffer

    image_path = destination / "rdata.bin"
    index_path = destination / "rdata.index.json"
    temporary_image = image_path.with_name(f".{image_path.name}.{os.getpid()}.tmp")
    entries = []
    recipe_output_order = tuple(output for recipe in module.constant_recipes for output in recipe.outputs)
    recipe_outputs = frozenset(recipe_output_order)
    requested_outputs = recipe_outputs & set(by_key)
    direct_ranges = _direct_buffer_ranges(checkpoint, readonly_source, recipe_output_order, requested_outputs, module)
    int8_keys = frozenset(buffer.weight_key for buffer in int8_weight_buffers(module, buffers))
    direct_ranges = {output: byte_range for output, byte_range in direct_ranges.items() if output not in int8_keys}
    evaluated_outputs = requested_outputs - set(direct_ranges)
    ordered_buffers = sorted(buffers, key=lambda value: (value.offset, value.id))
    programs, sources = [], []
    if source_layout:
        programs, sources = prepare_programs(
            module, checkpoint, ordered_buffers, destination,
            readonly_source=readonly_source, require_reflink=require_reflink,
            source_snapshot_dir=source_snapshot_dir,
        )
    buffer_by_id = {buffer.id: buffer for buffer in ordered_buffers}
    if any(buffer_by_id[program["buffer"]].weight_key in int8_keys for program in programs):
        raise ArtifactError("int8 packed weights cannot be written through a source-layout program.")
    virtual_outputs = {buffer_by_id[program["buffer"]].weight_key for program in programs}
    for program in programs:
        program["ranges"] = [list(pair) for pair in program_ranges(buffer_by_id[program["buffer"]])]
    evaluated_outputs -= virtual_outputs
    evaluation_order = tuple(output for output in recipe_output_order if output in evaluated_outputs)
    buffer_evaluation_order = tuple(
        buffer.weight_key for buffer in ordered_buffers if buffer.weight_key in evaluated_outputs
    )
    can_hash_while_writing = evaluation_order == buffer_evaluation_order
    chip_count = (
        launch_chip_count(module)
        if any(
            buffer.distributed_storage_kind is DistributedBufferStorageKind.COMPACT_PER_CHIP
            for buffer in buffers
        )
        else 1
    )
    segment_nbytes = plan.rdata_bytes
    image_nbytes = segment_nbytes * chip_count
    try:
        with temporary_image.open("w+b") as stream:
            stream.truncate(image_nbytes)
            payload_hash = None
            segment_chunks = None
            if chip_count > 1 or programs:
                entries, segment_chunks = _pack_chip_segments(
                    stream, module, checkpoint, ordered_buffers, direct_ranges,
                    evaluated_outputs, recipe_outputs, segment_nbytes, chip_count,
                    virtual_outputs=virtual_outputs,
                    require_reflink=require_reflink or readonly_source is not None,
                    virtual_ranges=[tuple(pair) for program in programs for pair in program["ranges"]],
                    int8_keys=int8_keys,
                )
            elif can_hash_while_writing:
                entries, payload_hash = _pack_in_offset_order(
                    stream, module, checkpoint, ordered_buffers, direct_ranges,
                    evaluated_outputs, recipe_outputs, image_nbytes, int8_keys,
                )
            else:
                entries = _pack_with_post_hash(
                    stream, module, checkpoint, by_key, direct_ranges,
                    evaluated_outputs, recipe_outputs, int8_keys,
                )
            stream.flush()
            os.fsync(stream.fileno())

        entries.sort(key=lambda value: (int(value["offset"]), str(value["buffer"])))
        if programs:
            segment_hashes = None
        elif segment_chunks is not None:
            segment_hashes = [_chunk_segment_digest(chunks, segment_nbytes) for chunks in segment_chunks]
        elif payload_hash is None:
            segment_hashes = _segment_digests(temporary_image, segment_nbytes, chip_count)
        else:
            segment_hashes = [payload_hash]
        os.replace(temporary_image, image_path)
    except BaseException:
        with suppress(OSError):
            temporary_image.unlink(missing_ok=True)
        raise
    index = {
        "schema": SOURCE_LAYOUT_SCHEMA
        if programs
        else (RDATA_INDEX_SCHEMA if segment_chunks is not None else RDATA_INDEX_SCHEMA_V3),
        "image": image_path.name,
        "nbytes": image_nbytes,
        "segment_nbytes": segment_nbytes,
        "chip_count": chip_count,
        "alignment": plan.alignment,
        "digest_kind": SOURCE_LAYOUT_DIGEST
        if programs
        else (RDATA_CHUNK_DIGEST_KIND if segment_chunks is not None else "sha256"),
        "segment_sha256": segment_hashes,
        "entries": entries,
    }
    if segment_chunks is not None:
        index["segment_chunks"] = segment_chunks
    if programs:
        index.pop("segment_sha256")
        index.update(programs=programs, sources=sources)
    if readonly_source is not None:
        index["materialized_sources"] = [
            {**readonly_source.table, "bindings": prove_output_reuse(module, readonly_source)["bindings"]}
        ]
        index["materialized_checkpoint_identity"] = readonly_source.checkpoint_identity
    index["sha256"] = content_digest(index) if programs else _segment_content_digest(index)
    write_json_atomic(index_path, index)
    return index


__all__ = [
    "_pack_rdata_uncached",
    "pack_rdata",
]
