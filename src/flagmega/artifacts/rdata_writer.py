# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pack deterministic readonly data images from a verified memory plan."""

from __future__ import annotations

import os
from contextlib import suppress
from pathlib import Path

from flagmega.artifacts.rdata_reader import _chunk_segment_digest, _segment_content_digest, _segment_digests
from flagmega.artifacts.readonly.rdata_index import (
    RDATA_CHUNK_DIGEST_KIND,
    RDATA_INDEX_SCHEMA,
    RDATA_INDEX_SCHEMA_V3,
    write_json_atomic,
)
from flagmega.artifacts.source_layout import (
    SOURCE_LAYOUT_DIGEST,
    SOURCE_LAYOUT_SCHEMA,
    content_digest,
    prepare_programs,
    program_ranges,
)
from flagmega.errors import ArtifactError
from flagmega.io.checkpoint_storage import (
    CheckpointStorage,
)
from flagmega.io.file_integrity import (
    _FICLONE as _FICLONE,
)
from flagmega.io.file_integrity import (
    _FICLONERANGE as _FICLONERANGE,
)
from flagmega.io.file_integrity import (
    _bind_clone_destination as _bind_clone_destination,
)
from flagmega.io.file_integrity import (
    _overlay_clone_source as _overlay_clone_source,
)
from flagmega.io.file_integrity import (
    fcntl as fcntl,
)
from flagmega.ir import DistributedBufferStorageKind, IRModule, verify_buffer_plan, verify_module
from flagmega.ir.schemas.pinned_readonly import is_readonly_view as _aliases_rdata_owner
from flagmega.ir.types.distributed_type import launch_chip_count
from flagmega.weight_quantization import (
    int8_weight_buffers,
)


def iter_numpy_materialized_constant_assets(*args, **kwargs):
    from flagmega.evaluator import iter_numpy_materialized_constant_assets as materialize

    return materialize(*args, **kwargs)

def materialize_numpy_recipe(*args, **kwargs):
    from flagmega.evaluator.backends.numpy_backend import materialize_numpy_recipe as materialize

    return materialize(*args, **kwargs)

def _source_tensor(checkpoint, buffer, module=None):
    """Load a readonly buffer's contents from its checkpoint source(s).

    A parameter-bank field whose program fuses several tensors stores one
    buffer per row, so the sources are assembled here in the order that
    program concatenates them. The layout work itself stays offline.

    That program joins the sources along the trailing axis of each owner's
    already-sharded tile, so one owner holds its share of q, then of k, then
    of v -- not all of q followed by all of k. Both orders hold the same
    elements, which is why a permutation-invariant comparison cannot tell them
    apart, yet every consumer of the wrong order reads mismatched weights.
    """
    keys = getattr(buffer, "fused_weight_keys", ()) or (buffer.weight_key,)
    if len(keys) == 1:
        return checkpoint.load_tensor(keys[0], device="cpu")
    if module is None:
        raise ArtifactError(
            f"Fused readonly buffer {buffer.id!r} cannot be assembled without "
            "the module that declares its parameter-bank field program."
        )
    return _replay_bank_field(checkpoint, buffer, module)

def _replay_bank_field(checkpoint, buffer, module):
    """Assemble a fused buffer by replaying its bank field's own program.

    The program packs lanes, permutes the N and K axes and takes each owner's
    shard before concatenating, so the packed bytes are not a row split of the
    sources. Replaying it reuses the one authoritative implementation instead
    of restating those semantics here, where any restatement would be a
    different permutation of the same elements -- indistinguishable to a check
    that only compares element multisets.
    """
    from flagmega.evaluator.backends.torch_backend import CheckpointWeightResolver
    from flagmega.evaluator.core.context import EvaluationContext
    from flagmega.ir.ops.builtin.parameter_bank import ParameterBankValue

    group = str(buffer.rdata_group or buffer.source_node or "")
    node = next(
        (
            value
            for value in module.nodes
            if value.attrs.get("schema") is not None and group.startswith(f"{value.id}.")
        ),
        None,
    )
    if node is None:
        raise ArtifactError(
            f"Fused readonly buffer {buffer.id!r} names no parameter bank."
        )
    name = group[len(node.id) + 1:]
    index = next(
        (
            ordinal
            for ordinal, field in enumerate(node.attrs["schema"].fields)
            if field.name == name
        ),
        None,
    )
    if index is None:
        raise ArtifactError(
            f"Fused readonly buffer {buffer.id!r} matches no parameter-bank "
            f"field (looked for {name!r})."
        )
    import torch

    context = EvaluationContext(
        module,
        torch=torch,
        inputs={},
        weights=CheckpointWeightResolver(checkpoint, device="cpu"),
        constant_assets={},
    )
    return ParameterBankValue(node, context).row(int(buffer.group_index or 0))[index]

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
    """Pack readonly data, optionally reusing a trusted local build cache.

    require_reflink forbids payload-copy fallback for source/cache snapshots
    and striped extent assembly; fresh checkpoint materialization is unchanged.
    """
    from flagmega.artifacts.readonly.rdata_cache import _pack_rdata_cached, _rdata_cache_key, _rdata_cache_key_data

    if type(require_reflink) is not bool:
        raise TypeError("require_reflink must be a bool")
    verify_module(module)
    if readonly_source is not None:
        from flagmega.artifacts.materialized_source import prove_output_reuse, require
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
                readonly_source=readonly_source,
                require_reflink=require_reflink,
                source_layout=source_layout,
            )
    return _pack_rdata_uncached(module, checkpoint, output_dir, source_layout=source_layout,
                                readonly_source=readonly_source, require_reflink=require_reflink)

def _pack_rdata_uncached(
    module: IRModule,
    checkpoint: CheckpointStorage,
    output_dir: str | Path,
    *, readonly_source=None, require_reflink=False, source_layout=True, source_snapshot_dir=None,
) -> dict[str, object]:
    from flagmega.artifacts.readonly.rdata_segments import _direct_buffer_ranges, _pack_chip_segments
    from flagmega.artifacts.relocate import _pack_in_offset_order, _pack_with_post_hash

    plan = verify_buffer_plan(module)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    # A view denotes bytes another buffer owns, so it names that buffer's
    # checkpoint tensor without claiming it. Packing a view double-counts the
    # tensor and trips the uniqueness check below.
    buffers = [
        buffer
        for buffer in plan.buffers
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
    recipe_output_order = tuple(
        output
        for recipe in module.constant_recipes
        for output in recipe.outputs
    )
    recipe_outputs = frozenset(recipe_output_order)
    requested_outputs = recipe_outputs & set(by_key)
    direct_ranges = _direct_buffer_ranges(checkpoint, readonly_source, recipe_output_order, requested_outputs, module)
    # A quantized weight is re-encoded from its materialized BF16 packing, so
    # it never streams checkpoint bytes directly. A source-layout program (an
    # address-only copy) cannot express that re-encoded packing either.
    int8_keys = frozenset(buffer.weight_key for buffer in int8_weight_buffers(module, buffers))
    direct_ranges = {
        output: byte_range for output, byte_range in direct_ranges.items()
        if output not in int8_keys
    }
    evaluated_outputs = requested_outputs - set(direct_ranges)
    ordered_buffers = sorted(
        buffers,
        key=lambda value: (value.offset, value.id),
    )
    programs, sources = [], []
    if source_layout:
        programs, sources = prepare_programs(
            module, checkpoint, ordered_buffers, destination,
            readonly_source=readonly_source, require_reflink=require_reflink,
            source_snapshot_dir=source_snapshot_dir,
        )
    buffer_by_id = {buffer.id: buffer for buffer in ordered_buffers}
    if any(buffer_by_id[program["buffer"]].weight_key in int8_keys for program in programs):
        raise ArtifactError(
            "int8 packed weights cannot be written through a source-layout program."
        )
    virtual_outputs = {buffer_by_id[program["buffer"]].weight_key for program in programs}
    for program in programs:
        program["ranges"] = [list(pair) for pair in program_ranges(buffer_by_id[program["buffer"]])]
    evaluated_outputs -= virtual_outputs
    evaluation_order = tuple(
        output for output in recipe_output_order if output in evaluated_outputs
    )
    buffer_evaluation_order = tuple(
        buffer.weight_key
        for buffer in ordered_buffers
        if buffer.weight_key in evaluated_outputs
    )
    can_hash_while_writing = evaluation_order == buffer_evaluation_order
    chip_count = (
        launch_chip_count(module)
        if any(
            buffer.distributed_storage_kind
            is DistributedBufferStorageKind.COMPACT_PER_CHIP
            for buffer in buffers
        )
        else 1
    )
    segment_nbytes = plan.rdata_bytes
    image_nbytes = segment_nbytes * chip_count
    try:
        with temporary_image.open("w+b") as stream:
            # A newly truncated file defines alignment gaps as zero without a
            # model-sized Python bytearray.  Individual tensors are then written
            # directly to their verified physical ranges.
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
            segment_hashes = [_chunk_segment_digest(chunks, segment_nbytes)
                              for chunks in segment_chunks]
        elif payload_hash is None:
            # Segment digests cover every payload byte, including padding.
            # A second whole-image chain and per-entry chains add no coverage.
            segment_hashes = _segment_digests(
                temporary_image, segment_nbytes, chip_count
            )
        else:
            # Written and hashed in offset order, which only happens for a
            # single-segment image: its segment digest is the image digest.
            segment_hashes = [payload_hash]
        os.replace(temporary_image, image_path)
    except BaseException:
        # Failed multi-gigabyte packs must not strand a hidden sparse image in
        # the artifact directory.  Preserve the original exception even if a
        # best-effort cleanup races with external filesystem activity.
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
        from flagmega.artifacts.materialized_source import prove_output_reuse

        index["materialized_sources"] = [
            {**readonly_source.table, "bindings": prove_output_reuse(module, readonly_source)["bindings"]}
        ]
        index["materialized_checkpoint_identity"] = readonly_source.checkpoint_identity
    index["sha256"] = content_digest(index) if programs else _segment_content_digest(index)
    write_json_atomic(index_path, index)
    return index
