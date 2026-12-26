# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Write readonly ranges and relocate image segments to their planned offsets."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from threading import Lock

from flagmega.artifacts.readonly.rdata_index import _HASH_CHUNK_BYTES, _ZERO_HASH_CHUNK, _rdata_entry
from flagmega.artifacts.readonly.rdata_validation import _tensor_buffer
from flagmega.errors import ArtifactError
from flagmega.io.checkpoint_storage import (
    TensorByteRange,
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
    clone_file_range,
)
from flagmega.io.file_integrity import (
    fcntl as fcntl,
)
from flagmega.weight_quantization import (
    encode_packed_weight_int8,
    packed_k_major_tiles,
)


def _pack_in_offset_order(
    stream,
    module,
    checkpoint,
    buffers,
    direct_ranges,
    evaluated_outputs,
    recipe_outputs,
    image_nbytes,
    int8_keys=frozenset(),
):
    from flagmega.artifacts.rdata_writer import _source_tensor, iter_numpy_materialized_constant_assets

    materialized = iter_numpy_materialized_constant_assets(
        module,
        checkpoint,
        outputs=evaluated_outputs,
    )
    image_hasher = hashlib.sha256()
    entries = []
    cursor = 0
    for buffer in buffers:
        if buffer.offset < cursor:  # pragma: no cover - buffer verifier owns this.
            raise ArtifactError(f"Rdata buffer {buffer.id!r} overlaps a prior buffer.")
        _hash_zeros(image_hasher, buffer.offset - cursor)
        key = buffer.weight_key
        if key in direct_ranges:
            entry = _write_rdata_range(
                stream, buffer, direct_ranges[key], image_hasher=image_hasher
            )
        elif key in evaluated_outputs:
            try:
                materialized_key, tensor = next(materialized)
            except StopIteration as error:
                raise ArtifactError(
                    f"Constant recipe output {key!r} was not materialized."
                ) from error
            if materialized_key != key:
                raise ArtifactError(
                    f"Constant recipe materialization order changed: expected {key!r}, "
                    f"got {materialized_key!r}."
                )
            entry = _write_rdata_entry(
                stream, buffer, tensor, image_hasher=image_hasher, int8=key in int8_keys
            )
        elif key in recipe_outputs:
            raise ArtifactError(f"Constant recipe output {key!r} was not materialized.")
        else:
            tensor = _source_tensor(checkpoint, buffer, module)
            entry = _write_rdata_entry(
                stream, buffer, tensor, image_hasher=image_hasher, int8=key in int8_keys
            )
        entries.append(entry)
        cursor = buffer.offset + buffer.nbytes
    try:
        unexpected, _ = next(materialized)
    except StopIteration:
        pass
    else:  # pragma: no cover - ordering equality proves exact coverage.
        raise ArtifactError(f"Unexpected materialized constant output {unexpected!r}.")
    _hash_zeros(image_hasher, image_nbytes - cursor)
    return entries, image_hasher.hexdigest()

def _pack_with_post_hash(
    stream,
    module,
    checkpoint,
    by_key,
    direct_ranges,
    evaluated_outputs,
    recipe_outputs,
    int8_keys=frozenset(),
):
    from flagmega.artifacts.rdata_writer import _source_tensor, iter_numpy_materialized_constant_assets

    entries = []
    written: set[str] = set()
    for key, tensor in iter_numpy_materialized_constant_assets(
        module,
        checkpoint,
        outputs=evaluated_outputs,
    ):
        entries.append(_write_rdata_entry(stream, by_key[key], tensor, int8=key in int8_keys))
        written.add(key)
    for key, byte_range in direct_ranges.items():
        entries.append(_write_rdata_range(stream, by_key[key], byte_range))
        written.add(key)
    for key, buffer in by_key.items():
        if key in written:
            continue
        if key in recipe_outputs:
            raise ArtifactError(f"Constant recipe output {key!r} was not materialized.")
        entries.append(
            _write_rdata_entry(
                stream, buffer, _source_tensor(checkpoint, buffer, module),
                int8=key in int8_keys,
            )
        )
    return entries

def _buffer_pieces(buffer, raw: memoryview, int8: bool) -> tuple[tuple[int, memoryview], ...]:
    """Return (buffer-relative offset, bytes) runs covering one readonly buffer."""

    if not int8:
        return ((0, raw),)
    k_groups, n_groups = packed_k_major_tiles(buffer)
    data, scales = encode_packed_weight_int8(raw, k_groups, n_groups)
    # The scales start at the first byte the BF16 image would have held beyond
    # the int8 tiles; the rest of the buffer stays untouched (sparse).
    scale_offset = len(data)
    if scale_offset + len(scales) > buffer.nbytes:
        raise ArtifactError(f"int8 scales do not fit in rdata buffer {buffer.id!r}.")
    return ((0, memoryview(data)), (scale_offset, memoryview(scales)))

def _write_rdata_entry(
    stream, buffer, tensor, *, image_hasher=None, int8=False
) -> dict[str, object]:
    raw = _tensor_buffer(tensor)
    if raw.nbytes != buffer.nbytes:
        raise ArtifactError(
            f"Checkpoint tensor {buffer.weight_key!r} has {raw.nbytes} bytes; "
            f"IR requires {buffer.nbytes}."
        )
    cursor = buffer.offset
    for relative, piece in _buffer_pieces(buffer, raw, int8):
        cursor = buffer.offset + relative
        stream.seek(cursor)
        _write_all(stream, piece)
        if image_hasher is not None:
            image_hasher.update(piece)
        cursor += piece.nbytes
    if image_hasher is not None:
        _hash_zeros(image_hasher, buffer.offset + buffer.nbytes - cursor)
    return _rdata_entry(buffer, int8=int8)

def _write_rdata_range(
    stream,
    buffer,
    source: TensorByteRange,
    *,
    image_hasher=None,
) -> dict[str, object]:
    if source.nbytes != buffer.nbytes:
        raise ArtifactError(
            f"Checkpoint byte range for {buffer.weight_key!r} has {source.nbytes} bytes; "
            f"IR requires {buffer.nbytes}."
        )
    remaining = source.nbytes
    scratch = bytearray(min(_HASH_CHUNK_BYTES, max(remaining, 1)))
    scratch_view = memoryview(scratch)
    stream.seek(buffer.offset)
    try:
        with source.path.open("rb", buffering=0) as input_stream:
            input_stream.seek(source.offset)
            while remaining:
                requested = min(remaining, len(scratch))
                count = input_stream.readinto(scratch_view[:requested])
                if count is None or count <= 0:
                    raise ArtifactError(
                        f"Checkpoint byte range for {buffer.weight_key!r} is truncated."
                    )
                chunk = scratch_view[:count]
                _write_all(stream, chunk)
                if image_hasher is not None:
                    image_hasher.update(chunk)
                remaining -= count
    except ArtifactError:
        raise
    except OSError as error:
        raise ArtifactError(
            f"Cannot stream checkpoint bytes for {buffer.weight_key!r} from "
            f"{source.path}: {error}."
        ) from error
    return _rdata_entry(buffer)

def _hash_zeros(hasher, nbytes: int) -> None:
    remaining = nbytes
    while remaining:
        count = min(remaining, len(_ZERO_HASH_CHUNK))
        hasher.update(memoryview(_ZERO_HASH_CHUNK)[:count])
        remaining -= count

def _write_all(stream, raw: memoryview) -> None:
    written = 0
    while written < raw.nbytes:
        count = stream.write(raw[written:])
        if count is None or count <= 0:
            raise ArtifactError("Rdata image write made no forward progress.")
        written += count

class _MappedChunkWriter:
    """Hash the same bounded, immutable bytes passed to positioned writes."""

    def __init__(self, image, segment_base):
        self.image = image
        self.position = 0
        self.segment_base = segment_base
        self.chunks = []

    def seek(self, position):
        self.position = position

    def write(self, raw):
        for start in range(0, raw.nbytes, _HASH_CHUNK_BYTES):
            chunk = raw[start:start + _HASH_CHUNK_BYTES]
            offset = self.position - self.segment_base
            # A positioned syscall still takes the inode's exclusive write
            # lock. Disjoint mapped ranges allow concurrent C-level copies;
            # fsync at the producer boundary retains durable publication.
            self.image.write_at(self.position, chunk)
            self.position += chunk.nbytes
            self.chunks.append({"offset": offset, "nbytes": chunk.nbytes,
                                "sha256": hashlib.sha256(chunk).hexdigest()})
        return raw.nbytes

class _StripedImage:
    """Construct disjoint physical extents without one inode's allocation lock.

    Extents are joined by reflink range cloning: assembly changes ownership
    metadata and reads no payload. Source maps live until all writers join.
    """

    def __init__(self, stream, nbytes, *, preallocate=True, require_reflink=False):
        self.require_reflink = require_reflink
        self.stream = stream
        self.nbytes = nbytes
        self.preallocate = preallocate
        self.part_nbytes = max(256 * 1024**2, ((nbytes + 128 * 4096 - 1) // (128 * 4096)) * 4096)
        scratch = None if require_reflink else os.environ.get("FLAGMEGA_RDATA_EXTENT_TMPDIR")
        self.directory = tempfile.TemporaryDirectory(prefix=".rdata-extents-", dir=scratch or Path(stream.name).parent)
        self.parts = {}
        self.lock = Lock()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        for _path, array in self.parts.values():
            array._mmap.close()
        self.parts.clear()
        self.directory.cleanup()

    def write_at(self, position, raw):
        import numpy
        written = 0
        while written < raw.nbytes:
            part, offset = divmod(position + written, self.part_nbytes)
            value = self.parts.get(part)
            if value is None:
                with self.lock:
                    value = self.parts.get(part)
                    if value is None:
                        path = Path(self.directory.name) / f"{part}.bin"
                        size = min(self.part_nbytes, self.nbytes - part * self.part_nbytes)
                        # Page-aligned physical extents also allow the final
                        # partial image page to participate in range cloning.
                        size = ((size + 4095) // 4096) * 4096
                        with path.open("w+b") as extent:
                            if self.preallocate and hasattr(os, "posix_fallocate"):
                                os.posix_fallocate(extent.fileno(), 0, size)
                            else:
                                extent.truncate(size)
                            array = numpy.memmap(extent, dtype=numpy.uint8, mode="r+", shape=(size,))
                        value = path, array
                        self.parts[part] = value
            count = min(raw.nbytes - written, self.part_nbytes - offset)
            numpy.copyto(value[1][offset:offset + count],
                         numpy.frombuffer(raw[written:written + count], dtype=numpy.uint8))
            written += count

    def assemble(self):
        # Reflink range cloning flushes source pages before publishing shared
        # extents. The artifact boundary fsyncs the assembled destination.
        for part, (path, array) in sorted(self.parts.items()):
            with path.open("rb") as source:
                clone_file_range(
                    source.fileno(), 0, self.stream.fileno(), part * self.part_nbytes, array.nbytes,
                    require_reflink=self.require_reflink,
                )
            # Writers have joined. Consume each staging extent as soon as its
            # bytes belong to the image, so copy assembly needs one extra extent
            # instead of retaining a second complete image until context exit.
            array._mmap.close()
            path.unlink()
            del self.parts[part]
        self.stream.truncate(self.nbytes)
