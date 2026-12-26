# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pack chip-specific readonly image segments."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from itertools import product
from pathlib import Path
from threading import Condition, Event, Lock

from flagmega.artifacts.readonly.rdata_index import _checkpoint_storage_key, _rdata_entry, _zero_chunks
from flagmega.artifacts.readonly.rdata_validation import _tensor_buffer
from flagmega.artifacts.source_layout import (
    program_ranges,
)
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
    fcntl as fcntl,
)
from flagmega.ir import DistributedBufferStorageKind, VectorType
from flagmega.ir.types.distributed_type import block_owner_axes, chip_owner_axes
from flagmega.ir.types.local_shard import local_shard_descriptor, unravel_placement_index


def _direct_buffer_ranges(checkpoint, readonly_source, recipe_output_order, requested_outputs, module):
    direct_ranges: dict[str, TensorByteRange] = {}
    tensor_byte_range = getattr(checkpoint, "tensor_byte_range", None)
    if tensor_byte_range is not None and readonly_source is None:
        for output in recipe_output_order:
            if output not in requested_outputs:
                continue
            source_key = _checkpoint_storage_key(module, output)
            if source_key is None:
                continue
            byte_range = tensor_byte_range(source_key)
            if byte_range is not None:
                if not isinstance(byte_range, TensorByteRange):
                    raise ArtifactError(
                        f"Checkpoint tensor_byte_range({source_key!r}) returned "
                        f"{type(byte_range).__name__}, expected TensorByteRange or None."
                    )
                direct_ranges[output] = byte_range
    return direct_ranges

def _pack_chip_segments(
    stream,
    module,
    checkpoint,
    buffers,
    direct_ranges,
    evaluated_outputs,
    recipe_outputs,
    segment_nbytes,
    chip_count,
    *,
    virtual_outputs=frozenset(),
    virtual_ranges=None,
    require_reflink=False,
    int8_keys=frozenset(),
):
    """Write one chip-local image segment per launch chip.

    Device/node-sharded readonly buffers are packed owner-major over block
    coordinates. Other buffers are replicated in each segment; this keeps the
    image ABI valid for mixed replicated and sharded constants.
    """
    from flagmega.artifacts.relocate import _StripedImage
    from flagmega.evaluator.backends.numpy_backend import NumpyStorageReader

    entries_by_key = {}
    buffer_by_key = {buffer.weight_key: buffer for buffer in buffers}
    segment_chunks = [[] for _ in range(chip_count)]
    result_lock = Lock()
    workers = min(4, os.cpu_count() or 1)
    budget = _MaterializationBudget()
    storage_reader = NumpyStorageReader()
    failed = Event()
    image = _StripedImage(stream, segment_nbytes * chip_count, preallocate=not virtual_outputs,
                          require_reflink=require_reflink)

    def write_source(buffer, source, writer_pool):

        sharded = buffer.distributed_storage_kind is DistributedBufferStorageKind.COMPACT_PER_CHIP
        array = _as_numpy_array(source, buffer) if sharded else _tensor_buffer(source)
        if not sharded and array.nbytes != buffer.nbytes:
            raise ArtifactError(
                f"Checkpoint tensor {buffer.weight_key!r} has {array.nbytes} bytes; "
                f"IR requires {buffer.nbytes}."
            )

        def write_chip(chip):
            from flagmega.artifacts.relocate import _buffer_pieces, _MappedChunkWriter, _write_all

            writer = _MappedChunkWriter(image, chip * segment_nbytes)
            base = chip * segment_nbytes
            if sharded:
                _write_chip_sharded_buffer(writer, buffer, array, chip, base)
            else:
                for relative, piece in _buffer_pieces(buffer, array, buffer.weight_key in int8_keys):
                    writer.seek(base + buffer.offset + relative)
                    _write_all(writer, piece)
            with result_lock:
                segment_chunks[chip].extend(writer.chunks)

        # Recipe and writer pools are separate: a recipe waiting for its chip
        # writes cannot occupy the workers needed to finish those writes.
        list(writer_pool.map(write_chip, range(chip_count)))
        with result_lock:
            entries_by_key[buffer.weight_key] = _rdata_entry(
                buffer, int8=buffer.weight_key in int8_keys
            )

    _write_chip_segment_buffers(
        module,
        evaluated_outputs,
        image,
        chip_count,
        workers,
        failed,
        buffer_by_key,
        budget,
        checkpoint,
        storage_reader,
        write_source,
        buffers,
        entries_by_key,
        virtual_outputs,
        direct_ranges,
        recipe_outputs,
    )
    if set(entries_by_key) != set(buffer_by_key):
        raise ArtifactError("Rdata packing did not cover every planned buffer.")
    if virtual_ranges is None:
        virtual_ranges = [pair for buffer in buffers if buffer.weight_key in virtual_outputs
                          for pair in program_ranges(buffer)]
    for chunks in segment_chunks:
        chunks.sort(key=lambda chunk: chunk["offset"])
        cursor = 0
        padding = []
        coverage = [(chunk["offset"], chunk["nbytes"]) for chunk in chunks]
        coverage.extend(virtual_ranges)
        for start, count in sorted(coverage):
            if start < cursor:
                raise ArtifactError("Rdata writes overlap in a chip segment.")
            if start > cursor:
                padding.extend(_zero_chunks(cursor, start - cursor))
            cursor = start + count
        if cursor < segment_nbytes:
            padding.extend(_zero_chunks(cursor, segment_nbytes - cursor))
        chunks.extend(padding)
        chunks.sort(key=lambda chunk: chunk["offset"])
    return list(entries_by_key.values()), segment_chunks

def _write_chip_segment_buffers(
    module,
    evaluated_outputs,
    image,
    chip_count,
    workers,
    failed,
    buffer_by_key,
    budget,
    checkpoint,
    storage_reader,
    write_source,
    buffers,
    entries_by_key,
    virtual_outputs,
    direct_ranges,
    recipe_outputs,
):

    recipes = [
        recipe for recipe in module.constant_recipes if any(output in evaluated_outputs for output in recipe.outputs)
    ]
    with (
        image,
        ThreadPoolExecutor(
            max_workers=max(chip_count, workers), thread_name_prefix="flagmega-rdata-write"
        ) as writer_pool,
    ):

        def materialize(recipe):
            from flagmega.artifacts.rdata_writer import materialize_numpy_recipe

            if failed.is_set():
                return
            selected = [output for output in recipe.outputs if output in evaluated_outputs]
            cost = _recipe_storage_budget(recipe, [buffer_by_key[key] for key in selected], chip_count)
            try:
                with budget.reserve(cost):
                    if failed.is_set():
                        return
                    values = materialize_numpy_recipe(module, recipe, checkpoint, storage_reader=storage_reader,
                                                      outputs=selected)
                    for key, source in zip(selected, values, strict=True):
                        if failed.is_set():
                            return
                        if key in evaluated_outputs:
                            write_source(buffer_by_key[key], source, writer_pool)
            except BaseException:
                failed.set()
                raise

        with ThreadPoolExecutor(max_workers=workers,
                                thread_name_prefix="flagmega-rdata-recipe") as recipe_pool:
            # Closed recipes have no inter-recipe data dependencies. Physical
            # output ranges were verified before any worker starts.
            list(recipe_pool.map(materialize, recipes))

        for buffer in buffers:
            key = buffer.weight_key
            if key in entries_by_key:
                continue
            if key in virtual_outputs:
                entries_by_key[key] = _rdata_entry(buffer)
                continue
            direct = direct_ranges.get(key)
            if direct is not None:
                write_source(buffer, _range_numpy_array(buffer, direct), writer_pool)
            elif key in recipe_outputs:
                raise ArtifactError(f"Constant recipe output {key!r} was not materialized.")
            else:
                write_source(buffer, checkpoint.load_tensor(key, device="cpu"), writer_pool)
        image.assemble()

class _MaterializationBudget:
    """Bound concurrent recipe storage, even when one recipe exceeds the budget."""

    def __init__(self, nbytes=None):
        if nbytes is None:
            # If the host cannot report available pages, reserve one recipe
            # at a time until a platform memory limit is available.
            available = 0
            if hasattr(os, "sysconf"):
                for key in ("SC_AVPHYS_PAGES", "SC_PHYS_PAGES"):
                    with suppress(OSError, ValueError):
                        available = os.sysconf(key) * os.sysconf("SC_PAGE_SIZE")
                        if available > 0:
                            break
            else:
                import ctypes

                class _MEMORYSTATUSEX(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]

                stat = _MEMORYSTATUSEX(dwLength=ctypes.sizeof(_MEMORYSTATUSEX))
                windll = getattr(ctypes, "windll", None)
                ok = windll is not None and bool(windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)))
                available = stat.ullAvailPhys if ok else 8 * 1024**3
            try:
                for line in Path("/proc/meminfo").read_text().splitlines():
                    if line.startswith("MemAvailable:"):
                        available = int(line.split()[1]) * 1024
                        break
            except OSError:
                pass
            nbytes = min(128 * 1024**3, max(1, available // 4))
        self.nbytes = nbytes
        self.used = 0
        self.condition = Condition()

    @contextmanager
    def reserve(self, nbytes):
        charge = min(self.nbytes, max(1, nbytes))
        with self.condition:
            self.condition.wait_for(lambda: self.used + charge <= self.nbytes)
            self.used += charge
        try:
            yield
        finally:
            with self.condition:
                self.used -= charge
                self.condition.notify_all()

def _recipe_storage_budget(recipe, buffers, chip_count):
    from flagmega.ir.core.model import DistributedType, TensorType, TupleType
    from flagmega.ir.ops.core import tensor_nbytes
    from flagmega.ir.types.distributed_inference import tensor_of
    def size(value_type):
        if isinstance(value_type, (TensorType, DistributedType)):
            return tensor_nbytes(tensor_of(value_type)) or 0
        if isinstance(value_type, TupleType):
            return sum(size(item) for item in value_type.fields)
        return 0
    views = {"builtin.weight", "distributed.sharded_view", "tensors.reshape", "tensors.bitcast"}
    intermediates = sum(size(node.type) for node in recipe.nodes if node.op not in views)
    # Each chip writer may hold a dense owner component while the recipe's
    # materialized intermediates remain live. Numeric Torch recipes also need
    # conversion storage; a factor of two accounts for that transient lifetime.
    pieces = sum(buffer.nbytes for buffer in buffers) * chip_count
    return max(1, 2 * intermediates + pieces)

def _write_chip_sharded_buffer(stream, buffer, array, chip, segment_base):
    from flagmega.artifacts.relocate import _write_all

    distributed = buffer.distributed_type
    if distributed is None:
        raise ArtifactError(f"Chip-sharded rdata buffer {buffer.id!r} has no DistributedType.")
    chip_axes = chip_owner_axes(distributed)
    chip_hierarchy = tuple(distributed.placement.hierarchy[axis] for axis in chip_axes)
    chip_coordinates = unravel_placement_index(chip, chip_hierarchy) if chip_hierarchy else ()
    coordinates = [0] * distributed.placement.rank
    for axis, value in zip(chip_axes, chip_coordinates, strict=True):
        coordinates[axis] = value
    block_axes = block_owner_axes(distributed)
    block_hierarchy = tuple(distributed.placement.hierarchy[axis] for axis in block_axes)
    stride = buffer.component_stride_bytes
    for owner, block_coordinates in enumerate(product(*(range(v) for v in block_hierarchy))):
        owner_coordinates = list(coordinates)
        for axis, value in zip(block_axes, block_coordinates, strict=True):
            owner_coordinates[axis] = value
        descriptor = local_shard_descriptor(distributed, tuple(owner_coordinates))
        piece = _extract_local_shard(array, descriptor, buffer.component_shape)
        raw = _tensor_buffer(piece)
        if raw.nbytes != buffer.nbytes:
            raise ArtifactError(
                f"Chip-local shard for {buffer.weight_key!r} has {raw.nbytes} bytes; "
                f"IR requires {buffer.nbytes}."
            )
        stream.seek(segment_base + buffer.offset + owner * stride)
        _write_all(stream, raw)

def _extract_local_shard(array, descriptor, component_shape):
    import numpy

    result = array
    for axis_index, axis in enumerate(descriptor.axes):
        active = int(axis.active_extent.fixed_value)
        capacity = int(axis.local_capacity.fixed_value)
        window = axis.local_slice
        if window is not None:
            # A strided slice is a view: an unsplit axis costs nothing, and a
            # split axis pays one copy in the trailing ascontiguousarray rather
            # than a model-sized Python index list plus a fancy-index gather.
            selected = result[(slice(None), ) * axis_index + (window, )]
        else:
            indices = [
                int(axis.map_local_to_global(index).fixed_value)
                for index in range(active)
            ]
            selected = numpy.take(result, indices, axis=axis_index) if indices else numpy.take(
                result, [], axis=axis_index
            )
        if active != capacity:
            shape = list(selected.shape)
            shape[axis_index] = capacity
            padded = numpy.zeros(shape, dtype=selected.dtype)
            if active:
                slices = [slice(None)] * selected.ndim
                slices[axis_index] = slice(0, active)
                padded[tuple(slices)] = selected
            selected = padded
        result = selected
    expected = (*tuple(int(value) for value in component_shape), *tuple(array.shape[len(descriptor.axes):]))
    if tuple(result.shape) != expected:
        raise ArtifactError(
            f"Chip-local shard shape {tuple(result.shape)} does not match expected {expected}."
        )
    return numpy.ascontiguousarray(result)

def _as_numpy_array(value, buffer):
    import numpy

    dtype = buffer.dtype
    scalar = dtype.elem_type if isinstance(dtype, VectorType) else dtype
    storage_dtype = {
        "bool": numpy.bool_,
        "uint8": numpy.uint8,
        "int32": numpy.int32,
        "int64": numpy.int64,
        "bfloat16": numpy.uint16,
        "float16": numpy.float16,
        "float32": numpy.float32,
        "float8_e4m3fn": numpy.uint8,
    }[scalar.value]
    raw = _tensor_buffer(value)
    shape = (*buffer.shape, *(dtype.lanes if isinstance(dtype, VectorType) else ()))
    return numpy.frombuffer(raw, dtype=storage_dtype).reshape(shape)

def _range_numpy_array(buffer, source):
    import numpy

    dtype = buffer.dtype
    scalar = dtype.elem_type if isinstance(dtype, VectorType) else dtype
    storage_dtype = {
        "bool": numpy.bool_,
        "uint8": numpy.uint8,
        "int32": numpy.int32,
        "int64": numpy.int64,
        "bfloat16": numpy.uint16,
        "float16": numpy.float16,
        "float32": numpy.float32,
        "float8_e4m3fn": numpy.uint8,
    }[scalar.value]
    shape = (*buffer.shape, *(dtype.lanes if isinstance(dtype, VectorType) else ()))
    return numpy.memmap(source.path, dtype=storage_dtype, mode="r", offset=source.offset, shape=shape, order="C")
