# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate index records against tensor and buffer plan contracts."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.errors import ArtifactError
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
from flagmega.ir import DistributedBufferStorageKind, IRModule, verify_buffer_plan
from flagmega.ir.schemas.pinned_readonly import is_readonly_view as _aliases_rdata_owner
from flagmega.ir.types import data_type_to_data
from flagmega.ir.types.distributed_type import launch_chip_count
from flagmega.weight_quantization import (
    INT8_WEIGHT_QUANTIZATION,
    int8_weight_buffers,
)


def _verify_module_contract(
    module: IRModule,
    index: Mapping[str, object],
    entries: list[object],
) -> None:
    plan = verify_buffer_plan(module)
    expected_chip_count = (
        launch_chip_count(module)
        if any(
            buffer.distributed_storage_kind
            is DistributedBufferStorageKind.COMPACT_PER_CHIP
            for buffer in plan.buffers
            if buffer.storage == "rdata"
        )
        else 1
    )
    if int(index.get("chip_count", 1)) != expected_chip_count:
        raise ArtifactError("Rdata chip count does not match the module launch contract.")
    if int(index.get("segment_nbytes", index.get("nbytes", -1))) != plan.rdata_bytes:
        raise ArtifactError("Rdata segment size does not match the module buffer plan.")
    if int(index.get("alignment", -1)) != plan.alignment:
        raise ArtifactError("Rdata alignment does not match the module buffer plan.")
    actual = {str(entry["buffer"]): entry for entry in entries if isinstance(entry, Mapping)}
    # Views are not packed -- their owner contributes those bytes -- so the
    # image is expected to cover only the buffers that own storage.
    expected = {
        buffer.id: buffer
        for buffer in plan.buffers
        if buffer.storage == "rdata" and not _aliases_rdata_owner(buffer)
    }
    if set(actual) != set(expected):
        raise ArtifactError("Rdata entries do not exactly cover the module readonly-data buffers.")
    quantized_keys = {
        buffer.weight_key for buffer in int8_weight_buffers(module, plan.buffers)
    }
    for buffer_id, buffer in expected.items():
        entry = actual[buffer_id]
        declared = entry.get("weight_quantization")
        if (declared == INT8_WEIGHT_QUANTIZATION) != (buffer.weight_key in quantized_keys):
            raise ArtifactError(
                f"Rdata entry {buffer_id!r} does not match the module weight quantization."
            )
        contract = {
            "key": buffer.weight_key,
            "dtype": data_type_to_data(buffer.dtype),
            "shape": list(buffer.shape),
            "offset": buffer.offset,
            "nbytes": buffer.nbytes,
        }
        for field, value in contract.items():
            if entry.get(field) != value:
                raise ArtifactError(
                    f"Rdata entry {buffer_id!r} field {field!r} does not match the module buffer plan.")

def _tensor_buffer(tensor) -> memoryview:
    try:
        import numpy
    except ImportError as error:
        raise ArtifactError("Rdata packing requires NumPy storage access.") from error
    if isinstance(tensor, numpy.ndarray):
        contiguous = numpy.ascontiguousarray(tensor)
        return memoryview(contiguous.view(numpy.uint8)).cast("B")
    try:
        import torch
    except ImportError as error:
        raise ArtifactError("Rdata packing requires PyTorch tensor storage access.") from error
    if not isinstance(tensor, torch.Tensor):
        raise ArtifactError(
            f"Checkpoint returned {type(tensor).__name__}, expected ndarray or torch.Tensor."
        )
    contiguous = tensor.detach().cpu().contiguous()
    # The ndarray and memoryview both retain the tensor storage owner. Casting
    # to a flat byte view gives file.write/hashlib the buffer protocol directly
    # and avoids a second model-sized allocation from ndarray.tobytes().
    return memoryview(contiguous.reshape(-1).view(torch.uint8).numpy()).cast("B")
