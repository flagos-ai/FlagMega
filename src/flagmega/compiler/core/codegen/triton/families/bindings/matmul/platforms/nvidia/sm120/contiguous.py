# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compact operand encoding for SM120 tensor-core projections."""

from math import prod

from flagmega.compiler.core.codegen.triton.families.bindings.common import _flattened_buffers
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing import _tensor_output_writer_active
from flagmega.errors import CodegenError


def compact_tensor(binding):
    from flagmega.compiler.core.codegen.triton.families.bindings.common import (
        _logical_dimensions,
        _pointer,
        _static_shape,
    )

    abi = binding["abi"]
    dimensions = _logical_dimensions(abi)
    shape = tuple(dimension.maximum for dimension in dimensions)
    strides = _static_shape(abi, "scalar_storage_strides")
    if (shape != _static_shape(abi, "local_capacity_shape")
            or any(d > 1 and stride != prod(shape[i + 1:])
                   for i, (d, stride) in enumerate(zip(shape, strides, strict=True)))):
        raise CodegenError("Contiguous matmul require contiguous, fully replicated tensors.")
    return shape, _pointer(binding)


def _ceil(value, divisor):
    return (value + divisor - 1) // divisor


def contiguous_matmul_call(raw):
    params = {**raw["parameters"], **raw["semantic_attrs"]}
    inputs = tuple(binding for operand in raw["inputs"] for binding in operand["buffers"])
    outputs = _flattened_buffers(raw, "outputs")
    shapes, pointers = zip(*(compact_tensor(value) for value in inputs), strict=True)
    output_shapes, output_pointers = zip(*(compact_tensor(value) for value in outputs), strict=True)
    m, width = shapes[0]
    n = output_shapes[0][1]
    bm, bn, bk = (params[f"tile_{axis}"] for axis in "mnk")
    tasks, extent = _ceil(m, bm) * _ceil(n, bn), bm * bn
    args = (m, n, width, bm, bn, bk, *params["mma_warps"])
    writers = {_tensor_output_writer_active(value["abi"]).replace("block_index", "shard_index")
               for value in outputs if value["abi"]["placement_owner_count"] > 1}
    return {
        "projection_writer": " & ".join(f"({writer})" for writer in sorted(writers)) or "True",
        "projection_args": ", ".join((*pointers, *output_pointers, *(repr(arg) for arg in args))),
        "tasks": tasks,
        "task_partition": {"tasks_per_owner": tasks, "disjoint_writes": True,
                           "owner_extent": tasks * extent, "task_extent": extent},
    }
