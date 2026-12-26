# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compact operand encoding for SM120 tensor-core projections."""

from flagmega.codegen.triton.families.static_tensor import _ceil
from flagmega.codegen.triton.renderers.common import _flattened_buffers
from flagmega.codegen.triton.renderers.distributed.boxing import _tensor_output_writer_active
from flagmega.codegen.triton.renderers.tensor.static_tensor import compact_tensor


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
