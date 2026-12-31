# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Serialize producer and consumer events within transfer regions."""

from __future__ import annotations

from flagmega.abi.package.call_abi_bindings import _buffer_edge
from flagmega.errors import CodegenError


def _transfer_pipeline_abi(dispatch, shared_buffers) -> dict[str, object]:
    """Serialize selected transfer resources without a target/model lookup."""

    selection = dispatch.microkernel
    pipeline = None if selection is None else selection.transfer_pipeline
    if selection is None:
        return {}
    descriptors = selection.shared_workspaces
    buffers = tuple(shared_buffers)
    if len(descriptors) != len(buffers):
        raise CodegenError(
            f"Kernel {dispatch.candidate!r} transfer-pipeline Shared ABI has "
            f"{len(buffers)} buffers, expected {len(descriptors)}."
        )
    encoded_workspaces = []
    for descriptor, buffer in zip(descriptors, buffers, strict=True):
        try:
            shape = tuple(value.fixed_value for value in buffer.dimensions)
            strides = tuple(value.fixed_value for value in buffer.strides)
            offset = buffer.mem_span.absolute_start.fixed_value
            nbytes = buffer.mem_span.size.fixed_value
        except ValueError as error:
            raise CodegenError(
                f"Kernel {dispatch.candidate!r} Shared workspace "
                f"{descriptor.name!r} must have a fixed post-Bufferize ABI."
            ) from error
        encoded_workspaces.append({
            "name": descriptor.name,
            "dtype": buffer.elem_type.value,
            "shape": shape,
            "strides": strides,
            "offset_bytes": offset,
            "nbytes": nbytes,
            "alignment_bytes": descriptor.alignment_bytes,
            "matrix_compatible": descriptor.matrix_compatible,
            "physical_buffer": buffer.mem_span.buffer.id,
        })
    result = {"shared_workspaces": encoded_workspaces}
    if pipeline is not None:
        result["transfer_pipeline"] = {
            "capacity": pipeline.capacity,
            "producer_read_argument_indices": list(pipeline.producer_read_argument_indices),
            "channels": [
                {
                    "name": channel.name,
                    "source_argument_indices": list(
                        channel.source_argument_indices
                    ),
                    "shared_workspace_indices": list(
                        channel.shared_workspace_indices
                    ),
                    "source_alignment_bytes": channel.source_alignment_bytes,
                    **({"source_field_path": channel.source_field_path} if channel.source_field_path else {}),
                    **({"inplace_partition": channel.inplace_partition.to_data()}
                       if channel.inplace_partition is not None else {}),
                }
                for channel in pipeline.channels
            ],
            "consumer_shared_workspace_indices": list(
                pipeline.consumer_shared_workspace_indices
            ),
            "auxiliary_consumer": (
                None
                if pipeline.auxiliary_consumer is None
                else {
                    "channel_indices": list(
                        pipeline.auxiliary_consumer.channel_indices
                    ),
                    "consumer_shared_workspace_indices": list(
                        pipeline.auxiliary_consumer
                        .consumer_shared_workspace_indices
                    ),
                }
            ),
        }
    return result


def _nested_event(
    plan,
    call_id,
    callee,
    arguments,
    results,
    memory_pools,
    pool_scope_counts,
) -> dict[str, object]:
    encoded_pools = []
    for pool in memory_pools:
        affine = (
            None
            if pool.allocation is None
            else getattr(plan.physical_buffer_map[pool.allocation], "affine", None)
        )
        encoded_pools.append({
            "memory_space": pool.memory_space,
            "allocation": pool.allocation,
            "offset": pool.offset if affine is None else affine.start_base,
            **(
                {
                    "offset_linear": {
                        "symbol": affine.symbol,
                        "stride_bytes": affine.start_stride,
                    }
                }
                if affine is not None and affine.start_stride
                else {}
            ),
            "alignment_bytes": (
                1 if pool.allocation is None or pool_scope_counts.get(pool.memory_space, 1) > 1
                else plan.physical_buffer_map[pool.allocation].alignment
            ),
            "scope_bytes": (
                pool.scope_bytes
                if hasattr(pool, "scope_bytes")
                else pool.nbytes
            ),
            "scope_count": pool_scope_counts.get(pool.memory_space, 1),
        })
    return {
        "kind": "function_call",
        "call": call_id,
        "callee": callee,
        "arguments": [
            _buffer_edge(plan, formal, actual, pool_scope_counts)
            for formal, actual in arguments
        ],
        "results": [
            _buffer_edge(plan, formal, actual, pool_scope_counts)
            for formal, actual in results
        ],
        "memory_pools": encoded_pools,
    }
