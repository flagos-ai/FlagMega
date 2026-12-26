# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Call ABI schema identities and physical buffer bindings."""

from __future__ import annotations

from flagmega.errors import CodegenError

CALL_ABI_SCHEMA = "flagmega.triton-call-abi/v1"


LOCAL_BUFFER_ABI_SCHEMA = "flagmega.local-buffer-abi/v2"


FUNCTION_CALL_ABI_SCHEMA = "flagmega.function-call-abi/v2"


def _function_value_binding(
    plan, node_id, buffer_ids, pool_scope_counts
) -> dict[str, object]:
    from flagmega.abi.package.local_buffer_abi import describe_local_buffer_abi

    return {
        "value": str(node_id),
        "buffers": [
            {
                "buffer": str(buffer_id),
                "abi": describe_local_buffer_abi(
                    plan.buffer_map[str(buffer_id)],
                    plan,
                    pool_scope_count=pool_scope_counts.get(
                        plan.buffer_map[str(buffer_id)].mem_span.buffer.memory_space,
                        1,
                    ),
                ),
            }
            for buffer_id in buffer_ids
        ],
    }


def _buffer_edge(
    plan, formal: str, actual: str, pool_scope_counts
) -> dict[str, object]:
    from flagmega.abi.package.local_buffer_abi import describe_local_buffer_abi

    try:
        formal_buffer = plan.buffer_map[formal]
        actual_buffer = plan.buffer_map[actual]
    except KeyError as error:
        raise CodegenError(
            f"Nested function call references unknown buffer {error.args[0]!r}."
        ) from error
    return {
        "formal": formal,
        "actual": actual,
        "formal_abi": describe_local_buffer_abi(
            formal_buffer,
            plan,
            pool_scope_count=pool_scope_counts.get(
                formal_buffer.mem_span.buffer.memory_space, 1
            ),
        ),
        "actual_abi": describe_local_buffer_abi(
            actual_buffer,
            plan,
            pool_scope_count=pool_scope_counts.get(
                actual_buffer.mem_span.buffer.memory_space, 1
            ),
        ),
    }
