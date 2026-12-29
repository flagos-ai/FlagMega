# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton pipeline storage."""

from __future__ import annotations

import keyword
import re
from collections.abc import Mapping

from flagmega.abi.memory.pool_abi import emit_pool_scope_base
from flagmega.errors import CodegenError
from flagmega.ir import Buffer, ProducerConsumerRegion, Sequential, execution_calls_of


def function_call_storage_roots(
    caller_binding: Mapping[str, object],
    callee_binding: Mapping[str, object],
    event: Mapping[str, object],
    caller_roots: Mapping[str, tuple[str, int]],
) -> dict[str, tuple[str, int]]:
    """Propagate verified physical storage roots through one function call."""

    edges = {
        str(edge["formal"]): edge
        for edge in (*event["arguments"], *event["results"])
    }
    result: dict[str, tuple[str, int]] = {}
    for argument in callee_binding["arguments"]:
        formal_buffer = str(argument["buffer"])
        try:
            edge = edges[formal_buffer]
        except KeyError as error:
            raise CodegenError(
                f"TIR nested call {event['call']!r} has no storage edge for "
                f"callee buffer {formal_buffer!r}."
            ) from error
        if edge.get("actual_runtime_value_kind") != "pointer":
            continue
        actual_abi = edge["actual_abi"]
        local_root = str(
            actual_abi.get("source_root_argument") or edge["actual_runtime_argument"]
        )
        try:
            root_name, root_offset = caller_roots[local_root]
        except KeyError as error:
            raise CodegenError(
                f"TIR nested call {event['call']!r} cannot resolve caller "
                f"storage root {local_root!r}."
            ) from error
        storage = str(actual_abi.get("storage"))
        byte_offset = (
            int(actual_abi.get("pool_byte_offset", 0))
            if bool(actual_abi.get("pooled", False))
            else 0
        )
        result[str(argument["name"])] = (
            root_name, root_offset + byte_offset
        )

    caller_pools = {
        str(pool["storage"]): pool
        for pool in caller_binding["pools"]
    }
    caller_typed_views = {
        (str(view["storage"]), str(view["dtype"])): view
        for view in caller_binding.get("source_root_views", ())
    }
    callee_typed_views = tuple(callee_binding.get("source_root_views", ()))
    frames = {
        str(frame["memory_space"]): frame
        for frame in event["memory_pools"]
    }
    for pool in callee_binding["pools"]:
        storage = str(pool["storage"])
        local_views = tuple(view for view in callee_typed_views if str(view["storage"]) == storage)
        if local_views:
            from flagmega.abi.memory.source_roots import source_root_call_binding

            for local_view in local_views:
                caller_view = caller_typed_views.get((storage, str(local_view["dtype"])))
                if caller_view is None:
                    raise CodegenError(
                        f"TIR nested call {event['call']!r} has no caller typed root "
                        f"for {storage}/{local_view['dtype']}."
                    )
                typed_binding = source_root_call_binding(caller_binding, local_view, event)
                root_name, root_offset = caller_roots[str(caller_view["name"])]
                result[str(local_view["name"])] = (
                    root_name,
                    root_offset + int(typed_binding["byte_offset"]),
                )
            continue
        try:
            caller_pool = caller_pools[storage]
            caller_pool_name = str(caller_pool["name"])
            root_name, root_offset = caller_roots[caller_pool_name]
        except KeyError as error:
            raise CodegenError(
                f"TIR nested call {event['call']!r} cannot bind callee "
                f"{storage!r} storage."
            ) from error
        frame = frames.get(storage)
        if frame is not None:
            root_name = emit_pool_scope_base(caller_pool, root_name)
            root_offset += int(frame["offset"])
        result[str(pool["name"])] = (root_name, root_offset)
    return result


def _top_level_region(
    body: Sequential, function_name: str
) -> ProducerConsumerRegion | None:
    regions = tuple(
        value for value in body.fields if isinstance(value, ProducerConsumerRegion)
    )
    if not regions:
        return None
    if len(body.fields) != 1 or len(regions) != 1:
        raise CodegenError(
            f"Pipeline function @{function_name} must contain exactly one "
            "top-level ProducerConsumerRegion."
        )
    return regions[0]


def _execution_shared_buffers(function) -> tuple[Buffer, ...]:
    result: list[Buffer] = []
    seen: set[str] = set()
    for call in execution_calls_of(function):
        for buffer in call.shared_workspace_buffers:
            if buffer.name not in seen:
                seen.add(buffer.name)
                result.append(buffer)
    return tuple(result)


def _substitute(expression: str, values: Mapping[str, str]) -> str:
    if expression in values:
        return values[expression]
    names = tuple(sorted(values, key=len, reverse=True))
    if not names:
        return expression
    pattern = re.compile(
        r"(?<![A-Za-z0-9_])(" + "|".join(map(re.escape, names))
        + r")(?![A-Za-z0-9_])"
    )
    return pattern.sub(lambda match: f"({values[match.group(1)]})", expression)


def _identifier(value: str) -> str:
    stem = re.sub(r"[^a-zA-Z0-9_]+", "_", value).strip("_").lower()
    if not stem:
        raise CodegenError("Pipeline source identity cannot be empty.")
    if stem[0].isdigit() or keyword.iskeyword(stem):
        stem = f"pipeline_{stem}"
    return stem


def _triton_dtype(value: str) -> str:
    mapping = {
        "bfloat16": "tl.bfloat16",
        "float16": "tl.float16",
        "float32": "tl.float32",
        "int8": "tl.int8",
        "uint8": "tl.uint8",
        "int16": "tl.int16",
        "int32": "tl.int32",
        "int64": "tl.int64",
    }
    try:
        return mapping[value]
    except KeyError as error:
        raise CodegenError(
            f"Pipeline Shared workspace has unsupported Triton dtype {value!r}."
        ) from error


def _join_arguments(first: list[str], rest: str) -> str:
    prefix = ", ".join(first)
    if not prefix:
        return rest
    return prefix if not rest else f"{prefix}, {rest}"
