# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Emit transfer events and reuse pipeline handoffs and resources."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from flagmega.compiler.core.codegen.triton.programs.pipeline.drains import (
    _append_deferred_releases as _append_deferred_releases,
)
from flagmega.compiler.core.codegen.triton.programs.pipeline.drains import _collect_trip_closes as _collect_trip_closes
from flagmega.compiler.core.codegen.triton.programs.pipeline.drains import _handoff_index as _handoff_index
from flagmega.compiler.core.codegen.triton.programs.pipeline.drains import _induction_formal as _induction_formal
from flagmega.compiler.core.codegen.triton.programs.pipeline.drains import _post_loop_closes as _post_loop_closes
from flagmega.compiler.core.codegen.triton.programs.pipeline.drains import _split_drains as _split_drains
from flagmega.compiler.core.codegen.triton.programs.pipeline.drains import (
    _stage_commits_per_trip as _stage_commits_per_trip,
)
from flagmega.compiler.core.codegen.triton.programs.pipeline.drains import _static_bound as _static_bound
from flagmega.compiler.core.codegen.triton.programs.pipeline.drains import _trip_count as _trip_count
from flagmega.compiler.core.codegen.triton.programs.pipeline.drains import _wrap_around_priming as _wrap_around_priming
from flagmega.compiler.core.codegen.triton.programs.pipeline.drains import (
    source_signature_probe as source_signature_probe,
)
from flagmega.compiler.core.codegen.triton.programs.pipeline.history import (
    _elide_redundant_source_barriers as _elide_redundant_source_barriers,
)
from flagmega.compiler.core.codegen.triton.programs.pipeline.history import (
    _fixed_context_across_calls as _fixed_context_across_calls,
)
from flagmega.compiler.core.codegen.triton.programs.pipeline.history import (
    _issue_historical_attention_tiles as _issue_historical_attention_tiles,
)
from flagmega.compiler.core.codegen.triton.programs.pipeline.resource_reuse import (
    _bind_reused_ring as _bind_reused_ring,
)
from flagmega.compiler.core.codegen.triton.programs.pipeline.resource_reuse import (
    _reuse_entry_handoffs as _reuse_entry_handoffs,
)
from flagmega.compiler.core.codegen.triton.programs.pipeline.resource_reuse import (
    _reuse_pipeline_stage_rings as _reuse_pipeline_stage_rings,
)
from flagmega.compiler.core.codegen.triton.programs.pipeline.resource_reuse import (
    _reuse_straight_line_resources as _reuse_straight_line_resources,
)
from flagmega.compiler.core.codegen.triton.programs.pipeline.resource_reuse import (
    _rewrite_reused_pipeline_resources as _rewrite_reused_pipeline_resources,
)
from flagmega.compiler.core.codegen.triton.programs.pipeline.resource_reuse import _same_bf16_ring as _same_bf16_ring
from flagmega.compiler.core.codegen.triton.programs.pipeline.resource_reuse import (
    _workspace_geometry as _workspace_geometry,
)
from flagmega.compiler.core.codegen.triton.programs.pipeline.storage import (
    _execution_shared_buffers as _execution_shared_buffers,
)
from flagmega.compiler.core.codegen.triton.programs.pipeline.storage import _identifier as _identifier
from flagmega.compiler.core.codegen.triton.programs.pipeline.storage import _join_arguments as _join_arguments
from flagmega.compiler.core.codegen.triton.programs.pipeline.storage import _substitute as _substitute
from flagmega.compiler.core.codegen.triton.programs.pipeline.storage import _top_level_region as _top_level_region
from flagmega.compiler.core.codegen.triton.programs.pipeline.storage import _triton_dtype as _triton_dtype
from flagmega.compiler.core.codegen.triton.programs.pipeline.storage import (
    function_call_storage_roots as function_call_storage_roots,
)
from flagmega.errors import CodegenError
from flagmega.ir import Buffer

KernelEventFactory = Callable[
    [
        str,
        Mapping[str, object],
        Mapping[str, str],
        Mapping[str, tuple[str, int]],
        tuple[str, ...],
        list[Mapping[str, object]],
    ],
    dict[str, object],
]


@dataclass(frozen=True)
class _Context:
    function_name: str
    actual_by_formal: Mapping[str, str]
    storage_roots: Mapping[str, tuple[str, int]]
    shared_by_name: Mapping[str, Buffer]
    call_path: tuple[str, ...]


class PipelineTransferEmitter:
    def _auxiliary_consumer_plan(
        self,
        key: tuple[str, ...],
        encoded: Mapping[str, object],
        channels: list[dict[str, object]],
        workspaces: list[dict[str, object]],
        consumer_indices: set[int],
    ) -> dict[str, object] | None:
        contract = encoded["pipeline_contract"].get("auxiliary_consumer")
        prepared = encoded.get("pipeline_auxiliary_consumer")
        if contract is None:
            if prepared is not None:
                raise CodegenError(
                    "Prepared auxiliary consumer has no typed contract."
                )
            return None
        if not isinstance(contract, Mapping) or not isinstance(prepared, Mapping):
            raise CodegenError(
                "Auxiliary consumer requires matching typed and prepared ABI."
            )
        try:
            channel_indices = tuple(
                int(value) for value in contract["channel_indices"]
            )
            workspace_indices = tuple(
                int(value)
                for value in contract.get(
                    "consumer_shared_workspace_indices", ()
                )
            )
        except (KeyError, TypeError, ValueError) as error:
            raise CodegenError(
                "Auxiliary consumer has invalid channel/workspace indices."
            ) from error
        if (
            not channel_indices
            or len(set(channel_indices)) != len(channel_indices)
            or any(index < 0 or index >= len(channels) for index in channel_indices)
            or len(set(workspace_indices)) != len(workspace_indices)
            or any(index not in consumer_indices for index in workspace_indices)
            or tuple(prepared.get("channel_indices", ())) != channel_indices
            or tuple(prepared.get("consumer_shared_workspace_indices", ()))
            != workspace_indices
        ):
            raise CodegenError(
                "Auxiliary consumer ownership differs from its prepared helper ABI."
            )
        parameters = encoded.get("parameters")
        if not isinstance(parameters, Mapping):
            raise CodegenError(
                "Auxiliary consumer requires implementation worker parameters."
            )
        try:
            warps = int(parameters["auxiliary_consumer_warps"])
            registers = int(parameters["auxiliary_consumer_registers"])
        except (KeyError, TypeError, ValueError) as error:
            raise CodegenError(
                "Auxiliary consumer requires integer warp/register resources."
            ) from error
        if warps <= 0 or registers <= 0:
            raise CodegenError(
                "Auxiliary consumer warp/register resources must be positive."
            )
        start = self._handoff((*key, "auxiliary", "start"))
        done = self._handoff((*key, "auxiliary", "done"))
        start["semantic"] = False
        done["semantic"] = False
        selected_channels = [channels[index] for index in channel_indices]
        selected_workspaces = [workspaces[index] for index in workspace_indices]
        return {
            "channel_indices": channel_indices,
            "consumer_shared_workspace_indices": workspace_indices,
            "primary_endpoints": (
                start["writer_name"], done["reader_name"],
            ),
            "endpoints": (
                *(value["reader_name"] for value in selected_channels),
                start["reader_name"],
                done["writer_name"],
                *(value["variable"] for value in selected_workspaces),
            ),
            "drain_endpoints": tuple(
                value["reader_name"] for value in selected_channels
            ),
            "warps": warps,
            "registers": registers,
        }

    def _append_auxiliary_event(
        self,
        key: tuple[str, ...],
        event: Mapping[str, object],
        stage: Mapping[str, object],
    ) -> None:
        auxiliary = stage["auxiliary_consumer"]
        if auxiliary is None or key in self.auxiliary_event_keys:
            return
        prepared = event.get("pipeline_auxiliary_consumer")
        if not isinstance(prepared, Mapping):
            raise CodegenError(
                "Auxiliary consumer stage has no prepared helper ABI."
            )
        endpoints = tuple(str(value) for value in auxiliary["endpoints"])
        if len(endpoints) != len(tuple(prepared.get("parameters", ()))):
            raise CodegenError(
                "Auxiliary consumer endpoint arity differs from its helper ABI."
            )
        self.auxiliary_events.append({
            **event,
            "kind": "pipeline_kernel_call",
            "role": "auxiliary_consumer",
            "symbol": f"{event['symbol']}__auxiliary_consumer",
            "arguments": _join_arguments(endpoints, str(event["arguments"])),
        })
        self.auxiliary_event_keys.add(key)

    def _handoff(
        self, key: tuple[str, ...], *, wrap_around: bool = False
    ) -> dict[str, object]:
        existing = self.handoff_by_key.get(key)
        if existing is not None:
            return existing
        stem = _identifier("__".join(key))
        handoff = {
            "id": f"handoff_{len(self.handoffs)}_{stem}",
            "pipe_name": f"_flagmega_{stem}_handoff",
            "reader_name": f"_flagmega_{stem}_handoff_reader",
            "writer_name": f"_flagmega_{stem}_handoff_writer",
            "semantic": True,
            # A handoff inside a structured loop is performed once per
            # iteration, so a one-shot slot would be consumed by the first
            # iteration and the next would wait on it forever.
            "repeated": self.in_loop,
            # This edge's producer side waits for the *previous* trip's
            # consumer, so the first trip has no predecessor and the pipe is
            # primed with one commit before the loop.
            "wrap_around": bool(wrap_around),
        }
        self.handoffs.append(handoff)
        self.handoff_by_key[key] = handoff
        return handoff

    def _resolve_drains(self, events: list[dict[str, object]]) -> None:
        resolved = []
        for event in events:
            if event["kind"] == "loop":
                # A loop's nested events are part of the same role body, so
                # their drains resolve against the same stage leaves.
                nested_events = list(event["events"])
                self._resolve_drains(nested_events)
                event["events"] = tuple(nested_events)
                resolved.append(event)
                continue
            if event["kind"] != "drain":
                resolved.append(event)
                continue
            key = tuple(str(value) for value in event.pop("logical_stage"))
            try:
                leaves = self.logical_stage_leaves[key]
            except KeyError as error:
                raise CodegenError(
                    f"Pipeline drain references unknown logical stage {key}."
                ) from error
            by_id = {str(value["id"]): value for value in self.stages}
            role = event.pop("role")
            self.drained_stage_ids.update(leaves)
            endpoints = []
            for leaf in leaves:
                stage = by_id[leaf]
                auxiliary = stage["auxiliary_consumer"]
                if role == "producer":
                    endpoints.extend(
                        channel["writer_name"] for channel in stage["channels"]
                    )
                elif role == "auxiliary":
                    if auxiliary is not None:
                        endpoints.extend(auxiliary["drain_endpoints"])
                else:
                    excluded = (
                        set(auxiliary["channel_indices"])
                        if auxiliary is not None else set()
                    )
                    endpoints.extend(
                        channel["reader_name"]
                        for index, channel in enumerate(stage["channels"])
                        if index not in excluded
                    )
            if endpoints:
                event["endpoints"] = [str(value) for value in endpoints]
                resolved.append(event)
        events[:] = resolved
