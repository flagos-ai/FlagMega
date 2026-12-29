# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Schedule typed pipeline stages and nested producer and consumer events."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from flagmega.abi.memory.descriptor_resources import DescriptorResources
from flagmega.compiler.core.codegen.triton.programs.pipeline.call_events import PipelineCallEvents as PipelineCallEvents
from flagmega.compiler.core.codegen.triton.programs.pipeline.control_flow import (
    PipelineControlFlow as PipelineControlFlow,
)
from flagmega.compiler.core.codegen.triton.programs.pipeline.leaf_calls import PipelineLeafCalls as PipelineLeafCalls
from flagmega.compiler.core.codegen.triton.programs.pipeline.leaf_channels import (
    _materialize_leaf_channels as _materialize_leaf_channels,
)
from flagmega.compiler.core.codegen.triton.programs.pipeline.stage_events import (
    PipelineStageEvents as PipelineStageEvents,
)
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import (
    KernelEventFactory as KernelEventFactory,
)
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import (
    PipelineTransferEmitter as PipelineTransferEmitter,
)
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import (
    _append_deferred_releases as _append_deferred_releases,
)
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import (
    _collect_trip_closes as _collect_trip_closes,
)
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import _Context as _Context
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import (
    _execution_shared_buffers as _execution_shared_buffers,
)
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import _handoff_index as _handoff_index
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import _identifier as _identifier
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import _join_arguments as _join_arguments
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import _post_loop_closes as _post_loop_closes
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import _split_drains as _split_drains
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import (
    _stage_commits_per_trip as _stage_commits_per_trip,
)
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import _static_bound as _static_bound
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import _substitute as _substitute
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import _top_level_region as _top_level_region
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import _trip_count as _trip_count
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import _triton_dtype as _triton_dtype
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import (
    _wrap_around_priming as _wrap_around_priming,
)
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import (
    function_call_storage_roots as function_call_storage_roots,
)
from flagmega.errors import CodegenError, IRSchemaError
from flagmega.ir import IRModule, ProducerConsumerRegion, Sequential, verify_buffer_plan


class _PipelineSourceBuilder(
    PipelineControlFlow, PipelineStageEvents, PipelineCallEvents, PipelineLeafCalls, PipelineTransferEmitter,
):
    def __init__(
        self,
        module: IRModule,
        bindings: Mapping[str, Mapping[str, object]],
        encoded_calls: Mapping[str, list[dict[str, object]]],
        kernel_event_factory: KernelEventFactory,
        function_builder: Callable,
        descriptor_instantiator: Callable,
        pool_abis: Mapping[str, Mapping] | None = None,
        has_offset_tables: bool = False,
    ) -> None:
        self.module = module
        self.bindings = bindings
        self.encoded_calls = encoded_calls
        self.kernel_event_factory = kernel_event_factory
        self.function_builder = function_builder
        self.descriptor_instantiator = descriptor_instantiator
        self.pool_abis = {} if pool_abis is None else pool_abis
        self.has_offset_tables = has_offset_tables
        self.descriptor_specs = DescriptorResources()
        self.function_instances: dict[tuple[str, ...], dict[str, object]] = {}
        self.drained_stage_ids: set[str] = set()
        self.stages: list[dict[str, object]] = []
        self.stage_by_key: dict[tuple[str, ...], dict[str, object]] = {}
        self.logical_stage_leaves: dict[tuple[str, ...], tuple[str, ...]] = {}
        self.handoffs: list[dict[str, object]] = []
        self.in_loop = False
        self.loop_variable = None
        self.active_loop_vars: dict[str, str] = {}
        self.loop_trips = 0
        # True when this function itself receives a bank row index to forward.
        self.row_index_formal = False
        self._deferred_drains: dict[str, list[dict[str, object]]] = {}
        self.handoff_by_key: dict[tuple[str, ...], dict[str, object]] = {}
        self.event_cache: dict[tuple[str, ...], dict[str, object]] = {}
        self.consumer_events: list[dict[str, object]] = []
        self.producer_events: list[dict[str, object]] = []
        self.auxiliary_events: list[dict[str, object]] = []
        self.auxiliary_event_keys: set[tuple[str, ...]] = set()
        self.incoming_readiness = None
        self.incoming_readiness_uses = 0
        self.host_scope = False

    def build(
        self, region: ProducerConsumerRegion | Sequential, context: _Context
    ) -> dict[str, object]:
        self._visit_body(
            region.consume_body if isinstance(region, ProducerConsumerRegion) else region, "consumer", context,
            (context.function_name,), self.consumer_events,
        )
        if isinstance(region, ProducerConsumerRegion):
            self._visit_body(
                region.produce_body, "producer", context,
                (context.function_name,), self.producer_events,
            )
        if isinstance(region, ProducerConsumerRegion) and not self.stages:
            raise CodegenError(
                f"Pipeline entry @{context.function_name} has no leaf transfer stage."
            )
        if self.incoming_readiness is not None and self.incoming_readiness_uses != 1:
            raise CodegenError("Imported readiness must be consumed once at its typed mutable transfer.")
        # A wrap-around wait guards the arena bytes this body's own later
        # stages refill, so its release belongs after them, not next to the
        # wait.  Each role body is appended to independently because the
        # handoff is rendered in whichever body contains it.
        self.producer_events = _append_deferred_releases(self.producer_events)
        self.auxiliary_events = _append_deferred_releases(self.auxiliary_events)
        self._resolve_drains(self.consumer_events)
        self._resolve_drains(self.producer_events)
        self._resolve_drains(self.auxiliary_events)
        # When the caller repeats this function once per loop trip, its pipe
        # streams close in the caller after the final trip; a drain cannot
        # precede that close from inside this body, so defer it upward.
        if self.in_loop:
            # Every drain follows its stream's close out of the loop: one
            # pipe instance serves all trips, so the close is after the loop
            # and `tle.pipe.drain` needs it in the same async task.  Arena
            # hazards that need per-trip waiting are handoffs instead.
            self.producer_events, producer_drains = _split_drains(
                self.producer_events
            )
            self.consumer_events, consumer_drains = _split_drains(
                self.consumer_events
            )
            self.auxiliary_events, auxiliary_drains = _split_drains(
                self.auxiliary_events
            )
            self._deferred_drains = {
                "producer": producer_drains,
                "consumer": consumer_drains,
                "auxiliary": auxiliary_drains,
            }
        producer_warps = {int(value["producer_warps"]) for value in self.stages}
        producer_registers = {
            int(value["producer_registers"]) for value in self.stages
        }
        if len(producer_warps) > 1 or len(producer_registers) > 1:
            raise CodegenError(
                "One producer task cannot combine stages with different worker "
                "warp/register contracts."
            )
        auxiliary_stages = [
            value for value in self.stages
            if value["auxiliary_consumer"] is not None
        ]
        auxiliary_warps = {
            int(value["auxiliary_consumer"]["warps"])
            for value in auxiliary_stages
        }
        auxiliary_registers = {
            int(value["auxiliary_consumer"]["registers"])
            for value in auxiliary_stages
        }
        if (
            len(auxiliary_warps) > 1
            or len(auxiliary_registers) > 1
        ):
            raise CodegenError(
                "One auxiliary consumer task cannot combine stages with "
                "different warp/register contracts."
            )
        shared_arena_required_nbytes = max((
            int(workspace["offset_bytes"]) + int(workspace["nbytes"])
            for stage in self.stages
            for workspace in stage["workspaces"]
        ), default=0)
        shared_arena_alignment_bytes = max((
            max(int(workspace["alignment_bytes"]),
                int(workspace["allocation_alignment_bytes"]))
            for stage in self.stages
            for workspace in stage["workspaces"]
        ), default=16)
        shared_arena_nbytes = 0
        if shared_arena_required_nbytes:
            shared_space = next(
                value for value in verify_buffer_plan(self.module).memory_spaces
                if value.name == "shared"
            )
            try:
                shared_arena_nbytes = shared_space.allocation_bytes(
                    shared_arena_required_nbytes
                )
            except IRSchemaError as error:
                raise CodegenError(
                    "Triton Shared arena allocation violates the target "
                    f"memory-space contract: {error}"
                ) from error
        return {
            "schema": "flagmega.triton-pipeline-source-schedule/v3",
            "drained_stage_ids": tuple(sorted(self.drained_stage_ids)),
            "stages": self.stages,
            "handoffs": self.handoffs,
            "consumer_events": self.consumer_events,
            "producer_events": self.producer_events,
            "auxiliary_events": self.auxiliary_events,
            # Writers whose stream stays open across loop trips; the caller
            # closes each once after the final trip.
            "trip_scoped_drains": self._deferred_drains,
            "trip_scoped_closes": [
                *_post_loop_closes(self.producer_events, 1),
                *(
                    close
                    for event in self.producer_events
                    for close in (event.get("trip_scoped_closes") or ())
                ),
            ],
            "consumer_endpoints": [
                *(
                    str(channel["reader_name"])
                    for stage in self.stages
                    for channel in stage["channels"]
                ),
                *(
                    str(workspace["variable"])
                    for stage in self.stages
                    for workspace in stage["consumer_workspaces"]
                ),
                *(
                    str(endpoint)
                    for stage in self.stages
                    if stage["auxiliary_consumer"] is not None
                    for endpoint in stage["auxiliary_consumer"][
                        "primary_endpoints"
                    ]
                ),
                *(
                    str(value["writer_name"])
                    for value in self.handoffs
                    if value["semantic"]
                ),
            ],
            "producer_endpoints": [
                *(
                    str(channel["writer_name"])
                    for stage in self.stages
                    for channel in stage["channels"]
                ),
                *(
                    str(value["reader_name"])
                    for value in self.handoffs
                    if value["semantic"]
                ),
                *(('_flagmega_incoming_source_reader',) if self.incoming_readiness is not None else ()),
            ],
            "auxiliary_endpoints": [
                str(endpoint)
                for stage in self.stages
                if stage["auxiliary_consumer"] is not None
                for endpoint in stage["auxiliary_consumer"]["endpoints"]
            ],
            "shared_arena_nbytes": shared_arena_nbytes,
            "shared_arena_alignment_bytes": shared_arena_alignment_bytes,
            "shared_arena_required_nbytes": shared_arena_required_nbytes,
            "producer_warps": producer_warps.pop() if producer_warps else None,
            "producer_registers": producer_registers.pop() if producer_registers else None,
            "auxiliary_consumer_warps": (
                None if not auxiliary_warps else auxiliary_warps.pop()
            ),
            "auxiliary_consumer_registers": (
                None if not auxiliary_registers else auxiliary_registers.pop()
            ),
        }
