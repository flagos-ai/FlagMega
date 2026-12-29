# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton pipeline control flow."""

from __future__ import annotations

from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import (
    _collect_trip_closes as _collect_trip_closes,
)
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import _Context as _Context
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import _handoff_index as _handoff_index
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import _split_drains as _split_drains
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import _static_bound as _static_bound
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import _substitute as _substitute
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import _top_level_region as _top_level_region
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import _trip_count as _trip_count
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import (
    _wrap_around_priming as _wrap_around_priming,
)
from flagmega.errors import CodegenError
from flagmega.ir import (
    Barrier,
    For,
    KernelInvoke,
    PipelineDrain,
    PipelineHandoff,
    PipelineStage,
    PrimFunctionCall,
    ProducerConsumerRegion,
    Sequential,
    synchronization_scope_name,
)


class PipelineControlFlow:
    def _visit_body(
        self,
        body: Sequential,
        role: str,
        context: _Context,
        region_path: tuple[str, ...],
        output: list[dict[str, object]],
    ) -> None:
        for statement in body.fields:
            if isinstance(statement, Sequential):
                self._visit_body(statement, role, context, region_path, output)
                continue
            if isinstance(statement, For):
                self._visit_loop(context, statement, role, region_path, output)
                continue
            if isinstance(statement, Barrier):
                # A producer partition reads global arenas the consumer wrote,
                # and the transfer pipe orders only the shared-memory slots it
                # hands over.  LowerTransferPipelineRegions keeps the hazard's
                # barrier in both bodies for that reason, so both roles emit
                # it rather than the consumer alone.
                output.append({
                    "kind": "barrier",
                    "scope": synchronization_scope_name(statement.scope),
                    "axis_group_axes": tuple(statement.axis_group_axes),
                    "after": tuple(statement.after),
                    "before": statement.before,
                    "hazards": tuple(statement.hazards),
                    "ranges": tuple(value.to_data() for value in statement.ranges),
                })
                continue
            if isinstance(statement, PipelineHandoff):
                handoff = self._handoff(
                    (*region_path, statement.handoff_id),
                    wrap_around=bool(statement.wrap_around),
                )
                output.append({
                    "kind": "handoff",
                    "handoff_id": statement.handoff_id,
                    "endpoint": handoff[
                        "writer_name" if role == "consumer" else "reader_name"
                    ],
                    "action": "commit" if role == "consumer" else "wait",
                    # A reusable slot must be released after it is consumed,
                    # or the next iteration's commit waits on a full pipe. A
                    # one-shot slot is never reused and needs no release.
                    #
                    # A wrap-around handoff is the exception: it guards the
                    # arena bytes the stages after it are about to refill, so
                    # releasing here -- immediately after the wait -- would
                    # let the next trip's commit proceed before those stages
                    # have run.  Its release is deferred to the end of the
                    # body instead, which is where the guarded work finishes.
                    "release": (bool(handoff.get("repeated")) or self.in_loop)
                               and role != "consumer"
                               and not statement.wrap_around,
                    # Deferred release for the wrap-around case above.
                    "deferred_release": (
                        bool(statement.wrap_around) and role != "consumer"
                    ),
                    # phase = (iter // capacity) % 2, so a reusable slot must
                    # advance its index with the loop or the next iteration
                    # waits on a phase the pipe has already passed.  The pipe
                    # indexes slots with i32 while a loop variable is i64.
                    #
                    # A wrap-around edge spans the trip boundary.  Its wait
                    # sits at the producer's head and its commit at the
                    # consumer's tail, so trip i's producer must be released
                    # by trip i-1's consumer: the consumer runs one index
                    # ahead, and a priming commit before the loop supplies
                    # index 0 for the first trip.  Using one index on both
                    # sides would make trip i wait on its own later commit.
                    "index": _handoff_index(
                        self.loop_variable,
                        ahead=bool(statement.wrap_around) and role == "consumer",
                    ),
                    # The enclosing loop reads this to emit the priming
                    # commit the first trip's wait depends on.
                    "wrap_around": bool(statement.wrap_around),
                    # The writer side of a reusable slot must acquire before
                    # committing, or a later trip's commit overruns a slot the
                    # reader has not released yet.
                    "acquire": (bool(handoff.get("repeated")) or self.in_loop)
                               and role == "consumer",
                })
                continue
            if isinstance(statement, PipelineDrain):
                output.append({
                    "kind": "drain",
                    "logical_stage": (*region_path, statement.stage_id),
                    "role": role,
                    "arena_reuse": bool(statement.arena_reuse),
                })
                if role == "consumer":
                    self.auxiliary_events.append({
                        "kind": "drain",
                        "logical_stage": (*region_path, statement.stage_id),
                        "role": "auxiliary",
                        "arena_reuse": bool(statement.arena_reuse),
                    })
                continue
            if isinstance(statement, PipelineStage):
                self._visit_pipeline_stage(role, statement, output, context, region_path)
                continue
            if isinstance(statement, (PrimFunctionCall, KernelInvoke)):
                if role != "consumer":
                    raise CodegenError(
                        "A pipeline producer body may contain calls only through "
                        "PipelineStage."
                    )
                self._visit_call(statement, role, context, output, staged=False)
                continue
            raise CodegenError(
                f"Pipeline source generation does not support "
                f"{type(statement).__name__} in @{context.function_name}; lower "
                "structured task control flow to explicit source-schedule nodes."
            )

    def _visit_loop(self, context, statement, role, region_path, output):
        # A structured loop keeps its body as one region: emit the body
        # once, nested inside a loop event, so the generated source
        # repeats it per iteration instead of unrolling the schedule.
        # The region marker's own body is empty: the loop's calls live
        # in the body function's ExecutionFunction. Visit that body so
        # the generated loop actually executes one iteration's work.
        from ..loop_carry import loop_copy
        from ..loop_iv import loop_variable_identifier
        caller_binding = self.bindings[context.function_name]
        buffers = caller_binding['call_abi'].get('loop_buffers', {})
        def copies(source_field, result_field, statement=statement, buffers=buffers, caller_binding=caller_binding):
            events = []
            for carry in statement.carry_bindings:
                event = loop_copy(
                    buffers[getattr(carry,source_field)],
                    buffers[getattr(carry,result_field)],
                    module=self.module,
                    caller_binding=caller_binding,
                    active_loop_vars=self.active_loop_vars,
                )
                for key in ('source','source_offset','result','result_offset','active','writer_active','value'):
                    if isinstance(event.get(key),str):
                        event[key] = _substitute(event[key], context.actual_by_formal)
                events.append(event)
            return events
        carry_barrier = {'kind':'barrier','scope':synchronization_scope_name(statement.carry_scope),
                         'axis_group_axes':(), 'loop_carry':True}
        carry_prologue = [*copies('initial','current'), carry_barrier] if statement.carry_bindings else []
        nested: list[dict[str, object]] = []
        loop_local = loop_variable_identifier(statement.loop_var.name)
        outer_in_loop = self.in_loop
        outer_loop_variable = self.loop_variable
        outer_active_loop_vars = self.active_loop_vars
        outer_loop_trips = self.loop_trips
        self.in_loop = True
        self.loop_variable = loop_local
        self.active_loop_vars = {**outer_active_loop_vars, statement.loop_var.name: loop_local}
        self.loop_trips = _trip_count(
            _static_bound(statement.domain.start),
            _static_bound(statement.domain.stop),
            _static_bound(statement.domain.step),
        )
        region_body = statement.body
        if statement.body_function and not getattr(region_body, "fields", ()):
            callee = self.module.execution_function_map.get(statement.body_function)
            if callee is None:
                raise CodegenError(
                    "A structured loop references unmaterialized "
                    f"@{statement.body_function}."
                )
            region = _top_level_region(callee.body, callee.name) or callee.body
            if isinstance(region, ProducerConsumerRegion):
                # The body's own producer side belongs to its transfer
                # pipeline, which this loop does not re-establish.
                raise CodegenError(
                    f"Structured loop body @{callee.name} owns a transfer "
                    "pipeline; lower it to a callable region first."
                )
            region_body = region
        try:
            self._visit_body(
                region_body, role, context,
                (*region_path, statement.loop_var.name), nested,
            )
            if statement.carry_bindings:
                nested.append(carry_barrier)
                nested.extend(copies('yielded','staging'))
                nested.append(carry_barrier)
                nested.extend(copies('staging','current'))
                nested.append(carry_barrier)
        finally:
            self.in_loop = outer_in_loop
            self.loop_variable = outer_loop_variable
            self.active_loop_vars = outer_active_loop_vars
            self.loop_trips = outer_loop_trips
        # A trip-scoped stream closes once after the final trip, and
        # `tle.pipe.drain` requires that close to precede it in the
        # same async task, so the matching drain moves out with it.
        trips = _trip_count(
            _static_bound(statement.domain.start),
            _static_bound(statement.domain.stop),
            _static_bound(statement.domain.step),
        )
        hoisted = (
            _collect_trip_closes(nested, trips)
            if role == "producer" else []
        )
        nested, hoisted_drains = _split_drains(nested)
        for event in nested:
            hoisted_drains.extend(event.get("trip_scoped_drains") or ())
        # A wrap-around handoff orders each trip's producer against
        # the previous trip's consumer.  The first trip has no
        # previous one, so prime the slot here: without it the loop
        # cannot start, and with it every trip waits on a commit
        # that has already happened.  The handoff may belong to a
        # callee, which instantiates it into this schedule, so the
        # instantiated registry is what names the endpoints.
        if role == "consumer":
            output.extend(_wrap_around_priming(self.handoffs))

        output.append({
            "kind": "loop",
            "call": f"{context.function_name}.{statement.loop_var.name}",
            "loop_var": loop_local,
            # The manifest is JSON, so publish plain bounds rather
            # than DimConst objects.
            "start": _static_bound(statement.domain.start),
            "stop": _static_bound(statement.domain.stop),
            "step": _static_bound(statement.domain.step),
            "body_function": statement.body_function,
            "iter_args": tuple(value.name for value in statement.iter_args),
            "yield_values": tuple(value.name for value in statement.yield_values),
            "events": nested,
            **({'prologue_events':carry_prologue,
                'epilogue_events':[*copies('current','result'),carry_barrier]}
               if statement.carry_bindings else {}),
        })
        # The loop ran every trip's acquire/commit on one pipe
        # instance, so each trip-scoped writer closes exactly once,
        # after the final trip, at the iteration the stream reached.
        output.extend(hoisted)
        output.extend(hoisted_drains)
