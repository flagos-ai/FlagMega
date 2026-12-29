# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton pipeline call events."""

from __future__ import annotations

from flagmega.abi.memory.function_pool_abi import ROW_INDEX, function_pool_actuals, function_pool_aliases
from flagmega.abi.programs.pipeline_function_abi import descriptor_requests, instantiate_resources
from flagmega.compiler.core.codegen.triton.programs.function_call import emit_function_call_arguments
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import _Context as _Context
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import (
    _execution_shared_buffers as _execution_shared_buffers,
)
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import _identifier as _identifier
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import _join_arguments as _join_arguments
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import (
    _stage_commits_per_trip as _stage_commits_per_trip,
)
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import _substitute as _substitute
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import _top_level_region as _top_level_region
from flagmega.compiler.core.codegen.triton.programs.pipeline_transfer_emit import (
    function_call_storage_roots as function_call_storage_roots,
)
from flagmega.errors import CodegenError
from flagmega.ir import PrimFunctionCall, kernel_dispatch_of


class PipelineCallEvents:
    def _visit_call(
        self,
        call: PrimFunctionCall,
        role: str,
        context: _Context,
        output: list[dict[str, object]],
        *,
        staged: bool,
        source_readiness=None,
        incoming_reader=None,
    ) -> None:
        primitive = self.module.kernel_callable_map.get(call.callee)
        if primitive is not None:
            return self._visit_primitive_call(primitive, call, role, staged, source_readiness, output, context)

        execution = self.module.execution_function_map.get(call.callee)
        if execution is None:
            raise CodegenError(
                f"Pipeline call {call.call_id!r} references unknown @{call.callee}."
            )
        nested = self._nested_context(context, call, execution.name)
        region = _top_level_region(execution.body, execution.name)
        if not self.host_scope and staged != (region is not None):
            raise CodegenError(
                f"Call {call.call_id!r} PipelineStage placement differs from "
                f"ExecutionFunction @{execution.name}."
            )
        key = (*context.call_path, call.call_id)
        instance = self.function_instances.get(key)
        definition = self.function_builder(execution.name, self.in_loop, source_readiness)
        if instance is None:
            if self.host_scope:
                if role != 'consumer' or staged or source_readiness is not None:
                    raise CodegenError('A host call cannot transport CTA pipeline state.')
                resources, names = {'stages': [], 'handoffs': []}, {}
            else:
                resources, names = instantiate_resources(
                    definition["schedule"], nested.shared_by_name,
                    f"_flagmega_{_identifier('__'.join(key))}",
                )
            if source_readiness is not None:
                if not incoming_reader:
                    raise CodegenError("An imported readiness formal lacks a caller reader endpoint.")
                names['_flagmega_incoming_source_reader'] = incoming_reader
            self.stages.extend(resources["stages"])
            # A callee invoked from a structured loop performs its handoffs
            # once per iteration, so their slots must be reusable.
            self.handoffs.extend(
                {**value, "repeated": True} if self.in_loop else value
                for value in resources["handoffs"]
            )
            descriptor_binding_start = len(self.descriptor_specs.argument_bindings)
            descriptors = self.descriptor_instantiator(
                {"host_tensor_descriptor_requests": descriptor_requests(
                    definition["host_tensor_descriptor_specs"])},
                nested.storage_roots, self.descriptor_specs, key,
            )
            actuals = [
                nested.actual_by_formal[str(formal)]
                for formal in self.bindings[execution.name]["signature"]
                if formal not in function_pool_aliases(self.pool_abis.get(execution.name))
            ]
            pool_actuals = function_pool_actuals(
                self.bindings[context.function_name], call, self.pool_abis.get(execution.name),
                context.actual_by_formal, has_tables=self.has_offset_tables,
                # Inside a counted loop the callee's bank row is the trip.
                # A function between the loop and the bank user receives the
                # index as its own formal and forwards it unchanged.
                row_index=self.loop_variable or (
                    ROW_INDEX if self.row_index_formal else None
                ),
            )
            instance = {
                "names": names,
                "arguments": [*actuals, *descriptors, *pool_actuals],
                "descriptor_argument_bindings": dict(
                    zip(
                        definition["host_tensor_descriptor_specs"].parameters(),
                        self.descriptor_specs.argument_bindings[descriptor_binding_start:],
                        strict=True,
                    )
                ),
                "drained_stages": ()
                if self.host_scope
                else tuple(names[value] for value in definition["schedule"]["drained_stage_ids"]),
            }
            self.function_instances[key] = instance
            self.drained_stage_ids.update(instance["drained_stages"])
            if not self.host_scope and definition["schedule"]["auxiliary_events"]:
                self.auxiliary_events.append(self._function_event(call, definition, instance, "auxiliary"))
        if self.host_scope:
            arguments = tuple(instance["arguments"])
            output.append(
                {
                    "kind": "function_call",
                    "call": call.call_id,
                    "callee": call.callee,
                    "symbol": definition["symbol"],
                    "arguments": ", ".join(arguments),
                    "argument_expressions": arguments,
                    "descriptor_argument_bindings": instance["descriptor_argument_bindings"],
                    "endpoint_bindings": {},
                    "drained_stages": (),
                    "barrier_before": False,
                    "host_invocation": True,
                }
            )
        else:
            output.append(self._function_event(call, definition, instance, role))

    def _visit_primitive_call(self, primitive, call, role, staged, source_readiness, output, context):
        dispatch = kernel_dispatch_of(primitive)
        if dispatch is None:
            raise CodegenError(
                f"Pipeline call {call.call_id!r} references general TIR "
                f"PrimFunction @{call.callee}; only a selected kernel ABI is supported."
            )
        is_pipeline = (
            dispatch.microkernel is not None
            and dispatch.microkernel.transfer_pipeline is not None
        )
        if self.host_scope:
            if role != 'consumer' or staged or source_readiness is not None:
                raise CodegenError('A host invocation cannot carry native pipeline endpoints.')
            output.append(self._kernel_event(context, call))
            return
        if staged != is_pipeline:
            raise CodegenError(
                f"Pipeline role structure for call {call.call_id!r} differs "
                "from its selected transfer contract."
            )
        event = self._kernel_event(context, call)
        if not is_pipeline:
            output.append(event)
            return
        stage_plan = self._leaf_stage(context, call, event)
        endpoints = [
            str(channel[
                "reader_name" if role == "consumer" else "writer_name"
            ])
            for channel in stage_plan["channels"]
        ]
        if role == "consumer":
            endpoints.extend(
                str(workspace["variable"])
                for workspace in stage_plan["consumer_workspaces"]
            )
            auxiliary = stage_plan["auxiliary_consumer"]
            if auxiliary is not None:
                endpoints.extend(
                    str(value) for value in auxiliary["primary_endpoints"]
                )
        expected = tuple(event[f"pipeline_{role}_parameters"])
        if len(endpoints) != len(expected):
            raise CodegenError(
                f"Pipeline stage {call.call_id!r} {role} endpoint arity "
                "differs from its prepared helper ABI."
            )
        arguments = _join_arguments(endpoints, str(event["arguments"]))
        # A counted loop calls this stage once per trip against ONE pipe
        # instance, where the straight-line schedule gave every call site
        # its own instance.  One instance means one lifetime: `stage =
        # iter % capacity` and `phase = (iter // capacity) % 2`, so the
        # iteration stream has to keep advancing across trips and stay
        # gap-free, or a later trip waits on a phase the pipe has already
        # passed.  Pass the trip's base iteration so the stage offsets its
        # own indices; `close` is emitted once after the loop instead.
        # A stage whose commit count per invocation is not statically
        # known (paged attention closes at a run-time `sequence`) cannot
        # have its iteration base advanced by a fixed stride, so it keeps
        # the per-trip lifecycle the straight-line schedule gives it.
        commits = _stage_commits_per_trip(event) if self.in_loop else 0
        # A stage whose commit count is decided at run time still issues
        # the SAME count every trip (paged attention's stream length
        # follows the context, not the layer), so it can scale its own
        # base: give it the trip index and the trip count and let it do
        # the arithmetic, including closing on the final trip.
        dynamic = bool(self.in_loop) and not commits
        if commits:
            arguments = _join_arguments(
                (arguments,),
                f"({self.loop_variable}) * {commits}",
            )
        elif dynamic:
            arguments = _join_arguments(
                (arguments,),
                f"({self.loop_variable}), {self.loop_trips}",
            )
        output.append({
            **event,
            "kind": "pipeline_kernel_call",
            "role": role,
            "symbol": f"{event['symbol']}__{role}",
            "arguments": arguments,
            **({"census_endpoint": endpoints[0]} if event.get("census_selected") else {}),
            "trip_scoped_pipe": bool(commits),
            "trip_scoped_dynamic": dynamic,
            # Instantiated writer endpoints, so the enclosing loop can
            # close this stage's stream once after the final trip.
            "trip_scoped_writers": tuple(
                str(channel["writer_name"])
                for channel in stage_plan["channels"]
            ) if commits and role == "producer" else (),
        })
        if role == "consumer":
            self._append_auxiliary_event(
                (*context.call_path, call.call_id), event, stage_plan
            )
        return

    @staticmethod
    def _function_event(call, definition, instance, role):
        names = instance["names"]
        endpoints = [names[value] for value in definition["schedule"][f"{role}_endpoints"]]
        suffix = "auxiliary_consumer" if role == "auxiliary" else role
        arguments = (*endpoints, *instance["arguments"])
        return {
            "kind": "function_call",
            "call": call.call_id,
            "callee": call.callee,
            "symbol": f"{definition['symbol']}__{suffix}",
            "arguments": ", ".join(arguments),
            "argument_expressions": arguments,
            "descriptor_argument_bindings": instance["descriptor_argument_bindings"],
            "endpoint_bindings": dict(zip(
                definition["schedule"][f"{role}_endpoints"], endpoints, strict=True,
            )),
            "barrier_before": False,
            "drained_stages": instance["drained_stages"],
            # Per-trip stage closes deferred to the caller, remapped to this
            # instance's endpoint names.
            "trip_scoped_closes": [
                {**close, "endpoint": names.get(
                    str(close["endpoint"]), str(close["endpoint"]))}
                for close in definition["schedule"].get("trip_scoped_closes", ())
            ],
            # Drains the callee deferred because its stream now closes in the
            # caller, after the final trip.
            "trip_scoped_drains": [
                {**drain, "endpoints": [
                    names.get(str(value), str(value))
                    for value in drain.get("endpoints", ())
                ]}
                for drain in (definition["schedule"].get("trip_scoped_drains") or {}).get(role, ())
            ],
        }

    def _kernel_event(
        self, context: _Context, call: PrimFunctionCall
    ) -> dict[str, object]:
        key = (*context.call_path, call.call_id)
        cached = self.event_cache.get(key)
        if cached is not None:
            return dict(cached)
        try:
            encoded = next(
                value for value in self.encoded_calls[context.function_name]
                if str(value["call"]) == call.call_id
            )
        except (KeyError, StopIteration) as error:
            raise CodegenError(
                f"Pipeline call {call.call_id!r} has no encoded kernel ABI in "
                f"@{context.function_name}."
            ) from error
        actual_by_formal = context.actual_by_formal
        if "census_layer_actual" in encoded:
            from flagmega.compiler.core.codegen.triton.programs.trace_config import CENSUS_LAYER_ARGUMENT
            actual_by_formal = {**actual_by_formal, CENSUS_LAYER_ARGUMENT:
                               _substitute(str(encoded["census_layer_actual"]), actual_by_formal)}
        event = self.kernel_event_factory(
            context.function_name,
            encoded,
            actual_by_formal,
            context.storage_roots,
            key,
            self.descriptor_specs,
        )
        if "census_layer_actual" in encoded:
            event["census_selected"] = True
        # Pipeline source is built only from a materialized ExecutionFunction;
        # all required synchronization is already present as Barrier nodes in
        # that body.  ``barrier_before`` is retained by the flat package path
        # for legacy/pre-schedule modules, but must not be emitted a second
        # time here.
        event["barrier_before"] = False
        event["barrier_scope"] = None
        event["barrier_axis_group_axes"] = ()
        self.event_cache[key] = dict(event)
        return event

    def _nested_context(
        self,
        context: _Context,
        call: PrimFunctionCall,
        callee: str,
    ) -> _Context:
        caller_binding = self.bindings[context.function_name]
        callee_binding = self.bindings[callee]
        event = next(
            value for value in caller_binding["call_abi"]["events"]
            if value["kind"] == "function_call"
            and str(value["call"]) == call.call_id
        )
        local_actuals = emit_function_call_arguments(
            self.module,
            caller_binding,
            event,
            callee_binding=callee_binding,
            active_loop_vars=self.active_loop_vars,
        )
        signature = callee_binding["signature"]
        if len(local_actuals) != len(signature):
            raise CodegenError(
                f"Pipeline call {call.call_id!r} does not match @{callee} ABI."
            )
        actual_by_formal = {
            str(formal): _substitute(str(actual), context.actual_by_formal)
            for formal, actual in zip(signature, local_actuals, strict=True)
        }
        storage_roots = function_call_storage_roots(
            caller_binding, callee_binding, event, context.storage_roots
        )
        local_shared = _execution_shared_buffers(
            self.module.execution_function_map[callee]
        )
        actual_shared = tuple(
            context.shared_by_name.get(value.name, value)
            for value in call.shared_workspace_buffers
        )
        if len(local_shared) != len(actual_shared):
            raise CodegenError(
                f"Pipeline call {call.call_id!r} exposes {len(actual_shared)} "
                f"Shared buffers, but @{callee} owns {len(local_shared)}."
            )
        shared_by_name = {
            local.name: actual
            for local, actual in zip(local_shared, actual_shared, strict=True)
        }
        return _Context(
            callee,
            actual_by_formal,
            storage_roots,
            shared_by_name,
            (*context.call_path, call.call_id),
        )
