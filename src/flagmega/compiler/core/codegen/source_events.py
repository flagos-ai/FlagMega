# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Project call events, loop scopes, and barrier dependencies."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import TYPE_CHECKING

from flagmega.abi.diagnostics.trace_schema import LAYER_ARGUMENT
from flagmega.abi.package.package_plan import plain_package_value
from flagmega.abi.programs.schedule import memory_barriers_for_function
from flagmega.compiler.core.codegen.descriptor_binding import _instantiate_descriptor_requests
from flagmega.errors import CodegenError
from flagmega.ir import IRModule, execution_calls_of

if TYPE_CHECKING:
    from flagmega.compiler.core.codegen.source_package import SourcePackageServices


def _trip_scoped_stage_calls(source_schedule):
    """Return call ids of stages invoked once per counted-loop trip.

    The first set scales its pipe iteration by a statically known commit
    count; the second has to compute its own base at run time because the
    stream length is only known on the device.
    """

    found: set[str] = set()
    dynamic: set[str] = set()

    def walk(events):
        for event in events or ():
            if event.get("trip_scoped_pipe"):
                found.add(str(event.get("call")))
            if event.get("trip_scoped_dynamic"):
                dynamic.add(str(event.get("call")))
            if event.get("kind") == "loop":
                walk(event.get("events"))

    for role in ("consumer_events", "producer_events", "auxiliary_events"):
        walk(source_schedule.get(role))
    for definition in source_schedule.get("device_functions", ()) or ():
        schedule = definition.get("schedule") or {}
        for role in ("consumer_events", "producer_events", "auxiliary_events"):
            walk(schedule.get(role))
    return found, dynamic


def _attach_greedy_sample_workspace_slots(call):
    partials = {
        binding["formal"]: binding["buffers"][0]["abi"]
        for binding in call["workspaces"]
        if binding["formal"] in ("partial_max", "partial_index") and len(binding["buffers"]) == 1
    }
    if len(partials) != 2:
        return
    shape = tuple(partials["partial_max"]["local_capacity_shape"])
    if len(shape) != 2 or shape[0] != call["batch_capacity"]:
        return
    slots = shape[1]
    if all(
        tuple(abi["local_capacity_shape"]) == shape
        and abi.get("pool_scope_stride_bytes", 0) == 0
        and tuple(abi["scalar_storage_strides"]) == (slots, 1)
        for abi in partials.values()
    ):
        call["partial_workspace_slots"] = slots


def _expand_entry_events(
    module: IRModule,
    function_name: str,
    bindings: Mapping[str, Mapping[str, object]],
    encoded_calls: Mapping[str, list[dict[str, object]]],
    actual_by_formal: Mapping[str, str],
    active: tuple[str, ...],
    storage_roots: Mapping[str, tuple[str, int]],
    descriptor_specs: list[Mapping[str, object]],
    call_path: tuple[str, ...],
    *,
    services: SourcePackageServices,
) -> list[dict[str, object]]:
    if function_name in active:
        raise CodegenError("Recursive TIR source schedule: " + " -> ".join((*active, function_name)))
    binding = bindings[function_name]
    call_by_id = {str(value["call"]): value for value in encoded_calls[function_name]}
    synchronization_before = memory_barriers_for_function(module, function_name)
    result: list[dict[str, object]] = []
    for event in _execution_events(module, function_name, binding):
        if event["kind"] == "kernel_call":
            call = call_by_id[str(event["call"])]
            result.append(
                _kernel_source_event(
                    call,
                    actual_by_formal,
                    storage_roots,
                    descriptor_specs,
                    (*call_path, str(event["call"])),
                    memory_dependencies=synchronization_before.get(str(event["call"]), ()),
                )
            )
            continue
        if event["kind"] != "function_call":
            raise CodegenError(f"TIR function @{function_name} has unknown event {event['kind']!r}.")
        callee = str(event["callee"])
        if callee not in bindings:
            raise CodegenError(f"TIR function @{function_name} calls unplanned @{callee}.")
        local_actuals = services.emit_function_call_arguments(module, binding, event, callee_binding=bindings[callee])
        callee_signature = bindings[callee]["signature"]
        if len(local_actuals) != len(callee_signature):
            raise CodegenError(f"TIR call {event['call']!r} does not match @{callee} signature.")
        callee_actuals = {
            str(formal): _substitute(actual, actual_by_formal)
            for formal, actual in zip(callee_signature, local_actuals, strict=True)
        }
        callee_storage_roots = services.function_call_storage_roots(
            binding,
            bindings[callee],
            event,
            storage_roots,
        )
        nested = _expand_entry_events(
            module,
            callee,
            bindings,
            encoded_calls,
            callee_actuals,
            (*active, function_name),
            callee_storage_roots,
            descriptor_specs,
            (*call_path, str(event["call"])),
            services=services,
        )
        dependencies = synchronization_before.get(str(event["call"]), ())
        if nested and dependencies:
            nested[0]["memory_dependencies"] = plain_package_value(
                (
                    *tuple(nested[0].get("memory_dependencies", ())),
                    *dependencies,
                )
            )
            scope, axes = _merge_barrier_requirements(
                (
                    str(nested[0].get("barrier_scope", "block")),
                    tuple(nested[0].get("barrier_axis_group_axes", ())),
                )
                if nested[0].get("barrier_before")
                else None,
                _dependency_barrier_requirement(dependencies),
            )
            nested[0]["barrier_before"] = True
            nested[0]["barrier_scope"] = scope
            nested[0]["barrier_axis_group_axes"] = axes
        for value in nested:
            value["call"] = f"{event['call']}::{value['call']}"
        result.extend(nested)
    return result


def _kernel_source_event(
    call: Mapping[str, object],
    actual_by_formal: Mapping[str, str],
    storage_roots: Mapping[str, tuple[str, int]],
    descriptor_specs: list[Mapping[str, object]],
    call_path: tuple[str, ...],
    *,
    memory_dependencies,
) -> dict[str, object]:
    if "trace_layer_actual" in call:
        actual_by_formal = {
            **actual_by_formal,
            LAYER_ARGUMENT: _substitute(str(call["trace_layer_actual"]), actual_by_formal),
        }
    descriptor_arguments = _instantiate_descriptor_requests(call, storage_roots, descriptor_specs, call_path)
    descriptor_parameters = tuple(call.get("descriptor_parameters", ()))
    pointer_argument_count = len(call["arguments"]) - len(descriptor_parameters)
    pointer_arguments = call["arguments"][:pointer_argument_count]
    dependencies = tuple(memory_dependencies)
    requirement = _dependency_barrier_requirement(
        dependencies,
        force_full_grid=call["execution_kind"] == "collective",
    )
    barrier_scope, barrier_axis_group_axes = (None, ()) if requirement is None else requirement
    return {
        "kind": "tir.kernel_call",
        "call": str(call["call"]),
        "family": str(call["family"]),
        "variant": str(call["variant"]),
        "execution_kind": str(call["execution_kind"]),
        "participation_active": str(call.get("participation_active", "True")),
        "barrier_before": (call["execution_kind"] == "collective" or bool(dependencies)),
        "barrier_scope": barrier_scope,
        "barrier_axis_group_axes": barrier_axis_group_axes,
        "memory_dependencies": plain_package_value(dependencies),
        "symbol": str(call["symbol"]),
        "pipeline_channels": call.get("pipeline_channels", ()),
        # How many pipe iterations one invocation consumes; a counted
        # loop needs it to advance the stage's iteration base per trip.
        "pipeline_commits_per_invocation": call.get("pipeline_commits_per_invocation", 0),
        "pipeline_consumer_workspaces": call.get("pipeline_consumer_workspaces", ()),
        "pipeline_consumer_parameters": call.get("pipeline_consumer_parameters", ()),
        "pipeline_producer_parameters": call.get("pipeline_producer_parameters", ()),
        "pipeline_auxiliary_consumer": call.get("pipeline_auxiliary_consumer"),
        **(
            {
                "whole_head_core_operands": {
                    name: _substitute(value, actual_by_formal)
                    for name, value in call["whole_head_core_operands"].items()
                }
            }
            if "whole_head_core_operands" in call
            else {}
        ),
        "arguments": ", ".join(
            (
                *(_substitute(value, actual_by_formal) for value in pointer_arguments),
                *descriptor_arguments,
            )
        ),
    }


def _dependency_barrier_requirement(
    dependencies,
    *,
    force_full_grid: bool = False,
) -> tuple[str, tuple[int, ...]] | None:
    dependencies = tuple(dependencies)
    # A device dependency outranks the collective promotion below: a chip-local
    # grid barrier orders nothing between chips.
    if any(str(value.get("scope", "grid")) == "device" for value in dependencies):
        return "device", ()
    if force_full_grid:
        return "grid", ()
    if not dependencies:
        return None
    grid_axes = []
    for dependency in dependencies:
        if str(dependency.get("scope", "grid")) != "grid":
            continue
        axes = tuple(int(value) for value in dependency.get("axis_group_axes", ()))
        if not axes:
            return "grid", ()
        grid_axes.extend(axes)
    if grid_axes:
        return "grid", tuple(sorted(set(grid_axes)))
    return "block", ()


def _merge_barrier_requirements(
    lhs: tuple[str, tuple[int, ...]] | None,
    rhs: tuple[str, tuple[int, ...]] | None,
) -> tuple[str, tuple[int, ...]]:
    if lhs is None:
        assert rhs is not None
        return rhs
    if rhs is None:
        return lhs
    if "device" in {lhs[0], rhs[0]}:
        return "device", ()
    if lhs[0] == "block":
        return rhs
    if rhs[0] == "block":
        return lhs
    if not lhs[1] or not rhs[1]:
        return "grid", ()
    return "grid", tuple(sorted(set((*lhs[1], *rhs[1]))))


def _execution_events(module, function_name, binding):
    abi_events = binding["call_abi"]["events"]
    function = module.execution_function_map.get(function_name)
    if function is None:
        return tuple(abi_events)
    by_id = {str(value["call"]): value for value in abi_events}
    calls = execution_calls_of(function)
    if {call.call_id for call in calls} != set(by_id):
        raise CodegenError(f"ExecutionFunction @{function_name} call closure differs from its runtime binding ABI.")
    return tuple(by_id[call.call_id] for call in calls)


def _substitute(expression: str, values: Mapping[str, str]) -> str:
    if expression in values:
        return values[expression]
    names = tuple(sorted(values, key=len, reverse=True))
    if not names:
        return expression
    pattern = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(map(re.escape, names)) + r")(?![A-Za-z0-9_])")
    return pattern.sub(lambda match: f"({values[match.group(1)]})", expression)
