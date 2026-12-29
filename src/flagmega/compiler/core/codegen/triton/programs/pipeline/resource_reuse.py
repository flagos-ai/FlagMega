# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton pipeline resource reuse."""

from __future__ import annotations

from flagmega.compiler.core.codegen.triton.programs.pipeline.drains import _stage_commits_per_trip
from flagmega.compiler.core.codegen.triton.programs.pipeline.history import (
    _fixed_context_across_calls,
    _issue_historical_attention_tiles,
)


def _workspace_geometry(workspace):
    return tuple(workspace.get(key) for key in (
        "offset_bytes", "nbytes", "shape", "strides", "dtype", "slot_dim",
        "alignment_bytes", "allocation_alignment_bytes", "matrix_compatible",
    ))


def _reuse_straight_line_resources(schedule, definitions, encoded_calls):
    """Reuse CTA streams across matched, unconditional role invocations."""
    roles = ("consumer", "producer")
    root_events = [schedule[f"{role}_events"] for role in roles]
    if (schedule["auxiliary_events"] or schedule["producer_warps"] != 1
            or any(event["kind"] == "loop" for events in root_events for event in events)):
        return
    calls = [[event for event in events if event["kind"] == "function_call"]
             for events in root_events]
    if [event["call"] for event in calls[0]] != [event["call"] for event in calls[1]]:
        return

    channels = {channel["writer_name"]: channel for stage in schedule["stages"]
                for channel in stage["channels"]}
    workspaces = {workspace["variable"]: workspace for stage in schedule["stages"]
                  for workspace in stage["workspaces"]}
    handoffs = {handoff["writer_name"]: handoff for handoff in schedule["handoffs"]}
    replacements = {}
    closes = []
    for callee in dict.fromkeys(event["callee"] for event in calls[0]):
        definition = definitions[callee, False]
        cell = definition["schedule"]
        body = [cell[f"{role}_events"] for role in roles]
        if cell["auxiliary_events"] or any(
            event["kind"] in {"loop", "drain", "function_call"}
            or event.get("census_selected")
            for events in body for event in events
        ):
            continue
        instances = [(consumer, producer) for consumer, producer in zip(*calls, strict=True)
                     if consumer["callee"] == callee]
        if len(instances) < 2 or any(
            event.get("participation_active", "True") != "True"
            for pair in instances for event in pair
        ):
            continue
        # Slot positions must refer to the same physical Shared bytes, even
        # when the logical buffer names differ across invocations.
        bindings = [producer["endpoint_bindings"] for _, producer in instances]
        selected = {event["call"]: event for event in encoded_calls[callee]}
        producer_stages = [event for event in body[1] if event["kind"] == "pipeline_kernel_call"]
        consumer_stages = {event["call"]: event for event in body[0]
                           if event["kind"] == "pipeline_kernel_call"}
        if len(producer_stages) != len(cell["stages"]):
            continue
        _reuse_pipeline_stage_rings(
            cell,
            producer_stages,
            selected,
            definition,
            root_events,
            instances,
            channels,
            bindings,
            consumer_stages,
            replacements,
            roles,
            body,
            closes,
        )

        reused_handoff = False
        for handoff in cell["handoffs"]:
            if handoff["repeated"] or handoff["wrap_around"] or not handoff["semantic"]:
                continue
            reader, writer = handoff["reader_name"], handoff["writer_name"]
            waits = [event for event in body[1] if event.get("endpoint") == reader]
            commits = [event for event in body[0] if event.get("endpoint") == writer]
            if len(waits) != 1 or len(commits) != 1:
                continue
            actuals = [handoffs[consumer["endpoint_bindings"][writer]] for consumer, _ in instances]
            canonical = actuals[0]
            canonical.update(repeated=True, capacity=2)
            for actual in actuals[1:]:
                actual["omit_reused_pipe"] = True
                replacements[actual["reader_name"]] = canonical["reader_name"]
                replacements[actual["writer_name"]] = canonical["writer_name"]
            waits[0].update(index="_flagmega_pipe_trip", release=True)
            commits[0].update(index="_flagmega_pipe_trip", acquire=True)
            reused_handoff = True

        if reused_handoff or any(
            event.get("trip_scoped_pipe") or event.get("trip_scoped_dynamic")
            or event.get("reused_terminal") for event in producer_stages
        ):
            definition["typed_signature_arguments"] = [
                *definition["typed_signature_arguments"], "_flagmega_pipe_trip",
            ]
            for trip, pair in enumerate(instances):
                for event in pair:
                    event["argument_expressions"] += (f"tl.full((), {trip}, tl.int32)",)

    _reuse_entry_handoffs(root_events, calls, definitions, handoffs, replacements)
    _issue_historical_attention_tiles(root_events[0], calls[0], definitions, encoded_calls)

    canonical_views = {}
    _rewrite_reused_pipeline_resources(schedule, canonical_views, workspaces, replacements, roles, root_events)
    schedule["producer_events"].extend(closes)


def _reuse_pipeline_stage_rings(
    cell,
    producer_stages,
    selected,
    definition,
    root_events,
    instances,
    channels,
    bindings,
    consumer_stages,
    replacements,
    roles,
    body,
    closes,
):
    for stage, producer in zip(cell["stages"], producer_stages, strict=True):
        call = selected[producer["call"]]
        commits = _stage_commits_per_trip(producer)
        fixed_terminal = (call["family"], call["variant"]) == (
            "qkv_parallel_linear", "packed_gemv_smem_pipeline",
        )
        open_stream = call["family"] in {"dense_matmul", "dense_matmul_glu"} and call["variant"] in {
            "packed_tensor_descriptor_smem_pipeline_gemv_norm_stats",
            "packed_tensor_descriptor_smem_pipeline_gemv",
        }
        dynamic_stream = (
            (call["family"], call["variant"]) == ("paged_attention_partial", "mma_tma_smem_pipeline")
            and _fixed_context_across_calls(call, selected, definition, root_events[0], instances)
        )
        if not dynamic_stream and (not commits or not (fixed_terminal or open_stream)):
            continue
        rings = [
            [channels[binding[channel["writer_name"]]] for binding in bindings]
            for channel in stage["channels"]
        ]
        if not all(_same_bf16_ring(ring) for ring in rings):
            continue
        if dynamic_stream:
            for event in (producer, consumer_stages[producer["call"]]):
                event["trip_scoped_dynamic"] = True
                event["arguments"] += f", _flagmega_pipe_trip, {len(instances)}"
            for ring in rings:
                _bind_reused_ring(ring, replacements)
            continue
        if len(rings) != 1:
            continue
        actuals = rings[0]
        canonical = actuals[0]
        formal = stage["channels"][0]["writer_name"]
        if fixed_terminal:
            # The legacy helper closes at a local sequence. Its terminal
            # also toggles one slot and must be retired by both roles
            # before the next invocation binds its history.
            capacity = canonical["capacity"]
            if capacity > 32:
                continue
            rounds, tail = divmod(commits + 1, capacity)
            parity = sum(((rounds + (slot < tail)) % 2) << slot for slot in range(capacity))
            for role, name in zip(roles, ("reader_name", "writer_name"), strict=True):
                for trip, channel in enumerate(actuals):
                    history = (trip % 2) * parity
                    root_call = instances[trip][roles.index(role)]
                    endpoint = channel[name]
                    root_call["argument_expressions"] = tuple(
                        f"{canonical[name]}.with_slot_history(tl.full((), {history}, tl.int32))"
                        if argument == endpoint else argument
                        for argument in root_call["argument_expressions"]
                    )
            first, second = consumer_stages[producer["call"]], producer
            for events, event, endpoint, terminal in (
                (body[0], first, stage["channels"][0]["reader_name"], commits),
                (body[1], second, formal, None),
            ):
                events.insert(events.index(event) + 1, {
                    "kind": "drain", "endpoints": (endpoint,),
                    "drain_epoch": "_flagmega_pipe_trip", "drain_terminal": terminal,
                })
        _bind_reused_ring(actuals, replacements)
        if fixed_terminal:
            producer["reused_terminal"] = True
        else:
            for event in (producer, consumer_stages[producer["call"]]):
                event["trip_scoped_pipe"] = True
                event["arguments"] += f", _flagmega_pipe_trip * {commits}"
            closes.append({
                "kind": "pipe_close", "endpoint": canonical["writer_name"],
                "iteration": len(instances) * commits,
            })


def _rewrite_reused_pipeline_resources(schedule, canonical_views, workspaces, replacements, roles, root_events):
    for stage in schedule["stages"]:
        for workspace in stage["consumer_workspaces"]:
            name = workspace["variable"]
            canonical = canonical_views.setdefault(_workspace_geometry(workspaces[name]), name)
            if name != canonical:
                workspace["reuse_view"] = canonical
                replacements[name] = canonical
    for role, events in zip(roles, root_events, strict=True):
        for event in events:
            if event["kind"] == "handoff":
                event["endpoint"] = replacements.get(event["endpoint"], event["endpoint"])
            if event["kind"] == "function_call":
                event["argument_expressions"] = tuple(
                    replacements.get(arg, arg) for arg in event["argument_expressions"]
                )
                event["arguments"] = ", ".join(event["argument_expressions"])
                event["endpoint_bindings"] = {
                    formal: replacements.get(actual, actual)
                    for formal, actual in event["endpoint_bindings"].items()
                }
        key = f"{role}_endpoints"
        schedule[key] = [endpoint for endpoint in schedule[key] if endpoint not in replacements]


def _reuse_entry_handoffs(root_events, calls, definitions, handoffs, replacements):
    """Reuse the producer's incoming readiness ring in entry execution order."""
    consumer_events, producer_events = root_events
    incoming = "_flagmega_incoming_source_reader"
    publications = [event for event in consumer_events if event.get("action") == "commit"]
    if len(publications) < 2:
        return
    resources = [handoffs[event["endpoint"]] for event in publications]
    if any(not value["semantic"] or value["repeated"] or value["wrap_around"] for value in resources):
        return
    readers = [value["reader_name"] for value in resources]
    uses = [
        (endpoint, event)
        for event in producer_events
        if (endpoint := (event.get("endpoint") if event.get("action") == "wait"
                        else event.get("endpoint_bindings", {}).get(incoming))) in readers
    ]
    if [endpoint for endpoint, _ in uses] != readers:
        return

    callees = {}
    for _, wait in uses:
        if wait["kind"] != "function_call":
            continue
        callee = wait["callee"]
        definition = definitions[callee, False]
        local = [event for event in definition["schedule"]["producer_events"]
                 if event.get("endpoint") == incoming and event.get("action") == "wait"]
        callers = [event for event in calls[1] if event["callee"] == callee]
        if len(local) != 1 or any(
            event.get("endpoint_bindings", {}).get(incoming) not in readers for event in callers
        ):
            return
        callees[callee] = (definition, local[0])
    if any(event.get("participation_active", "True") != "True" for events in calls for event in events):
        return

    epoch_arg = "_flagmega_incoming_epoch"
    for definition, wait in callees.values():
        definition["typed_signature_arguments"] = [*definition["typed_signature_arguments"], epoch_arg]
        wait.update(index=epoch_arg, release=True)
    consumer_calls = {event["call"]: event for event in calls[0]}
    for epoch, (resource, publication, (_, wait)) in enumerate(zip(resources, publications, uses, strict=True)):
        canonical = resources[0]
        if epoch == 0:
            canonical.update(repeated=True, capacity=2)
        else:
            resource["omit_reused_pipe"] = True
            for endpoint in ("reader_name", "writer_name"):
                replacements[resource[endpoint]] = canonical[endpoint]
        publication.update(index=str(epoch), acquire=True)
        if wait["kind"] == "function_call":
            literal = f"tl.full((), {epoch}, tl.int32)"
            wait["argument_expressions"] += (literal,)
            consumer_calls[wait["call"]]["argument_expressions"] += (literal,)
        else:
            wait.update(index=str(epoch), release=True)


def _same_bf16_ring(channels):
    def geometry(channel):
        return channel["capacity"], tuple(
            (field["name"], _workspace_geometry(field["workspace"]))
            for field in channel["fields"]
        )

    return len({geometry(channel) for channel in channels}) == 1 and all(
        field["workspace"]["dtype"] == "tl.bfloat16" for field in channels[0]["fields"]
    )


def _bind_reused_ring(channels, replacements):
    canonical = channels[0]
    for channel in channels[1:]:
        channel["omit_reused_pipe"] = True
        for endpoint in ("reader_name", "writer_name"):
            replacements[channel[endpoint]] = canonical[endpoint]
