# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton pipeline history."""

from __future__ import annotations

from itertools import pairwise


def _issue_historical_attention_tiles(root, callers, definitions, encoded_calls):
    """Move only immutable KV transfers before the append handoff."""
    if len(callers) < 2 or callers[0]["callee"] == callers[1]["callee"]:
        return
    first, *later = callers
    callee = later[0]["callee"]
    if any(event["callee"] != callee for event in later):
        return
    if any(event not in callers and event["kind"] not in {"barrier", "handoff"}
           for event in root[root.index(first):root.index(later[-1]) + 1]):
        return
    fronts = []
    readers = []
    for name in (first["callee"], callee):
        calls = encoded_calls[name]
        owners = [call for call in calls if call["family"] == "packed_qkv_cache_front"]
        attention = [call for call in calls if call["family"] == "paged_attention_partial"]
        if len(owners) != 1 or len(attention) != 1:
            return
        front, = owners
        reader, = attention
        if (front["variant"] != "decode" or not front.get("reuse_slot_mapping")
                or reader["variant"] != "mma_tma_smem_pipeline"
                or any(reader.get(key) != front.get(key)
                       for key in ("slot_mapping", "block_table", "layer_id", "kv_cache"))):
            return
        fronts.append(front)
        readers.append(reader)

    # In the first call, the whole grid observes the initial slot before
    # any later incoming relay can authorize an early producer read.
    first_schedule = definitions[first["callee"], False]["schedule"]
    first_definition = definitions[first["callee"], False]
    first_selected = {call["call"]: call for call in encoded_calls[first["callee"]]}
    if not _fixed_context_across_calls(readers[0], first_selected, first_definition, root, [(first, None)]):
        return
    if not any(event["kind"] == "barrier" and event["scope"] == "grid"
               and not event["axis_group_axes"] and event["after"] == (fronts[0]["call"],)
               and event["before"] == readers[0]["call"]
               for event in first_schedule["consumer_events"]):
        return

    def state_actuals(event, front):
        definition = definitions[event["callee"], False]
        formals = definition["schedule"]["consumer_endpoints"] + definition["typed_signature_arguments"]
        names = [front[key] for key in ("slot_mapping", "query_start_loc", "sequence_lengths", "block_table",
                                       "kv_cache", "advance_sequence")]
        if all(name in formals for name in names):
            return tuple(event["argument_expressions"][formals.index(name)] for name in names)
        return ()

    snapshots = [state_actuals(event, fronts[0 if event is first else 1]) for event in callers]
    if (not all(snapshots) or len({snapshot[:-1] for snapshot in snapshots}) != 1
            or any(snapshot[-1] != "tl.full((), False, tl.int1)" for snapshot in snapshots[:-1])
            or snapshots[-1][-1] not in {"tl.full((), True, tl.int1)", "tl.full((), False, tl.int1)"}):
        return
    schedule = definitions[callee, False]["schedule"]
    producer = schedule["producer_events"]
    reader = readers[-1]
    indices = [i for i, e in enumerate(producer)
               if e["kind"] == "pipeline_kernel_call" and e["call"] == reader["call"]]
    if len(indices) != 1 or indices[0] < 2:
        return
    index, = indices
    append, incoming, attention = producer[index - 2:index + 1]
    if (not attention.get("trip_scoped_dynamic") or append.get("action") != "wait"
            or not append.get("acquire_global") or not append.get("release")
            or incoming.get("action") != "wait" or incoming.get("endpoint") != "_flagmega_incoming_source_reader"):
        return
    prior_calls = {e["call"] for e in producer[:index - 2] if e["kind"] == "pipeline_kernel_call"}
    prior_workspaces = [workspace for stage in schedule["stages"] if stage["call"] in prior_calls
                        for workspace in stage["workspaces"]]
    kv_workspaces = [workspace for stage in schedule["stages"] if stage["call"] == reader["call"]
                     for workspace in stage["workspaces"]]
    if any(a["offset_bytes"] < b["offset_bytes"] + b["nbytes"]
           and b["offset_bytes"] < a["offset_bytes"] + a["nbytes"]
           for a in prior_workspaces for b in kv_workspaces):
        return
    fronts[-1]["reuse_published_metadata"] = True
    reader["early_kv_handoff"] = True
    attention["arguments"] += f', {append["endpoint"]}, {append["index"]}'
    del producer[index - 2]


def _fixed_context_across_calls(call, selected, definition, root, instances):
    """Check that every trip of the attention stream sees the same KV length."""
    # This producer reads slot_mapping, which the fused update writes from
    # sequence_lengths before it conditionally advances the cursor. A frontend
    # with a different publication contract keeps its separate pipes.
    update_kind = ("packed_qkv_cache_front", "decode")
    supported = {
        update_kind,
        ("qkv_parallel_linear", "packed_gemv_smem_pipeline"),
        ("paged_attention_partial", "mma_tma_smem_pipeline"),
        ("paged_attention_combine", "decode"),
        ("dense_matmul", "packed_tensor_descriptor_smem_pipeline_gemv_norm_stats"),
        ("dense_matmul_glu", "packed_tensor_descriptor_smem_pipeline_gemv"),
    }
    kinds = [(value["family"], value["variant"]) for value in selected.values()]
    if not set(kinds) <= supported or kinds.count(update_kind) != 1:
        return False
    updates = [value for value in selected.values() if (value["family"], value["variant"]) == update_kind]
    update, = updates
    if any(update.get(key) != call.get(key) for key in ("slot_mapping", "block_table")):
        return False
    if call.get("context_shards", 0) < 1 or call.get("block_n", 0) < 1:
        return False
    formals = definition["schedule"]["consumer_endpoints"] + definition["typed_signature_arguments"]
    context_args = [update.get(key) for key in ("sequence_lengths", "slot_mapping", "block_table", "advance_sequence")]
    if not all(name in formals for name in context_args):
        return False
    indices = [formals.index(name) for name in context_args]
    callers = [consumer for consumer, _ in instances]
    start, end = root.index(callers[0]), root.index(callers[-1])
    if any(event not in callers and event["kind"] not in {"barrier", "handoff"}
           for event in root[start:end + 1]):
        return False
    snapshots = [tuple(event["argument_expressions"][index] for index in indices)
                 for event in callers]
    if len({snapshot[:-1] for snapshot in snapshots}) != 1:
        return False
    return all(snapshot[-1] == "tl.full((), False, tl.int1)" for snapshot in snapshots[:-1]) and (
        snapshots[-1][-1] in {"tl.full((), False, tl.int1)", "tl.full((), True, tl.int1)"}
    )


def _elide_redundant_source_barriers(consumer_events, producer_events):
    """A matched consumer grid barrier publishes through the CTA handoff."""
    publications = {
        event["handoff_id"]: barrier
        for barrier, event in pairwise(consumer_events)
        if barrier["kind"] == "barrier" and barrier["scope"] == "grid"
        and not barrier["axis_group_axes"] and event.get("action") == "commit" and not event.get("wrap_around")
    }
    for index in range(len(producer_events) - 1, 0, -1):
        event = producer_events[index]
        barrier = producer_events[index - 1]
        following = next((item for item in producer_events[index + 1:]
                          if item.get("action") != "wait"), {})
        if (event.get("action") == "wait" and barrier["kind"] == "barrier"
                and barrier == publications.get(event.get("handoff_id"))
                and following.get("kind") == "pipeline_kernel_call"
                and following["call"] == barrier["before"]):
            event["acquire_global"] = True
            del producer_events[index - 1]
