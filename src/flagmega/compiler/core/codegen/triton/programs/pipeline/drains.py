# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton pipeline drains."""

from __future__ import annotations

from flagmega.abi.memory.function_pool_abi import function_pool_signature
from flagmega.errors import CodegenError


def _append_deferred_releases(events):
    """Move each wrap-around wait's release to the end of the body.

    The wait guards arena bytes the following stages refill, so the slot
    cannot go back to the writer until those stages have run.
    """

    releases: list[dict[str, object]] = []
    seen: set[str] = set()

    def walk(items):
        for event in items or ():
            if event.get("kind") == "loop":
                walk(event.get("events"))
                continue
            if event.get("kind") != "handoff":
                continue
            if not event.pop("deferred_release", False):
                continue
            endpoint = str(event["endpoint"])
            if endpoint in seen:
                continue
            seen.add(endpoint)
            releases.append({
                "kind": "handoff",
                "endpoint": endpoint,
                "action": "release",
                "index": event.get("index", "0"),
            })

    walk(events)
    return [*events, *releases]


def _wrap_around_priming(handoffs):
    """Build the pre-loop commit each wrap-around handoff needs.

    Only the committing side is primed: the waiting side's first trip is
    satisfied by this commit instead of by a predecessor trip.  The slot is
    acquired first, exactly as the in-loop commit does, so capacity-1
    accounting stays balanced.  The consumer owns the writer endpoint of a
    semantic handoff, which is the side that commits.
    """

    result: list[dict[str, object]] = []
    for handoff in handoffs or ():
        if not handoff.get("wrap_around"):
            continue
        result.append({
            "kind": "handoff",
            "endpoint": str(handoff["writer_name"]),
            "action": "commit",
            "index": "0",
            "acquire": True,
            "release": False,
        })
    return result


def _handoff_index(loop_variable, *, ahead=False):
    """Render a handoff's slot index, optionally one trip ahead.

    The pipe indexes slots with i32 while a loop variable is i64, so a loop
    trip's index is narrowed. A call site that is not inside a loop supplies a
    constant instead: it carries no Triton value to narrow, and ``.to`` on a
    Python int raises during kernel compilation, so it is emitted as-is.
    """

    if loop_variable is None:
        return "1" if ahead else "0"
    text = str(loop_variable).strip()
    if text.lstrip("+-").isdigit():
        return str(int(text) + 1) if ahead else text
    offset = " + 1" if ahead else ""
    return f"(({loop_variable}){offset}).to(tl.int32)"


def _split_drains(events):
    """Separate a loop body's events from the drains that must follow it.

    One pipe instance serves every trip, so its close is after the loop, and
    `tle.pipe.drain` needs that close in the same async task and in both
    tasks at once.  A drain therefore cannot stay inside a repeated body at
    all; the arena hazards that would need per-trip waiting are expressed as
    handoffs by LowerTransferPipelineRegions instead.
    """

    body: list[dict[str, object]] = []
    drains: list[dict[str, object]] = []
    for event in events or ():
        if event.get("kind") == "drain":
            drains.append(event)
            continue
        if event.get("kind") == "loop":
            inner, inner_drains = _split_drains(event.get("events"))
            if inner_drains:
                event = {**event, "events": inner}
                drains.extend(inner_drains)
        body.append(event)
    return body, drains


def _collect_trip_closes(events, trips: int):
    """Gather trip-scoped closes from a loop body, scaled to the trip count."""

    closes: list[dict[str, object]] = []
    seen: set[str] = set()

    def walk(items):
        for event in items or ():
            if event.get("kind") == "loop":
                walk(event.get("events"))
                continue
            for close in (*_post_loop_closes([event], 1),
                          *(event.get("trip_scoped_closes") or ())):
                endpoint = str(close["endpoint"])
                if endpoint in seen:
                    continue
                seen.add(endpoint)
                closes.append({
                    "kind": "pipe_close",
                    "endpoint": endpoint,
                    "iteration": trips * int(close["iteration"]),
                })
    walk(events)
    return closes


def source_signature_probe(signature, pool_abi, has_tables: bool):
    """Return the callee signature, to test whether it carries a row index."""

    return function_pool_signature(tuple(signature), pool_abi, has_tables=has_tables)


def _trip_count(start: int, stop: int, step: int) -> int:
    """Return how many times a counted loop executes its body."""

    if step <= 0:
        raise CodegenError(f"A structured loop requires a positive step, got {step}.")
    return max(0, -(-(stop - start) // step))


def _post_loop_closes(events, trips: int):
    """Build one close event per trip-scoped writer reached inside the loop."""

    closes: list[dict[str, object]] = []
    seen: set[str] = set()

    def walk(items):
        for event in items or ():
            if event.get("kind") == "loop":
                walk(event.get("events"))
                continue
            if not event.get("trip_scoped_pipe"):
                continue
            commits = _stage_commits_per_trip(event)
            for writer in event.get("trip_scoped_writers", ()) or ():
                writer = str(writer)
                if not writer or writer in seen:
                    continue
                seen.add(writer)
                closes.append({
                    "kind": "pipe_close",
                    "endpoint": writer,
                    "iteration": trips * commits,
                })
    walk(events)
    return closes


def _stage_commits_per_trip(event) -> int:
    """Return how many pipe iterations one invocation of a stage consumes.

    A pipelined stage commits one slot per (n_tile, k_tile) pair, so that
    product is the stride a counted loop must advance the stage's iteration
    base by.  The stride must equal the commits actually issued: a larger
    stride leaves holes in the iteration stream, and `phase = (iter //
    capacity) % 2` then disagrees between the writer and the reader.
    """

    value = event.get("pipeline_commits_per_invocation")
    return value if isinstance(value, int) and value > 0 else 0


def _static_bound(value):
    """Return a structured loop bound as a plain integer."""
    for attribute in ("fixed_value", "value", "fixed"):
        candidate = getattr(value, attribute, None)
        if isinstance(candidate, int):
            return candidate
    if isinstance(value, int):
        return value
    raise CodegenError(f"A structured loop requires static bounds, got {value!r}.")


def _induction_formal(module, function_name):
    """Return an in-scope value that advances with the enclosing loop.

    A loop body has the induction value as its own first formal. A callee of
    that body does not, but it receives the per-iteration layer index, which
    advances identically and is already a scalar in its signature.
    """
    from flagmega.ir.core.region import is_region

    function = module.function_map.get(function_name)
    if function is None or not function.parameters:
        return None
    if is_region(function):
        return function.parameters[0]
    for parameter in function.parameters:
        node = module.node_map.get(parameter)
        if node is not None and str(node.attrs.get("name", "")) == "layer_id":
            return parameter
    return None
