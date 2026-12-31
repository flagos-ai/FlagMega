# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Project Hexagon read-only chunk addresses and lifetimes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from flagmega.compiler.core.codegen.cpp.platforms.hexagon.chunks import chunk_table_words, plan_finished_chunks
from flagmega.errors import CodegenError


def _split_top_level_args(text: str) -> list[str]:
    arguments: list[str] = []
    depth = 0
    start = 0
    for index, character in enumerate(text):
        if character in "([{":
            depth += 1
        elif character in ")]}":
            depth -= 1
        elif character == "," and depth == 0:
            arguments.append(text[start:index])
            start = index + 1
    arguments.append(text[start:])
    return [arg for arg in arguments if arg.strip()]


def _collect_chunks_from_expr(
    expr: object, chunks: Sequence[tuple[int, int]], *, allow_bare_rdata: bool = False,
) -> set[int]:
    from flagmega.compiler.core.codegen.cpp.expressions import translate

    if not isinstance(expr, str) or "rdata" not in expr:
        return set()
    used: set[int] = set()
    translate(expr, rdata_chunks=chunks, used_chunks=used, allow_bare_rdata=allow_bare_rdata)
    return used


def _collect_chunks_from_nested(value: object, chunks: Sequence[tuple[int, int]]) -> set[int]:
    used: set[int] = set()
    if isinstance(value, str):
        if "rdata.to(" in value:
            return _collect_chunks_from_expr(value, chunks, allow_bare_rdata=True)
        return set()
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key in {"abi", "inputs", "outputs", "semantic_attrs", "parameters", "arguments"}:
                continue
            used.update(_collect_chunks_from_nested(item, chunks))
    elif isinstance(value, (list, tuple)):
        for item in value:
            used.update(_collect_chunks_from_nested(item, chunks))
    return used


def _event_used_rdata_chunks(
    event: Mapping[str, object],
    chunks: Sequence[tuple[int, int]],
    calls_by_symbol: Mapping[str, Mapping[str, object]],
    dev_fn_chunks: Mapping[str, set[int]],
) -> set[int]:
    used: set[int] = set()
    kind = event.get("kind")
    if kind == "function_call":
        for arg in _split_top_level_args(str(event.get("arguments") or "")):
            used.update(_collect_chunks_from_expr(arg, chunks, allow_bare_rdata=True))
        callee = str(event.get("callee") or "")
        used.update(dev_fn_chunks.get(callee, ()))
        return used
    if kind == "loop_copy":
        for field in ("result", "source", "value"):
            used.update(_collect_chunks_from_expr(event.get(field), chunks))
        return used
    if kind == "barrier":
        return used
    symbol = str(event.get("symbol") or "")
    if symbol in calls_by_symbol:
        used.update(_collect_chunks_from_nested(calls_by_symbol[symbol], chunks))
    return used


def attach_hexagon_rdata_chunks(
    descriptor: Mapping[str, object],
    chunks: Sequence[tuple[int, int]],
    *,
    emit_table: bool = True,
    report_chunks: bool = False,
) -> dict[str, object]:
    """Attach native Hexagon rdata chunk layout metadata onto a C++ package descriptor."""
    if descriptor.get("platform") != "hexagon":
        raise CodegenError("Hexagon rdata chunking requires a Hexagon C++ descriptor.")
    normalized = tuple((int(lo), int(hi)) for lo, hi in chunks)
    if len(normalized) < 2:
        raise CodegenError("Hexagon rdata chunking requires a head chunk and at least one payload chunk.")
    updated = dict(descriptor)
    updated["rdata_chunks"] = normalized
    updated["extra_rdata_argument_count"] = len(normalized) - 1
    updated["rdata_chunk_done_symbol"] = "ftt_hexagon_chunk_done" if report_chunks else None
    if emit_table:
        updated["rdata_chunk_table_words"] = chunk_table_words(normalized)
    else:
        updated.pop("rdata_chunk_table_words", None)

    if report_chunks:
        calls_by_symbol = {str(call.get("symbol") or ""): call for call in descriptor.get("render_calls", ())}
        dev_fn_chunks: dict[str, set[int]] = {}
        for fn in descriptor.get("device_functions", ()):
            fn_used: set[int] = set()
            for ev in (fn.get("schedule") or {}).get("consumer_events", ()):
                fn_used.update(_event_used_rdata_chunks(ev, normalized, calls_by_symbol, {}))
            dev_fn_chunks[str(fn.get("function") or "")] = fn_used
        entry_events = [dict(ev) for ev in descriptor.get("entry_events", ())]
        event_chunks = [
            _event_used_rdata_chunks(ev, normalized, calls_by_symbol, dev_fn_chunks)
            for ev in entry_events
        ]
        finished = plan_finished_chunks(event_chunks)
        for idx, chunk_ids in finished.items():
            entry_events[idx]["finished_rdata_chunks"] = chunk_ids
        updated["entry_events"] = entry_events
    return updated
