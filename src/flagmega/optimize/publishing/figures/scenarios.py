# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Resolve workload scenarios from recorded timing documents."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from flagmega.optimize.core import metrics as gates
from flagmega.optimize.publishing.figures.history import _measured
from flagmega.optimize.publishing.figures.provenance import PHASES
from flagmega.optimize.publishing.figures.verify import _positive_runs, _same_runs


def _natural_scenario_key(raw: Any) -> tuple[int, int | str]:
    text = str(raw).strip()
    if text.isdigit() or (text.startswith("-") and text[1:].isdigit()):
        return (0, int(text))
    return (1, text)


def _extract_scenario_timings_from_doc(doc: Mapping[str, Any]) -> list[tuple[str, list[float]]] | None:
    per_k = doc.get("per_k")
    if isinstance(per_k, Mapping) and len(per_k) >= 2:
        return _scenario_timings_from_per_k(per_k)

    records = doc.get("measurements")
    if isinstance(records, list) and len(records) >= 4:
        bucketed: dict[str, list[tuple[int, float]]] = {}
        order_keys: dict[str, tuple[int, int | str]] = {}
        for idx, item in enumerate(records):
            if not isinstance(item, Mapping):
                return None
            ms = item.get("ms_per_token")
            if type(ms) not in (int, float) or not math.isfinite(ms) or ms <= 0:
                return None
            if "mtp" in item and type(item["mtp"]) is int:
                label = f"mtp={item['mtp']}"
                order_keys[label] = (0, int(item["mtp"]))
            elif isinstance(item.get("scenario"), str) and item["scenario"].strip():
                label = item["scenario"].strip()
                order_keys.setdefault(label, (1, idx))
            else:
                return None
            run_order = (
                int(item["run"]) if type(item.get("run")) is int else (
                    int(item["run_idx"]) if type(item.get("run_idx")) is int else idx
                )
            )
            bucketed.setdefault(label, []).append((run_order, float(ms)))
        if len(bucketed) >= 2 and all(len(v) >= 2 for v in bucketed.values()):
            return [
                (label, [ms for _, ms in sorted(bucketed[label], key=lambda pair: pair[0])])
                for label in sorted(bucketed.keys(), key=lambda name: order_keys[name])
            ]

    scenarios_map = doc.get("scenarios")
    if isinstance(scenarios_map, Mapping) and len(scenarios_map) >= 2:
        groups = []
        for raw_name, payload in scenarios_map.items():
            name = str(raw_name).strip()
            if not name:
                return None
            raw_runs = payload.get("runs_ms") if isinstance(payload, Mapping) else payload
            if not isinstance(raw_runs, list) or len(raw_runs) < 2:
                return None
            if not all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in raw_runs):
                return None
            groups.append((name, [float(x) for x in raw_runs]))
        return groups
    return None


def _scenario_timings_from_per_k(per_k):
    groups: list[tuple[str, list[float]]] = []
    for raw_key in sorted(per_k.keys(), key=_natural_scenario_key):
        records = per_k.get(raw_key)
        if not isinstance(records, list) or len(records) < 2:
            return None
        ordered = sorted(
            (r for r in records if isinstance(r, Mapping)),
            key=lambda r: int(r["run_idx"]) if isinstance(r.get("run_idx"), int) else (
                int(r["run"]) if isinstance(r.get("run"), int) else 0
            ),
        )
        if len(ordered) != len(records):
            return None
        timings: list[float] = []
        for item in ordered:
            ms = item.get("ms_per_token")
            if type(ms) not in (int, float) or not math.isfinite(ms) or ms <= 0:
                return None
            timings.append(float(ms))
        key_text = str(raw_key).strip()
        label = f"mtp={int(key_text)}" if key_text.isdigit() else key_text
        groups.append((label, timings))
    return groups


def _extract_prompt_scenario_timings(
    doc: Mapping[str, Any], recorded: Sequence[Any],
) -> tuple[list[tuple[str, list[float]]], dict[str, Any]] | None:
    prompts_map = doc.get("prompts")
    if not isinstance(prompts_map, Mapping) or len(prompts_map) < 2:
        return None
    parsed: list[tuple[int, list[float]]] = []
    for raw_len, payload in prompts_map.items():
        text = str(raw_len).strip()
        if not text.isdigit():
            return None
        plen = int(text)
        if plen <= 0 or not isinstance(payload, Mapping):
            return None
        runs = payload.get("runs")
        if not isinstance(runs, list) or len(runs) != len(recorded):
            return None
        per_tok_ms: list[float] = []
        for item in runs:
            ttft = item.get("ttft_ms") if isinstance(item, Mapping) else None
            if type(ttft) not in (int, float) or not math.isfinite(ttft) or ttft <= 0:
                return None
            per_tok_ms.append(float(ttft) / plen)
        parsed.append((plen, per_tok_ms))
    parsed.sort(key=lambda pair: pair[0])
    primary: tuple[str, int] | None = None
    for plen, per_tok_ms in parsed:
        if all(
            type(expected) in (int, float) and gates.same_value(per_tok_ms[idx] * plen, float(expected))
            for idx, expected in enumerate(recorded)
        ):
            primary = (f"P={plen}", plen)
            break
    if primary is None:
        return None
    groups = [(f"P={plen}", per_tok_ms) for plen, per_tok_ms in parsed]
    meta = {
        "aggregation": "primary_prompt_ttft_ms",
        "primary_scenario": primary[0],
        "prompt_tokens": primary[1],
    }
    return groups, meta


def _scenario_phase(name: str, cell: Mapping[str, Any]) -> str | None:
    if "+" in name:
        return None
    phase = cell.get("phase")
    if phase in PHASES:
        return phase
    name = name.lower()
    if name.startswith("prefill") or re.fullmatch(r"(?:pp|p=)\d+", name):
        return "prefill"
    if name.startswith("decode") or re.fullmatch(r"(?:tg\d+(?:@.*)?|mtp=\d+)", name):
        return "decode"
    return None


def _embedded_number_key(name: str) -> tuple:
    parts = re.split(r"(\d+)", name.casefold())
    return tuple(int(part) if idx % 2 else part for idx, part in enumerate(parts)), name


def _phase_scenario_timings(doc, count):
    """Return per-token timings partitioned by phase."""

    scenarios = doc.get("scenarios")
    if not isinstance(scenarios, Mapping):
        return None
    timings = {phase: {} for phase in PHASES}
    for name, cell in scenarios.items():
        if not name.strip() or not isinstance(cell, Mapping) or (phase := _scenario_phase(name, cell)) is None:
            continue
        runs = cell.get("runs_ms", cell.get("runs"))
        if not _positive_runs(runs, count):
            return None
        runs_ms = [float(run) for run in runs] if "runs_ms" in cell else [1000.0 / run for run in runs]
        if not _positive_runs(runs_ms, count):
            return None
        timings[phase][name] = runs_ms
    return timings


def _primary_scenario_timings(doc, recorded):
    timings = _phase_scenario_timings(doc, len(recorded))
    if timings is None or not all(timings.values()):
        return None
    phases = {name: phase for phase, entries in timings.items() for name in entries}
    groups = sorted(
        ((name, runs) for entries in timings.values() for name, runs in entries.items()),
        key=lambda item: _embedded_number_key(item[0]),
    )
    primary = next((name for name, runs in groups if _same_runs(runs, recorded)), None)
    if primary is None:
        return None
    return groups, {
        "aggregation": "primary_scenario_ms",
        "primary_scenario": primary,
        "primary_runs_ms": dict(groups)[primary],
        "primary_phase": phases[primary],
        "phases": phases,
        "all_stacks": doc.get("all_stacks"),
        "selected_stack": doc.get("selected_stack"),
        "software": doc.get("software"),
    }


def _job_timing_documents(state, measurement, *, prefer_runs):
    job_id = str(measurement.get("job") or "").strip()
    if not job_id:
        return
    job = ((state.get("jobs") or {}).get(job_id)) or {}
    job_dir_text = str(job.get("job_file") or "").strip()
    if not job_dir_text:
        return
    job_dir = Path(job_dir_text)
    if not job_dir.is_dir():
        return
    skip = {"job.json", "done.json", "command.json", "result.json"}
    for candidate in sorted(job_dir.glob("*.json"), key=lambda path: (prefer_runs and path.name != "runs.json", path)):
        if candidate.name in skip:
            continue
        try:
            if candidate.stat().st_size > 2 * 1024 * 1024:
                continue
            doc = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(doc, Mapping):
            yield doc


def _job_scenario_timings(
    state: Mapping[str, Any], measurement: Mapping[str, Any] | None, *, phased: bool = False
) -> tuple[list[tuple[str, list[float]]], dict[str, Any]] | None:
    if not isinstance(measurement, Mapping) or not _measured(measurement) or measurement.get("numerics") == "fail":
        return None
    recorded = measurement.get("runs_ms")
    if not isinstance(recorded, list) or not recorded:
        return None
    for doc in _job_timing_documents(state, measurement, prefer_runs=phased):
        if phased:
            primary = _primary_scenario_timings(doc, recorded)
            if primary is not None:
                return primary
            continue
        prompt_groups = _extract_prompt_scenario_timings(doc, recorded)
        if prompt_groups is not None:
            return prompt_groups
        groups = _extract_scenario_timings_from_doc(doc)
        if groups is None:
            continue
        if any(len(runs) != len(recorded) for _, runs in groups):
            continue
        consistent = True
        for round_idx, expected_mean in enumerate(recorded):
            actual_mean = sum(runs[round_idx] for _, runs in groups) / len(groups)
            if type(expected_mean) not in (int, float) or not gates.same_value(actual_mean, float(expected_mean)):
                consistent = False
                break
        if consistent:
            return groups, {"aggregation": "round_mean_ms"}
    return None
