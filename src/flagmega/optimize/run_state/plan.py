# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate loop plans and operator dispositions."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from typing import Any

from flagmega.optimize.errors import DecisionRequired, StateError
from flagmega.optimize.run_state.analysis import _analysis_record_problems, _open_findings
from flagmega.optimize.run_state.evidence import _best_known_artifact_digest
from flagmega.optimize.run_state.measurements import (
    _job_evidence,
    _measurement_records,
    _recompute_kernel,
    normalize_measurement,
)
from flagmega.optimize.run_state.schema import (
    _PLAN_KERNEL_KEYS,
    _flag,
    _identifier,
    _mapping,
    _nonempty,
    _require,
    _require_loop,
    _string_list,
)


def _plan_sota(
    state: dict[str, Any],
    kernel_id: str,
    item: Mapping[str, Any],
    index: int,
    now: str,
) -> tuple[Mapping[str, Any] | None, bool, str]:
    phase = state.get("phase")
    no_sota = _flag(item.get("no_sota", False), f"plan.kernels[{index}].no_sota")
    raw_sota = item.get("sota")
    reason = str(item.get("no_sota_reason") or "").strip()
    _require(
        not (no_sota and raw_sota is not None),
        f"kernel {kernel_id!r}: a kernel cannot both pin a SOTA and claim no_sota",
    )
    if no_sota:
        _require(
            bool(reason),
            f"kernel {kernel_id!r}: no_sota needs no_sota_reason naming the stacks that were searched",
        )
    else:
        _require(not reason, f"kernel {kernel_id!r}: no_sota_reason is only valid with no_sota")
    if phase == "S1":
        _require(
            raw_sota is not None or no_sota,
            f"kernel {kernel_id!r}: pin a SOTA measurement or set no_sota with a reason",
        )
    sota: Mapping[str, Any] | None = None
    if isinstance(raw_sota, str):
        measurement_id = raw_sota.strip()
        existing = next((
            measurement for measurement in _measurement_records(state)
            if measurement.get("id") == measurement_id
        ), None)
        _require(existing is not None, f"SOTA measurement {measurement_id!r} is not recorded")
        assert existing is not None
        _require(existing.get("kind") == "sota_per_op", f"measurement {measurement_id!r} must be sota_per_op")
        _require(existing.get("kernel") == kernel_id, f"kernel {kernel_id!r}: sota names {existing.get('kernel')!r}")
        _require(existing.get("status") == "verified", f"kernel {kernel_id!r}: SOTA must be verified or no_sota")
        sota = copy.deepcopy(dict(existing))
        if sota.get("job"):
            job = (state.get("jobs") or {}).get(sota["job"]) or {}
            loop_id = sota.get("loop") or job.get("loop")
            if phase == "S1":
                loop_id = _require_loop(state)["id"]
            _job_evidence(state, sota, loop_id)
            if loop_id:
                sota["loop"] = loop_id
    elif raw_sota is not None:
        document = _mapping(raw_sota, f"plan.kernels[{index}].sota")
        _require(
            document.get("kind") == "sota_per_op",
            f"kernel {kernel_id!r}: sota must be a sota_per_op measurement",
        )
        sota = normalize_measurement(state, document, now)
        _require(sota["kernel"] == kernel_id, f"kernel {kernel_id!r}: sota names {sota['kernel']!r}")
        _require(sota["status"] == "verified", f"kernel {kernel_id!r}: SOTA must be verified or no_sota")
    return sota, no_sota, reason


def _apply_plan_dispositions(state: dict[str, Any], plan: Mapping[str, Any], now: str) -> None:
    """Turn the plan's ``findings`` map into fix/accept decisions.

    Every open finding of a required subject needs a disposition.  ``accept``
    waives it with the rationale the report will cite; ``fix`` keeps it open so
    the INTEGRATE gate still demands a re-analysis that no longer reports it.
    Error findings cannot be accepted by the agent: they stop the plan until
    the user waives them or they are fixed.
    """

    dispositions = plan.get("findings", {})
    _require(
        isinstance(dispositions, Mapping),
        "plan.findings must map a finding fingerprint to its disposition",
    )
    open_items = {str(item.get("fingerprint")): item for item in _open_findings(state)}
    unknown = sorted(str(fingerprint) for fingerprint in dispositions if fingerprint not in open_items)
    _require(
        not unknown,
        "plan.findings names finding(s) that are not open: " + ", ".join(unknown),
    )
    errors = [item for item in open_items.values() if item.get("severity") == "error"]
    if errors:
        raise DecisionRequired(
            "the analysis reports "
            + str(len(errors))
            + " error finding(s): "
            + ", ".join(f"{item['rule']} at {item['location']}" for item in errors)
            + "; fix them and re-analyze, or ask the user to waive them"
        )
    for fingerprint, item in open_items.items():
        spec = dispositions.get(fingerprint)
        _require(
            spec is not None,
            f"open finding {fingerprint} ({item.get('rule')}) needs a plan disposition: "
            "fix it, or accept it with a rationale",
        )
        document = _mapping(spec, f"plan.findings[{fingerprint}]")
        action = _nonempty(document.get("disposition"), f"plan.findings[{fingerprint}].disposition")
        _require(
            action in ("fix", "accept"),
            f"plan.findings[{fingerprint}].disposition must be fix or accept",
        )
        if action == "accept":
            rationale = _nonempty(document.get("rationale"), f"plan.findings[{fingerprint}].rationale")
            item["status"] = "waived"
            item["rationale"] = rationale
            item["disposition"] = {"kind": "accept", "at": now, "rationale": rationale}
        else:
            item["disposition"] = {"kind": "fix", "at": now}


def _record_plan(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    _require(state.get("stage") == "GRAPH_PLAN", "a plan is recorded at the GRAPH_PLAN stage")
    loop = _require_loop(state)
    plan = _mapping(event.get("plan"), "plan")
    problems = _analysis_record_problems(state, _best_known_artifact_digest(state))
    _require(
        not problems,
        "the plan needs a current analysis of the profiled artifact: "
        + "; ".join(problems)
        + ". Run `flagmega opt analyze` before planning.",
    )
    _apply_plan_dispositions(state, plan, now)
    kernels = plan.get("kernels")
    if not isinstance(kernels, list) or not kernels:
        raise StateError("plan.kernels must be a non-empty list")
    unplanned = plan.get("unplanned", {})
    _require(isinstance(unplanned, Mapping), "plan.unplanned must map a hotspot to the reason it is not planned")
    for hotspot, reason in unplanned.items():
        _nonempty(reason, f"plan.unplanned[{hotspot!r}]")

    previous_kernels = dict(state.get("kernels") or {})
    archive = state.setdefault("kernel_archive", {})
    for kernel_id, record in previous_kernels.items():
        archive[kernel_id] = record

    fresh: dict[str, Any] = {}
    covered: set[str] = set()
    for index, entry in enumerate(kernels):
        item = _mapping(entry, f"plan.kernels[{index}]")
        unknown = sorted(set(item) - _PLAN_KERNEL_KEYS)
        _require(not unknown, f"plan.kernels[{index}] has unknown key(s): {', '.join(unknown)}")
        kernel_id = _identifier(item.get("id"), f"plan.kernels[{index}].id")
        _require(kernel_id not in fresh, f"duplicate kernel id {kernel_id!r}")
        covers = _string_list(item.get("covers", []), f"plan.kernels[{index}].covers")
        covered.update([kernel_id, *covers])

        sota, no_sota, reason = _plan_sota(state, kernel_id, item, index, now)
        if sota is not None and not sota.get("loop"):
            sota = {**sota, "loop": loop["id"]}
        spec = item.get("spec")
        spec_sha = json.dumps(spec, sort_keys=True, separators=(",", ":")) if spec is not None else None
        previous = archive.get(kernel_id) or {}
        same_spec = spec_sha is not None and previous.get("spec_sha") == spec_sha
        same_loop = previous.get("attempts_loop") == loop["id"]
        record = {
            "id": kernel_id,
            "note": str(item.get("note") or ""),
            "sota": dict(sota) if sota is not None else None,
            "no_sota": no_sota,
            "no_sota_reason": reason,
            "covers": covers,
            "results": list(previous.get("results") or []) if same_spec else [],
            "best": None,
            "latest": None,
            "attempts": int(previous.get("attempts", 0)) if same_spec and same_loop else 0,
            "attempts_loop": loop["id"],
            "spec": spec,
            "spec_sha": spec_sha,
            "status": "open",
        }
        fresh[kernel_id] = record

    hotspots = (state.get("profile") or {}).get("hotspots") or []
    missing = [hotspot for hotspot in hotspots if hotspot not in covered and hotspot not in unplanned]
    _require(
        not missing,
        "the plan does not cover profiled hotspot(s) "
        + ", ".join(missing)
        + "; list them in a kernel's covers or in plan.unplanned with a reason",
    )

    state["kernels"] = fresh
    for kernel_id in fresh:
        archive.pop(kernel_id, None)
        _recompute_kernel(state, kernel_id)
    state["plan"] = {
        "at": now,
        "document": dict(plan),
        "kernels": [str(item["id"]) for item in kernels],
    }
