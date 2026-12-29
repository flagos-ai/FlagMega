# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Optimization loop and decision commands."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from typing import Any, cast

from flagmega.optimize import gates
from flagmega.optimize.core.errors import DecisionRequired, StateError
from flagmega.optimize.state import requirements as evidence
from flagmega.optimize.state.analysis import _analysis_state, _resolve_rulesets
from flagmega.optimize.state.schema import STAGES, _identifier, _nonempty, _require, _require_loop

_NEXT_STAGE = {
    "PROFILE": "GRAPH_PLAN",
    "GRAPH_PLAN": "KERNEL_LOOPS",
    "KERNEL_LOOPS": "INTEGRATE",
    "INTEGRATE": "VERIFY_MEASURE",
    "VERIFY_MEASURE": "DECIDE",
    "DECIDE": None,
}


def _start_stage1(state: dict[str, Any], _event: Mapping[str, Any], now: str) -> None:
    _require(
        state.get("phase") == "BASELINE",
        f"stage 1 starts from BASELINE, state is {state.get('phase')!r}",
    )
    gate = gates.evaluate(state, "s0", now)
    state["gates"]["s0"] = gate
    _require(gate["pass"], "baseline gate failed: " + gate["summary"])
    analysis = _analysis_state(state)
    analysis["ruleset"] = _resolve_rulesets(analysis.get("selection") or {})
    analysis["records"] = {}
    analysis["findings"] = {}
    state["phase"] = "S1"


def _start_loop(state: dict[str, Any], _event: Mapping[str, Any], now: str) -> None:
    phase = state.get("phase")
    _require(phase in ("S1", "S2"), f"cannot start a loop in phase {phase!r}")
    _require(state.get("loop") is None, "a loop is already active; close it before starting another")
    _require(state.get("stage") is None, "a stage is already active; close the loop first")

    policy = gates.policy_of(state)
    budget = state["budget"]
    baseline = state["measurements"].get("baseline")

    if phase == "S1":
        _require(gates.valid_reference(baseline), "record a verified baseline before starting S1")
        limit = policy["stage1_hours"] + float(budget.get("stage1_extra_hours", 0.0) or 0.0)
        elapsed = gates.active_hours(state, now, "S1")
        if budget.get("stage1_started_at") and elapsed > limit:
            raise DecisionRequired(
                f"stage 1 time budget is exhausted ({elapsed:.1f}h of {limit:.1f}h); "
                "ask the user before extending it"
            )
    else:
        recorded = (state.get("gates") or {}).get("s1") or {}
        _require(recorded.get("pass") is True, "S2 requires a passing s1 gate recorded at DECIDE")

    _require(
        int(budget.get("big_loops", 0)) < policy["max_big_loops"],
        f"all {policy['max_big_loops']} big loops are used; finish the run",
    )
    if phase == "S2":
        reasons = gates.budget_reasons(state, now)
        if reasons:
            raise DecisionRequired("the stage 2 budget is exhausted: " + "; ".join(reasons))

    sequence = int(state.get("loop_seq", 0)) + 1
    loop_id = f"g{sequence:03d}"
    best = state["measurements"].get("best")
    anchor: Mapping[str, Any] | None = best if gates.promotable(best) else None
    if anchor is None and gates.valid_reference(baseline):
        anchor = baseline
    state["loop"] = {
        "id": loop_id,
        "phase": phase,
        "started_at": now,
        "baseline_best": float(anchor["value"]) if anchor is not None else None,
        "baseline_best_id": anchor.get("id") if anchor is not None else None,
        "candidates": [],
        "replans": 0,
    }
    state["loop_seq"] = sequence
    state["stage"] = "PROFILE"
    state["profile"] = None
    state["plan"] = None
    budget["big_loops"] = int(budget.get("big_loops", 0)) + 1
    key = "s1_loops" if phase == "S1" else "s2_loops"
    budget[key] = int(budget.get(key, 0)) + 1
    if phase == "S1" and budget.get("stage1_started_at") is None:
        budget["stage1_started_at"] = now
    if phase == "S2" and budget.get("stage2_started_at") is None:
        budget["stage2_started_at"] = now


def _replan(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    loop = cast(MutableMapping[str, Any], _require_loop(state))
    _require(state.get("stage") == "KERNEL_LOOPS", "a replan returns from KERNEL_LOOPS to GRAPH_PLAN")
    reason = _nonempty(event.get("reason"), "reason")
    loop["replans"] = int(loop.get("replans", 0)) + 1
    loop.setdefault("replan_reasons", []).append({"at": now, "reason": reason})
    state["stage"] = "GRAPH_PLAN"
    state["plan"] = None


def _start_attempt(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    loop = _require_loop(state)
    _require(state.get("stage") == "KERNEL_LOOPS", "kernel attempts start at the KERNEL_LOOPS stage")
    kernel_id = _identifier(event.get("kernel"), "kernel")
    _require(kernel_id in state["kernels"], f"kernel {kernel_id!r} is not part of the current plan")
    record = state["kernels"][kernel_id]
    if record.get("attempts_loop") != loop["id"]:
        record["attempts"] = 0
        record["attempts_loop"] = loop["id"]
    status = record.get("status")
    _require(status in ("open", "no_sota"), f"kernel {kernel_id!r} is already {status}")
    limit = int(gates.policy_of(state)["max_attempts_per_kernel"])
    _require(
        int(record.get("attempts", 0)) < limit,
        f"kernel {kernel_id!r} used all {limit} attempts; replan or ask the user",
    )
    record["attempts"] = int(record.get("attempts", 0)) + 1


def _advance_stage(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    _require_loop(state)
    current = str(state.get("stage") or "")
    _require(current in STAGES, f"no active stage to advance from ({current!r})")
    target = _nonempty(event.get("to"), "to")
    expected = _NEXT_STAGE.get(current)
    _require(
        expected is not None and target == expected,
        f"cannot advance {current} to {target}; the only legal next stage is {expected}",
    )

    evidence.require(
        f"advance from {current} to {target}", evidence.for_advance(state, target)
    )
    state["stage"] = target


def _archive_loop(state: dict[str, Any], outcome: str, rationale: str, now: str, gained: bool | None) -> None:
    loop = state.get("loop")
    if not isinstance(loop, Mapping):
        return
    best = state["measurements"].get("best")
    state["history"].append(
        {
            "loop": loop.get("id"),
            "phase": loop.get("phase"),
            "outcome": outcome,
            "gained": gained,
            "best_before": loop.get("baseline_best"),
            "best_after": float(best["value"]) if gates.promotable(best) else None,
            "rationale": rationale,
            "at": now,
        }
    )


def _close_loop(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    from flagmega.optimize.state.interaction import _block

    _require_loop(state)
    _require(state.get("stage") == "DECIDE", "a loop is closed from the DECIDE stage")
    phase = state.get("phase")
    outcome = _nonempty(event.get("outcome"), "outcome")
    rationale = _nonempty(event.get("rationale"), "rationale")

    decision = gates.decide(state, now)
    _require(
        outcome == decision["outcome"],
        f"outcome {outcome!r} contradicts the recorded state ({decision['outcome']!r}): {decision['rationale']}",
    )
    evidence.require("close the loop", evidence.for_close_loop(state))
    counters = decision["counters"]
    state["budget"]["no_gain_rounds"] = int(counters.get("no_gain_rounds", 0))

    if phase == "S1":
        state["gates"]["s1"] = decision["gate"]

    _archive_loop(state, outcome, rationale, now, bool(counters.get("gained")))
    state["loop"] = None
    state["stage"] = None

    if outcome == "s1_pass":
        state["phase"] = "S2"
    elif outcome == "s1_blocked":
        state["phase"] = "S1"
        _block(
            state,
            {
                "question": (
                    "S1 did not reach the gate. Extend stage 1 and run another loop, "
                    "waive specific failing checks, or stop and report."
                ),
                "options": ["extend stage 1", "waive failing checks", "stop and report"],
                "source": "decide",
                "detail": decision["rationale"],
            },
            now,
        )
    elif outcome in ("s2_done", "s2_stalled", "s2_budget"):
        state["gates"]["s2"] = decision["gate"]
        integrity = [
            entry
            for entry in decision["gate"]["checks"]
            if entry["id"] in gates.INTEGRITY_CHECKS and not entry["ok"]
        ]
        if outcome != "s2_done" and integrity:
            # The stop condition fired, but the evidence is incomplete. Finishing
            # here would freeze a failed gate in DONE, where it can no longer be
            # resolved: ask the user to stop explicitly or keep working.
            _block(
                state,
                {
                    "question": (
                        "The stop condition fired, but verification is incomplete: "
                        + "; ".join(f"{entry['id']}: {entry['detail']}" for entry in integrity)
                        + ". Stop and report, or add time and resolve the failing checks?"
                    ),
                    "options": ["stop and report", "add time and resolve the checks"],
                    "source": "decide",
                    "detail": decision["rationale"],
                },
                now,
            )
        else:
            state["phase"] = "DONE"
            verdict = {"s2_done": "target_met", "s2_stalled": "no_gain", "s2_budget": "budget"}[outcome]
            state["stop_reason"] = verdict
            state["stop_kind"] = verdict
    elif outcome == "continue":
        state["phase"] = phase
    else:
        raise StateError(f"unknown outcome {outcome!r}")
