# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Record user questions, waivers, and run completion."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from typing import Any, cast

from flagmega.optimize import gates
from flagmega.optimize.core import clock
from flagmega.optimize.state import requirements as evidence
from flagmega.optimize.state.analysis import _analysis_state
from flagmega.optimize.state.loops import _archive_loop
from flagmega.optimize.state.schema import (
    STOP_VERDICTS,
    _flag,
    _mapping,
    _nonempty,
    _number,
    _require,
    _string_list,
)


def _next_question_id(state: Mapping[str, Any]) -> str:
    return f"q{len(state.get('questions') or []) + 1:03d}"


def _open_question(state: Mapping[str, Any]) -> MutableMapping[str, Any] | None:
    for item in reversed(state.get("questions") or []):
        if "answer" not in item:
            return cast(MutableMapping[str, Any], item)
    return None


def _block(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    phase = state.get("phase")
    _require(phase in ("S1", "S2"), f"cannot block in phase {phase!r}")
    question = _nonempty(event.get("question"), "question")
    options = event.get("options", [])
    identifier = _next_question_id(state)
    state["questions"].append(
        {
            "id": identifier,
            "at": now,
            "phase": phase,
            "stage": state.get("stage"),
            "text": question,
            "options": _string_list(options, "options"),
            "source": str(event.get("source") or "orchestrator"),
            "detail": str(event.get("detail") or ""),
        }
    )
    state["blocked_from"] = {"phase": phase, "stage": state.get("stage"), "at": now, "question": identifier}
    state["phase"] = "BLOCKED_USER"


def _record_waiver(state: dict[str, Any], event: Mapping[str, Any], now: str, answer: str) -> None:
    """Grant the user's waiver of named, currently failing checks of the paused phase's gate."""

    origin = state.get("blocked_from") or {}
    paused = str(origin.get("phase") or "").lower()
    stage = str(event.get("gate") or paused).lower()
    _require(stage in gates.WAIVABLE_GATES, f"gate must be one of {', '.join(gates.WAIVABLE_GATES)}")
    _require(stage == paused, f"the paused phase is {origin.get('phase')}; only its gate can be waived")
    checks = event.get("checks")
    _require(isinstance(checks, list) and bool(checks), "checks must name at least one failing check")
    names = list(dict.fromkeys(_string_list(checks, "checks")))
    _require("all" not in names, "waive named checks; 'all' is not accepted")
    fixed = [name for name in names if name in gates.UNWAIVABLE_CHECKS]
    _require(
        not fixed,
        f"{', '.join(fixed)} cannot be waived: shipping needs a verified best and artifact measured on "
        "the task device, and completion is decided by the target or a stop rule",
    )
    failing = gates.failing_checks(state, stage, now)
    unknown = [name for name in names if name not in failing]
    _require(
        not unknown,
        f"{', '.join(unknown)} is not a failing {stage} check; failing: {', '.join(failing) or 'none'}",
    )
    question = _open_question(state)
    _require(question is not None, "no open question records the user's decision")
    reason = _nonempty(event.get("reason") or answer, "reason")
    grants = state["waivers"].setdefault(stage, [])
    for name in names:
        grant: dict[str, Any] = {
            "check": name,
            "at": now,
            "reason": reason,
            "question": cast(Mapping[str, Any], question)["id"],
        }
        if name == "kernels":
            grant["kernels"] = gates.failing_kernel_ids(state, stage)
        grants.append(grant)


def _waive_findings(state: dict[str, Any], waivers: Mapping[str, Any], now: str) -> None:
    """The user's answer to an error finding: waive named fingerprints with a reason."""

    findings = _analysis_state(state).get("findings") or {}
    question = _open_question(state)
    _require(question is not None, "no open question records the user's decision")
    _require(isinstance(waivers, Mapping) and bool(waivers), "waive_findings must name at least one finding")
    for fingerprint, reason in waivers.items():
        item = findings.get(fingerprint)
        _require(item is not None, f"waive_findings names unknown finding {fingerprint!r}")
        _require(
            item.get("status") in ("open", "stale"),
            f"finding {fingerprint} is {item.get('status')!r}, not open",
        )
        item["status"] = "waived"
        item["rationale"] = _nonempty(reason, f"waive_findings[{fingerprint}]")
        item["waived_at"] = now
        item["waived_question"] = cast(Mapping[str, Any], question)["id"]


def _waive_traces(state: dict[str, Any], payload: Mapping[str, Any], now: str, answer: str) -> None:
    """The user's answer to a missing kernel trace: waive named accepted kernels.

    Only the user may skip the swimlane, because the rule is about what ships.
    The grant is scoped to the loop it was given in and to the kernels that
    are accepted and missing a trace at that moment.
    """

    origin = state.get("blocked_from") or {}
    _require(
        state.get("phase") == "BLOCKED_USER",
        "a waiver records the user's answer; ask first with `opt block`",
    )
    _require(
        origin.get("stage") == "KERNEL_LOOPS",
        "a kernel trace is waived while the run is blocked at KERNEL_LOOPS",
    )
    loop = state.get("loop")
    _require(isinstance(loop, Mapping), "no active loop records the kernel traces")
    kernels = payload.get("kernels")
    _require(isinstance(kernels, list) and bool(kernels), "kernels must name at least one kernel")
    names = list(dict.fromkeys(_string_list(kernels, "kernels")))
    rows = {row["id"]: row for row in gates.kernel_rows(state)}
    for kernel_id in names:
        row = rows.get(kernel_id)
        _require(row is not None, f"kernel {kernel_id!r} is not part of the current plan")
        _require(
            row["ok"],
            f"kernel {kernel_id!r} is not accepted; only an accepted kernel needs a trace",
        )
        record = (state.get("kernels") or {}).get(kernel_id) or {}
        ready, _ = gates.kernel_trace_ready(state, kernel_id, record)
        _require(not ready, f"kernel {kernel_id!r} already pins a trace; nothing to waive")
    reason = _nonempty(payload.get("reason") or answer, "reason")
    question = _open_question(state)
    _require(question is not None, "no open question records the user's decision")
    state.setdefault("trace_waivers", []).append(
        {
            "kernels": names,
            "loop": str(loop["id"]),
            "at": now,
            "reason": reason,
            "question": cast(Mapping[str, Any], question)["id"],
        }
    )


def _waive_gate(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    _require(
        state.get("phase") == "BLOCKED_USER",
        "a waiver records the user's answer; ask first with `opt block`",
    )
    _record_waiver(state, event, now, "")


def _unblock(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    _require(state.get("phase") == "BLOCKED_USER", "the run is not blocked on a question")
    origin = state.get("blocked_from") or {}
    _require(origin.get("phase") in ("S1", "S2"), "blocked state lost its origin phase")
    answer = _nonempty(event.get("answer"), "answer")

    if "waive" in event:
        _record_waiver(state, _mapping(event["waive"], "waive"), now, answer)
    if "waive_findings" in event:
        _waive_findings(state, _mapping(event["waive_findings"], "waive_findings"), now)
    if "waive_traces" in event:
        _waive_traces(state, _mapping(event["waive_traces"], "waive_traces"), now, answer)

    restart = event.get("restart_loop")
    if restart is None:
        restart = origin.get("stage") == "DECIDE"
    restart = _flag(restart, "restart_loop")

    question = _open_question(state)
    _require(question is not None, "no open question to answer")
    cast(MutableMapping[str, Any], question)["answer"] = answer
    cast(MutableMapping[str, Any], question)["answered_at"] = now

    for key in ("stage1_extra_hours", "stage2_extra_hours"):
        if key in event:
            hours = _number(event[key], key)
            _require(hours >= 0, f"{key} must be >= 0")
            state["budget"][key] = float(state["budget"].get(key, 0.0) or 0.0) + hours

    paused = clock.hours_between(origin.get("at"), now)
    budget = state["budget"]
    budget["paused_hours"] = float(budget.get("paused_hours", 0.0) or 0.0) + paused
    phase_key = f"paused_{str(origin['phase']).lower()}_hours"
    budget[phase_key] = float(budget.get(phase_key, 0.0) or 0.0) + paused

    if restart and isinstance(state.get("loop"), Mapping):
        _archive_loop(state, "abandoned", f"user answer: {answer}", now, None)
        state["loop"] = None
    state["stage"] = None if restart else origin.get("stage")
    state["phase"] = origin["phase"]
    state["blocked_from"] = None

    # A waiver that answers a failed S1 decision moves the run on when the
    # waived gate now passes; the gate is recorded as the S1 receipt.
    answered = cast(Mapping[str, Any], question)["id"]
    if (
        state["phase"] == "S1"
        and state.get("loop") is None
        and any(grant.get("question") == answered for grant in gates.waiver_grants(state, "s1"))
    ):
        gate = gates.evaluate(state, "s1", now)
        if gate["pass"]:
            state["gates"]["s1"] = gate
            state["phase"] = "S2"


def _finish(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    _require(state.get("phase") != "DONE", "the run is already finished")
    reason = _nonempty(event.get("reason"), "reason")
    _require(
        reason not in STOP_VERDICTS,
        f"{reason!r} is a gate verdict; a manual stop records why the user stopped the run",
    )
    if state.get("phase") == "BLOCKED_USER":
        question = _open_question(state)
        if question is not None:
            question["answer"] = reason
            question["answered_at"] = now
        state["blocked_from"] = None
    _archive_loop(state, "finished", reason, now, None)
    state["phase"] = "DONE"
    state["stage"] = None
    state["loop"] = None
    state["stop_reason"] = reason
    state["stop_kind"] = "manual"


def _record_report(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    _require(state.get("phase") == "DONE", "a report is recorded after the run is finished")
    evidence.require("record the report", evidence.for_report(state))
    state["report"] = {
        "path": _nonempty(event.get("path"), "path"),
        "sha256": str(event.get("sha256") or ""),
        "verdict": gates.verdict(state),
        "at": now,
    }
