# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Track structural findings, pinned rulesets, and figure scope."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping, MutableMapping
from pathlib import Path
from typing import Any, cast

from flagmega.optimize import gates
from flagmega.optimize.run_state.evidence import _best_known_artifact_digest
from flagmega.optimize.run_state.schema import _SHA256, _mapping, _nonempty, _require, _require_loop
from flagmega.optimize.task import (
    optimize_dir,
)

#: Analysis subjects, in the order ``opt analyze`` records them.
_ANALYSIS_SUBJECTS = ("artifact", "ttgir")


_FINDING_SEVERITIES = ("warning", "error")


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _analysis_state(state: Mapping[str, Any]) -> MutableMapping[str, Any]:
    """The analysis store, created lazily for runs whose snapshot predates it."""

    mutable = cast(MutableMapping[str, Any], state)
    analysis = cast(MutableMapping[str, Any], mutable.setdefault("analysis", {}))
    analysis.setdefault("selection", {})
    analysis.setdefault("ruleset", {})
    analysis.setdefault("records", {})
    analysis.setdefault("findings", {})
    return analysis


def _resolve_rulesets(selection: Mapping[str, Any]) -> dict[str, Any]:
    """Turn a task's ``analysis`` selection into one frozen ruleset per subject.

    ``packs`` narrows the registered packs; ``rules`` names exact rules.  A
    subject left without any selected pack or rule is disabled (``None``), so
    the run neither requires nor records an analysis of it.
    """

    from flagmega.analyze.engine import build_ruleset, registered_packs, select_packs

    packs = {pack.name: pack for pack in registered_packs()}
    requested_packs = [str(name) for name in selection.get("packs") or []]
    requested_rules = [str(name) for name in selection.get("rules") or []]
    rulesets: dict[str, Any] = {}
    for subject in _ANALYSIS_SUBJECTS:
        subject_packs = [
            name for name in requested_packs
            if name in packs and packs[name].subject == subject
        ]
        subject_rules = [
            name for name in requested_rules
            if any(
                rule.name == name
                for pack in packs.values()
                if pack.subject == subject
                for rule in pack.rules
            )
        ]
        if (requested_packs and not subject_packs) or (requested_rules and not subject_rules):
            rulesets[subject] = None
            continue
        rulesets[subject] = build_ruleset(
            select_packs(packs=subject_packs, rules=subject_rules, subject=subject)
        )
    return rulesets


def _frozen_rulesets(state: Mapping[str, Any]) -> Mapping[str, Any]:
    """The rulesets frozen at ``start_stage1``; recomputed for older runs."""

    analysis = _analysis_state(state)
    ruleset = analysis.get("ruleset") or {}
    if not ruleset:
        ruleset = _resolve_rulesets(analysis.get("selection") or {})
        analysis["ruleset"] = ruleset
    return ruleset


def _required_subjects(state: Mapping[str, Any]) -> list[str]:
    """Subjects this loop must analyze before its plan or its measurement.

    The artifact subject is always required when the ruleset selects it; the
    TTGIR subject only when the loop's profile pinned TTGIR evidence to read.
    """

    ruleset = _frozen_rulesets(state)
    required: list[str] = []
    if ruleset.get("artifact") is not None:
        required.append("artifact")
    profile = state.get("profile") or {}
    if ruleset.get("ttgir") is not None and profile.get("ttgir_evidence"):
        required.append("ttgir")
    return required


def _analysis_record_problems(state: Mapping[str, Any], digest: str | None) -> list[str]:
    """Why the recorded analyses do not describe ``digest`` (empty when they do)."""

    if digest is None:
        return ["no artifact is known yet: record the baseline with --artifact-sha256"]
    analysis = _analysis_state(state)
    records = analysis.get("records") or {}
    problems: list[str] = []
    for subject in _required_subjects(state):
        record = records.get(subject)
        if not isinstance(record, Mapping):
            problems.append(f"no {subject} analysis is recorded")
            continue
        recorded = str(record.get("artifact_sha256") or "")
        if recorded != digest:
            problems.append(
                f"the {subject} analysis is stale: it covers artifact {recorded[:12]}, "
                f"not {digest[:12]}"
            )
    return problems


def _open_findings(state: Mapping[str, Any]) -> list[MutableMapping[str, Any]]:
    """Findings of required subjects that still need a fix, an acceptance or a waiver."""

    analysis = _analysis_state(state)
    required = set(_required_subjects(state))
    return [
        item
        for item in (analysis.get("findings") or {}).values()
        if item.get("status") in ("open", "stale") and item.get("subject") in required
    ]


def analysis_rulesets(state: Mapping[str, Any]) -> Mapping[str, Any]:
    """The rulesets frozen when stage 1 started, keyed by subject."""

    return _frozen_rulesets(state)


def analysis_problems(state: Mapping[str, Any], digest: str | None) -> list[str]:
    """Why the recorded analyses do not describe ``digest`` (empty when they do)."""

    return _analysis_record_problems(state, digest)


def open_findings(state: Mapping[str, Any]) -> list[MutableMapping[str, Any]]:
    """Findings of required subjects that still need a disposition or a waiver."""

    return _open_findings(state)


def best_artifact_digest(state: Mapping[str, Any]) -> str | None:
    """The artifact a new loop would profile, as the run recorded it."""

    return _best_known_artifact_digest(state)


def analysis_artifact_digest(state: Mapping[str, Any]) -> str | None:
    """The artifact to analyze at the current stage of the loop."""

    if state.get("stage") in ("INTEGRATE", "VERIFY_MEASURE", "DECIDE"):
        record = gates.artifact_latest(state)
        if record is not None and gates.artifact_verified(record):
            digest = record["artifact_sha256"]
            if _SHA256.fullmatch(digest):
                return digest
    return _best_known_artifact_digest(state)


#: State keys that never change what a figure shows: the revision counter and
#: the timestamp are bookkeeping, so hashing them would make every collection
#: invalidate itself.
_FIGURE_NEUTRAL = frozenset({"revision", "updated_at"})


def figures_digest(state: Mapping[str, Any]) -> str:
    """Digest of everything the run's figures are derived from.

    The collector is deterministic, so two states with the same digest render
    the same sources.  Comparing this digest is how ``figures_problems`` knows
    whether a dashboard still describes the run, without caring how many
    bookkeeping events (including collecting again) happened in between.
    """

    document = {key: value for key, value in state.items() if key not in _FIGURE_NEUTRAL}
    payload = json.dumps(document, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def figures_manifest(state: Mapping[str, Any]) -> Path | None:
    """The collector's manifest for this run, or ``None`` when the run predates the path."""

    root = str(state.get("work_dir") or "")
    if not root:
        return None
    return optimize_dir(root) / "figures" / "HEAD.json"


def figures_problems(state: Mapping[str, Any]) -> list[str]:
    """Why the recorded figures do not describe this state (empty when they do)."""

    manifest = figures_manifest(state)
    if manifest is None:
        return ["the run state does not name its directory; collect the figures again"]
    if not manifest.is_file():
        return ["no figures were collected for this run"]
    try:
        record = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return [f"the figures manifest {manifest} is unreadable"]
    if not isinstance(record, Mapping):
        return [f"the figures manifest {manifest} is not an object"]
    problems: list[str] = []
    if str(record.get("digest") or "") != figures_digest(state):
        problems.append("the figures are stale: the run changed after they were collected")
    dashboard = str(record.get("dashboard") or "")
    if not dashboard or not Path(dashboard).is_file():
        problems.append(f"the figures dashboard {dashboard or '-'} is missing")
    return problems


def analysis_current(state: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Whether every required subject holds an analysis of the current artifact."""

    problems = _analysis_record_problems(state, _best_known_artifact_digest(state))
    return not problems, problems


def analysis_ready(state: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Whether the loop holds a current analysis of every required subject."""

    problems = _analysis_record_problems(state, _best_known_artifact_digest(state))
    if not problems and _open_findings(state):
        open_items = _open_findings(state)
        names = ", ".join(sorted({str(item.get("rule")) for item in open_items}))
        problems.append(f"{len(open_items)} open finding(s) need a plan disposition: {names}")
    return not problems, problems


def _record_analysis(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    """Record one subject's analysis and move its findings through their lifecycle.

    A re-analysis of the same subject opens what it still reports and resolves
    what disappeared, so a finding marks a defect, not a build.  A waived
    finding stays waived across rebuilds until the user says otherwise.
    """

    stage = state.get("stage")
    _require(
        stage in ("GRAPH_PLAN", "INTEGRATE"),
        "analysis is recorded at GRAPH_PLAN or INTEGRATE; advance the loop there first",
    )
    loop = _require_loop(state)
    analysis = _analysis_state(state)
    subject = _nonempty(event.get("subject"), "subject")
    _require(subject in _ANALYSIS_SUBJECTS, f"subject must be one of {', '.join(_ANALYSIS_SUBJECTS)}")
    pinned = _frozen_rulesets(state).get(subject)
    _require(
        pinned is not None,
        f"the task disables {subject!r} analysis; change task.analysis and start a new run",
    )
    given = _mapping(event.get("ruleset"), "ruleset")
    _require(
        _canonical_json(given) == _canonical_json(pinned),
        "the analysis ruleset does not match the ruleset frozen at start_stage1; "
        "re-run `flagmega opt analyze` with this run's task",
    )
    digest = _nonempty(event.get("artifact_sha256"), "artifact_sha256")
    _require(bool(_SHA256.match(digest)), "artifact_sha256 must be a sha256 hex digest")
    expected = analysis_artifact_digest(state)
    _require(
        expected is not None,
        "no artifact is known yet: record the baseline with --artifact-sha256 before analyzing",
    )
    _require(
        digest == expected,
        f"the analysis names artifact {digest[:12]}, but the current artifact is "
        f"{expected[:12]}; analyze the artifact this loop would ship",
    )
    document_sha = _nonempty(event.get("document_sha256"), "document_sha256")
    _require(bool(_SHA256.match(document_sha)), "document_sha256 must be a sha256 hex digest")
    raw = event.get("findings")
    _require(isinstance(raw, list), "findings must be a list")

    from flagmega.analyze.model import finding_fingerprint

    findings = analysis["findings"]
    seen: list[str] = []
    for index, entry in enumerate(raw):
        item = _mapping(entry, f"findings[{index}]")
        rule = _nonempty(item.get("rule"), f"findings[{index}].rule")
        severity = _nonempty(item.get("severity"), f"findings[{index}].severity")
        _require(
            severity in _FINDING_SEVERITIES,
            f"findings[{index}].severity must be one of {', '.join(_FINDING_SEVERITIES)}",
        )
        location = _mapping(item.get("location"), f"findings[{index}].location")
        evidence = _mapping(item.get("evidence"), f"findings[{index}].evidence")
        fingerprint = finding_fingerprint(rule, location, evidence)
        stated = item.get("fingerprint")
        if stated is not None:
            _require(
                stated == fingerprint,
                f"findings[{index}]: fingerprint does not match its rule, location and evidence",
            )
        _require(fingerprint not in seen, f"findings[{index}]: duplicate finding {fingerprint}")
        seen.append(fingerprint)
        previous = findings.get(fingerprint) or {}
        status = "waived" if previous.get("status") == "waived" else "open"
        record = {
            "rule": rule,
            "severity": severity,
            "location": dict(location),
            "evidence": dict(evidence),
            "fingerprint": fingerprint,
            "subject": subject,
            "status": status,
            "first_seen": previous.get("first_seen") or now,
            "last_seen": now,
            "loop": str(loop["id"]),
            "reported": int(previous.get("reported", 0) or 0) + 1,
        }
        if status == "waived" and previous.get("rationale"):
            record["rationale"] = previous["rationale"]
        findings[fingerprint] = record

    for fingerprint, item in findings.items():
        if (
            item.get("subject") == subject
            and fingerprint not in seen
            and item.get("status") in ("open", "stale")
        ):
            item["status"] = "resolved"
            item["resolved_at"] = now

    by_severity = {name: 0 for name in _FINDING_SEVERITIES}
    for fingerprint in seen:
        by_severity[findings[fingerprint]["severity"]] += 1
    analysis["records"][subject] = {
        "at": now,
        "loop": str(loop["id"]),
        "artifact_sha256": digest,
        "document_sha256": document_sha,
        "ruleset": copy.deepcopy(dict(pinned)),
        "summary": {"total": len(seen), "by_severity": by_severity},
        "findings": seen,
    }
