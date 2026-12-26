# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Commands that inspect artifact structure and compiled kernels."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from flagmega.optimize import gates, jobs, stage_ir
from flagmega.optimize import state as state_mod
from flagmega.optimize import task as task_mod
from flagmega.optimize.commands.common import _current_state, _root, _sha256_file
from flagmega.optimize.errors import (
    TaskError,
)


def _analysis_selection(ruleset: Mapping[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The pack and rule names a frozen ruleset lists, so a re-run reproduces it."""

    packs: list[str] = []
    rules: list[str] = []
    for pack in ruleset.get("packs") or ():
        if not isinstance(pack, Mapping):
            continue
        name = pack.get("name")
        if isinstance(name, str) and name:
            packs.append(name)
        for rule in pack.get("rules") or ():
            if isinstance(rule, Mapping) and isinstance(rule.get("name"), str):
                rules.append(rule["name"])
    return tuple(packs), tuple(rules)


def _require_frozen_ruleset(subject: str, document: Any, frozen: Mapping[str, Any]) -> None:
    """Refuse an analysis whose ruleset is not the one frozen at stage 1."""

    from flagmega.analyze.model import canonical_json

    if canonical_json(document.ruleset) != canonical_json(frozen):
        raise TaskError(
            f"the installed {subject} rule packs differ from the ruleset frozen at start_stage1; "
            "run analyze from the revision the run started with"
        )


def _analysis_expected_digest(state: Mapping[str, Any]) -> str | None:
    """Use the active loop's verified build once it reaches integration."""

    return state_mod.analysis_artifact_digest(state)


def _cmd_analyze(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    """Analyze the artifact this loop would ship and record the findings."""

    from flagmega.analyze import (
        collect_artifact_facts,
        collect_ttgir_facts,
        render_report,
        render_ttgir_report,
        require_matching_artifact,
        run_analysis,
        run_ttgir_analysis,
    )

    root = _root(args)
    state = _current_state(root)
    rulesets = state_mod.analysis_rulesets(state)
    if not any(rulesets.get(subject) for subject in ("artifact", "ttgir")):
        raise TaskError("this run froze no analysis ruleset; check task.analysis and start again")

    stage = state.get("stage")
    profile = state.get("profile") if isinstance(state.get("profile"), Mapping) else None
    if args.artifact:
        artifact = Path(args.artifact).expanduser().resolve()
    elif stage == "GRAPH_PLAN" and profile is not None:
        artifact = Path(str(profile["artifact_path"])).resolve()
    else:
        record = gates.artifact_latest(state)
        if not gates.artifact_verified(record):
            raise TaskError(
                "analyze needs a verified loop artifact at this stage: "
                "`flagmega opt loop artifact --path <dir>` first"
            )
        artifact = Path(str(record["path"])).resolve()

    digest = _analysis_expected_digest(state)
    if digest is None:
        raise TaskError(
            "no artifact is known yet: record the baseline with --artifact-sha256 first"
        )
    manifest = artifact / "artifact.json"
    if not manifest.is_file():
        raise TaskError(f"{artifact} has no artifact.json; analyze an executable artifact directory")
    actual = _sha256_file(manifest)
    if actual != digest:
        raise TaskError(
            f"the artifact at {artifact} is {actual[:12]}, but this loop ships {digest[:12]}; "
            "analyze the artifact the loop would ship"
        )

    evidence: Path | None = None
    if args.ttgir_evidence:
        evidence = Path(args.ttgir_evidence).expanduser().resolve()
    elif profile is not None and profile.get("ttgir_evidence"):
        evidence = Path(str(profile["ttgir_evidence"])).resolve()

    artifact_facts = collect_artifact_facts(artifact)
    documents: dict[str, Any] = {}
    reports: dict[str, str] = {}
    artifact_ruleset = rulesets.get("artifact")
    if artifact_ruleset is not None:
        packs, rules = _analysis_selection(artifact_ruleset)
        document = run_analysis(artifact_facts, packs=packs, rules=rules)
        _require_frozen_ruleset("artifact", document, artifact_ruleset)
        documents["artifact"] = document
        reports["artifact"] = render_report(document)

    from flagmega.analyze.ttgir import supports_ttgir

    ttgir_ruleset = rulesets.get("ttgir")
    if ttgir_ruleset is not None and evidence is not None and supports_ttgir(artifact_facts.target):
        packs, rules = _analysis_selection(ttgir_ruleset)
        ttgir_facts = collect_ttgir_facts(evidence)
        require_matching_artifact(ttgir_facts, artifact_facts)
        document = run_ttgir_analysis(ttgir_facts, packs=packs, rules=rules)
        _require_frozen_ruleset("ttgir", document, ttgir_ruleset)
        documents["ttgir"] = document
        reports["ttgir"] = render_ttgir_report(document)

    if not documents:
        raise TaskError(
            "there is nothing to analyze: every subject is disabled, or the profile pinned "
            "no TTGIR evidence (do not capture with --no-ttgir)"
        )

    loop_id = str((state.get("loop") or {}).get("id") or "loop")
    output = task_mod.optimize_dir(root) / "analysis" / loop_id
    written: dict[str, Any] = {}
    for subject, document in documents.items():
        data = document.to_data()
        document_path = output / f"{subject}.json"
        report_path = output / f"{subject}.md"
        task_mod.atomic_write_text(
            document_path,
            json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        )
        task_mod.atomic_write_text(report_path, reports[subject] + "\n")
        state = state_mod.apply_event(
            root,
            {
                "type": "record_analysis",
                "subject": subject,
                "ruleset": rulesets[subject],
                "document_sha256": document.sha256,
                "artifact_sha256": digest,
                "findings": [finding.to_data() for finding in document.findings],
            },
        )
        written[subject] = {
            "document": data,
            "summary": data["summary"],
            "document_path": str(document_path),
            "report": str(report_path),
        }

    open_findings = [
        {
            "fingerprint": item.get("fingerprint"),
            "rule": item.get("rule"),
            "severity": item.get("severity"),
            "location": item.get("location"),
            "status": item.get("status"),
        }
        for item in ((state.get("analysis") or {}).get("findings") or {}).values()
        if item.get("status") in ("open", "stale")
    ]
    lines = [
        f"analysis recorded for artifact {digest[:12]}: "
        + ", ".join(
            f"{subject} {item['summary']['total']} finding(s)" for subject, item in written.items()
        )
    ]
    for subject, item in written.items():
        summary = item["summary"]
        lines.append(
            f"  {subject}: {summary['by_severity']['warning']} warning, "
            f"{summary['by_severity']['error']} error; report {item['report']}"
        )
    for item in open_findings:
        symbol = (item.get("location") or {}).get("entry_symbol", "?")
        lines.append(
            f"  open: {item['severity']} {item['rule']} at {symbol} "
            f"[{str(item['fingerprint'])[:12]}]"
        )
    stage_manifest = stage_ir.find_manifest(jobs.jobs_root(root), digest)
    if stage_manifest is not None:
        lines.append(f"stage IR evidence: {stage_manifest}")
    return (
        {
            "artifact": {"path": str(artifact), "sha256": digest},
            "analysis_dir": str(output),
            "subjects": written,
            "findings": open_findings,
            **({"stage_evidence": str(stage_manifest)} if stage_manifest is not None else {}),
        },
        lines,
    )
