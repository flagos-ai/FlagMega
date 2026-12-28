# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate final run closure and apply recorded waivers."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from flagmega.optimize.core.metrics import UNWAIVABLE_CHECKS, promotable
from flagmega.optimize.gates.progress import kernels_waived, waiver_for
from flagmega.optimize.gates.stages import _check


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _done_checks(state: Mapping[str, Any], checks: list[dict[str, Any]]) -> None:
    from flagmega.optimize.publishing import artifacts as artifacts_mod
    from flagmega.optimize.publishing import figures as figures_mod

    kind = state.get("stop_kind")
    recorded = (state.get("gates") or {}).get("s2")
    if kind == "manual":
        _check(
            checks,
            "s2_gate",
            True,
            f"stopped by the user ({state.get('stop_reason')}); no achievement is claimed",
        )
    elif isinstance(recorded, Mapping):
        _check(
            checks,
            "s2_gate",
            recorded.get("pass") is True,
            str(recorded.get("summary") or "recorded s2 gate"),
        )
    else:
        _check(checks, "s2_gate", False, "the run did not record a final s2 gate")

    best = (state.get("measurements") or {}).get("best")
    best_digest = best.get("artifact_sha256") if isinstance(best, Mapping) and promotable(best) else None
    profile = state.get("profile")
    if kind != "manual" and isinstance(best_digest, str) and best_digest and isinstance(profile, Mapping):
        prof_digest = str(profile.get("artifact_sha256") or "")
        _check(
            checks,
            "final_profile",
            prof_digest == best_digest,
            (
                f"final profile pins best artifact {best_digest[:12]}"
                if prof_digest == best_digest
                else f"recorded profile pins {prof_digest[:12] or 'none'}, not final best artifact {best_digest[:12]}; "
                "run `flagmega opt profile capture` on the final best artifact and record it with `flagmega opt "
                "profile`"
            ),
        )

    report = state.get("report")
    if not isinstance(report, Mapping) or not report.get("path"):
        _check(checks, "report", False, "no report recorded")
        return

    report_path_text = str(report.get("path") or "")
    recorded_sha = str(report.get("sha256") or "")
    if not recorded_sha:
        _check(checks, "report", True, f"report {report_path_text}")
        return

    report_path = Path(report_path_text)
    if not report_path.is_file():
        _check(checks, "report", False, f"report {report_path} is missing on disk")
        return
    actual_sha = _file_sha256(report_path)
    if actual_sha != recorded_sha:
        _check(
            checks,
            "report",
            False,
            f"report {report_path} changed since `flagmega opt report` "
            f"(recorded {recorded_sha[:12]}, on disk {actual_sha[:12]}); re-run `flagmega opt report --file "
            f"{report_path}`",
        )
        return

    figure_problems = figures_mod.verify_report_figures(report_path)
    _check(
        checks,
        "report",
        not figure_problems,
        f"report {report_path}" if not figure_problems else "; ".join(figure_problems),
    )

    if kind != "manual" and isinstance(best_digest, str) and best_digest:
        artifacts_dir = report_path.parent / "artifacts"
        has_published_state = bool((state.get("artifacts") or {}).get("published"))
        if artifacts_dir.is_dir() or has_published_state:
            artifact_problems = artifacts_mod.verify_published(
                artifacts_dir, expected_best_sha256=best_digest, allow_superseded=True
            )
            _check(
                checks,
                "published_artifacts",
                not artifact_problems,
                (
                    f"published artifacts under {artifacts_dir} pin best {best_digest[:12]}"
                    if not artifact_problems
                    else "; ".join(artifact_problems)
                ),
            )


def _apply_waiver(state: Mapping[str, Any], stage: str, checks: list[dict[str, Any]]) -> bool:
    applied = False
    for entry in checks:
        if entry["ok"] or entry.get("informational") or entry["id"] in UNWAIVABLE_CHECKS:
            continue
        grant = waiver_for(state, stage, entry["id"])
        if grant is None:
            continue
        if entry["id"] == "kernels" and not kernels_waived(state, stage):
            covered = ", ".join(grant.get("kernels") or []) or "none"
            entry["detail"] += f" (the waiver from {grant.get('question', '?')} covers only: {covered})"
            continue
        entry["ok"] = True
        entry["waived"] = True
        entry["detail"] = (
            f"waived by the user's answer to {grant.get('question', '?')} "
            f"({grant.get('reason', '')}): {entry['detail']}"
        )
        applied = True
    return applied
