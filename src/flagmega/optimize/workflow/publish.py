# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stateful workspace artifact and figure publication orchestration."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from flagmega.optimize import state as state_mod
from flagmega.optimize.publishing import artifacts as artifacts_mod
from flagmega.optimize.publishing import figures as figures_mod
from flagmega.optimize.workflow import brief as brief_mod


def publish_artifacts(
    work_dir: str | Path,
    *,
    artifact: str | Path | None = None,
    output: str | Path | None = None,
    subdir: str | None = None,
    stage_checkpoints: Sequence[str] = (),
    clean: bool = True,
    supersedes_artifact_sha256: str | None = None,
) -> dict[str, Any]:
    """Publish compiler artifacts from ``work_dir`` and record the state event."""

    root = Path(work_dir).expanduser().resolve()
    current = state_mod.load_state(root)
    return artifacts_mod.publish(
        root,
        artifact=artifact,
        output=output,
        subdir=subdir,
        stage_checkpoints=stage_checkpoints,
        clean=clean,
        supersedes_artifact_sha256=supersedes_artifact_sha256,
        state=current,
        record_event=state_mod.apply_event,
    )


def collect_figures(work_dir: str | Path) -> dict[str, Any]:
    """Load state, attach job timing evidence, collect figures, and build dashboard."""

    current = state_mod.load_state(work_dir)
    next_step = brief_mod.next_action(current) if current is not None else None
    return figures_mod.collect(
        work_dir,
        state=current,
        prepare_state=state_mod.attach_timing_evidence,
        next_step=next_step,
    )


def publish_figures(
    work_dir: str | Path,
    output: str | Path,
    *,
    clean: bool = False,
) -> dict[str, Any]:
    """Collect figures with live run state and publish a self-contained bundle."""

    current = state_mod.load_state(work_dir)
    next_step = brief_mod.next_action(current) if current is not None else None
    return figures_mod.publish(
        work_dir,
        output,
        clean=clean,
        state=current,
        prepare_state=state_mod.attach_timing_evidence,
        next_step=next_step,
    )
