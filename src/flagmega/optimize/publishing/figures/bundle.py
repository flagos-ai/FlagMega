# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Collect, publish, and verify rendered figure bundles."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from flagmega.optimize.core.errors import FigureError, StateError
from flagmega.optimize.model.snapshot import figures_digest, read_snapshot
from flagmega.optimize.publishing.figures.provenance import (
    FIGURES_DIR,
    _protected_output,
    _provenance,
    _snapshot,
    figures_dir,
)
from flagmega.optimize.publishing.figures.render_bundle import dashboard, derive, render_source
from flagmega.optimize.publishing.figures.verify import _validated_svg


def collect(
    work_dir: str | Path,
    *,
    state: dict[str, Any] | None = None,
    prepare_state: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    next_step: str | None = None,
) -> dict[str, Any]:
    """Freeze the state, derive and render every figure, and rebuild the dashboard."""

    if state is None:
        state = read_snapshot(work_dir)
    if state is None:
        raise StateError("no run state yet; record the baseline first")
    digest = figures_digest(state)
    if prepare_state is not None:
        prepare_state(state)
    directory = figures_dir(work_dir)
    sources = directory / "sources"
    sources.mkdir(parents=True, exist_ok=True)
    snapshot = _snapshot(directory, state)
    rendered = []
    keep_sources: set[Path] = set()
    keep_svgs: set[Path] = set()
    keep_data: set[Path] = set()
    data_root = (directory / "data").resolve()
    for name, document in derive(state, snapshot, sources).items():
        source = sources / f"{name}.json"
        source.write_text(json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        svg_path = render_source(source, directory / f"{name}.svg")
        keep_sources.add(source.resolve())
        keep_svgs.add(svg_path.resolve())
        for pin in _provenance(source):
            pinned = (source.parent / str(pin.get("path") or "")).resolve()
            if pinned.is_relative_to(data_root):
                keep_data.add(pinned)
        rendered.append({"name": name, "source": str(source), "svg": str(svg_path)})
    _prune_bundle(
        directory,
        keep_snapshots={snapshot.resolve()},
        keep_sources=keep_sources,
        keep_svgs=keep_svgs,
        keep_data=keep_data,
    )
    board = directory / "dashboard.md"
    board.write_text(dashboard(state, [item["name"] for item in rendered], next_step=next_step), encoding="utf-8")
    # The manifest is how the figures boundary knows the bundle still describes
    # the run: it is written last, so a half-written bundle never passes.
    manifest = {
        "schema": "flagmega.optimize-figures/v1",
        "digest": digest,
        "revision": state.get("revision"),
        "snapshot": str(snapshot),
        "dashboard": str(board),
        "figures": [item["name"] for item in rendered],
    }
    (directory / "HEAD.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        "snapshot": str(snapshot),
        "revision": state.get("revision"),
        "figures": rendered,
        "dashboard": str(board),
    }


def _prune_bundle(
    directory: Path,
    *,
    keep_snapshots: set[Path],
    keep_sources: set[Path],
    keep_svgs: set[Path],
    keep_data: set[Path],
) -> list[str]:
    removed: list[str] = []
    for candidate in (
        sorted((directory / "snapshots").glob("state-*.json")) if (directory / "snapshots").is_dir() else ()
    ):
        if candidate.resolve() not in keep_snapshots:
            candidate.unlink(missing_ok=True)
            removed.append(str(candidate))
    for candidate in sorted((directory / "sources").glob("*.json")) if (directory / "sources").is_dir() else ():
        if candidate.resolve() not in keep_sources:
            candidate.unlink(missing_ok=True)
            removed.append(str(candidate))
    for candidate in sorted(directory.glob("*.svg")) if directory.is_dir() else ():
        if candidate.resolve() not in keep_svgs:
            candidate.unlink(missing_ok=True)
            removed.append(str(candidate))
    for candidate in sorted((directory / "data").glob("*.json")) if (directory / "data").is_dir() else ():
        if candidate.resolve() not in keep_data:
            candidate.unlink(missing_ok=True)
            removed.append(str(candidate))
    return removed


def publish(
    work_dir: str | Path,
    output: str | Path | None = None,
    *,
    clean: bool = True,
    state: dict[str, Any] | None = None,
    prepare_state: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    next_step: str | None = None,
) -> dict[str, Any]:
    """Collect the run's figures, then copy one self-contained bundle to ``output``.

    The bundle keeps the ``sources/<name>.json`` and ``../snapshots/state-*.json``
    layout, because every source pins the frozen state it was derived from; the
    renderer reproduces each SVG from the bundle alone, wherever it lives.  The
    same state copies the same bytes. The run's Git ignore rules keep the
    JSON provenance local while allowing the rendered SVGs into the report.
    When ``clean`` is true (the default), stale snapshots, sources, SVGs, and data
    files from earlier runs in ``output`` are removed.
    """

    root = Path(work_dir)
    target = root / FIGURES_DIR if output is None else Path(output)
    for probe in (target / "sources" / "figure.json", target / "snapshots" / "state.json"):
        if _protected_output(probe):
            raise FigureError("the output would write the run state; figures belong under optimize/figures")
    if target.exists() and not target.is_dir():
        raise FigureError(f"{target}: the output must be a directory")
    report = collect(root, state=state, prepare_state=prepare_state, next_step=next_step)
    snapshot = Path(report["snapshot"])
    data_root = (figures_dir(root) / "data").resolve()
    snap_dst = target / "snapshots" / snapshot.name
    pairs = [(snapshot, snap_dst)]
    keep_sources: set[Path] = set()
    keep_svgs: set[Path] = set()
    keep_data: set[Path] = set()
    for item in report["figures"]:
        source, svg = Path(item["source"]), Path(item["svg"])
        src_dst = target / "sources" / source.name
        svg_dst = target / svg.name
        pairs.append((source, src_dst))
        pairs.append((svg, svg_dst))
        keep_sources.add(src_dst.resolve())
        keep_svgs.add(svg_dst.resolve())
        for pin in _provenance(source):
            pinned = (source.parent / str(pin.get("path") or "")).resolve()
            try:
                relative = pinned.relative_to(data_root)
            except ValueError:
                continue
            data_dst = target / "data" / relative
            pairs.append((pinned, data_dst))
            keep_data.add(data_dst.resolve())
    files = []
    for source_path, destination in pairs:
        if destination.resolve() == source_path.resolve():
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source_path.read_bytes())
        files.append(str(destination))
    removed: list[str] = []
    if clean and target.resolve() != figures_dir(root).resolve():
        removed = _prune_bundle(
            target,
            keep_snapshots={snap_dst.resolve()},
            keep_sources=keep_sources,
            keep_svgs=keep_svgs,
            keep_data=keep_data,
        )
    return {
        "output": str(target),
        "snapshot": str(snap_dst),
        "figures": [item["name"] for item in report["figures"]],
        "files": files,
        **({"removed": removed} if removed else {}),
    }


_REPORT_FIGURE_LINK = re.compile(r"\((?:\./)?figures/([A-Za-z0-9._-]+)\.svg\)")


def verify_report_figures(report_path: str | Path, bundle_dir: str | Path | None = None) -> list[str]:
    """Check a published ``figures/`` bundle and every ``figures/<name>.svg`` a report embeds."""

    report = Path(report_path).expanduser().resolve()
    if not report.is_file():
        return [f"{report}: report file is missing"]
    try:
        text = report.read_text(encoding="utf-8")
    except OSError as error:
        return [f"{report}: cannot read report ({error})"]

    referenced = sorted(set(_REPORT_FIGURE_LINK.findall(text)))
    bundle = Path(bundle_dir).expanduser().resolve() if bundle_dir is not None else (report.parent / FIGURES_DIR)
    problems: list[str] = []

    if not bundle.is_dir():
        if referenced:
            problems.append(
                f"{bundle}: report embeds {', '.join(referenced)}, but the published figures bundle is missing; "
                "run `flagmega opt figures publish`"
            )
        return problems

    snapshots = sorted((bundle / "snapshots").glob("state-*.json")) if (bundle / "snapshots").is_dir() else []
    if len(snapshots) > 1:
        problems.append(
            f"{bundle / 'snapshots'}: holds {len(snapshots)} mixed state snapshots "
            f"({', '.join(p.name for p in snapshots)}); run `flagmega opt figures publish --clean`"
        )

    sources = sorted((bundle / "sources").glob("*.json")) if (bundle / "sources").is_dir() else []
    svgs = {path.stem: path for path in sorted(bundle.glob("*.svg"))}
    source_stems = {path.stem for path in sources}
    for orphan_svg in sorted(set(svgs) - source_stems):
        problems.append(f"{bundle / f'{orphan_svg}.svg'}: orphan SVG without sources/{orphan_svg}.json")

    for src in sources:
        svg = bundle / f"{src.stem}.svg"
        if not svg.is_file():
            problems.append(f"{svg}: missing rendered SVG for {src.name}")
            continue
        try:
            expected_svg = _validated_svg(src).encode("utf-8")
        except FigureError as error:
            problems.append(str(error))
            continue
        if svg.read_bytes() != expected_svg:
            problems.append(f"{svg}: on-disk SVG differs from {src.name}; re-run `flagmega opt figures publish`")

    for name in referenced:
        if not (bundle / f"{name}.svg").is_file() or not (bundle / "sources" / f"{name}.json").is_file():
            problems.append(
                f"report embeds figures/{name}.svg, which is missing from {bundle}; "
                "update the report links or run `flagmega opt figures publish`"
            )
    return problems
