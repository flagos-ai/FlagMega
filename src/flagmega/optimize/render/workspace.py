# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Render graph timelines, operator/backend bars and revision history as provenance-bound SVG."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from html import escape
from pathlib import Path

from flagmega.optimize.render.swimlane import COLORS
from flagmega.optimize.render.workspace_panels import (
    LEFT,
    RIGHT,
    WIDTH,
    _render_bars,
    _render_grouped_bars,
    _render_milestones,
    _render_pending,
    _render_performance_point_table,
    _render_series,
    _render_timeline,
    _render_work_status,
)
from flagmega.optimize.render.workspace_validation import compact_history as compact_history
from flagmega.optimize.render.workspace_validation import milestone_gain as milestone_gain
from flagmega.optimize.render.workspace_validation import performance_points as performance_points
from flagmega.optimize.render.workspace_validation import revision_table_rows as revision_table_rows
from flagmega.optimize.render.workspace_validation import validate as validate
from flagmega.optimize.render.workspace_validation import validate_milestones as validate_milestones

STATUS_COLORS = {
    'measured': COLORS['tensor'], 'qualified': COLORS['tensor'], 'achieved': COLORS['store'], 'no_gain':
    COLORS['unknown'], 'rejected': COLORS['wait'], 'pending': COLORS['sync']
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


#: The maintained templates; a figure binds one by id, never by a filesystem path.
TEMPLATES_DIR = Path(__file__).resolve().parents[1] / 'assets' / 'workspace-figures'


TEMPLATE_IDS = ('backends', 'graph', 'history', 'milestones', 'operators')


def template_path(template_id):
    require(template_id in TEMPLATE_IDS, f'unknown figure template {template_id!r}; known: {", ".join(TEMPLATE_IDS)}')
    return TEMPLATES_DIR / f'{template_id}.json'


def renderer_sha256():
    """The digest a figure pins: this renderer plus the swimlane module it draws with."""
    digest = hashlib.sha256()
    source = Path(__file__).resolve()
    for path in (source, *(source.with_name(name) for name in (
        'swimlane.py', 'workspace_panels.py', 'workspace_validation.py',
    ))):
        digest.update(path.name.encode() + b'\0' + sha(path).encode() + b'\n')
    return digest.hexdigest()


def template_binding(template_id):
    """The binding a figure source records for ``template_id``."""
    return {
        'source': 'package', 'template_id': template_id, 'sha256': sha(template_path(template_id)),
        'renderer_sha256': renderer_sha256()
    }


def render(data):
    parts = []

    def text(x, y, content, size=13, fill='#334155', anchor='start'):
        parts.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}">{escape(str(content))}</text>'
        )

    def line(x1, y1, x2, y2, color='#cbd5e1', width=1, extra=''):
        parts.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" stroke-width="{width}" '
            f'{extra}/>'
        )

    def rect(x, y, w, h, fill, extra='', title=None):
        attributes = f'x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill}" {extra}'
        parts.append(f'<rect {attributes}><title>{escape(title)}</title></rect>' if title else f'<rect {attributes}/>')

    title = data['title'] + (' [SYNTHETIC EXAMPLE]' if data['synthetic'] else '')
    text(24, 32, title, 21, '#0f172a')
    text(24, 55, data['cohort'])
    text(24, 76, data.get('aggregation', data.get('uncertainty_method', 'No uncertainty interval supplied')))
    compact = compact_history(data)
    points = performance_points(data) if compact else []
    rows = points if compact and not data.get('pending_only') else data['rows']
    plot_width = WIDTH - LEFT - RIGHT
    if data.get('pending_only'):
        height = _render_pending(data, rows, plot_width, text, rect)
    elif data['kind'] == 'series':
        height = _render_series(data, rows, plot_width, compact, parts, line, text)
    elif data["kind"] == "bar" and data.get("group_by") == "scenario":
        height = _render_grouped_bars(data, rows, plot_width, line, text, rect)
    elif data["kind"] == "bar":
        height = _render_bars(data, rows, plot_width, line, text, rect)
    else:
        height = _render_timeline(data, rows, plot_width, parts, line, text, rect)
    height = _render_performance_point_table(data, compact, points, height, parts, text, rect)

    height = _render_milestones(data, compact, height, text, line, rect)

    height = _render_work_status(data, compact, height, text)

    metadata = escape(
        json.dumps(
            {
                "schema_version": 1,
                "synthetic": data["synthetic"],
                "provenance": data["provenance"],
                "template_binding": data.get("template_binding"),
                "working_status": None if compact else data.get("working_status"),
                "performance_points": points if compact else None,
            }
        )
    )
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" viewBox="0 0 {WIDTH} {height}"><'
        f'metadata>{metadata}</metadata><rect width="100%" height="100%" fill="white"/><defs><pattern '
        f'id="sampled-pattern" width="6" height="6" patternUnits="userSpaceOnUse"><path d="M0,6 L6,0" stroke="#334155" '
        f'stroke-opacity=".4"/></pattern><pattern id="unknown-pattern" width="8" height="8" '
        f'patternUnits="userSpaceOnUse"><path d="M0,0 L8,8 M0,8 L8,0" stroke="#64748b" stroke-opacity=".4"/></pattern><'
        f'/defs><g font-family="Inter,DejaVu Sans,sans-serif">'
        + "".join(parts)
        + "</g></svg>\n"
    )
    return svg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        require(args.input.resolve() != args.output.resolve(), 'output cannot overwrite input data')
        data = json.loads(args.input.read_text())
        validate(data, args.input)
        svg = render(data)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(svg)
        print(args.output)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(2, f'error: {error}\n')


if __name__ == '__main__':
    sys.exit(main())
