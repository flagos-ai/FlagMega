# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Render workspace figure panels as SVG."""

from __future__ import annotations

import textwrap
from collections import defaultdict
from html import escape

from flagmega.optimize.render.swimlane import COLORS
from flagmega.optimize.render.workspace_validation import milestone_gain, revision_table_rows

WIDTH, LEFT, RIGHT = 1500, 290, 55


def _render_work_status(data, compact, height, text):
    working = data.get('working_status')
    if working and not compact:
        text(24, height + 18, 'Actual working source / validation', 16, '#0f172a')
        for index, value in enumerate(working.get('visible_context', [])):
            text(24, height + 42 + index * 18, value, 11)
        height += 64 + 18 * len(working.get('visible_context', []))
    attempts = data.get('attempts_table', [])
    if attempts and not compact:
        text(24, height + 18, 'Actual attempt states — failures/pending are not zero-performance points', 16)
        py = height + 30
        for item in attempts:
            text(
                34, py + 18,
                f"{item['id']} | {item.get('source_id', 'source unavailable')} | {item['status']} | exit "
                f"{item.get('exit_code', 'unknown')}",
                11)
            py += 26
        height = py + 24
    return height


def _render_milestones(data, compact, height, text, line, rect):
    if 'milestones' in data and not compact:
        top = height + 5
        text(24, top + 18, 'Milestone improvements', 18, '#0f172a')
        text(
            24, top + 39,
            f"Gain uses the listed baseline; {data['metric']} ({data['unit']}), {data['direction']}-is-better. "
            f"Positive delta alone does not establish achievement.",
            12)
        columns = [24, 215, 805, 1150, 1320, WIDTH - 24]
        py = top + 52
        rect(24, py, WIDTH - 48, 31, '#e2e8f0')
        for column, heading in zip(
            columns,
            ["Milestone / revision", "Main improvement", "Performance / baseline", "Gain", "Status"],
            strict=True,
        ):
            text(column + 10, py + 21, heading, 12, "#0f172a")
        py += 31
        entries = data['milestones']
        if not entries:
            text(34, py + 24, 'No milestone entries yet.', 12)
            py += 36
        for item in entries:
            improvement = textwrap.wrap(item['main_improvement'], width=78) or ['']
            gain = milestone_gain(data, item)
            performance = (
                f"{item['baseline_value']:.6g} -> {item['value']:.6g} {data['unit']}"
                if gain is not None
                else f"{item['baseline_value']:.6g} -> unavailable"
            )
            baseline = textwrap.wrap("vs " + item["baseline_id"], width=39)
            first = [item["milestone_id"], item.get("revision_id") or "not selected"]
            values = [
                first, improvement, [performance, *baseline], [f'{gain:+.2%}' if gain is not None else 'unavailable'],
                [item['status']]
            ]
            row_height = max(len(cell) for cell in values) * 18 + 16
            rect(24, py, WIDTH - 48, row_height, '#f8fafc')
            for column, cell in zip(columns, values, strict=True):
                for index, value in enumerate(cell):
                    text(column + 10, py + 22 + index * 18, value, 12)
            line(24, py + row_height, WIDTH - 24, py + row_height)
            py += row_height
        height = py + 24
    return height


def _render_performance_point_table(data, compact, points, height, parts, text, rect):
    if compact and points:
        optimization_column = data.get('chart_role') == 'revision_history'
        revision_coverage = 'revision_table' in data
        table_rows = revision_table_rows(data, points) if revision_coverage else points
        value_x = 230 if optimization_column else 780
        summary_x = 650 if revision_coverage else 420
        py = height + 5
        rect(24, py, WIDTH - 48, 31, '#e2e8f0')
        text(34, py + 21, 'Revision' if revision_coverage else 'Performance point', 13, '#0f172a')
        text(
            value_x, py + 21, 'Model decode tokens/s or status' if revision_coverage else
            'Decode TPS' if data['unit'] == 'tokens/s' else f"{data['metric']} ({data['unit']})", 13, '#0f172a')
        if optimization_column:
            text(summary_x, py + 21, 'Main optimization', 13, '#0f172a')
        py += 31
        for point in table_rows:
            summary = point.get('main_improvement', 'Optimization summary pending')
            summaries = textwrap.wrap(summary, width=64) if revision_coverage else [summary]
            row_height = max(32, 16 + 16 * len(summaries))
            parts.append(
                f'<g class="performance-point-table-row" data-point-id="{escape(str(point["point_id"]), quote=True)}" '
                f'data-model-measured="{str(point.get("value") is not None).lower()}">'
            )
            rect(24, py, WIDTH - 48, row_height, '#f8fafc')
            text(34, py + 22, point['point_id'], 12)
            text(value_x, py + 22, f"{point['value']:.6f}" if point.get('value') is not None else point['model_status'],
                 12)
            if optimization_column:
                for index, summary_line in enumerate(summaries):
                    text(summary_x, py + 22 + index * 16, summary_line, 12)
            parts.append('</g>')
            py += row_height
        height = py + 24
    return height


def _render_pending(data, rows, plot_width, text, rect):
    height = 190 + 54 * len(rows)
    text(LEFT, 101, 'Capture pending — no measured axis or synthetic timeline', 15, '#475569')
    for index, row in enumerate(rows):
        py = 119 + index * 54
        text(LEFT - 14, py + 18, row['label'], anchor='end')
        rect(LEFT, py, plot_width, 40, '#f1f5f9')
        for line_index, value in enumerate(textwrap.wrap(row['reason'], width=140)[:2]):
            text(LEFT + 8, py + 16 + line_index * 16, value, 12)
    text(24, height - 28, data['pending_reason'], 12)
    return height


def _render_series(data, rows, plot_width, compact, parts, line, text):
    from flagmega.optimize.render.workspace import STATUS_COLORS, require

    height, bottom, top = 490, 380, 110
    valid = [row for row in rows if row.get('value') is not None]
    require(valid, 'series needs at least one measured point')
    xs = [row['x'] for row in rows]
    xmax = max(1, max(xs))
    ymin = min(row.get('low', row['value']) for row in valid)
    ymax = max(row.get('high', row['value']) for row in valid)
    padding = max((ymax - ymin) * .15, abs(ymax) * .03, 1e-9)
    ymin, ymax = max(0, ymin - padding), ymax + padding
    def x(v):
        return LEFT + v / xmax * plot_width
    def y(v):
        return bottom - (v - ymin) / (ymax - ymin) * (bottom - top)
    for tick in range(5):
        value = ymin + (ymax - ymin) * tick / 4
        line(LEFT, y(value), WIDTH - RIGHT, y(value))
        text(LEFT - 12, y(value) + 4, f'{value:.4g}', anchor='end')
    text(LEFT, 96, f"{data['metric']} ({data['unit']})")
    for index in sorted(set(xs)):
        labels = data.get('x_labels', {})
        text(x(index), bottom + 24, labels.get(str(index), index), anchor='middle')
    text((LEFT + WIDTH - RIGHT) / 2, bottom + 46, data['x_axis'], anchor='middle')
    groups = defaultdict(list)
    for row in rows:
        groups[row['label']].append(row)
    for label, group in groups.items():
        previous = None
        for row in sorted(group, key=lambda item: item['x']):
            if row.get('value') is None:
                text(x(row['x']), bottom - 8, '?', fill=COLORS['unknown'], anchor='middle')
                previous = None
                continue
            px, py = x(row['x']), y(row['value'])
            color = STATUS_COLORS[row['status']]
            if previous and ((compact and not row.get('_gap_before')) or row['x'] == previous['x'] + 1):
                line(x(previous['x']), y(previous['value']), px, py, COLORS['tensor'], 1.5)
            if 'low' in row:
                line(px, y(row['low']), px, y(row['high']), color, 1.5)
                for bound in ('low', 'high'):
                    line(px - 5, y(row[bound]), px + 5, y(row[bound]), color)
            parts.append(
                f'<circle class="performance-point-marker" cx="{px:.2f}" cy="{py:.2f}" r="5" fill="{color}"><'
                f'title>{escape(label)}: {row["value"]} {escape(data["unit"])}; {escape(row["status"])}</title><'
                f'/circle>'
            )
            if row['status'] == 'achieved':
                parts.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="9" fill="none" stroke="{color}"/>')
            text(px + 8, py - 9, label, 11)
            previous = row
    text(
        24,
        456,
        "Point status: blue measured/qualified; green ring achieved; gray no gain; orange rejected; purple "
        "pending. Missing values remain gaps.",
        12,
    )
    return height


def _bar_color(index):
    from flagmega.optimize.render.workspace import STATUS_COLORS

    return STATUS_COLORS["measured"] if index == 0 else COLORS[("simt", "store", "transfer", "sync")[index % 4]]


def _render_bar_legend(frameworks, text, rect):
    x, y = LEFT, 92
    row_height = 20
    max_chars = (WIDTH - RIGHT - LEFT - 36) // 7
    for index, framework in enumerate(frameworks):
        lines = textwrap.wrap(framework, width=max_chars)
        width = 36 + 7 * max(map(len, lines))
        if x > LEFT and x + width > WIDTH - RIGHT:
            x, y = LEFT, y + row_height
            row_height = 20
        rect(x, y, 12, 12, _bar_color(index))
        for offset, label in enumerate(lines):
            text(x + 18, y + 10 + 15 * offset, label, 12)
        x += width
        row_height = max(row_height, 20 + 15 * (len(lines) - 1))
    return y + row_height


def _render_grouped_bars(data, rows, plot_width, line, text, rect):
    from flagmega.optimize.render.workspace import require

    scenarios = data["scenarios"]
    frameworks = data["frameworks"]
    lookup = {(row["scenario"], row["label"]): row for row in rows}
    values = [row["value"] for row in rows if row.get("value") is not None]
    require(values, "grouped bars need at least one measured value")
    maximum = max(row.get("high", row["value"]) for row in rows if row.get("value") is not None) or 1
    has_unavailable = any(row.get("value") is None for row in rows)
    legend_bottom = _render_bar_legend(frameworks, text, rect)
    axis_label_y = legend_bottom + 14
    top = legend_bottom + 46
    bottom = top + 220
    height = bottom + (130 if has_unavailable else 110)
    def y(value):
        return bottom - value / maximum * (bottom - top)
    text(LEFT, axis_label_y, f"{data['metric']} ({data['unit']})")
    for tick in range(5):
        value = maximum * tick / 4
        line(LEFT, y(value), WIDTH - RIGHT, y(value))
        text(LEFT - 12, y(value) + 4, f'{value:.4g}', anchor='end')
    group_width = plot_width / len(scenarios)
    bar_width = min(64, group_width / (len(frameworks) + 1))
    for group_index, scenario in enumerate(scenarios):
        center = LEFT + group_width * (group_index + .5)
        text(center, bottom + 24, scenario, 12, anchor='middle')
        span = bar_width * len(frameworks)
        for index, framework in enumerate(frameworks):
            row = lookup.get((scenario, framework))
            bx = center - span / 2 + index * bar_width + bar_width * .1
            if row is None:
                continue
            if row.get('value') is None:
                rect(bx, top, bar_width * .8, bottom - top, '#f1f5f9', 'stroke="#94a3b8" stroke-dasharray="4 3"',
                     title=f'{scenario} / {framework}: unavailable — {row["reason"]}')
                text(bx + bar_width * .4, bottom + 44, 'unavailable', 10, '#64748b', anchor='middle')
                continue
            rect(
                bx,
                y(row["value"]),
                bar_width * 0.8,
                bottom - y(row["value"]),
                _bar_color(index),
                title=f"{scenario} / {framework}: {row['value']} {data['unit']} ({row['status']})",
            )
            if "low" in row:
                line(bx, y(row["low"]), bx + bar_width * 0.8, y(row["low"]), "#0f172a", 2)
                line(bx, y(row["high"]), bx + bar_width * 0.8, y(row["high"]), "#0f172a", 2)
            label = f"{row['value']:.4g}"
            font_size = min(11, int((bar_width - 4) / (.65 * len(label))))
            if font_size >= 8:
                text(bx + bar_width * 0.4, y(row["value"]) - 6, label, font_size, anchor="middle")
    text((LEFT + WIDTH - RIGHT) / 2, bottom + (64 if has_unavailable else 48), data["x_axis"], anchor="middle")
    text(
        24,
        height - 24,
        "Filled bars are measured values; dashed placeholders are unavailable and carry their reason in the "
        "tooltip.",
        12,
    )
    return height


def _render_bars(data, rows, plot_width, line, text, rect):
    from flagmega.optimize.render.workspace import STATUS_COLORS

    sort = data.get("sort_by", "input")
    if sort != "input":
        rows = sorted(
            rows, key=lambda row:
            (row.get('value') is None, -row['value']
             if row.get('value') is not None and sort == 'value_desc' else row.get('value', 0) or 0))
    maximum = max([row.get('high', row['value']) for row in rows if row.get('value') is not None] or [1]) or 1
    height = 145 + 39 * len(rows)
    text(LEFT, 96, f"{data['metric']} ({data['unit']})")
    for index, row in enumerate(rows):
        py = 113 + index * 39
        text(LEFT - 14, py + 16, row['label'], anchor='end')
        rect(LEFT, py, plot_width, 24, '#f1f5f9')
        if row.get('value') is None:
            text(LEFT + 8, py + 17, 'Unavailable: ' + row['reason'])
            continue
        value = row['value']
        rect(LEFT, py, value / maximum * (plot_width - 140), 24, STATUS_COLORS[row['status']])
        if 'low' in row:
            line(LEFT + row['low'] / maximum * (plot_width - 140), py + 12,
                 LEFT + row['high'] / maximum * (plot_width - 140), py + 12, '#0f172a', 2)
        text(LEFT + value / maximum * (plot_width - 140) + 8, py + 17,
             f'{value:.4g} {data["unit"]} / {row["status"]}', 11)
    return height


def _render_timeline(data, rows, plot_width, parts, line, text, rect):
    from flagmega.optimize.render.workspace import require

    intervals = [event for row in rows for event in row['intervals']]
    require(intervals, 'timeline needs real intervals; missing lanes are not idle')
    recorded_leaders = data.get('scope') == 'observed_role_leaders'
    recorded_callers = data.get('scope') == 'observed_TIR_callers'
    origin, end = data['observed_window_raw_units'
                       if recorded_callers else 'observed_window_ns' if recorded_leaders else 'window_ns']
    start_key, end_key = ('start_raw_units', 'end_raw_units') if recorded_callers else ('start_ns', 'end_ns')
    clock_unit = 'raw globaltimer units' if recorded_callers else 'ns'
    span = max(1, end - origin)
    def x(value):
        return LEFT + (value - origin) / span * plot_width

    text(
        LEFT,
        96,
        (
            f"{data['invocation']}; CTA{data['caller_capture']['cta']}/SM{data['caller_capture']['SM']}; raw "
            f"clock, resolution/calibration pending"
            if recorded_callers
            else f"{data['invocation']}; CTA{data['leader_capture']['cta']} nominal globaltimer ns; "
            f"resolution/calibration pending"
            if recorded_leaders
            else f"{data['invocation']}; common clock; relative ns from {origin}"
        ),
    )
    py = 110
    for row in rows:
        tracks = []
        placed = []
        for event in sorted(row['intervals'], key=lambda item: (item[start_key], item[end_key])):
            slot = next((i for i, endpoint in enumerate(tracks) if endpoint <= event[start_key]), len(tracks))
            if slot == len(tracks):
                tracks.append(event[end_key])
            else:
                tracks[slot] = event[end_key]
            placed.append((event, slot))
        row_height = max(1, len(tracks)) * 24 + 8
        rect(20, py, WIDTH - 40, row_height, '#f8fafc')
        text(LEFT - 12, py + 18, row['label'], anchor='end')
        if not placed:
            text(LEFT + 8, py + 18, row['status'])
        for event, slot in placed:
            start, stop = x(event[start_key]), x(event[end_key])
            extra = {
                'observed_activity': '', 'inflight_envelope':
                'fill-opacity=".08" stroke="#475569" stroke-dasharray="5 3"', 'sampled':
                'fill-opacity=".45" stroke="#475569"', 'inferred':
                'fill-opacity=".35" stroke="#64748b" stroke-dasharray="2 3"', 'unknown':
                'fill-opacity=".2" stroke="#64748b"'
            }[event['evidence']]
            tooltip = f"{event['id']}: {event[start_key]}..{event[end_key]} {clock_unit}; {event['evidence']}"
            if recorded_callers:
                tooltip = (
                    f"{event.get('callsite', event['id'])} / layer {event.get('layer')} / {event.get('role')}: "
                    f"{event[start_key]}..{event[end_key]} {clock_unit}; {event['evidence']}; TIR "
                    f"{event.get('source_link')}"
                )
                link = event.get('source_link', {})
                if link.get('path') and type(link.get('line')) is int:
                    parts.append('<a href="' + escape(str(link['path']) + '#L' + str(link['line']), quote=True) +
                                 '">')
            if stop == start:
                line(start, py + slot * 24 + 3, start, py + slot * 24 + 21, COLORS[event['kind']], 1)
            else:
                rect(start, py + slot * 24 + 3, stop - start, 18, COLORS[event['kind']], extra, tooltip)
                if event['evidence'] in {'sampled', 'unknown'}:
                    rect(start, py + slot * 24 + 3, stop - start, 18, f"url(#{event['evidence']}-pattern)")
            if recorded_callers and event.get('source_link', {}).get('path') and type(
                    event['source_link'].get('line')) is int:
                parts.append('</a>')
        py += row_height + 6
    height = py + 65
    for tick in range(5):
        offset = span * tick / 4
        text(LEFT + plot_width * tick / 4, py + 19, f"{offset:.0f}", anchor="middle")
    text(
        24,
        py + 46,
        (
            f"Observed TIR caller window: {end - origin} raw units; one CTA/SM, inclusive overlapping envelopes. "
            f"No cross-SM/host alignment or engine busy; full315 pending."
            if recorded_callers
            else f"Observed role-leader window: {end - origin} nominal ns; unobserved prefix/tail and D2H "
            f"excluded. No engine busy/full-warp/whole-model claim."
            if recorded_leaders
            else f"Full model window: {end - origin} ns. Missing attribution does not imply idle time; evidence "
            f"styles distinguish observations/envelopes/inference."
        ),
        12,
    )
    return height
