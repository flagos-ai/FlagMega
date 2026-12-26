# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate workspace figure rows and provenance."""

from __future__ import annotations

import json
import math
import re

from flagmega.optimize.render.swimlane import COLORS, EVIDENCE


def milestone_gain(data, row):
    if row.get('value') is None:
        return None
    baseline, value = row['baseline_value'], row['value']
    return value / baseline - 1 if data['direction'] == 'higher' else 1 - value / baseline


def compact_history(data):
    return data['kind'] == 'series' and data.get('chart_role') in {'revision_history', 'milestone_history'}


def performance_points(data):
    """One shared curve/table list; only numerical changes create records."""
    selected, last, gaps = [], {}, set()
    for row in sorted(data['rows'], key=lambda item: (item['x'], item['label'])):
        group = (row['label'], json.dumps(row.get('cohort_id', data['cohort']), sort_keys=True))
        if row.get('value') is None or row.get('status') == 'pending':
            gaps.add(group)
            continue
        if last.get(group) == row['value']:
            continue
        point = dict(row)
        point['_gap_before'] = group in gaps
        point['point_id'] = row.get('point_id') or data.get('x_labels', {}).get(str(
            row['x'])) or f"{row['label']} / {row['x']}"
        selected.append(point)
        last[group] = row['value']
        gaps.discard(group)
    return selected


def revision_table_rows(data, points):
    from flagmega.optimize.render.workspace import nonempty, require

    table = data.get('revision_table')
    if table is None:
        return points
    require(
        data.get('chart_role') == 'revision_history' and isinstance(table, list) and table,
        'revision table belongs to revision history')
    numerical = {p['point_id']: p for p in points}
    seen, measured = set(), set()
    for row in table:
        rid = row.get('point_id')
        require(nonempty(rid) and rid not in seen, 'revision table IDs must be unique')
        seen.add(rid)
        require(nonempty(row.get('main_improvement')), 'revision table needs a main optimization')
        if row.get('value') is None:
            require(rid not in numerical and nonempty(row.get('model_status')),
                    'unmeasured table row must not hide a numerical point')
            require(not row.get('measurement_ids'), 'unmeasured table row cannot claim model samples')
        else:
            point = numerical.get(rid)
            require(
                point is not None and row['value'] == point['value']
                and row.get('measurement_ids') == point.get('measurement_ids')
                and row['main_improvement'] == point.get('main_improvement'),
                'revision table numeric row must match its full-model point')
            measured.add(rid)
    require(measured == set(numerical), 'revision table must cover every full-model point')
    return table


def validate_milestones(data):
    from flagmega.optimize.render.workspace import nonempty, number, require

    achieved_points = {(row['label'], row['x'])
                       for row in data['rows']
                       if data['kind'] == 'series' and row.get('status') == 'achieved'}
    require(not achieved_points or 'milestones' in data, 'achieved curve points need milestone table entries')
    if data.get('x_axis') == 'milestone':
        require('milestones' in data, 'milestone history needs its improvement table')
    if 'milestones' not in data:
        return
    require(data['kind'] == 'series', 'milestone table belongs to a history series')
    require(data.get('direction') in {'higher', 'lower'}, 'milestone gains need higher/lower direction')
    require(isinstance(data['milestones'], list), 'milestones must be a list')
    points = {(row['label'], row['x']): row for row in data['rows']}
    seen, table_points, table_achieved = set(), set(), set()
    for item in data['milestones']:
        milestone = item.get('milestone_id')
        require(
            isinstance(milestone, str) and re.fullmatch(r'm[0-9]{3,}', milestone) and milestone not in seen,
            'unique mNNN milestone ID required')
        seen.add(milestone)
        for key in ('series', 'baseline_id', 'main_improvement'):
            require(nonempty(item.get(key)), f'milestone {key} required')
        require(
            item.get('status') in {'achieved', 'open', 'pending', 'no_gain', 'rejected', 'improved'},
            'invalid milestone status')
        require(
            type(item.get('point_x')) is int and type(item.get('baseline_point_x')) is int
            and 0 <= item['baseline_point_x'] < item['point_x'], 'milestone baseline must precede the candidate point')
        key = (item['series'], item['point_x'])
        require(key not in table_points, 'each milestone must have a distinct plotted point')
        table_points.add(key)
        point = points.get(key)
        baseline = points.get((item['series'], item.get('baseline_point_x')))
        require(point is not None and baseline is not None, 'milestone/baseline must reference plotted points')
        require((item['status'] == 'achieved') == (point.get('status') == 'achieved'),
                'milestone table/curve achievement states disagree')
        require(
            number(item.get('baseline_value')) and item['baseline_value'] > 0
            and baseline.get('value') == item['baseline_value'],
            'milestone baseline disagrees with curve or is not positive')
        require(item.get('value') == point.get('value'), 'milestone value disagrees with plotted point')
        if item.get('value') is None:
            require(item['status'] != 'achieved' and nonempty(item.get('reason')),
                    'missing milestone performance cannot be achieved')
            continue
        gain = milestone_gain(data, item)
        if item['status'] == 'achieved':
            table_achieved.add(key)
            require(gain > 0 and point.get('status') == 'achieved',
                    'achieved milestone needs a positive gain and matching achieved point')
            require(
                isinstance(item.get('revision_id'), str) and re.fullmatch(r'r[0-9]{3,}', item['revision_id']),
                'achieved milestone needs winning revision')
        if 'gain' in item:
            require(
                number(item['gain']) and math.isclose(item['gain'], gain, rel_tol=1e-9, abs_tol=1e-12),
                'supplied gain disagrees with metric values')
    require(achieved_points == table_achieved, 'every achieved curve point needs its matching achieved milestone entry')


def validate(data, input_path):
    from flagmega.optimize.render.workspace import (
        STATUS_COLORS,
        nonempty,
        number,
        renderer_sha256,
        require,
        sha,
        template_path,
    )

    require(data.get('schema_version') == 1, 'schema_version must be 1')
    require(type(data.get('synthetic')) is bool, 'synthetic must be explicit')
    require(data.get('kind') in {'series', 'bar', 'timeline'}, 'kind must be series/bar/timeline')
    for key in ('title', 'unit', 'cohort'):
        require(nonempty(data.get(key)), f'{key} is required')
    binding = data.get('template_binding')
    if binding is not None:
        require(isinstance(binding, dict), 'template_binding must be an object')
        require(binding.get('source') == 'package',
                'template_binding must name a packaged template ({"source": "package", "template_id": ...}); '
                'path bindings to the retired skills/flagmega-developer copies are no longer accepted')
        template = template_path(binding.get('template_id'))
        require(sha(template) == binding.get('sha256'), 'canonical template source changed')
        definition = json.loads(template.read_text())
        require(data['kind'] == definition['kind'] and data.get('chart_role') == definition.get('chart_role'),
                'figure kind/role differs from the bound canonical template')
        require(binding.get('renderer_sha256') == renderer_sha256(), 'maintained renderer source changed')
    provenance = data.get('provenance')
    require(isinstance(provenance, list), 'provenance must be a list')
    if not data['synthetic']:
        require(provenance, 'actual figures need raw/audited-summary pins')
        for item in provenance:
            path = (input_path.parent / item['path']).resolve()
            require(path.is_file() and sha(path) == item['sha256'], 'provenance file changed or is missing')
    rows = data.get('rows')
    require(isinstance(rows, list) and rows, 'rows must be nonempty; empty templates are not measurements')
    if data.get('pending_only'):
        require(not data['synthetic'], 'pending working panels must describe actual evidence state')
        require(nonempty(data.get('pending_reason')), 'pending panel needs its actual missing-evidence reason')
        require(not data.get('window_ns') and not data.get('timebase'),
                'pending panel cannot fabricate a clock or execution window')
        require(
            all(
                nonempty(row.get('label')) and nonempty(row.get('reason')) and row.get('value') is None
                and not row.get('intervals') for row in rows), 'pending panel cannot contain measurements or intervals')
        require(not data.get('milestones'), 'pending-only panels cannot claim achieved milestones')
        return
    if data['kind'] == 'timeline':
        _validate_timeline_scope(data, provenance, rows)
    else:
        require(nonempty(data.get('metric')), 'metric is required')
        if data['kind'] == 'bar':
            require(data.get('sort_by', 'input') in {'input', 'value_desc', 'value_asc'}, 'invalid bar sort order')
            if data.get('chart_role') == 'graph_operator_latency':
                require(
                    data.get('sort_by') == 'value_desc' and nonempty(data.get('aggregation')),
                    'graph latency bars need descending time and declared aggregation')
        if data['kind'] == 'series':
            require(
                data.get('x_axis') in {'attempt', 'revision', 'iteration', 'milestone'},
                'series needs an explicit attempt/revision/iteration/milestone axis')
        keys = set()
        for row in rows:
            require(nonempty(row.get('label')), 'row label required')
            if data['kind'] == 'series':
                require(type(row.get('x')) is int and row['x'] >= 0, 'series x must be a nonnegative index')
                key = (row['label'], row['x'])
                require(key not in keys, 'duplicate series/index')
                keys.add(key)
            value = row.get('value')
            if value is None:
                require(nonempty(row.get('reason')), 'missing data needs a reason')
                continue
            require(number(value) and value >= 0, 'values must be finite and nonnegative')
            require(row.get('status') in STATUS_COLORS, 'numeric points need an actual status')
            if 'main_improvement' in row:
                require(nonempty(row['main_improvement']), 'point main improvement must be nonempty')
            require(data['synthetic'] or row.get('measurement_ids'), 'actual values need measurement IDs')
            if 'low' in row or 'high' in row:
                require(
                    number(row.get('low')) and number(row.get('high')) and 0 <= row['low'] <= value <= row['high'],
                    'invalid uncertainty interval')
                require(nonempty(data.get('uncertainty_method')), 'uncertainty intervals need the declared method')

    validate_milestones(data)
    if 'revision_table' in data:
        revision_table_rows(data, performance_points(data))


def _validate_timeline_scope(data, provenance, rows):
    from flagmega.optimize.render.workspace import nonempty, require

    recorded_callers = data.get('scope') == 'observed_TIR_callers'
    require(data['unit'] == ('raw globaltimer units' if recorded_callers else 'ns'),
            'timeline unit must match its admitted clock scope')
    require(nonempty(data.get('invocation')), 'timeline invocation is required')
    clock = data.get('timebase', {})
    recorded_leaders = data.get('scope') == 'observed_role_leaders'
    if recorded_callers:
        require(not data['synthetic'] and not data.get('window_ns'),
                'observed callers cannot claim the whole model window')
        capture = data.get('caller_capture', {})
        require(
            capture.get('health_validated') is True and capture.get('observer') == 'physical_warp_caller'
            and type(capture.get('cta')) is int and capture['cta'] >= 0 and type(capture.get('SM')) is int,
            'actual caller CTA/SM attribution required')
        require(
            capture.get('observed_engine_busy') is False and capture.get('full_model_window') is False,
            'caller envelopes cannot claim engine busy or full model time')
        for key in ('source_pin', 'clock_pin', 'dataset_pin'):
            pin = capture.get(key, {})
            require(
                any(pin.get('path') == item['path'] and pin.get('sha256') == item['sha256'] for item in provenance),
                'callers need pinned source, clock and admitted dataset')
        require(
            nonempty(clock.get('source')) and clock.get('actual_resolution_ns') is None
            and clock.get('host_alignment') is None and clock.get('alignment') == 'pending',
            'raw caller clock calibration must remain unknown')
        window = data.get('observed_window_raw_units')
        require(
            isinstance(window, list) and len(window) == 2 and all(type(t) is int for t in window)
            and 0 <= window[0] < window[1], 'callers need the actual emitted raw-unit window')
    elif recorded_leaders:
        require(not data['synthetic'] and not data.get('window_ns'),
                'recorded leaders cannot claim a full model window')
        capture = data.get('leader_capture', {})
        require(
            capture.get('health_validated') is True and capture.get('observer') == 'role_local_leader'
            and type(capture.get('cta')) is int and capture['cta'] >= 0,
            'recorded leader health/CTA attribution required')
        require(
            capture.get('observed_engine_busy') is False and capture.get('full_model_window') is False,
            'leader envelopes cannot claim engine busy or full model time')
        for key in ('source_pin', 'clock_pin'):
            pin = capture.get(key, {})
            require(
                any(pin.get('path') == item['path'] and pin.get('sha256') == item['sha256'] for item in provenance),
                'recorded leaders need pinned source and nominal clock documentation')
        require(
            nonempty(clock.get('source')) and clock.get('nominal_ns_verified') is True
            and (clock.get('resolution_ns') is None
                 or type(clock.get('resolution_ns')) is int and clock['resolution_ns'] > 0),
            'recorded leaders need documented nominal ns; unknown resolution stays null')
        require(
            clock.get('alignment') == 'pending',
            'recorded leader mode does not establish calibrated clock alignment')
        window = data.get('observed_window_ns')
        require(
            isinstance(window, list) and len(window) == 2 and all(type(t) is int for t in window)
            and 0 <= window[0] < window[1], 'recorded leaders need their emitted observed window')
    else:
        require(
            nonempty(clock.get('source')) and type(clock.get('resolution_ns')) is int
            and clock['resolution_ns'] > 0, 'timeline needs a real clock source/resolution')
        require(
            clock.get('alignment') == ('synthetic' if data['synthetic'] else 'validated_common'),
            'timeline lanes require a shared validated timebase')
        window = data.get('window_ns')
        require(
            isinstance(window, list) and len(window) == 2 and all(type(t) is int for t in window)
            and 0 <= window[0] < window[1], 'timeline needs the full model window_ns')
        require(data.get('scope') == 'whole_model', 'graph timeline must declare whole_model scope')
    ids = set()
    for row in rows:
        require(nonempty(row.get('label')), 'timeline lane label required')
        require(
            row.get('status') in {'captured', 'unavailable', 'not_used', 'not_applicable'},
            'invalid timeline lane status')
        require(isinstance(row.get('intervals'), list), 'intervals list required')
        require(row['status'] == 'captured' or not row['intervals'], 'unavailable lanes cannot contain intervals')
        for interval in row['intervals']:
            require(nonempty(interval.get('id')) and interval['id'] not in ids, 'interval IDs must be unique')
            ids.add(interval['id'])
            start_key, end_key = ('start_raw_units', 'end_raw_units') if recorded_callers else ('start_ns',
                                                                                                'end_ns')
            begin, end = interval.get(start_key), interval.get(end_key)
            require(
                type(begin) is int and type(end) is int and 0 <= begin <= end,
                'intervals need ordered integer clock values')
            require(window[0] <= begin <= end <= window[1], 'operator interval leaves its observed window')
            if recorded_callers:
                require(
                    interval.get('cta') == capture['cta'] and interval.get('SM') == capture['SM']
                    and interval.get('role') in {'consumer', 'producer'} and type(interval.get('warp')) is int
                    and interval['evidence'] == 'inflight_envelope',
                    'caller lanes require one actual CTA/SM and physical role envelopes')
            require(
                interval.get('kind') in COLORS and interval.get('evidence') in EVIDENCE,
                'invalid interval kind/evidence')
            require(not data['synthetic'] or interval['evidence'] not in {'observed_activity', 'sampled'},
                    'synthetic events cannot claim observed activity')
            if recorded_leaders:
                require(
                    interval.get('cta') == capture['cta'] and interval.get('role') in {'consumer', 'producer'}
                    and interval['evidence'] == 'inflight_envelope',
                    'recorded leader lanes need one actual CTA and role-local envelopes')
