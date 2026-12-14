# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Thread a logical 1-D launch domain through clustered Triton leaves."""
from __future__ import annotations

import ast

from flagmega.errors import CodegenError


def rebase_cta_sources(source, events):
    """Rewrite the selected leaf call graph, leaving the physical entry alone.

    Scan the rendered AST, not the raw templates: e.g. a persistent head
    helper may still mention a physical CTA id in one of its static arms.
    Preserve original source text except at the checked rewrite sites.
    """
    tree = ast.parse(source)
    definitions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    roots = {e['symbol'] for branch in events for e in branch.get('local_events', (branch,))
             if e.get('kind') != 'barrier'}
    roots |= {e['last_arrival']['consumer']['symbol'] for branch in events
              for e in branch.get('local_events', (branch,)) if e.get('last_arrival')}
    if not roots <= definitions.keys():
        raise CodegenError('Disjoint CTA cluster references an unrendered leaf.')
    lines = source.encode().splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    data = b''.join(lines)

    def position(line, col):
        return offsets[line - 1] + col

    dependencies = {}
    references = {}
    intrinsics = {}
    seen = set()
    pending = list(roots)
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        fn = definitions[name]
        refs = [n for s in fn.body for n in ast.walk(s)]
        if any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)) for n in refs):
            raise CodegenError(f'Disjoint CTA cluster cannot rebase nested callable in {name}.')
        local_calls = [n for n in refs if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                       and n.func.id in definitions]
        dependencies[name] = {n.func.id for n in local_calls}
        references[name] = local_calls
        pending.extend(dependencies[name] - seen)
        call_by_func = {id(n.func): n for n in refs if isinstance(n, ast.Call)}
        for ref in refs:
            if not isinstance(ref, ast.Attribute):
                continue
            if ref.attr in ('shard_id', 'grid_barrier', 'distributed_barrier', 'warp_specialize'):
                raise CodegenError(f'Disjoint CTA cluster cannot rebase {ref.attr} in {name}.')
            if ref.attr not in ('program_id', 'num_programs'):
                continue
            call = call_by_func.get(id(ref))
            if (not isinstance(ref.value, ast.Name) or ref.value.id != 'tl' or call is None
                    or len(call.args) != 1 or call.keywords or not isinstance(call.args[0], ast.Constant)
                    or type(call.args[0].value) is not int or call.args[0].value not in (0, 1, 2)):
                raise CodegenError(f'Disjoint CTA cluster has an unsupported {ref.attr} reference in {name}.')
            axis = call.args[0].value
            value = ('_fm_pid' if ref.attr == 'program_id' else '_fm_grid') if axis == 0 else (
                '0' if ref.attr == 'program_id' else '1')
            intrinsics.setdefault(name, []).append((call, value))

    needs_domain = roots | intrinsics.keys()
    while True:
        expanded = needs_domain | {f for f, callees in dependencies.items() if callees & needs_domain}
        if expanded == needs_domain:
            break
        needs_domain = expanded

    edits = []
    for name in needs_domain:
        fn = definitions[name]
        start = position(fn.lineno, fn.col_offset)
        insert = data.index(b'(', start, offsets[fn.lineno]) + 1
        # Logical domain comes first so signatures with defaults and keyword
        # actuals retain their original binding behavior.
        edits.append((insert, insert, b'_fm_pid, _fm_grid: tl.constexpr, '))
        for call in references[name]:
            if call.func.id in needs_domain:
                start = position(call.func.end_lineno, call.func.end_col_offset)
                insert = data.index(b'(', start) + 1
                edits.append((insert, insert, b'_fm_pid, _fm_grid, '))
        for call, value in intrinsics.get(name, ()):
            edits.append((position(call.lineno, call.col_offset),
                          position(call.end_lineno, call.end_col_offset), value.encode()))
    for begin, end, patch in sorted(edits, reverse=True):
        data = data[:begin] + patch + data[end:]
    return data.decode()
