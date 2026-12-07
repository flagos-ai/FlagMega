# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
# Derived from FlagTree; see LICENSE.metax-upstream.txt.
"""Opt-in owner-major permutation for contiguous packed C550 GEMV weights."""
from flagmega.codegen.readonly_layout import (
    READONLY_DEVICE_LAYOUT_SCHEMA,
    owner_major_weight_records,
    readonly_roots,
)
from flagmega.codegen.triton.physical_access import emit_buffer_pointer
from flagmega.errors import CodegenError
from flagmega.ir import verify_buffer_plan


_WEIGHT_ROLES = {
    'dense_matmul': ('dense', (('rhs', 'weight', 'weight_offset'),)),
    'dense_matmul_glu': ('dense_glu', (
        ('gate_weight', 'gate_weight', 'gate_weight_offset'),
        ('up_weight', 'up_weight', 'up_weight_offset'),
    )),
}


def select_owner_major(module, calls):
    """Validate the entire consumer closure before changing any pointer."""
    plan = verify_buffer_plan(module)
    layouts, selected = {}, []
    for call in calls:
        roles = _WEIGHT_ROLES.get(call.get('family'))
        if (roles is None or call.get('variant') != 'packed_k_major_gemv'
                or call.get('packed_layout') != 'k_major_n8_k16'):
            continue
        prefix, fields = roles
        n, k = int(call['local_n_capacity']), int(call['local_k_capacity'])
        if n <= 0 or k <= 0 or n % 8 or k % 16:
            continue
        candidates = []
        for formal, field, offset in fields:
            args = [a for a in call['inputs'] if a['formal'] == formal]
            if len(args) != 1 or len(args[0].get('buffers', ())) != 1:
                break
            binding, = args[0]['buffers']
            abi = binding['abi']
            if 'view_byte_offset' in abi or abi.get('pool_scope_stride_bytes', 0):
                break
            stride = int(abi['scalar_storage_strides'][0])
            records = owner_major_weight_records(plan, binding, n, k, stride)
            if not records:
                break
            candidates.append((binding, field, offset, records))
        if len(candidates) != len(fields):
            continue
        for binding, field, offset, records in candidates:
            for record in records:
                prior = layouts.setdefault(record['offset'], record)
                if prior != record:
                    raise CodegenError('Conflicting MetaX readonly owner layouts.')
            selected.append((call, binding, field, offset, n, k, prefix))
    chosen = {(id(c), id(b)) for c, b, *_ in selected}
    for call in calls:
        for argument in call.get('inputs', ()):
            for binding in argument.get('buffers', ()):
                roots = readonly_roots(plan, plan.buffer_map[binding['actual']])
                if any(root.offset in layouts for root in roots) and (id(call), id(binding)) not in chosen:
                    raise CodegenError('MetaX readonly root has an incompatible consumer.')
    for _, outputs in plan.entry_outputs:
        for value in outputs:
            if any(root.offset in layouts for root in readonly_roots(plan, plan.buffer_map[value])):
                raise CodegenError('MetaX readonly permutation cannot escape as an output.')
    for call, binding, field, offset, n, k, prefix in selected:
        abi = binding['abi']
        pointer = emit_buffer_pointer(abi, binding['runtime_argument'])
        call[field] = f"({pointer} + ({abi['owner_index_expression']}) * {n*k})"
        nn, kk = f'{prefix}_local_n_offsets[:, None]', f'{prefix}_local_k_offsets[None, :]'
        call[offset] = f'(({kk}) // 16) * {n*16} + (({nn}) // 8) * 128 + (({nn}) % 8) * 16 + (({kk}) % 16)'
        call['metax_owner_major_weight'] = True
    return {'schema': READONLY_DEVICE_LAYOUT_SCHEMA, 'buffers': sorted(layouts.values(), key=lambda r: r['offset'])}
