# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
# Derived from FlagTree; see LICENSE.metax-upstream.txt.
"""Opt-in owner-major permutation for contiguous packed C550 GEMV weights."""
from collections import defaultdict
from collections.abc import Mapping
from itertools import accumulate
from math import prod

from flagmega.artifacts.source_layout import content_digest
from flagmega.codegen.readonly_layout import (
    READONLY_DEVICE_LAYOUT_SCHEMA,
    owner_major_weight_records,
    readonly_roots,
)
from flagmega.codegen.triton.layout.physical_access import emit_buffer_pointer
from flagmega.errors import ArtifactError, CodegenError
from flagmega.ir import DistributedBufferStorageKind, verify_buffer_plan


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


SOA_SCHEMA = 'flagmega.metax-readonly-layout/v3'
SOA_POLICY = 'metax_ggml_soa_v1'

# (plane name, byte start in a canonical GGML block, width in bytes).
_FORMAT_PLANES = {
    'Q6_K': (('ql', 0, 128), ('qh', 128, 64), ('sc', 192, 16), ('d', 208, 2)),
    'Q5_K': (('ql', 48, 128), ('qh', 16, 32), ('hdr', 0, 16)),
    'Q4_K': (('ql', 16, 128), ('hdr', 0, 16)),
    'IQ4_XS': (('qs', 8, 128), ('hdr', 0, 8)),
    'Q8_0': (('qs', 2, 32), ('d', 0, 2)),
}


# Payload has a lane/fragment swizzle; panel16 metadata is instead
# [expert, panel, block (Q8_0 pair), row, raw metadata bytes].
_PANEL16_WIDTHS = {
    'Q8_0': {'qs': 64}, 'IQ4_XS': {'qs': 64}, 'Q4_K': {'ql': 64},
    'Q5_K': {'ql': 64, 'qh': 32}, 'Q6_K': {'ql': 64, 'qh': 64},
}


def _panel16_geometry(record):
    return record['rows'] % 16 == 0 and all(
        record['blocks_per_row'] * record['planes'][name]['bytes_per_block'] % width == 0
        for name, width in _PANEL16_WIDTHS[record['format']].items())


def soa_geometry(encoding, *, root_offset, experts, rows, blocks_per_row):
    """Return the unpadded plane geometry only when each plane base is aligned."""
    fields = _FORMAT_PLANES.get(encoding)
    if (fields is None or type(root_offset) is not int or root_offset < 0 or root_offset % 128
            or any(type(value) is not int or value <= 0 for value in (experts, rows, blocks_per_row))
            or (encoding == 'Q8_0' and blocks_per_row % 8)):
        return None
    blocks = rows * blocks_per_row
    block_bytes = sum(width for _, _, width in fields)
    stride = blocks * block_bytes
    offsets = (0, *accumulate(blocks * width for _, _, width in fields[:-1]))
    if (experts > 1 and stride % 128) or any(offset % 128 for offset in offsets):
        return None
    return {
        'format': encoding, 'experts': experts, 'rows': rows, 'blocks_per_row': blocks_per_row,
        'expert_stride': stride, 'planes': {
            name: {'offset': offset, 'bytes_per_block': width}
            for (name, _, width), offset in zip(fields, offsets, strict=True)
        },
    }


def _canonical_root(plan, buffer):
    while buffer.alias_of is not None:
        buffer = plan.buffer_map[buffer.alias_of]
    return buffer


def _known_roots(plan, buffer, callers, seen=()):
    """Keep the known readonly side of a mixed-view or mixed-caller use."""
    if buffer.storage == 'rdata':
        return (_canonical_root(plan, buffer),)
    if buffer.storage != 'parameter' or buffer.function in seen:
        return ()
    return tuple(root for call in callers[buffer.function]
                 for root in _known_roots(plan, plan.resolve_call_buffer(call.call, buffer.id), callers,
                                          (*seen, buffer.function)))


def _root_record(root, encoding):
    if (root.storage != 'rdata' or root.alias_of is not None or root.dtype.value != 'uint8'
            or root.distributed_storage_kind is not DistributedBufferStorageKind.CANONICAL_GLOBAL
            or not root.mem_span.start.is_fixed or root.byte_offset != 0
            or len(root.shape) not in (2, 3)):
        return None
    block_bytes = sum(width for _, _, width in _FORMAT_PLANES[encoding])
    experts = root.shape[0] if len(root.shape) == 3 else 1
    rows, row_bytes = root.shape[-2:]
    blocks, remainder = divmod(row_bytes, block_bytes)
    strides = tuple(prod(root.shape[i + 1:]) for i in range(len(root.shape)))
    if remainder or root.nbytes != experts * rows * row_bytes or tuple(root.strides) != strides:
        return None
    geometry = soa_geometry(encoding, root_offset=root.offset, experts=experts, rows=rows, blocks_per_row=blocks)
    return None if geometry is None else {'buffer': root.id, 'offset': root.offset, 'nbytes': root.nbytes, **geometry}


def select_ggml_soa(module, calls, policy, *, attach=True):
    """Seal a whole-root reader census and annotate only readers that can all use SoA."""
    plan = verify_buffer_plan(module)
    calls = tuple(calls)
    callers = defaultdict(list)
    for site in plan.call_map.values():
        callers[site.callee].append(site)
    readers = []
    ineligible = set()
    records = {}
    for call in calls:
        attrs = call.get('semantic_attrs', {})
        encoding = attrs.get('encoding')
        family = call.get('family')
        if family in ('decode_hc_down_low_prepare_batch', 'decode_hc_up_collapse_prepare_batch',
                      'decode_hc_low_up_collapse_prepare_batch'):
            family = 'ggml_matvec'
        if family is not None and call.get('supports_metax_soa'):
            family = family.removesuffix('_batch')
        for argument in (*call.get('inputs', ()), *call.get('outputs', ())):
            for binding in argument.get('buffers', ()):
                buffer = plan.buffer_map[binding['actual']]
                known = {root.id: root for root in _known_roots(plan, buffer, callers)}
                if not known:
                    continue
                formal = argument['formal']
                abi = binding['abi']
                full_roots = readonly_roots(plan, buffer)
                if (family not in policy.families or formal != 'weight' or encoding not in _FORMAT_PLANES
                        or call.get('supports_metax_soa') is not True
                        or len(argument['buffers']) != 1 or not full_roots or 'view_byte_offset' in abi
                        or abi.get('pool_scope_stride_bytes') or abi.get('component_stride_scalar_elements')):
                    ineligible.update(known)
                    continue
                selected = []
                for root in full_roots:
                    record = _root_record(root, encoding)
                    if (record is None or root.shape != tuple(abi['logical_shape'])
                            or tuple(root.strides) != tuple(abi['scalar_storage_strides'])):
                        break
                    selected.append(record)
                else:
                    for record in selected:
                        prior = records.setdefault(record['buffer'], record)
                        if prior != record:
                            ineligible.add(record['buffer'])
                    readers.append((call, formal, tuple(known)))
                    continue
                ineligible.update(known)
    for _, outputs in plan.entry_outputs:
        for output in outputs:
            ineligible.update(root.id for root in _known_roots(plan, plan.buffer_map[output], callers))

    # A function parameter is rendered once for all call sites. If one root
    # cannot move, all roots accessed by that same formal must stay canonical.
    changed = True
    while changed:
        prior = len(ineligible)
        for _, _, roots in readers:
            if ineligible.intersection(roots):
                ineligible.update(roots)
        changed = len(ineligible) != prior
    qualified = sorted((record for key, record in records.items() if key not in ineligible), key=lambda r: r['offset'])
    if any(left['offset'] + left['nbytes'] > right['offset'] for left, right in zip(qualified, qualified[1:])):
        raise CodegenError('C550 SoA roots overlap.')
    if attach:
        for call, formal, roots in readers:
            if not ineligible.intersection(roots):
                geometry = {key: value for key, value in records[roots[0]].items()
                            if key not in {'buffer', 'offset', 'nbytes'}}
                call.setdefault('metax_soa_weights', {})[formal] = geometry
                if module.metadata.get('metax_soa_panel16') is True:
                    call['metax_soa_reader_roots'] = tuple(sorted(roots))
    contract = {'schema': SOA_SCHEMA, 'module_semantic_hash': module.semantic_hash, 'buffers': qualified}
    return {**contract, 'plan_sha256': content_digest(contract)}


_PANEL16_READER_KEYS = ('metax_head_xpose', 'metax_grouped_xpose', 'metax_q8_xpose_pair',
                        'metax_dense_xpose', 'metax_nextn_eh_matrix', 'metax_hc_up_panel16',
                         'metax_qsa_hc_panel16_up', 'metax_hc_q5_panel16_up')


def seal_panel16(soa, calls, programs):
    """Close the physical sublayout over every emitted reader and paired root.

    A reused function may read any of its formal's roots, and a paired leaf
    has only one layout bit for both operands. One incompatible reader thus
    disables panel16 for the entire connected component. Use post-projection
    readers, so an unpaired, unfused, or reference path cannot silently inherit
    a layout intended for the replaced call.
    """
    records = {row['buffer']: row for row in soa['buffers']}
    eligible = {key for key, row in records.items() if _panel16_geometry(row)}
    cohort = []
    covered = set()
    for program in programs:
        for call in program['render_calls']:
            primary = call.get('metax_soa_reader_roots', ())
            secondary = call.get('metax_soa_second_reader_roots', ())
            if not primary:
                if call.get('metax_soa_weights') or secondary:
                    raise CodegenError('Panel16 SoA reader has no verified root set.')
                continue
            if bool(secondary) != bool(call.get('second_soa_weights')):
                raise CodegenError('Panel16 paired reader has no verified second root set.')
            roots = set((*primary, *secondary))
            if not roots <= records.keys():
                raise CodegenError('Panel16 projects an unknown SoA root.')
            covered.add(call['call'])
            if secondary:
                covered.add(call['metax_soa_second_reader_call'])
            candidate = (call['leaf']['n'] % 16 == 0 and not call.get('metax_wide_q5_xpose')
                         and (not call.get('metax_q5_mtile') or call.get('metax_nextn_eh_matrix') is True)
                         and any(call.get(key) is True for key in _PANEL16_READER_KEYS))
            if not candidate:
                eligible.difference_update(roots)
            cohort.append((call, roots))
    for call in calls:
        if call['call'] not in covered:
            eligible.difference_update(call.get('metax_soa_reader_roots', ()))

    while True:
        count = len(eligible)
        for _, roots in cohort:
            if not roots <= eligible:
                eligible.difference_update(roots)
        if len(eligible) == count:
            break
    for call, roots in cohort:
        if roots <= eligible:
            call['metax_soa_panel16'] = True
        else:
            call.pop('metax_soa_panel16', None)
    result = {key: val for key, val in soa.items() if key != 'plan_sha256'}
    result['buffers'] = [{**row, 'panel16': key in eligible} for key, row in records.items()]
    return {**result, 'plan_sha256': content_digest(result)}


def validate_ggml_soa(contract, module):
    """Check the sealed device permutation independently of the pool contents."""
    if (not isinstance(contract, Mapping) or contract.get('schema') != SOA_SCHEMA
            or module.metadata.get('codegen_backend') != 'triton-tle'
            or contract.get('module_semantic_hash') != module.semantic_hash
            or not isinstance(contract.get('buffers'), (tuple, list))
            or contract.get('plan_sha256') != content_digest({key: val for key, val in contract.items()
                                                              if key != 'plan_sha256'})):
        raise ArtifactError('Invalid C550 SoA layout identity.')
    roots = verify_buffer_plan(module).buffer_map
    end = 0
    for record in contract['buffers']:
        if not isinstance(record, Mapping):
            raise ArtifactError('C550 SoA layout requires a buffer record.')
        root = roots.get(record.get('buffer'))
        encoding = record.get('format')
        expected = _root_record(root, encoding) if root is not None and encoding in _FORMAT_PLANES else None
        panel_opt_in = module.metadata.get('metax_soa_panel16') is True
        if expected is not None and panel_opt_in:
            panel = record.get('panel16')
            if type(panel) is not bool or panel and not _panel16_geometry(expected):
                raise ArtifactError('Invalid C550 SoA panel16 geometry.')
            expected['panel16'] = panel
        if expected is None or dict(record) != expected or record['offset'] < end:
            raise ArtifactError('C550 SoA layout does not match the canonical root geometry.')
        end = record['offset'] + record['nbytes']
    return end


# GPU1-qualified (rows, GGML blocks per row). Q8_0 K=512, Q4_K,
# and Q6_K HC-up retain their previous byte order.
_PANEL16_METADATA_SHAPES = {
    'IQ4_XS': {(512, 8)},
    'Q5_K': {(12288, 8), (2048, 16)},
    'Q8_0': {(2048, 128), (8192, 64)},
    'Q6_K': {(248320, 8)},
}


def _has_panel16_metadata(record):
    return record.get('panel16') and (
        record['rows'], record['blocks_per_row']) in _PANEL16_METADATA_SHAPES.get(record['format'], ())


def _copy_panel16_metadata(field, plane, record, name, width, *, inverse=False):
    """Copy uninterpreted metadata bytes, keeping both Q8_0 scales in a pair."""
    experts = field.shape[0]
    panels = record['rows'] // 16
    pair = 2 if record['format'] == 'Q8_0' and name == 'd' else 1
    chunks = record['blocks_per_row'] // pair
    canonical = field.view(experts, panels, 16, chunks, pair, width)
    packed = plane.view(experts, panels, chunks, 16, pair, width)
    if inverse:
        canonical.copy_(packed.transpose(2, 3))
    else:
        packed.copy_(canonical.transpose(2, 3))


def _permute_experts(source, dest, record, *, inverse=False):
    """Copy complete experts between disjoint canonical and SoA byte views."""
    stride = record['expert_stride']
    blocks = record['rows'] * record['blocks_per_row']
    aos, soa = (dest, source) if inverse else (source, dest)
    aos = aos.view(-1, blocks, stride // blocks)
    for name, start, width in _FORMAT_PLANES[record['format']]:
        offset = record['planes'][name]['offset']
        plane = soa.narrow(1, offset, blocks * width)
        field = aos[:, :, start:start + width]
        subpanel = _PANEL16_WIDTHS[record['format']].get(name) if record.get('panel16') else None
        if subpanel is None:
            if _has_panel16_metadata(record):
                _copy_panel16_metadata(field, plane, record, name, width, inverse=inverse)
                continue
            plane = plane.view(-1, blocks, width)
            if inverse:
                field.copy_(plane)
            else:
                plane.copy_(field)
            continue
        n, row_bytes = record['rows'], record['blocks_per_row'] * width
        panels, chunks, vec = n // 16, row_bytes // subpanel, subpanel // 16
        n_experts = source.shape[0]
        # For within-block subpanels the AoS dimensions remain a view. An
        # across-block reshape (Q8_0), or the inverse, may copy this plane,
        # but apply_ggml_soa already bounds the number of experts per batch.
        if inverse:
            ordinary = plane.view(n_experts, panels, chunks, 4, 16, vec, 4).permute(0, 1, 4, 2, 5, 3, 6)
            # Some subpanels span multiple GGML blocks (Q8_0 groups pairs).
            field.copy_(ordinary.reshape(n_experts, blocks, width))
        else:
            ordinary = field.reshape(n_experts, panels, 16, chunks, vec, 4, 4)
            plane.view(n_experts, panels, chunks, 4, 16, vec, 4).copy_(ordinary.permute(0, 1, 3, 5, 2, 4, 6))


def apply_ggml_soa(pool, contract, module, *, buffer_ids=None, inverse=False):
    """Permute fresh bytes before capture using bounded expert-batch scratch."""
    import torch

    end = validate_ggml_soa(contract, module)
    if (pool.dtype != torch.uint8 or pool.ndim != 1 or not pool.is_contiguous()
            or pool.data_ptr() % 128 or pool.numel() < end):
        raise ArtifactError('C550 SoA requires an aligned contiguous device byte pool.')
    for record in contract['buffers']:
        if buffer_ids is not None and record['buffer'] not in buffer_ids:
            continue
        stride = record['expert_stride']
        experts = record['experts']
        batch = min(experts, max(1, (32 * 1024**2) // stride))
        scratch = torch.empty((batch, stride), device=pool.device, dtype=pool.dtype)
        for expert in range(0, experts, batch):
            size = min(batch, experts - expert)
            target = pool.narrow(0, record['offset'] + expert * stride, size * stride).view(size, stride)
            _permute_experts(target, scratch[:size], record, inverse=inverse)
            target.copy_(scratch[:size])
    return pool
