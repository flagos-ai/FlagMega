# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Select ordered sparse attention for the C550 three-token verifier."""

from flagmega.errors import CodegenError


def project_qsa(descriptor):
    programs = {p['symbol']: p for p in descriptor['programs']}
    expected = (512, 256, 16, 2, 256)
    hits = 0
    for launch in descriptor['kernels']:
        if launch['calls'] != ['n338']:
            continue
        call, = programs[launch['entry_symbol']]['render_calls']
        leaf = call['leaf']
        shape = tuple(leaf[key] for key in ('capacity', 'page_size', 'heads', 'kv_heads', 'width'))
        if (launch['grid'] != [48, 1, 1] or launch['num_warps'] != 4
                or call['family'] != 'decode_qsa_sparse_attend_gate_batch'
                or not leaf.get('qsa_ordered_v4') or not leaf['all_visible'] or shape != expected):
            raise CodegenError('Verifier QSA does not match the ordered sparse-attention contract.')
        call['metax_qsa_schedule'] = True
        hits += 1
    if hits != 10:
        raise CodegenError(f'Expected ten verifier QSA frames, found {hits}.')
