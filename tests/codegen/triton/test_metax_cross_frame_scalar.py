# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from flagmega.codegen.triton.programs.metax_cross_frame_scalar import FLAG, KEY, _apply, fold_envelopes, table_matches
from flagmega.codegen.triton.tir_package import describe_tir_package
from flagmega.errors import CodegenError
from flagmega.ir import load_module


def test_table_proof_requires_nonnegative_exact_record():
    assert table_matches((275200,549632),2,0,(0,1),(275200,549632))
    assert not table_matches((275200,549632),2,-2,(0,1),(275200,549632))
    assert not table_matches((275200,549632),2,True,(0,1),(275200,549632))
    assert not table_matches((275200,549632),2,0,(1,0),(275200,549632))


def test_different_stats_body_cannot_share_kernel():
    one=(0,{'symbol':'old'},{'symbol':'new'},{'tile':256},0,6,0,8704)
    other=(*one[:3],{'tile':128},*one[4:])
    with pytest.raises(CodegenError,match='different producer'):
        _apply(SimpleNamespace(),[one,other])


def test_nonadjacent_previous_frame_refused():
    rows=[{'call_path':['n'],KEY:{'previous_path':['p'],'previous_symbol':'wrong'}}]
    instances=[('f',('p',),('s',)),('f',('n',),('copy','norm'))]
    with pytest.raises(CodegenError,match='nonadjacent'):
        fold_envelopes(SimpleNamespace(metadata={FLAG:True}),instances,rows)


def test_real_288_to_261_preserves_head_tail_and_payload():
    key = 'FLAGMEGA_CROSS_FRAME_STRICT_CORPUS'
    if key not in os.environ:
        pytest.skip(f'set {key} to the strict 288-row corpus')
    p = Path(os.environ[key]) / 'ir/final.py'
    if not os.environ[key] or not p.is_file():
        pytest.fail(f'{key} must point to a corpus with ir/final.py.')
    m = load_module(p)
    a=describe_tir_package(m,specialize_readonly_layout=True)
    b=describe_tir_package(replace(m,metadata={**m.metadata,FLAG:True}),specialize_readonly_layout=True)
    assert len(a['kernels'])==288 and len(b['kernels'])==261
    assert a['function_offset_tables']==b['function_offset_tables']
    assert a['triton_readonly_device_layout']==b['triton_readonly_device_layout']
    rows=[r for r in b['kernels'] if KEY in r]
    assert len(rows)==27 and all(r['grid']==[16,1,1] and not r['requires_grid_wide_sync'] for r in rows)
    assert {tuple(r[KEY][k] for k in ('hidden_byte','scalar_byte')) for r in rows}=={(275200,549632),(0,8704)}
    for x in (0,-5,-4,-3,-2,-1):
        assert {k:v for k,v in a['kernels'][x].items() if k!='symbol'}=={k:v for k,v in b['kernels'][x].items() if k!='symbol'}
