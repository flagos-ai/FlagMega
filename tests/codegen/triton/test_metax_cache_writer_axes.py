# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

import pytest

from flagmega import ir
from flagmega.codegen.triton.renderers.attention.qkv_statistics_renderer import _separate_cache_writer_types
from flagmega.errors import CodegenError


def _fixture(mesh=(16, 16)):
    p = ir.Placement(mesh, 'yx', 'bb')
    def head(n, axis):
        return ir.DistributedType(ir.tensor_type('bfloat16', (1, n, 128)),
                                  (ir.SBP.broadcast(), ir.SBP.split_block_cyclic((axis,), 1), ir.SBP.broadcast()), p)
    return ir.TupleType((head(16, 1), head(8, 1), head(8, 0)))


def test_separates_owners_without_retyping_head_rows():
    before = _fixture()
    after = _separate_cache_writer_types(before, {'semantic_attrs': {'qkv_layout': ('seq', 'head', 'dim')}})
    assert [t.axis_policies[1].stages[0].hierarchy_axes for t in after.fields] == [(1,), (0,), (1,)]
    assert [t.tensor for t in before.fields] == [t.tensor for t in after.fields]
    assert before.fields[0] is after.fields[0]


@pytest.mark.parametrize('case', ['rectangular', 'bad_layout', 'partial', 'unequal_kv'])
def test_rejects_unsupported_cache_domain(case):
    t = _fixture((16, 8) if case == 'rectangular' else (16, 16))
    layout = ('head','seq','dim') if case == 'bad_layout' else ('seq','head','dim')
    if case == 'partial':
        t = replace(t, fields=(t.fields[0], replace(t.fields[1], partial=ir.SBP.partial((0,))), t.fields[2]))
    if case == 'unequal_kv':
        t = replace(t, fields=(t.fields[0], t.fields[0], t.fields[2]))
    with pytest.raises(CodegenError, match='C550 separate cache writers'):
        _separate_cache_writer_types(t, {'semantic_attrs': {'qkv_layout': layout}})
