# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The C550 ordinary target cannot consume the optional fused lookup ABI."""
from dataclasses import replace

import pytest

from flagmega.passes.tir.fuse_distributed_ops import fuse_distributed_ops
from flagmega.targets import get_target
from tests.passes.tir.test_fuse_gather_reduce_norm_apply import _graph


@pytest.mark.parametrize('round_before_scale', [False, True])
def test_c550_keeps_existing_typed_publication_and_rounding(round_before_scale):
    m = _graph()
    nod = m.node_map['output']
    m = replace(m, nodes=tuple(replace(x, attrs={**x.attrs, 'round_before_scale': round_before_scale})
                               if x.id == nod.id else x for x in m.nodes))
    target = get_target('metax-c550')
    a = fuse_distributed_ops(m, fusion_rules=target.pre_post_ops_rules(),
                             fuse_partial_norm_apply=target.fuse_partial_norm_apply)
    b = fuse_distributed_ops(m)
    assert a.node_map['output'] == m.node_map['output']
    assert a.node_map['materialized'] == m.node_map['materialized']
    assert 'materialized' not in b.node_map
    assert b.node_map['output'].op == 'ftt.gather_reduce_norm_apply'
