# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir as fm
from flagmega.compiler import Compiler
from flagmega.passes import freeze_constant_islands


@pytest.mark.parametrize("frozen", [False, True])
def test_distribution_checkpoints_resume_into_fusion(frozen):

    class Graph(fm.Module):

        def forward(self):
            x = self.input("x", fm.tensor_type("float32", (8, )))
            self.function("main", (x, ), (x, ))

    module = Graph(dialect="ftt", stage="distribute", entry="main").build()
    if frozen:
        module = freeze_constant_islands(module)
    result = Compiler().compile(module, stop_after="fuse-regions")
    assert result.module.stage == "fuse-regions"
    assert [p.name for p in result.reports[0].pass_executions] == ["fuse-regions"]


def test_refined_checkpoint_rewrites_graph_patterns():
    from tests.passes.target_independent.test_form_qkv_rope_with_cache import QKVRoPERegion
    from dataclasses import replace

    source = replace(QKVRoPERegion(rotary_dim=32).build(), stage="imported")
    compiler = Compiler()
    refined = compiler.compile(source, stop_after="refine-buckets").module
    result = compiler.compile(refined, stop_after="rewrite-graph")
    assert result.module.stage == "rewrite-graph"
    assert sum(n.op == "nn.qkv_rope_with_cache" for n in result.module.nodes) == 1
    assert [p.name for p in result.reports[0].pass_executions] == ["rewrite-graph"]
