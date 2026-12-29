# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir as fm
from flagmega.compiler import Compiler
from flagmega.compiler.core.passes import freeze_constant_islands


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
